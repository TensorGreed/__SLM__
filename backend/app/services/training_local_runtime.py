"""``builtin.local_process``: real training in the API process -- no Redis, no Celery worker.

Opt-in (``TRAINING_BACKEND=local`` or a run's ``training_runtime_id: builtin.local_process``;
the default stays ``external``). The run's command (``TRAINING_EXTERNAL_CMD``, i.e.
``scripts/train.py``) is spawned by the API process itself, in its own session, through the
same runner the Celery task uses (``training_command_runner.run_training_command``). Its
telemetry goes straight to the training websocket broadcast (``training_service.broadcast_event``,
as the simulate runtime does) instead of Redis pub/sub. Status, report, checkpoints, the
``training_start`` watcher and the automatic lift check are the real-run code paths, unchanged.

Rules:
* One local run at a time per API process (and none while another process's local run is
  alive): a second start is refused with "already running" (HTTP 409).
* The runner task is held in ``_LOCAL_RUNS`` (a strong reference; the GC would otherwise drop it).
* Cancel = the external-run cancel (marker + SIGTERM / SIGKILL of the process group); there is
  no Celery task to revoke.
* The API process owns the run: when it restarts (incl. ``uvicorn --reload``) the run cannot
  be followed any more. The startup sweep (``sweep_orphaned_local_runs``) stops a still-running
  ``train.py`` of such a run and marks it FAILED with a reason.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from app.config import settings

logger = logging.getLogger(__name__)

LOCAL_RUNTIME_KIND = "local_process"
ORPHANED_LOCAL_RUN_MESSAGE = (
    "The server restarted while this run was training on this machine (local runtime): the run was "
    "stopped and cannot be resumed from here. Start it again."
)

# experiment id -> the runner task (strong references; removed when the task ends).
_LOCAL_RUNS: dict[int, asyncio.Task] = {}
# Starts that passed the capacity check and have not launched (or failed) yet: they hold the slot, so two
# concurrent starts cannot both pass the check across the awaits between the check and the launch.
_RESERVED: set[int] = set()

# How long the runner waits for ``start_training`` to save the run's runtime block before spawning.
_START_HANDSHAKE_SECONDS = 30.0


def active_local_run_ids() -> list[int]:
    """Experiment ids whose local runner task is still running in this process, plus reserved starts."""
    running = {exp_id for exp_id, task in _LOCAL_RUNS.items() if not task.done()}
    return sorted(running | _RESERVED)


def release_local_reservation(experiment_id: int) -> None:
    """Give back a start's slot (no-op when it holds none; a launched run is tracked by its runner)."""
    _RESERVED.discard(int(experiment_id))


def is_local_run(config: dict | None) -> bool:
    runtime = (config or {}).get("_runtime") if isinstance(config, dict) else None
    return isinstance(runtime, dict) and str(runtime.get("runtime_kind") or "") == LOCAL_RUNTIME_KIND


async def _live_local_runs_in_db(exclude_experiment_id: int | None = None) -> list[int]:
    """RUNNING local runs whose recorded ``train.py`` is still alive (any API process)."""
    from app.database import async_session_factory
    from app.models.experiment import Experiment, ExperimentStatus
    from app.services import training_process_service as tps

    live: list[int] = []
    async with async_session_factory() as db:
        rows = (await db.execute(select(Experiment).where(Experiment.status == ExperimentStatus.RUNNING))).scalars().all()
        for exp in rows:
            if exclude_experiment_id is not None and int(exp.id) == int(exclude_experiment_id):
                continue
            if not is_local_run(exp.config) or not exp.output_dir:
                continue
            record = tps.read_training_process(exp.output_dir)
            if record and tps.identify_process(record) == "match":
                live.append(int(exp.id))
    return live


async def ensure_local_capacity(experiment_id: int) -> None:
    """Raise ``ValueError`` ("... already running ...", mapped to 409) when a local run is in progress."""
    busy = [exp_id for exp_id in active_local_run_ids() if exp_id != int(experiment_id)]
    if not busy:
        try:
            busy = await _live_local_runs_in_db(exclude_experiment_id=experiment_id)
        except Exception as exc:  # noqa: BLE001 - the in-process registry is the main guard
            logger.warning("local runtime capacity check skipped the database: %s", exc)
    if not busy:
        # Re-checked and reserved with no await in between: the slot is this start's until it launches or
        # fails (``release_local_reservation``, called by ``start_training`` on every exit).
        busy = [exp_id for exp_id in active_local_run_ids() if exp_id != int(experiment_id)]
        if not busy:
            _RESERVED.add(int(experiment_id))
            return
    if busy:
        raise ValueError(
            f"Run #{busy[0]} is already running on this machine (local runtime). The local runtime trains one "
            "run at a time: wait for it to finish, or cancel it, then start this one."
        )


def _start_committed(exp: Any, task_id: str) -> bool:
    """This start (not an earlier attempt of the same run) is saved: RUNNING with this runner's task id."""
    from app.models.experiment import ExperimentStatus

    if exp is None or exp.status != ExperimentStatus.RUNNING:
        return False
    runtime = (exp.config or {}).get("_runtime") if isinstance(exp.config, dict) else None
    return isinstance(runtime, dict) and str(runtime.get("local_task_id") or "") == task_id


async def _wait_for_start_handshake(experiment_id: int, task_id: str) -> bool:
    """Wait until ``start_training``'s request has committed THIS start (status RUNNING and
    ``_runtime.local_task_id == task_id``), so the runner's own status writes never race the start
    request's write of the same row. A re-start of a failed / cancelled local run already carries
    ``runtime_kind`` from its earlier attempt, so that alone is not enough. False on timeout: the start
    never committed, and the runner must not spawn."""
    from app.database import async_session_factory
    from app.models.experiment import Experiment

    deadline = asyncio.get_running_loop().time() + _START_HANDSHAKE_SECONDS
    while True:
        try:
            async with async_session_factory() as db:
                exp = await db.get(Experiment, experiment_id)
                if _start_committed(exp, task_id):
                    return True
        except Exception:  # noqa: BLE001 - keep waiting until the deadline
            pass
        if asyncio.get_running_loop().time() >= deadline:
            return False
        await asyncio.sleep(0.2)


async def _run_local(
    *,
    experiment_id: int,
    command: str,
    log_path: str,
    output_dir: str,
    task_id: str,
    timeout_seconds: int | None,
    timeout_source: str | None,
) -> dict:
    from app.services.training_command_runner import run_training_command
    from app.services.training_service import broadcast_event

    async def _publish(payload: dict) -> None:
        await broadcast_event(experiment_id, payload)

    if not await _wait_for_start_handshake(experiment_id, task_id):
        # Nothing was spawned. The registry entry goes with this task (done callback); a cancel marker
        # written meanwhile must not stop the next attempt.
        logger.warning(
            "local training run %s: the start (task %s) was not saved within %.0fs; not starting train.py",
            experiment_id, task_id, _START_HANDSHAKE_SECONDS,
        )
        from app.services import training_process_service as tps

        tps.clear_cancel_marker(output_dir)
        return {"returncode": None, "skipped": "start_not_committed"}
    try:
        return await run_training_command(
            experiment_id=experiment_id,
            command=command,
            log_path=log_path,
            output_dir=output_dir,
            publish=_publish,
            task_id=task_id,
            timeout_seconds=timeout_seconds,
            timeout_source=timeout_source,
            label="local",
            stop_process_on_error=True,
        )
    except Exception as exc:  # noqa: BLE001 - never leave the run RUNNING on a runner crash
        logger.exception("local training runner for experiment %s failed", experiment_id)
        await _mark_failed(experiment_id, f"Local training runner failed: {exc}")
        await broadcast_event(experiment_id, {"type": "status", "status": "failed", "error": str(exc)})
        return {"returncode": None, "error": str(exc)}


async def _mark_failed(experiment_id: int, message: str, *, extra: dict[str, Any] | None = None) -> bool:
    from app.database import async_session_factory
    from app.models.experiment import Experiment, ExperimentStatus

    async with async_session_factory() as db:
        exp = await db.get(Experiment, experiment_id)
        if exp is None or exp.status != ExperimentStatus.RUNNING:
            return False
        cfg = dict(exp.config or {})
        runtime = dict(cfg.get("_runtime") or {})
        runtime["failure"] = {"code": "error", "message": message, **(extra or {})}
        cfg["_runtime"] = runtime
        exp.config = cfg
        exp.status = ExperimentStatus.FAILED
        exp.completed_at = datetime.now(timezone.utc)
        await db.commit()
        return True


def launch_local_training(
    *,
    experiment_id: int,
    command: str,
    log_path: str,
    output_dir: str,
    timeout_seconds: int | None,
    timeout_source: str | None,
) -> str:
    """Start the runner task for one run; returns its id (``local-<exp>-<hex>``)."""
    from app.services import training_process_service as tps

    # A fresh start: an old cancel marker (a cancelled earlier attempt) must not stop it.
    tps.clear_cancel_marker(output_dir)
    task_id = f"local-{int(experiment_id)}-{uuid.uuid4().hex[:12]}"
    task = asyncio.create_task(
        _run_local(
            experiment_id=int(experiment_id),
            command=command,
            log_path=log_path,
            output_dir=output_dir,
            task_id=task_id,
            timeout_seconds=timeout_seconds,
            timeout_source=timeout_source,
        ),
        name=f"local-training-{experiment_id}",
    )
    _LOCAL_RUNS[int(experiment_id)] = task
    _RESERVED.discard(int(experiment_id))

    def _forget(done: asyncio.Task, exp_id: int = int(experiment_id)) -> None:
        if _LOCAL_RUNS.get(exp_id) is done:
            _LOCAL_RUNS.pop(exp_id, None)

    task.add_done_callback(_forget)
    return task_id


async def sweep_orphaned_local_runs(db) -> list[dict[str, Any]]:
    """Startup: RUNNING local runs no runner of this process follows (the server restarted) are
    stopped (their recorded process group, when it is still the same process) and marked FAILED
    with ``ORPHANED_LOCAL_RUN_MESSAGE``. Runs of other runtimes are never touched."""
    from app.models.experiment import Experiment, ExperimentStatus
    from app.services import training_process_service as tps

    rows = (await db.execute(select(Experiment).where(Experiment.status == ExperimentStatus.RUNNING))).scalars().all()
    reports: list[dict[str, Any]] = []
    for exp in rows:
        if not is_local_run(exp.config) or int(exp.id) in active_local_run_ids():
            continue
        stopped: dict[str, Any] = {"status": "no_process_record"}
        if exp.output_dir:
            record = tps.read_training_process(exp.output_dir)
            if record is not None:
                try:
                    stopped = await tps.terminate_process_record(record, grace_seconds=5.0)
                except Exception as exc:  # noqa: BLE001
                    stopped = {"status": "process_kill_failed", "error": str(exc)}
                tps.clear_training_process(exp.output_dir, pid=int(record.get("pid") or 0) or None)
        cfg = dict(exp.config or {})
        runtime = dict(cfg.get("_runtime") or {})
        runtime["failure"] = {"code": "error", "message": ORPHANED_LOCAL_RUN_MESSAGE}
        runtime["orphaned_local_run"] = {"swept_at": datetime.now(timezone.utc).isoformat(), "process": stopped}
        cfg["_runtime"] = runtime
        exp.config = cfg
        exp.status = ExperimentStatus.FAILED
        exp.completed_at = datetime.now(timezone.utc)
        reports.append({"experiment_id": int(exp.id), "process": stopped.get("status")})
    if reports:
        await db.commit()
    return reports


def local_runtime_validation_errors() -> list[str]:
    errors: list[str] = []
    if not settings.TRAINING_EXTERNAL_CMD.strip():
        errors.append("TRAINING_EXTERNAL_CMD is required for the local training runtime")
    return errors


__all__ = [
    "LOCAL_RUNTIME_KIND",
    "ORPHANED_LOCAL_RUN_MESSAGE",
    "active_local_run_ids",
    "ensure_local_capacity",
    "is_local_run",
    "launch_local_training",
    "local_runtime_validation_errors",
    "release_local_reservation",
    "sweep_orphaned_local_runs",
]
