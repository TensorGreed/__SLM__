"""Run one training command and relay its output (shared by every real-training runtime).

``run_training_command`` spawns the training command (``scripts/train.py`` via
``TRAINING_EXTERNAL_CMD``) in its own session, streams its stdout / stderr, turns
``SLM_METRIC`` / ``SLM_EVENT`` lines into telemetry envelopes, honours the cancel marker
and the run's time limit, saves the trainer's epoch plan, and hands the finished process
to ``training_service._monitor_external_training`` (status, report, checkpoints).

Where the envelopes go is the caller's ``publish`` coroutine:

* the Celery task (``worker.run_training_job``, ``builtin.external_celery``) publishes to
  Redis pub/sub (``log:experiment:<id>``), which the training websocket subscribes to;
* the local runtime (``builtin.local_process``, ``training_local_runtime``) runs this in the
  API process and publishes straight to the websocket broadcast
  (``training_service.broadcast_event``) -- no Redis, no worker.

This module imports neither Celery nor Redis.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

from app.config import settings

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent

TRAINING_METRIC_PREFIX = "SLM_METRIC "
TRAINING_EVENT_PREFIX = "SLM_EVENT "
TQDM_PROGRESS_RE = re.compile(r"^\s*\d+%\|.*\|\s*\d+/\d+")


def _coerce_metric_number(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _parse_training_metric_line(line: str, experiment_id: int) -> dict | None:
    if not isinstance(line, str):
        return None
    text = line.strip()
    raw = None

    metric_index = text.find(TRAINING_METRIC_PREFIX)
    if metric_index >= 0:
        payload = text[metric_index + len(TRAINING_METRIC_PREFIX):].strip()
        try:
            raw = json.loads(payload)
        except Exception:
            raw = None

    if raw is None and text.startswith("{") and text.endswith("}"):
        # HF Trainer default logs are often plain dict repr with single quotes.
        try:
            raw = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                parsed = None
            raw = parsed if isinstance(parsed, dict) else None

    if not isinstance(raw, dict):
        return None
    # HF's end-of-run summary row (``train_runtime`` + the run-AVERAGE ``train_loss``) is not a step: published
    # as a metric it added a last "train loss" point the curve never had (phase 7i fix pass; the history reader
    # ``training_service.read_run_metrics_history`` and the page's log parser skip it too).
    if "train_runtime" in raw:
        return None

    metric = {"experiment_id": experiment_id}
    step = raw.get("step")
    if isinstance(step, int):
        metric["step"] = step
    elif isinstance(step, float):
        metric["step"] = int(step)

    epoch = _coerce_metric_number(raw.get("epoch"))
    if epoch is not None:
        metric["epoch"] = round(epoch, 4)

    train_loss = _coerce_metric_number(raw.get("train_loss"))
    if train_loss is None:
        train_loss = _coerce_metric_number(raw.get("loss"))
    if train_loss is not None:
        metric["train_loss"] = train_loss

    eval_loss = _coerce_metric_number(raw.get("eval_loss"))
    if eval_loss is not None:
        metric["eval_loss"] = eval_loss

    learning_rate = _coerce_metric_number(raw.get("learning_rate"))
    if learning_rate is None:
        learning_rate = _coerce_metric_number(raw.get("lr"))
    if learning_rate is not None:
        metric["learning_rate"] = learning_rate

    if not any(key in metric for key in ("step", "epoch", "train_loss", "eval_loss", "learning_rate")):
        return None

    return metric


def _parse_training_event_line(line: str) -> dict | None:
    if not isinstance(line, str):
        return None
    text = line.strip()
    event_index = text.find(TRAINING_EVENT_PREFIX)
    if event_index < 0:
        return None
    payload = text[event_index + len(TRAINING_EVENT_PREFIX):].strip()
    try:
        raw = json.loads(payload)
    except Exception:
        return None
    return raw if isinstance(raw, dict) else None


# ``train.py`` events after which the trainer starts over at step 0 in the same process (a new attempt,
# an OOM retry, the non-deterministic fallback): the live step must restart with it.
ATTEMPT_RESTART_EVENTS = frozenset({"attempt_start", "oom_retry", "determinism_fallback"})
# A streamed step this far below the tracked one (less than half of it, and at least this many steps
# lower) is a restarted attempt, not a stray line.
LIVE_STEP_RESTART_MIN_DROP = 5


def reset_live_progress(live_metric: dict, progress: dict) -> None:
    """Forget the tracked step / loss (a new attempt starts at step 0); the total stays."""
    live_metric.clear()
    progress["step"] = None


def track_live_metric(live_metric: dict, progress: dict, metric: dict) -> None:
    """Fold one streamed metric (``step`` an int) into the live progress. Steps only move forward —
    except a sharp drop (below half the tracked step and at least ``LIVE_STEP_RESTART_MIN_DROP``
    lower), which is an in-process retry restarting at 0: the tracking restarts with it."""
    step = int(metric["step"])
    tracked = int(live_metric.get("step") or 0)
    if tracked and step < tracked / 2 and tracked - step >= LIVE_STEP_RESTART_MIN_DROP:
        reset_live_progress(live_metric, progress)
        tracked = 0
    progress["step"] = max(progress["step"] or 0, step)
    if step >= tracked:
        live_metric["step"] = step
        for key in ("train_loss", "epoch"):
            if metric.get(key) is not None:
                live_metric[key] = metric[key]


Publisher = Callable[[dict], Awaitable[None]]


async def run_training_command(
    *,
    experiment_id: int,
    command: str,
    log_path: str,
    output_dir: str,
    publish: Publisher,
    task_id: str | None = None,
    timeout_seconds: int | None = None,
    timeout_source: str | None = None,
    label: str = "worker",
    stop_process_on_error: bool = False,
) -> dict:
    """Run ``command`` for ``experiment_id`` to the end; returns ``{returncode, cancelled, payload,
    failure_message}`` (or ``{cancelled: True}`` when cancelled before spawning / ``{skipped: reason}``
    for a repeated delivery of the same ``task_id``). ``publish`` receives every telemetry envelope
    (``{"type": "log" | "metric" | "status" | "epoch_plan" | ...}``); a failing publish never stops
    the run. ``label`` prefixes this runner's own log lines (``[worker] ...`` / ``[local] ...``)."""
    from app.services import training_service

    publish_queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=4096)
    publisher_stop = asyncio.Event()
    dropped_publish_events = 0
    dropped_log_events = 0
    dropped_metric_events = 0

    async def _publish_event(payload: dict) -> None:
        await publish(payload)

    async def _publish_log(text: str) -> None:
        await _publish_event({"type": "log", "text": text})

    async def _publish_metric(metric: dict) -> None:
        await _publish_event({"type": "metric", "metric": metric})

    async def _publish_status(status: str, extra: dict | None = None) -> None:
        body = {"type": "status", "status": status}
        if isinstance(extra, dict):
            body.update(extra)
        await _publish_event(body)

    def _queue_publish(payload: dict) -> None:
        nonlocal dropped_publish_events, dropped_log_events, dropped_metric_events
        event_type = str(payload.get("type", "")).strip().lower()
        priority = event_type in {"metric", "status"}
        try:
            publish_queue.put_nowait(payload)
        except asyncio.QueueFull:
            if priority:
                # Prefer preserving metric/status events by evicting one queued item.
                try:
                    _ = publish_queue.get_nowait()
                    publish_queue.task_done()
                    publish_queue.put_nowait(payload)
                    dropped_publish_events += 1
                    dropped_log_events += 1
                    return
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    pass
            dropped_publish_events += 1
            if event_type == "metric":
                dropped_metric_events += 1
            elif event_type == "log":
                dropped_log_events += 1

    def _queue_log(text: str) -> None:
        if text:
            _queue_publish({"type": "log", "text": text})

    def _queue_metric(metric: dict) -> None:
        _queue_publish({"type": "metric", "metric": metric})

    async def _publisher_loop() -> None:
        while True:
            if publisher_stop.is_set() and publish_queue.empty():
                break
            try:
                payload = await asyncio.wait_for(publish_queue.get(), timeout=0.2)
            except TimeoutError:
                continue
            try:
                event_type = str(payload.get("type", "")).strip().lower()
                if event_type == "metric" and isinstance(payload.get("metric"), dict):
                    await _publish_metric(dict(payload["metric"]))
                elif event_type == "log":
                    await _publish_log(str(payload.get("text", "")))
                else:
                    await _publish_event(payload)
            except Exception:
                # Never block stream-draining on PubSub failures.
                pass
            finally:
                publish_queue.task_done()

    publisher_task = asyncio.create_task(_publisher_loop())

    from app.services import training_process_service as tps

    if tps.cancel_requested(output_dir):
        # Cancelled while the task sat in the queue: never spawn.
        publisher_stop.set()
        publisher_task.cancel()
        await asyncio.gather(publisher_task, return_exceptions=True)
        return {"returncode": None, "cancelled": True, "payload": {}}

    skip_reason = tps.redelivery_skip_reason(output_dir, task_id=task_id)
    if skip_reason:
        note = (
            f"[{label}] ignoring a repeated delivery of training task {task_id} for experiment "
            f"{experiment_id}: {skip_reason.replace('_', ' ')}"
        )
        logger.warning(note)
        _queue_log(note)
        publisher_stop.set()
        try:
            await asyncio.wait_for(asyncio.shield(publisher_task), timeout=5.0)
        except Exception:
            publisher_task.cancel()
            await asyncio.gather(publisher_task, return_exceptions=True)
        return {"returncode": None, "skipped": skip_reason, "payload": {}}

    # A previous attempt's live progress (same output dir) must not stand for this one.
    training_service.clear_live_progress(output_dir)

    # Own session/process group so a cancel can signal train.py and
    # everything it spawns (dataloader workers, the shell wrapper).
    process = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(BACKEND_DIR),
        start_new_session=True,
    )
    started_at = datetime.now(timezone.utc)
    process_record: dict | None = None
    try:
        process_record = tps.record_training_process(
            output_dir,
            pid=process.pid,
            command=command,
            experiment_id=experiment_id,
            task_id=task_id,
        )
    except Exception as record_error:  # noqa: BLE001
        logger.warning(
            "could not record training process for experiment %s: %s",
            experiment_id,
            record_error,
        )
    cancelled_by_worker = False

    try:
        _queue_log(
            f"[{label}] starting external training process for experiment {experiment_id}"
        )

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        last_progress_emit: dict[str, float] = {"stdout": 0.0, "stderr": 0.0}
        last_metric_signature: str | None = None
        # Latest step / total steps, for the time-limit projection.
        progress: dict[str, int | None] = {"step": None, "total": None}
        # The last streamed metric (step / loss / epoch), written to ``live_progress.json`` from the wait loop
        # so the ``training_start`` watcher (the bell) tracks a real run between checkpoints.
        live_metric: dict[str, float | int] = {}
        live_written: dict[str, str] = {}

        def _flush_live_progress() -> None:
            if not live_metric:
                return
            body = dict(live_metric)
            if progress["total"]:
                body["total_steps"] = int(progress["total"])
            signature = json.dumps(body, sort_keys=True)
            if live_written.get("signature") == signature:
                return
            live_written["signature"] = signature
            training_service.write_live_progress(
                output_dir, {**body, "updated_at": datetime.now(timezone.utc).isoformat()},
            )
        from app.services.training_failure_service import TrainingBarTracker

        bar_tracker = TrainingBarTracker()
        from app.services.training_epoch_plan_service import (
            epoch_plan_from_event,
            epoch_plan_log_line,
            record_epoch_plan,
        )

        # The trainer's own epoch / step plan (``epoch_plan`` event), saved on the run by the wait loop.
        pending_epoch_plan: dict[str, dict] = {}

        def _handle_stream_line(line: str, sink: list[str], is_stderr: bool) -> None:
            nonlocal last_metric_signature
            text_line = line.rstrip()
            if not text_line:
                return
            sink.append(text_line)
            for part in text_line.split("\r"):
                bar_tracker.observe(part)
            if bar_tracker.total:
                progress["total"] = bar_tracker.total
                progress["step"] = max(progress["step"] or 0, bar_tracker.step or 0)
            metric = _parse_training_metric_line(text_line, experiment_id)
            if metric is not None and isinstance(metric.get("step"), int):
                track_live_metric(live_metric, progress, metric)
            if metric is not None:
                signature = json.dumps(metric, sort_keys=True, ensure_ascii=False)
                if signature == last_metric_signature:
                    return
                last_metric_signature = signature
                _queue_metric(metric)
                return

            stream_event = _parse_training_event_line(text_line)
            if isinstance(stream_event, dict):
                event_type = str(stream_event.get("event", "")).strip().lower()
                if event_type in ATTEMPT_RESTART_EVENTS:
                    # An in-process retry restarts the trainer at step 0: drop the old attempt's step.
                    reset_live_progress(live_metric, progress)
                if event_type == "epoch_end":
                    epoch_value = stream_event.get("epoch")
                    _queue_log(
                        f"[event] epoch {epoch_value} completed"
                        if epoch_value is not None
                        else "[event] epoch completed"
                    )
                    return
                if event_type == "epoch_plan":
                    plan = epoch_plan_from_event(stream_event)
                    if plan:
                        if plan.get("total_steps"):
                            progress["total"] = int(plan["total_steps"])
                        pending_epoch_plan["plan"] = plan
                        _queue_publish({"type": "epoch_plan", "payload": plan})
                        _queue_log(epoch_plan_log_line(plan))
                    return
                if event_type in {"observability", "training_observability"}:
                    _queue_publish({"type": "observability", "payload": stream_event})
                    return
                if event_type in {"vibe_check", "vibe_snapshot"}:
                    snapshot_payload = stream_event.get("snapshot")
                    event_payload = {"type": "vibe_check"}
                    if isinstance(snapshot_payload, dict):
                        event_payload["snapshot"] = snapshot_payload
                    for key in ("timeline_path", "snapshot_count"):
                        if key in stream_event:
                            event_payload[key] = stream_event.get(key)
                    _queue_publish(event_payload)
                    return

            if TQDM_PROGRESS_RE.match(text_line):
                # Progress bars can emit very frequently (stderr with \r updates).
                # Throttle them so they don't starve metric/status events.
                key = "stderr" if is_stderr else "stdout"
                now_monotonic = time.monotonic()
                if now_monotonic - last_progress_emit[key] < 3.0:
                    return
                last_progress_emit[key] = now_monotonic
                _queue_log(f"[progress] {text_line}")
                return

            _queue_log(f"[ERR] {text_line}" if is_stderr else text_line)

        async def _stream_reader(stream, sink: list[str], is_stderr: bool) -> None:
            if stream is None:
                return
            buffer = ""
            while True:
                raw = await stream.read(4096)
                if not raw:
                    break
                chunk = raw.decode("utf-8", errors="replace")
                if not chunk:
                    continue
                # tqdm/progress bars commonly use carriage returns; normalize to line breaks.
                chunk = chunk.replace("\r", "\n")
                buffer += chunk

                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    _handle_stream_line(line, sink, is_stderr)

                # Avoid unbounded accumulation if stream emits long no-newline chunks.
                if len(buffer) > 8192:
                    _handle_stream_line(buffer, sink, is_stderr)
                    buffer = ""

            if buffer:
                _handle_stream_line(buffer, sink, is_stderr)

        stdout_task = asyncio.create_task(
            _stream_reader(process.stdout, stdout_lines, False)
        )
        stderr_task = asyncio.create_task(
            _stream_reader(process.stderr, stderr_lines, True)
        )

        from app.services.training_time_limit_service import (
            TimeLimitProjector,
            record_time_limit_warning,
        )

        limit_seconds = int(timeout_seconds or settings.EXTERNAL_COMMAND_TIMEOUT_SECONDS)
        limit_source = timeout_source if timeout_seconds else "server"
        timed_out = False
        fallback_record = {
            "pid": process.pid,
            "pgid": process.pid,
            "start_time": None,
            "command": command,
        }
        wait_task = asyncio.ensure_future(process.wait())
        wait_started = time.monotonic()
        projector = TimeLimitProjector(limit_seconds, wait_started)
        next_projection = wait_started + 30.0
        while True:
            done, _ = await asyncio.wait({wait_task}, timeout=2.0)
            if pending_epoch_plan:
                await record_epoch_plan(experiment_id, pending_epoch_plan.pop("plan"))
            _flush_live_progress()
            if done:
                break
            now_monotonic = time.monotonic()
            if now_monotonic >= next_projection:
                next_projection = now_monotonic + 30.0
                warning = projector.observe(
                    progress["step"], progress["total"], now_monotonic, source=limit_source
                )
                if warning:
                    _queue_log(f"[{label}] {warning['message']}")
                    _queue_publish({"type": "time_limit_warning", "payload": warning})
                    await record_time_limit_warning(experiment_id, warning)
            if tps.cancel_requested(output_dir) and not cancelled_by_worker:
                # Worker-side path: the API also signals the group,
                # but this one works even when it could not.
                cancelled_by_worker = True
                _queue_log(f"[{label}] cancel requested — stopping training process")
                await tps.terminate_process_record(
                    process_record or fallback_record,
                    grace_seconds=float(settings.TRAINING_CANCEL_GRACE_SECONDS),
                )
                continue
            if time.monotonic() - wait_started > limit_seconds:
                timed_out = True
                await tps.terminate_process_record(
                    process_record or fallback_record,
                    grace_seconds=5.0,
                )
                await wait_task
                break

        await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        if pending_epoch_plan:
            await record_epoch_plan(experiment_id, pending_epoch_plan.pop("plan"))
        _flush_live_progress()

        finished_at = datetime.now(timezone.utc)
        monitor_status = await training_service._monitor_external_training(
            experiment_id,
            process,
            command,
            Path(log_path),
            Path(output_dir),
            captured_stdout="\n".join(stdout_lines),
            captured_stderr="\n".join(stderr_lines),
            started_at=started_at,
            finished_at=finished_at,
            stop_reason="timeout" if timed_out else None,
            timeout_seconds=limit_seconds,
            timeout_source=limit_source,
        )
        failure_message = ""
        if monitor_status != "cancelled" and process.returncode != 0:
            from app.services.training_failure_service import load_failure_message

            failure_message = await load_failure_message(experiment_id)

        if monitor_status == "cancelled":
            _queue_log(f"[{label}] training process stopped by cancel request")
            await _publish_status("cancelled", {"returncode": process.returncode})
        elif timed_out:
            _queue_log(
                (
                    f"[{label}] external training command timed out after "
                    f"{limit_seconds} seconds"
                )
            )
            await _publish_status("failed", {"error": failure_message or "external command timeout"})
        else:
            status_extra: dict = {"returncode": process.returncode}
            if failure_message:
                status_extra["error"] = failure_message
            await _publish_status(
                str(monitor_status or ("completed" if process.returncode == 0 else "failed")),
                status_extra,
            )
        if failure_message:
            _queue_log(f"[{label}] {failure_message}")
        _queue_log(
            f"[{label}] training process exited with code {process.returncode}"
        )
        if dropped_publish_events > 0:
            _queue_log(
                (
                    f"[{label}] dropped telemetry events due full queue: "
                    f"total={dropped_publish_events} logs={dropped_log_events} metrics={dropped_metric_events}"
                )
            )

        payload = {}
        lp = Path(log_path)
        if lp.exists():
            try:
                payload = json.loads(lp.read_text(encoding="utf-8"))
            except Exception:
                payload = {}
        return {
            "returncode": process.returncode,
            "cancelled": monitor_status == "cancelled",
            "payload": payload,
            "failure_message": failure_message,
        }
    finally:
        if stop_process_on_error and process.returncode is None:
            # The runner is leaving (an exception, or its task was cancelled) while train.py still runs:
            # nothing would follow it any more, so stop it before its record (and the run's slot) is
            # released. Off for the Celery worker, whose re-delivery logic relies on a live process
            # outliving a worker restart.
            try:
                await tps.terminate_process_record(
                    process_record or tps.read_training_process(output_dir), grace_seconds=5.0
                )
            except Exception as stop_error:  # noqa: BLE001
                logger.warning("could not stop training process for experiment %s: %s", experiment_id, stop_error)
        tps.mark_task_done(output_dir, task_id=task_id, returncode=process.returncode)
        tps.clear_training_process(output_dir, pid=process.pid)
        publisher_stop.set()
        try:
            await asyncio.wait_for(publish_queue.join(), timeout=5.0)
        except Exception:
            pass
        publisher_task.cancel()
        await asyncio.gather(publisher_task, return_exceptions=True)
