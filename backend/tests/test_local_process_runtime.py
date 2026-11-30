"""Phase 7l: ``builtin.local_process`` -- real training spawned by the API process (no Redis, no Celery).

Pins, with a fake trainer (a short ``python`` script in place of ``scripts/train.py``):
  * start -> the runner relays metrics / the epoch plan / the final status to the websocket broadcast
    (no Redis), saves the epoch plan, and the run ends COMPLETED through the real-run monitor;
  * the ``training_start`` watcher then spawns the automatic lift check (held-out eval patched), whose
    result names the quick preset and the token budget sized from the test answers;
  * cancel stops the process group and never revokes a Celery task;
  * one local run at a time: a second start answers 409 and changes nothing;
  * the startup sweep stops an orphaned local run's process and marks it FAILED with a reason;
  * the quick CPU preset is refused for a base model over the size limit (preflight error);
  * ``GET .../training/quick-cpu-run`` reports CUDA, the size check, the rows + budget, an estimate.

No GPU (CUDA hidden), no broker, no Redis.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # never touch the GPU from this file

import pytest
from fastapi.testclient import TestClient

from _job_wait import wait_for_jobs_idle
from app.config import settings
from app.database import async_session_factory
from app.main import app
from app.models.experiment import EvalResult, Experiment, ExperimentStatus, TrainingMode
from app.services import training_process_service as tps
from app.services import training_service

pytestmark = pytest.mark.skipif(
    not Path("/proc/self/stat").exists() or not hasattr(os, "killpg"),
    reason="needs POSIX process groups + /proc",
)

SMALL_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
QUICK_CONFIG = {
    "base_model": SMALL_MODEL,
    "run_preset": "quick_cpu",
    "training_mode": "sft",
    "max_steps": 60,
    "num_seeds": 1,
    "seeds": None,
    "use_lora": True,
    "optimizer": "adamw_torch",
    "training_runtime_id": "builtin.local_process",
    "auto_lift_max_new_tokens": "auto",
}

FAKE_TRAINER = r'''
import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--output"); p.add_argument("--config")
a = p.parse_args()
out = Path(a.output)
cfg = json.loads(Path(a.config).read_text())
mode = os.environ.get("FAKE_TRAINER_MODE", "complete")
if mode == "sleep":
    print("ready", flush=True)
    time.sleep(120)
    sys.exit(0)
steps = int(cfg.get("max_steps") or 10)
print("SLM_EVENT " + json.dumps({"event": "epoch_plan", "num_epochs": 2.2222, "total_steps": steps}), flush=True)
for s in (20, 40, steps):
    print("SLM_METRIC " + json.dumps({"loss": 2.0 - s / 100, "epoch": s / 27, "step": s}), flush=True)
    time.sleep(0.05)
model = out / "model"
model.mkdir(parents=True, exist_ok=True)
(model / "adapter_config.json").write_text("{}")
(model / "adapter_model.safetensors").write_bytes(b"\0" * 8)
(out / "training_report.json").write_text(json.dumps({
    "status": "completed", "finished_at": "2026-11-24T00:00:00Z", "final_train_loss": 1.4,
    "epochs": 2.2222, "total_steps": steps, "max_steps": cfg.get("max_steps"),
    "trainer_plan": {"batch_size": 2, "gradient_accumulation_steps": 1, "gradient_checkpointing": False},
}))
print(json.dumps({"status": "completed"}), flush=True)
'''

_CLIENT_CM: TestClient | None = None
_CLIENT: TestClient | None = None
_TMP: tempfile.TemporaryDirectory | None = None
_SCRIPT: Path | None = None


def setUpModule() -> None:  # noqa: N802
    global _CLIENT_CM, _CLIENT, _TMP, _SCRIPT
    _TMP = tempfile.TemporaryDirectory(dir=settings.DATA_DIR)
    _SCRIPT = Path(_TMP.name) / "fake_train.py"
    _SCRIPT.write_text(FAKE_TRAINER, encoding="utf-8")
    _CLIENT_CM = TestClient(app)
    _CLIENT = _CLIENT_CM.__enter__()


def tearDownModule() -> None:  # noqa: N802
    if _CLIENT_CM is not None:
        _CLIENT_CM.__exit__(None, None, None)
    if _TMP is not None:
        _TMP.cleanup()


class _RecordingSocket:
    """Stands in for a browser websocket registered on the run (``broadcast_event`` target)."""

    def __init__(self) -> None:
        self.messages: list[dict] = []

    async def send_json(self, payload: dict) -> None:
        self.messages.append(json.loads(json.dumps(payload)))


async def _fake_heldout(db, *, experiment_id, model_path, **kwargs):
    is_base = model_path is not None
    score = 0.1 if is_base else 0.8
    er = EvalResult(
        experiment_id=experiment_id,
        dataset_name=kwargs["dataset_name"],
        eval_type=kwargs["eval_type"],
        metrics={"exact_match": score},
        pass_rate=score,
        details={
            "row_scores": {"keys": [f"k{i}" for i in range(10)],
                           "correct": [int(i == 0) if is_base else int(i < 8) for i in range(10)]},
            "inference": {"max_new_tokens_requested": kwargs.get("max_new_tokens")},
        },
    )
    db.add(er)
    await db.flush()
    return er


def _command() -> str:
    return f'{sys.executable} {_SCRIPT} --output "{{output_dir}}" --config "{{config_path}}"'


class LocalRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._patches = [
            patch.object(settings, "TRAINING_EXTERNAL_CMD", _command()),
            patch("app.services.evaluation_service.run_heldout_evaluation", _fake_heldout),
            patch("app.services.post_training_eval_service._resolve_lift_judge", self._no_judge),
            patch("app.services.decoding_settings.model_decoding_differs", lambda ref: None),
            patch("app.services.job_service.cancel_task"),
        ]
        self.started = [p.start() for p in self._patches]
        self.revoke = self.started[-1]
        self._env = patch.dict(os.environ, {"FAKE_TRAINER_MODE": "complete"})
        self._env.start()

    def tearDown(self) -> None:
        # Leave nothing running: cancel what is still RUNNING (409 otherwise), then let Jobs finish.
        for project_id, experiment_id in getattr(self, "_runs", []):
            _CLIENT.post(f"/api/projects/{project_id}/training/experiments/{experiment_id}/cancel")
        try:
            wait_for_jobs_idle(_CLIENT, timeout_s=60.0)
        finally:
            self._env.stop()
            for p in reversed(self._patches):
                p.stop()

    @staticmethod
    async def _no_judge(db, project):
        return None

    def _project(self) -> int:
        resp = _CLIENT.post("/api/projects", json={"name": f"local-rt-{uuid.uuid4().hex[:8]}", "description": "x"})
        self.assertEqual(resp.status_code, 201, resp.text)
        project_id = int(resp.json()["id"])
        prepared = Path(settings.DATA_DIR) / "projects" / str(project_id) / "prepared"
        prepared.mkdir(parents=True, exist_ok=True)
        rows = "".join(
            json.dumps({"question": f"q{i}", "answer": "x" * 300 if i == 0 else f"a{i}"}) + "\n" for i in range(4)
        )
        for split in ("train", "val", "test"):
            (prepared / f"{split}.jsonl").write_text(rows, encoding="utf-8")
        return project_id

    def _create(self, project_id: int, config: dict | None = None, name: str = "quick") -> int:
        resp = _CLIENT.post(
            f"/api/projects/{project_id}/training/experiments",
            json={"name": name, "config": dict(config or QUICK_CONFIG)},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        experiment_id = int(resp.json()["id"])
        self._runs = [*getattr(self, "_runs", []), (project_id, experiment_id)]
        return experiment_id

    def _start(self, project_id: int, experiment_id: int):
        return _CLIENT.post(f"/api/projects/{project_id}/training/experiments/{experiment_id}/start")

    def _experiment(self, project_id: int, experiment_id: int) -> dict:
        rows = _CLIENT.get(f"/api/projects/{project_id}/training/experiments").json()
        return next(r for r in rows if int(r["id"]) == experiment_id)

    def _wait_status(self, project_id: int, experiment_id: int, statuses: set[str], timeout: float = 60.0) -> dict:
        deadline = time.monotonic() + timeout
        row: dict = {}
        while time.monotonic() < deadline:
            row = self._experiment(project_id, experiment_id)
            if str(row["status"]).lower() in statuses:
                return row
            time.sleep(0.2)
        self.fail(f"run #{experiment_id} never reached {statuses}: {row.get('status')}")

    def _wait_process_record(self, output_dir: Path, timeout: float = 30.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            record = tps.read_training_process(output_dir)
            if record and tps.process_cmdline(int(record["pid"])):
                return record
            time.sleep(0.1)
        self.fail("the local runtime never recorded its training process")

    # ── tests ─────────────────────────────────────────────────────

    def test_quick_run_completes_relays_telemetry_and_gets_a_lift_check(self):
        project_id = self._project()
        experiment_id = self._create(project_id)
        socket = _RecordingSocket()
        training_service.register_websocket(experiment_id, socket)
        try:
            resp = self._start(project_id, experiment_id)
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            self.assertEqual(body["runtime_id"], "builtin.local_process")
            self.assertIsNone(body["task_id"])
            row = self._wait_status(project_id, experiment_id, {"completed", "failed"})
            self.assertEqual(str(row["status"]).lower(), "completed", row["config"].get("_runtime"))
        finally:
            wait_for_jobs_idle(_CLIENT, timeout_s=60.0)
            training_service.unregister_websocket(experiment_id, socket)

        runtime = row["config"]["_runtime"]
        self.assertEqual(runtime["runtime_kind"], "local_process")
        self.assertEqual(runtime["runtime_id"], "builtin.local_process")
        self.assertNotIn("task_id", runtime)
        self.assertEqual(runtime["returncode"], 0)
        self.revoke.assert_not_called()
        # Epoch plan saved (then the report's own totals); 60 steps.
        self.assertEqual(row["total_steps"], 60)
        self.assertEqual(row["total_epochs"], 3)
        # Telemetry reached the websocket without Redis.
        kinds = [m.get("type") for m in socket.messages]
        self.assertIn("epoch_plan", kinds)
        self.assertEqual([m["metric"]["step"] for m in socket.messages if m.get("type") == "metric"], [20, 40, 60])
        statuses = [m.get("status") for m in socket.messages if m.get("type") == "status"]
        self.assertEqual(statuses[-1], "completed")
        logs = [m.get("text") for m in socket.messages if m.get("type") == "log"]
        self.assertTrue(any(str(t).startswith("[local] starting") for t in logs), logs[:5])
        # No process record left behind.
        self.assertIsNone(tps.read_training_process(row["output_dir"]))
        # App-fix I: the batch settings the trainer reported reach the run ("Why this plan" reads them).
        self.assertEqual(runtime["trainer_plan"],
                         {"batch_size": 2, "gradient_accumulation_steps": 1, "gradient_checkpointing": False})
        # App-fix D: the runner left the last streamed step / loss for the watcher.
        live = training_service.read_live_progress(row["output_dir"])
        self.assertEqual((live.get("step"), live.get("total_steps")), (60, 60))
        self.assertAlmostEqual(live.get("train_loss"), 1.4)

        jobs = _CLIENT.get("/api/jobs/active", params={"include_recently_completed": "true", "limit": 50}).json()["jobs"]
        mine = [j for j in jobs if j.get("project_id") == project_id]
        watcher = next(j for j in mine if j["kind"] == "training_start")
        lift = next(j for j in mine if j["kind"] == "post_training_lift_eval")
        self.assertEqual(watcher["status"], "succeeded", watcher)
        self.assertEqual(watcher["result"].get("run_preset"), "quick_cpu")
        self.assertEqual(lift["status"], "succeeded", lift.get("error"))
        result = lift["result"]
        self.assertEqual(result["run_preset"], "quick_cpu")
        self.assertEqual(result["max_steps"], 60)
        # 300-char answer: ceil(300 / 3) * 1.5 = 150 -> 160 tokens (rounded up to 16).
        self.assertEqual(result["max_new_tokens"], 160)
        self.assertEqual(result["max_new_tokens_source"], "run_auto")
        self.assertEqual(result["lift_status"], "ok")

    def test_cancel_kills_the_process_group_without_a_celery_revoke(self):
        project_id = self._project()
        experiment_id = self._create(project_id)
        with patch.dict(os.environ, {"FAKE_TRAINER_MODE": "sleep"}):
            resp = self._start(project_id, experiment_id)
            self.assertEqual(resp.status_code, 200, resp.text)
            output_dir = Path(self._experiment(project_id, experiment_id)["output_dir"])
            record = self._wait_process_record(output_dir)
        pid = int(record["pid"])
        self.assertEqual(record["pgid"], pid, "own process group")
        resp = _CLIENT.post(f"/api/projects/{project_id}/training/experiments/{experiment_id}/cancel")
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["status"], "cancelled")
        self.assertIn(body["cancel_status"], {"process_terminated", "process_killed"}, body)
        self.assertFalse(body["task_revoked"])
        self.revoke.assert_not_called()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and tps._group_members(pid):
            time.sleep(0.1)
        self.assertEqual(tps._group_members(pid), [])
        row = self._wait_status(project_id, experiment_id, {"cancelled"})
        self.assertEqual(str(row["status"]).lower(), "cancelled")

    def test_one_local_run_at_a_time(self):
        project_id = self._project()
        first = self._create(project_id, name="first")
        second = self._create(project_id, name="second")
        with patch.dict(os.environ, {"FAKE_TRAINER_MODE": "sleep"}):
            self.assertEqual(self._start(project_id, first).status_code, 200)
            self._wait_process_record(Path(self._experiment(project_id, first)["output_dir"]))
            resp = self._start(project_id, second)
        self.assertEqual(resp.status_code, 409, resp.text)
        self.assertIn("already running", resp.text)
        self.assertEqual(str(self._experiment(project_id, second)["status"]).lower(), "pending")
        resp = _CLIENT.post(f"/api/projects/{project_id}/training/experiments/{first}/cancel")
        self.assertEqual(resp.status_code, 200, resp.text)

    def test_startup_sweep_stops_an_orphaned_local_run(self):
        from app.services.training_local_runtime import ORPHANED_LOCAL_RUN_MESSAGE, sweep_orphaned_local_runs

        project_id = self._project()
        output_dir = Path(settings.DATA_DIR) / f"orphan-{uuid.uuid4().hex[:8]}"
        output_dir.mkdir(parents=True)
        command = f'{sys.executable} -c "import time; time.sleep(120)"'
        import subprocess

        proc = subprocess.Popen(command, shell=True, start_new_session=True)
        self.addCleanup(lambda: proc.poll() is None and os.killpg(proc.pid, signal.SIGKILL))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not tps.process_cmdline(proc.pid):
            time.sleep(0.05)
        tps.record_training_process(output_dir, pid=proc.pid, command=command, experiment_id=None, task_id="local-x")

        async def seed() -> tuple[int, int]:
            async with async_session_factory() as db:
                local = Experiment(
                    project_id=project_id, name="orphan", status=ExperimentStatus.RUNNING,
                    training_mode=TrainingMode.SFT, base_model=SMALL_MODEL, output_dir=str(output_dir),
                    config={"_runtime": {"backend": "external", "runtime_kind": "local_process"}},
                )
                celery = Experiment(
                    project_id=project_id, name="worker-run", status=ExperimentStatus.RUNNING,
                    training_mode=TrainingMode.SFT, base_model=SMALL_MODEL,
                    config={"_runtime": {"backend": "external", "runtime_kind": "external_celery"}},
                )
                db.add_all([local, celery])
                await db.commit()
                return int(local.id), int(celery.id)

        local_id, celery_id = asyncio.run(seed())

        async def sweep() -> list[dict]:
            async with async_session_factory() as db:
                return await sweep_orphaned_local_runs(db)

        reports = asyncio.run(sweep())
        self.assertIn(local_id, [r["experiment_id"] for r in reports])
        self.assertNotIn(celery_id, [r["experiment_id"] for r in reports])
        proc.wait(timeout=15)
        local_row = self._experiment(project_id, local_id)
        self.assertEqual(str(local_row["status"]).lower(), "failed")
        self.assertEqual(local_row["config"]["_runtime"]["failure"]["message"], ORPHANED_LOCAL_RUN_MESSAGE)
        self.assertEqual(str(self._experiment(project_id, celery_id)["status"]).lower(), "running")

        async def settle() -> None:
            async with async_session_factory() as db:
                exp = await db.get(Experiment, celery_id)
                exp.status = ExperimentStatus.FAILED
                await db.commit()

        asyncio.run(settle())

    def test_multi_seed_is_refused_on_the_local_runtime(self):
        """Review fix 1: the local runtime trains one run at a time, so a seed group is refused up front (400,
        nothing created or changed) instead of leaving children PENDING and the leader RUNNING forever."""
        from app.services.training_local_runtime import active_local_run_ids

        project_id = self._project()
        for extra in ({"num_seeds": 3}, {"seeds": [1, 2]}, {"num_seeds": 2, "parallel_seeds": True}):
            before = len(_CLIENT.get(f"/api/projects/{project_id}/training/experiments").json())
            experiment_id = self._create(project_id, {**QUICK_CONFIG, **extra})
            resp = self._start(project_id, experiment_id)
            self.assertEqual(resp.status_code, 400, resp.text)
            self.assertIn("local runtime", resp.text)
            self.assertIn("one run at a time", resp.text)
            self.assertEqual(str(self._experiment(project_id, experiment_id)["status"]).lower(), "pending")
            rows = _CLIENT.get(f"/api/projects/{project_id}/training/experiments").json()
            self.assertEqual(len(rows), before + 1, "no seed children were created")
        self.assertEqual(active_local_run_ids(), [])

    def test_two_concurrent_starts_one_409_and_failed_starts_free_the_slot(self):
        """Review fix 2: the slot is reserved synchronously right after the capacity check, so two starts
        racing through the awaits between the check and the launch cannot both win; a start that fails
        after the check (preflight) gives the slot back."""
        import threading

        from app.services.training_local_runtime import active_local_run_ids

        project_id = self._project()
        # A failing start (preflight refuses the size) after the capacity check frees the slot.
        big = self._create(project_id, {**QUICK_CONFIG, "base_model": "Qwen/Qwen2.5-7B-Instruct"}, name="big")
        resp = self._start(project_id, big)
        self.assertEqual(resp.status_code, 400, resp.text)
        self.assertEqual(active_local_run_ids(), [])

        first = self._create(project_id, name="first")
        second = self._create(project_id, name="second")
        codes: dict[int, int] = {}
        barrier = threading.Barrier(2)

        def go(experiment_id: int) -> None:
            barrier.wait()
            codes[experiment_id] = self._start(project_id, experiment_id).status_code

        with patch.dict(os.environ, {"FAKE_TRAINER_MODE": "sleep"}):
            threads = [threading.Thread(target=go, args=(e,)) for e in (first, second)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60)
            self.assertEqual(sorted(codes.values()), [200, 409], codes)
            winner = next(e for e, c in codes.items() if c == 200)
            loser = next(e for e, c in codes.items() if c == 409)
            self._wait_process_record(Path(self._experiment(project_id, winner)["output_dir"]))
        self.assertEqual(str(self._experiment(project_id, loser)["status"]).lower(), "pending")
        resp = _CLIENT.post(f"/api/projects/{project_id}/training/experiments/{winner}/cancel")
        self.assertEqual(resp.status_code, 200, resp.text)

    def test_quick_preset_refuses_a_large_base_model(self):
        project_id = self._project()
        experiment_id = self._create(project_id, {**QUICK_CONFIG, "base_model": "Qwen/Qwen2.5-7B-Instruct"})
        resp = _CLIENT.get(f"/api/projects/{project_id}/training/experiments/{experiment_id}/preflight")
        self.assertEqual(resp.status_code, 200, resp.text)
        preflight = resp.json()["preflight"]
        self.assertFalse(preflight["ok"])
        self.assertTrue(any("Quick CPU run" in e for e in preflight["errors"]), preflight["errors"])
        # The same model without the preset is not refused for its size.
        other = self._create(project_id, {"base_model": "Qwen/Qwen2.5-7B-Instruct", "num_epochs": 1})
        preflight = _CLIENT.get(f"/api/projects/{project_id}/training/experiments/{other}/preflight").json()["preflight"]
        self.assertFalse(any("Quick CPU run" in e for e in preflight["errors"]))

    def test_quick_cpu_plan_endpoint(self):
        project_id = self._project()
        resp = _CLIENT.get(f"/api/projects/{project_id}/training/quick-cpu-run", params={"base_model": SMALL_MODEL})
        self.assertEqual(resp.status_code, 200, resp.text)
        plan = resp.json()
        self.assertFalse(plan["cuda_available"], "CUDA is hidden in this file")
        self.assertEqual(plan["max_steps"], 60)
        self.assertEqual(plan["test_rows"], 4)
        self.assertEqual(plan["scored_rows"], 4)
        self.assertEqual(plan["max_new_tokens"], 160)
        self.assertFalse(plan["too_large"])
        self.assertLess(plan["estimate_minutes"]["low"], plan["estimate_minutes"]["high"])
        big = _CLIENT.get(
            f"/api/projects/{project_id}/training/quick-cpu-run", params={"base_model": "Qwen/Qwen2.5-7B-Instruct"}
        ).json()
        self.assertTrue(big["too_large"])
        self.assertEqual(_CLIENT.get("/api/projects/999999/training/quick-cpu-run").status_code, 404)


class QuickCpuHelpersTests(unittest.TestCase):
    def test_size_from_name(self):
        from app.services.quick_cpu_run_service import params_from_model_name

        self.assertEqual(params_from_model_name("HuggingFaceTB/SmolLM2-135M-Instruct"), 0.135)
        self.assertEqual(params_from_model_name("Qwen/Qwen2.5-1.5B-Instruct"), 1.5)
        self.assertEqual(params_from_model_name("meta-llama/Llama-3.1-8B"), 8.0)
        self.assertIsNone(params_from_model_name("gpt2"))

    def test_token_budget_rule(self):
        from app.services.post_training_eval_service import row_answer_text, suggest_lift_max_new_tokens

        self.assertEqual(suggest_lift_max_new_tokens(None), 256)
        self.assertEqual(suggest_lift_max_new_tokens(10), 64)  # floor
        self.assertEqual(suggest_lift_max_new_tokens(300), 160)
        self.assertEqual(suggest_lift_max_new_tokens(10_000), 256)  # cap
        self.assertEqual(row_answer_text({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "ans"}]}), "ans")
        self.assertEqual(row_answer_text({"tool_name": "f", "tool_args": {"a": 1}}), '{"tool": "f", "args": {"a": 1}}')
        self.assertEqual(row_answer_text({"question": "q", "answer": "a"}), "a")

    def test_max_steps_reaches_train_py_args(self):
        """``max_steps`` -> ``TrainingArguments.max_steps`` (via ``resolve_max_steps``); unset leaves it out."""
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "train_for_max_steps", Path(__file__).resolve().parent.parent / "scripts" / "train.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.resolve_max_steps({"max_steps": 60}), 60)
        for absent in ({}, {"max_steps": None}, {"max_steps": 0}, {"max_steps": "x"}, {"max_steps": True}):
            self.assertIsNone(module.resolve_max_steps(absent), absent)
        source = (Path(__file__).resolve().parent.parent / "scripts" / "train.py").read_text()
        self.assertIn('args_kwargs["max_steps"] = step_cap', source)
        self.assertIn('"max_steps": resolve_max_steps(config)', source)

    def test_schema_keeps_unset_keys_out_of_the_config(self):
        from app.schemas.training import TrainingConfig

        dumped = TrainingConfig(base_model="m").model_dump()
        for key in ("max_steps", "run_preset", "auto_lift_max_new_tokens"):
            self.assertNotIn(key, dumped)
        dumped = TrainingConfig(**QUICK_CONFIG).model_dump()
        self.assertEqual(
            {k: dumped[k] for k in ("max_steps", "run_preset", "auto_lift_max_new_tokens", "training_runtime_id")},
            {"max_steps": 60, "run_preset": "quick_cpu", "auto_lift_max_new_tokens": "auto",
             "training_runtime_id": "builtin.local_process"},
        )
        with self.assertRaises(Exception):
            TrainingConfig(base_model="m", run_preset="something_else")

    def test_training_backend_local_alias(self):
        from app.services import training_runtime_service as trs

        with patch.object(settings, "TRAINING_BACKEND", "local"):
            self.assertEqual(trs.resolve_default_training_runtime_id(), "builtin.local_process")
        with patch.object(settings, "TRAINING_BACKEND", "external"):
            self.assertEqual(trs.resolve_default_training_runtime_id(), "builtin.external_celery")


class LocalRuntimeUnitTests(unittest.TestCase):
    """Review fixes 2-4 below the HTTP layer (no Jobs, no lifespan state beyond the module client)."""

    def test_capacity_reservation_is_taken_with_no_await_after_the_check(self):
        from app.services import training_local_runtime as tlr

        async def slow_db_check(exclude_experiment_id=None):
            await asyncio.sleep(0.05)  # both starts pass the database check before either reserves
            return []

        async def race() -> list:
            with patch.object(tlr, "_live_local_runs_in_db", slow_db_check):
                return await asyncio.gather(
                    tlr.ensure_local_capacity(901), tlr.ensure_local_capacity(902), return_exceptions=True
                )

        try:
            outcomes = asyncio.run(race())
            errors = [o for o in outcomes if isinstance(o, Exception)]
            self.assertEqual(len(errors), 1, outcomes)
            self.assertIn("already running", str(errors[0]))
            self.assertEqual(len(tlr.active_local_run_ids()), 1)
        finally:
            tlr.release_local_reservation(901)
            tlr.release_local_reservation(902)
        self.assertEqual(tlr.active_local_run_ids(), [])

    def test_start_handshake_waits_for_this_start_and_never_spawns_on_timeout(self):
        """Review fix 3: a re-start of a FAILED / CANCELLED local run already carries ``runtime_kind`` from
        the earlier attempt; the handshake waits for status RUNNING with THIS runner's task id, and on a
        timeout the runner returns without spawning (and clears a stale cancel marker)."""
        from app.services import training_local_runtime as tlr

        project = _CLIENT.post("/api/projects", json={"name": f"hs-{uuid.uuid4().hex[:8]}", "description": "x"})
        project_id = int(project.json()["id"])
        output_dir = Path(settings.DATA_DIR) / f"hs-{uuid.uuid4().hex[:8]}"
        output_dir.mkdir(parents=True)

        async def seed(status, task_id) -> int:
            async with async_session_factory() as db:
                exp = Experiment(
                    project_id=project_id, name="hs", status=status, training_mode=TrainingMode.SFT,
                    base_model=SMALL_MODEL, output_dir=str(output_dir),
                    config={"_runtime": {"backend": "external", "runtime_kind": "local_process",
                                         "local_task_id": task_id}},
                )
                db.add(exp)
                await db.commit()
                return int(exp.id)

        old = asyncio.run(seed(ExperimentStatus.CANCELLED, "local-old"))
        running = asyncio.run(seed(ExperimentStatus.RUNNING, "local-new"))
        try:
            with patch.object(tlr, "_START_HANDSHAKE_SECONDS", 0.5):
                self.assertFalse(asyncio.run(tlr._wait_for_start_handshake(old, "local-new")))
                self.assertFalse(asyncio.run(tlr._wait_for_start_handshake(running, "local-other")))
                self.assertTrue(asyncio.run(tlr._wait_for_start_handshake(running, "local-new")))

                async def must_not_run(**kwargs):
                    raise AssertionError("spawned although the start never committed")

                tps.write_cancel_marker(output_dir)
                with patch("app.services.training_command_runner.run_training_command", must_not_run):
                    out = asyncio.run(tlr._run_local(
                        experiment_id=old, command="true", log_path=str(output_dir / "log.json"),
                        output_dir=str(output_dir), task_id="local-new", timeout_seconds=None, timeout_source=None,
                    ))
            self.assertEqual(out.get("skipped"), "start_not_committed")
            self.assertFalse(tps.cancel_requested(output_dir))
        finally:
            async def settle() -> None:
                async with async_session_factory() as db:
                    exp = await db.get(Experiment, running)
                    exp.status = ExperimentStatus.FAILED
                    await db.commit()

            asyncio.run(settle())

    def _runner_cancelled_mid_run(self, stop_process_on_error: bool) -> tuple[dict, int]:
        from app.services.training_command_runner import run_training_command

        output_dir = Path(settings.DATA_DIR) / f"runner-{uuid.uuid4().hex[:8]}"
        output_dir.mkdir(parents=True)

        async def noop(payload: dict) -> None:
            return None

        async def scenario() -> tuple[dict, int]:
            task = asyncio.create_task(run_training_command(
                experiment_id=999999, command=f'{sys.executable} -c "import time; time.sleep(120)"',
                log_path=str(output_dir / "log.json"), output_dir=str(output_dir), publish=noop,
                task_id=f"local-x-{uuid.uuid4().hex[:6]}", label="local",
                stop_process_on_error=stop_process_on_error,
            ))
            record = None
            for _ in range(200):
                record = tps.read_training_process(output_dir)
                if record and tps.process_cmdline(int(record["pid"])):
                    break
                await asyncio.sleep(0.05)
            self.assertIsNotNone(record)
            task.cancel()  # the runner leaves mid-run (as on an exception)
            await asyncio.gather(task, return_exceptions=True)
            return record, int(record["pid"])

        return asyncio.run(scenario())

    def test_runner_leaving_mid_run_stops_train_py_on_the_local_runtime(self):
        """Review fix 4: the local runner stops a still-running ``train.py`` before releasing its record;
        the worker runner (default) leaves it alone (its re-delivery logic relies on a live process)."""
        _, pid = self._runner_cancelled_mid_run(stop_process_on_error=True)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and tps._group_members(pid):
            time.sleep(0.1)
        self.assertEqual(tps._group_members(pid), [])

        _, pid = self._runner_cancelled_mid_run(stop_process_on_error=False)
        try:
            self.assertNotEqual(tps._group_members(pid), [], "worker runner: the process is left running")
        finally:
            os.killpg(pid, signal.SIGKILL)

    def test_broadcast_tolerates_a_socket_unregistered_during_a_send(self):
        experiment_id = 990000 + (os.getpid() % 1000)

        class Dropping:
            async def send_json(self, payload):
                training_service.unregister_websocket(experiment_id, self)  # gone mid-send
                raise RuntimeError("closed")

        ok = _RecordingSocket()
        dropping = Dropping()
        training_service.register_websocket(experiment_id, dropping)
        training_service.register_websocket(experiment_id, ok)
        try:
            asyncio.run(training_service.broadcast_event(experiment_id, {"type": "log", "text": "x"}))
            self.assertEqual(ok.messages, [{"type": "log", "text": "x"}])
        finally:
            training_service.unregister_websocket(experiment_id, ok)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
