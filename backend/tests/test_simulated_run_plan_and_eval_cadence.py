"""App-fix slice 2, items H + S7-e.

H: a simulated run played a fixed 100 steps per epoch (300 steps for the form's 3 epochs) while the
config-gap scanner and the real trainer planned 216 for the same 108 rows. ``simulated_run_plan`` counts
the run the trainer would plan (auto epochs, batch, accumulation, a step cap) the way the scanner does,
and a simulate start saves it on the run.

S7-e: the stored eval / save cadence (100) gave a 216-step run two validation points. Run create marks
``eval_steps_auto`` when the request named neither ``eval_steps`` nor ``save_steps`` (an explicit value is
kept); the trainer then checks about 10 times (``auto_eval_cadence``).
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from _job_wait import wait_for_jobs_idle
from app.config import settings
from app.main import app
from app.services import training_service
from app.services.training_epoch_policy import auto_eval_cadence, eval_steps_auto_requested

client: TestClient | None = None


def setUpModule():  # noqa: N802 - unittest convention
    global client
    client = TestClient(app)
    client.__enter__()


def tearDownModule():  # noqa: N802 - unittest convention
    client.__exit__(None, None, None)


def _rows_file(directory: Path, count: int) -> Path:
    path = directory / "train.jsonl"
    path.write_text("".join(json.dumps({"question": f"q{i}", "answer": f"a{i}"}) + "\n" for i in range(count)))
    return path


class SimulatedRunPlanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_auto_epochs_plan_matches_the_trainer(self):
        train = _rows_file(self.dir, 108)
        plan = training_service.simulated_run_plan(
            {"auto_epochs": True, "num_epochs": 3, "batch_size": 4, "gradient_accumulation_steps": 4}, train,
        )
        self.assertEqual(plan, {"num_epochs": 8, "total_steps": 216, "train_rows": 108})

    def test_explicit_epochs_and_a_step_cap(self):
        train = _rows_file(self.dir, 108)
        explicit = {"auto_epochs": False, "num_epochs": 3, "batch_size": 4, "gradient_accumulation_steps": 4}
        self.assertEqual(training_service.simulated_run_plan(explicit, train)["total_steps"], 20)  # 324 // 16
        capped = training_service.simulated_run_plan({"auto_epochs": True, "max_steps": 60}, train)
        self.assertEqual(capped["total_steps"], 60)
        self.assertEqual(capped["num_epochs"], 3)  # 60 of 216 steps over 8 epochs -> ceil(2.2)

    def test_missing_or_empty_train_file_keeps_the_old_plan(self):
        self.assertIsNone(training_service.simulated_run_plan({}, self.dir / "nope.jsonl"))
        (self.dir / "empty.jsonl").write_text("\n")
        self.assertIsNone(training_service.simulated_run_plan({}, self.dir / "empty.jsonl"))
        self.assertIsNone(training_service.simulated_run_plan({}, None))


class AutoEvalCadenceTests(unittest.TestCase):
    def test_scales_down_to_about_ten_checks(self):
        self.assertEqual(auto_eval_cadence(total_steps=400, eval_steps=100, save_steps=100),
                         {"eval_steps": 40, "save_steps": 40, "total_steps": 400})

    def test_cadence_is_floored_and_short_runs_keep_the_stored_values(self):
        # 216 steps / 10 = 22, floored to AUTO_EVAL_MIN_STEPS (25).
        self.assertEqual(auto_eval_cadence(total_steps=216, eval_steps=100, save_steps=100),
                         {"eval_steps": 25, "save_steps": 25, "total_steps": 216})
        # A run of at most 2 x the floor keeps the stored cadence; just above it, never below the floor.
        self.assertEqual(auto_eval_cadence(total_steps=60, eval_steps=100, save_steps=100)["eval_steps"], 25)
        self.assertIsNone(auto_eval_cadence(total_steps=50, eval_steps=100, save_steps=100))
        self.assertIsNone(auto_eval_cadence(total_steps=20, eval_steps=100, save_steps=100))
        self.assertEqual(auto_eval_cadence(total_steps=51, eval_steps=100, save_steps=100)["eval_steps"], 25)

    def test_never_raises_the_cadence(self):
        self.assertIsNone(auto_eval_cadence(total_steps=5000, eval_steps=100, save_steps=100))
        self.assertIsNone(auto_eval_cadence(total_steps=0, eval_steps=100, save_steps=100))

    def test_flag_reading(self):
        self.assertTrue(eval_steps_auto_requested({"eval_steps_auto": True}))
        self.assertFalse(eval_steps_auto_requested({"eval_steps": 100}))
        self.assertFalse(eval_steps_auto_requested(None))


class CreateMarksEvalCadenceTests(unittest.TestCase):
    def _project(self) -> int:
        resp = client.post("/api/projects", json={"name": f"cadence-{time.time_ns()}", "description": "x"})
        self.assertEqual(resp.status_code, 201, resp.text)
        return int(resp.json()["id"])

    def _create(self, pid: int, config: dict) -> dict:
        resp = client.post(f"/api/projects/{pid}/training/experiments", json={
            "name": "cadence", "config": {"base_model": "HuggingFaceTB/SmolLM2-135M-Instruct", **config},
        })
        self.assertEqual(resp.status_code, 201, resp.text)
        return resp.json()["config"]

    def test_untouched_cadence_is_marked_auto(self):
        config = self._create(self._project(), {})
        self.assertIs(config.get("eval_steps_auto"), True)
        self.assertEqual(config["eval_steps"], 100)  # the stored value is unchanged

    def test_explicit_eval_or_save_steps_are_kept(self):
        pid = self._project()
        for body in ({"eval_steps": 100}, {"eval_steps": 50}, {"save_steps": 40}):
            config = self._create(pid, body)
            self.assertNotIn("eval_steps_auto", config, body)
        self.assertEqual(self._create(pid, {"eval_steps": 50})["eval_steps"], 50)

    def test_named_flag_wins_and_false_is_dropped(self):
        pid = self._project()
        self.assertIs(self._create(pid, {"eval_steps": 100, "save_steps": 100, "eval_steps_auto": True})
                      .get("eval_steps_auto"), True)
        self.assertNotIn("eval_steps_auto", self._create(pid, {"eval_steps_auto": False}))

    def test_step_capped_and_quick_cpu_runs_are_never_auto(self):
        pid = self._project()
        for body in ({"max_steps": 60}, {"run_preset": "quick_cpu", "max_steps": 60},
                     {"max_steps": 60, "eval_steps_auto": True}):
            config = self._create(pid, body)
            self.assertNotIn("eval_steps_auto", config, body)
            self.assertEqual(config["eval_steps"], 100, body)


class SimulateStartUsesThePlanTests(unittest.TestCase):
    def tearDown(self):
        wait_for_jobs_idle(client, timeout_s=60.0)

    def test_simulate_run_total_is_the_trainer_plan(self):
        pid = client.post("/api/projects", json={"name": f"sim-plan-{time.time_ns()}", "description": "x"}).json()["id"]
        prepared = Path(settings.DATA_DIR) / "projects" / str(pid) / "prepared"
        prepared.mkdir(parents=True, exist_ok=True)
        _rows_file(prepared, 108)
        (prepared / "val.jsonl").write_text(json.dumps({"question": "v", "answer": "w"}) + "\n")
        (prepared / "test.jsonl").write_text(json.dumps({"question": "t", "answer": "u"}) + "\n")
        resp = client.post(f"/api/projects/{pid}/training/experiments", json={
            "name": "sim", "config": {"base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
                                       "training_runtime_id": "builtin.simulate"},
        })
        self.assertEqual(resp.status_code, 201, resp.text)
        eid = resp.json()["id"]
        captured: dict = {}

        async def _fake_loop(experiment_id, config):
            captured["config"] = dict(config)

        with patch.object(training_service, "_simulate_training_loop", _fake_loop), \
                patch.object(settings, "ALLOW_SIMULATED_TRAINING", True):
            started = client.post(f"/api/projects/{pid}/training/experiments/{eid}/start")
        self.assertEqual(started.status_code, 200, started.text)
        rows = client.get(f"/api/projects/{pid}/training/experiments").json()
        row = next(r for r in rows if r["id"] == eid)
        self.assertEqual((row["total_epochs"], row["total_steps"]), (8, 216))
        self.assertEqual(captured["config"]["_simulated_plan"], {"num_epochs": 8, "total_steps": 216, "train_rows": 108})
        self.assertNotIn("_simulated_plan", row["config"])  # the stored config is unchanged
        client.post(f"/api/projects/{pid}/training/experiments/{eid}/cancel")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
