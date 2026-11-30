"""App-fix slice 2, item D: the bell tracks a real run between checkpoints.

A real run's ``training_start`` watcher read its step only from Checkpoint rows (every ``save_steps``) and the
trainer's ``metrics.jsonl`` lands only at the end, so the bell sat on "initializing" for most of the run. The
command runner now writes the last streamed step / loss to ``<output_dir>/live_progress.json`` and the
watcher reads it (like a simulate run's history file).

Private engine per test (like test_seed_group_watcher); no Job is started (``start_job`` is captured and the
runner driven directly, its watcher-cancel check ending it after one poll).
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

os.environ["DEBUG"] = "false"

import app.models  # noqa: F401,E402
from app.api import training as training_api  # noqa: E402
from app.database import Base  # noqa: E402
from app.models.experiment import Checkpoint, Experiment, ExperimentStatus, TrainingMode  # noqa: E402
from app.models.project import Project  # noqa: E402
from app.services import training_service  # noqa: E402

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"


class _Handle:
    """Records progress; asks the watcher to stop after its first poll."""

    def __init__(self):
        self.progress: list[tuple[float | None, str]] = []

    async def set_progress(self, fraction=None, message=None):
        self.progress.append((fraction, message))

    async def check_cancelled(self):
        return True


class LiveProgressFileTests(unittest.TestCase):
    def test_round_trip_clear_and_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(training_service.read_live_progress(tmp), {})
            training_service.write_live_progress(tmp, {"step": 40, "train_loss": 1.5, "total_steps": 216})
            self.assertEqual(training_service.read_live_progress(tmp),
                             {"step": 40, "train_loss": 1.5, "total_steps": 216})
            self.assertEqual([p.name for p in Path(tmp).iterdir()], [training_service.LIVE_PROGRESS_FILE])
            training_service.clear_live_progress(tmp)
            self.assertEqual(training_service.read_live_progress(tmp), {})
            (Path(tmp) / training_service.LIVE_PROGRESS_FILE).write_text("[1, 2]")
            self.assertEqual(training_service.read_live_progress(tmp), {})
        self.assertEqual(training_service.read_live_progress(None), {})


class WatcherLiveProgressTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name) / "run"
        self.out.mkdir()
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{Path(self._tmp.name) / 'w.db'}", future=True)
        self.sf = async_sessionmaker(self.engine, class_=AsyncSession, expire_on_commit=False)
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def asyncTearDown(self):
        await self.engine.dispose()
        self._tmp.cleanup()

    async def _run(self, *, total_steps: int | None, checkpoint_step: int | None = None) -> int:
        async with self.sf() as db:
            project = Project(name=f"lp-{uuid4().hex[:6]}", description="", base_model_name=BASE)
            db.add(project)
            await db.flush()
            exp = Experiment(project_id=project.id, name="real", base_model=BASE, training_mode=TrainingMode.SFT,
                             status=ExperimentStatus.RUNNING, total_steps=total_steps, output_dir=str(self.out),
                             config={"training_runtime_id": "builtin.external_celery"})
            db.add(exp)
            await db.flush()
            if checkpoint_step is not None:
                db.add(Checkpoint(experiment_id=exp.id, step=checkpoint_step, epoch=1, train_loss=3.0, file_path=""))
            await db.commit()
            return project.id, exp.id

    async def _first_progress(self, project_id: int, experiment_id: int) -> tuple[float | None, str]:
        captured: dict = {}

        async def _start_job(db, *, kind, title, runner, project_id, params):
            captured.update(runner=runner)

        async with self.sf() as db:
            with mock.patch("app.services.jobs_service.start_job", _start_job), \
                    mock.patch("app.database.async_session_factory", self.sf):
                await training_api._spawn_training_watcher_job(
                    db, project_id=project_id, experiment_id=experiment_id, base_model=BASE,
                )
        handle = _Handle()
        with mock.patch("app.database.async_session_factory", self.sf):
            result = await captured["runner"](handle)
        self.assertEqual(result["terminal_status"], "watcher_cancelled")
        return handle.progress[0]

    async def test_without_a_progress_file_a_real_run_still_says_initializing(self):
        pid, eid = await self._run(total_steps=216)
        fraction, message = await self._first_progress(pid, eid)
        self.assertIsNone(fraction)
        self.assertTrue(message.startswith("initializing"), message)

    async def test_progress_file_moves_the_bell_past_the_last_checkpoint(self):
        pid, eid = await self._run(total_steps=216, checkpoint_step=20)
        training_service.write_live_progress(self.out, {"step": 40, "train_loss": 1.5, "total_steps": 216})
        fraction, message = await self._first_progress(pid, eid)
        self.assertAlmostEqual(fraction, 40 / 216)
        self.assertTrue(message.startswith("step 40/216 · loss=1.5000"), message)

    async def test_progress_file_total_fills_in_before_the_plan_is_saved(self):
        pid, eid = await self._run(total_steps=None)
        training_service.write_live_progress(self.out, {"step": 10, "train_loss": 2.25, "total_steps": 60})
        fraction, message = await self._first_progress(pid, eid)
        self.assertAlmostEqual(fraction, 10 / 60)
        self.assertTrue(message.startswith("step 10/60 · loss=2.2500"), message)

    async def test_an_older_progress_file_never_moves_the_step_back(self):
        pid, eid = await self._run(total_steps=216, checkpoint_step=100)
        (self.out / training_service.LIVE_PROGRESS_FILE).write_text(json.dumps({"step": 40, "train_loss": 9.0}))
        fraction, message = await self._first_progress(pid, eid)
        self.assertTrue(message.startswith("step 100/216 · loss=3.0000"), message)


class RunnerLiveStepRestartTests(unittest.TestCase):
    """Review round: an in-process retry restarts at step 0; the runner's live step follows it."""

    def test_forward_steps_and_small_jitter(self):
        from app.services.training_command_runner import track_live_metric

        live, progress = {}, {"step": None, "total": 60}
        track_live_metric(live, progress, {"step": 10, "train_loss": 2.0})
        track_live_metric(live, progress, {"step": 20, "train_loss": 1.5})
        track_live_metric(live, progress, {"step": 18, "train_loss": 9.9})  # not a restart
        self.assertEqual(live["step"], 20)
        self.assertEqual(live["train_loss"], 1.5)
        self.assertEqual(progress["step"], 20)

    def test_a_sharp_drop_restarts_the_tracking(self):
        from app.services.training_command_runner import track_live_metric

        live, progress = {}, {"step": None, "total": 60}
        track_live_metric(live, progress, {"step": 40, "train_loss": 1.0, "epoch": 2.0})
        track_live_metric(live, progress, {"step": 2, "train_loss": 3.0})
        self.assertEqual(live, {"step": 2, "train_loss": 3.0})
        self.assertEqual(progress["step"], 2)
        self.assertEqual(progress["total"], 60)

    def test_attempt_events_reset(self):
        from app.services.training_command_runner import (
            ATTEMPT_RESTART_EVENTS,
            reset_live_progress,
            track_live_metric,
        )

        self.assertTrue({"attempt_start", "oom_retry"} <= ATTEMPT_RESTART_EVENTS)
        live, progress = {}, {"step": None, "total": 60}
        track_live_metric(live, progress, {"step": 4, "train_loss": 1.0})
        reset_live_progress(live, progress)
        track_live_metric(live, progress, {"step": 1, "train_loss": 2.0})
        self.assertEqual(live["step"], 1)
        self.assertEqual(progress["step"], 1)


if __name__ == "__main__":
    unittest.main()
