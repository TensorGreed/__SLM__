"""App fixes slice 3 (J): checkpoint rows carry a display path relative to the project (never absolute)."""

from __future__ import annotations

from app.config import settings
from app.models.experiment import Checkpoint
from app.services.checkpoint_service import checkpoint_display_path, serialize_checkpoint


def test_path_under_project_dir_drops_the_data_dir_and_project_prefix():
    raw = settings.DATA_DIR / "projects" / "12" / "experiments" / "34" / "checkpoints" / "step-100.json"
    assert checkpoint_display_path(str(raw)) == "experiments/34/checkpoints/step-100.json"


def test_path_outside_data_dir_shows_only_its_last_two_parts():
    assert checkpoint_display_path("/somewhere/else/run-9/checkpoint-50") == "run-9/checkpoint-50"
    assert checkpoint_display_path("") == ""
    assert checkpoint_display_path("relative/ckpt") == "relative/ckpt"


def test_serialized_row_keeps_path_and_adds_display_path():
    raw = str(settings.DATA_DIR / "projects" / "3" / "experiments" / "5" / "checkpoint-10")
    ckpt = Checkpoint(id=1, experiment_id=5, step=10, epoch=1, train_loss=0.5, eval_loss=None, file_path=raw, is_best=False, metrics={})
    row = serialize_checkpoint(ckpt)
    assert row["path"] == raw
    assert row["display_path"] == "experiments/5/checkpoint-10"
    assert str(settings.DATA_DIR) not in row["display_path"]
