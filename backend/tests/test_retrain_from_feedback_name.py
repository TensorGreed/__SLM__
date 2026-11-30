"""App fixes slice 3: POST /training/alignment/retrain-from-feedback names its run without crashing.

The run name used ``datetime`` / ``timezone`` with neither imported (NameError -> 500 on every call), and stamped
UTC; it now stamps the server's local time. The heavy steps (compose, filter, create, start) are stubbed: this
test pins only the endpoint's own code path.
"""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

os.environ.setdefault("AUTH_ENABLED", "false")
os.environ.setdefault("DB_REQUIRE_ALEMBIC_HEAD", "false")
os.environ.setdefault("ALLOW_SQLITE_AUTOCREATE", "true")

from fastapi.testclient import TestClient  # noqa: E402

from app.api import training as training_api  # noqa: E402
from app.config import settings  # noqa: E402
from app.main import app  # noqa: E402


def test_run_name_is_local_time():
    local = datetime(2026, 11, 30, 7, 5, tzinfo=timezone(timedelta(hours=-5)))
    assert training_api._retrain_from_feedback_run_name(local) == "Retrain from Feedback - 2026-11-30 07:05"


def test_endpoint_names_the_run_and_returns_200():
    prev_auth = settings.AUTH_ENABLED
    settings.AUTH_ENABLED = False
    captured: dict = {}

    async def _create(db, project_id, name, base_model, config, description="", training_mode=None):
        captured["name"] = name
        return SimpleNamespace(id=4242, status="pending", config=dict(config))

    try:
        with TestClient(app) as client:
            resp = client.post("/api/projects", json={"name": f"retrain-{uuid.uuid4().hex[:8]}"})
            assert resp.status_code == 201, resp.text
            pid = int(resp.json()["id"])
            with patch.object(training_api, "compose_alignment_training_dataset", return_value={"effective_train_path": "/x/train.jsonl", "playground_rows": 3}), \
                    patch.object(training_api, "filter_preference_dataset_by_quality", return_value={"target_path": "/x/filtered.jsonl", "keep_count": 3}), \
                    patch.object(training_api, "resolve_alignment_recipe", return_value={"resolved_config": {}, "recipe": {"training_mode": "dpo"}}), \
                    patch.object(training_api, "create_experiment", side_effect=_create), \
                    patch.object(training_api, "start_training", new=AsyncMock(return_value=None)):
                resp = client.post(f"/api/projects/{pid}/training/alignment/retrain-from-feedback", json={})
    finally:
        settings.AUTH_ENABLED = prev_auth
    assert resp.status_code == 200, resp.text
    assert resp.json()["experiment_id"] == 4242
    assert re.fullmatch(r"Retrain from Feedback - \d{4}-\d{2}-\d{2} \d{2}:\d{2}", captured["name"])


def test_audit_record_is_saved_on_the_experiment_config():
    """App fixes slice 4C: the audit trail was assigned to ``experiment.metadata_`` — a column Experiment does
    not have — so it was silently dropped. It is now stored in ``config["_audit"]`` and survives a reload."""
    prev_auth = settings.AUTH_ENABLED
    settings.AUTH_ENABLED = False
    composed = {"effective_train_path": "/x/train.jsonl", "playground_rows": 7}
    try:
        project_dir = settings.DATA_DIR / "projects"
        with TestClient(app) as client:
            resp = client.post("/api/projects", json={"name": f"retrain-audit-{uuid.uuid4().hex[:8]}"})
            assert resp.status_code == 201, resp.text
            pid = int(resp.json()["id"])
            composed["effective_train_path"] = str(project_dir / str(pid) / "alignment" / "train.jsonl")
            with patch.object(training_api, "compose_alignment_training_dataset", return_value=composed), \
                    patch.object(training_api, "filter_preference_dataset_by_quality", return_value={"target_path": "/x/filtered.jsonl", "keep_count": 5}), \
                    patch.object(training_api, "resolve_alignment_recipe", return_value={"resolved_config": {"num_epochs": 1}, "recipe": {"training_mode": "dpo"}}), \
                    patch.object(training_api, "start_training", new=AsyncMock(return_value=None)):
                resp = client.post(
                    f"/api/projects/{pid}/training/alignment/retrain-from-feedback",
                    json={"quality_threshold": 4.0, "recipe_id": "recipe.alignment.dpo.fast"},
                )
            assert resp.status_code == 200, resp.text
            exp_id = int(resp.json()["experiment_id"])
            got = client.get(f"/api/projects/{pid}/training/experiments")
            assert got.status_code == 200, got.text
            (row,) = [e for e in got.json() if int(e["id"]) == exp_id]
            config = row.get("config") or {}
            audit = config.get("_audit")
            assert row["training_mode"] == "dpo"
            # The validated config: num_epochs coerced, TrainingConfig defaults filled, train_file kept.
            assert config["num_epochs"] == 1 and "chat_template" in config
            assert config["train_file"] == "/x/filtered.jsonl"
    finally:
        settings.AUTH_ENABLED = prev_auth
    assert audit is not None, "audit record persisted"
    assert audit["source"] == "retrain_from_feedback"
    assert (audit["playground_rows"], audit["rows_after_filter"], audit["quality_threshold"]) == (7, 5, 4.0)
    assert audit["recipe_id"] == "recipe.alignment.dpo.fast"
    assert audit["composition_report"] == {**composed, "effective_train_path": "alignment/train.jsonl"}, \
        "paths relative to the project folder"
