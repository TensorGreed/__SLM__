"""App fixes slice 3 (S11-e): the training manifest says which prompt format the trainer used.

The config's ``chat_template`` preset (``llama3`` by default) stays in ``resolved_config`` (a rerun reads it); the
new ``chat_template`` block says "tokenizer" when the trainer wrapped rows with the tokenizer's own template.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from app.models.training_manifest import TrainingManifest
from app.services.training_manifest_service import effective_chat_template, serialize_training_manifest


def test_config_default_is_the_tokenizer_template_for_causal_lm():
    assert effective_chat_template({"chat_template": "llama3"}) == {"used": "tokenizer", "preset": "llama3", "source": "config"}


def test_switch_off_or_non_causal_keeps_the_preset():
    assert effective_chat_template({"chat_template": "chatml", "use_tokenizer_chat_template": False})["used"] == "chatml"
    assert effective_chat_template({"chat_template": "llama3", "task_type": "seq2seq"})["used"] == "llama3"


def test_training_report_wins(tmp_path):
    (tmp_path / "training_report.json").write_text(
        json.dumps({"runtime_environment": {"chat_template_rewrap": "raw_prompt"}}), encoding="utf-8"
    )
    assert effective_chat_template({"chat_template": "llama3"}, str(tmp_path)) == {
        "used": "raw_prompt", "preset": "llama3", "source": "training_report",
    }
    (tmp_path / "training_report.json").write_text(
        json.dumps({"runtime_environment": {"chat_template_rewrap": "tokenizer_chat_template"}}), encoding="utf-8"
    )
    assert effective_chat_template({"chat_template": "llama3"}, str(tmp_path))["used"] == "tokenizer"


def test_serialized_manifest_carries_the_block_and_keeps_resolved_config(tmp_path):
    row = TrainingManifest(
        id=1, experiment_id=2, project_id=3, schema_version=1, captured_at=datetime.now(timezone.utc),
        resolved_config={"chat_template": "llama3"}, artifact_ids={"output_dir": str(tmp_path)},
        dataset_snapshot_ids=[], warm_start={}, capture_warnings=[], data_provenance={},
    )
    out = serialize_training_manifest(row)
    assert out["chat_template"]["used"] == "tokenizer"
    assert out["resolved_config"]["chat_template"] == "llama3"
