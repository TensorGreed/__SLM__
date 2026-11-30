"""App fixes slice 3 (C / G / K): training preflight polish.

- C: paged_adamw_8bit without bitsandbytes is a quiet note (the trainer falls back to adamw_torch), not a warning.
- G: a simulated run gets no bf16 / flash-attention fallback warnings (it never loads a model).
- K: a missing prepared split is named relative to the project (no absolute DATA_DIR path).
"""

from __future__ import annotations

from unittest.mock import patch

from app.config import settings
from app.services import training_preflight_service as svc

_DEPS = {
    "torch": True, "transformers": True, "datasets": True, "accelerate": True,
    "trl": True, "peft": True, "bitsandbytes": False,
}
_PROJECT_ID = 987654  # no prepared split under DATA_DIR


def _run(config: dict) -> dict:
    with patch.object(svc, "_dependency_status_snapshot", return_value=dict(_DEPS)), \
            patch("torch.cuda.is_available", return_value=False):
        return svc.run_training_preflight(
            project_id=_PROJECT_ID,
            config={"base_model": "HuggingFaceTB/SmolLM2-135M-Instruct", **config},
        )


def test_missing_bitsandbytes_is_a_note_not_a_warning():
    out = _run({"optimizer": "paged_adamw_8bit", "training_runtime_id": "builtin.external_celery"})
    assert not any("bitsandbytes" in w for w in out["warnings"])
    assert any("bitsandbytes" in n and "adamw_torch" in n for n in out["notes"])


def test_simulated_run_has_no_precision_or_attention_warnings():
    out = _run({"bf16": True, "flash_attention": True, "training_runtime_id": "builtin.simulate"})
    assert not any("bf16 requested" in w for w in out["warnings"])
    assert not any("flash_attention requested" in w for w in out["warnings"])
    # A real runtime still says so.
    real = _run({"bf16": True, "flash_attention": True, "training_runtime_id": "builtin.external_celery"})
    assert any("bf16 requested" in w for w in real["warnings"])
    assert any("flash_attention requested" in w for w in real["warnings"])


def test_missing_split_names_no_absolute_path():
    data_dir = str(settings.DATA_DIR)
    for runtime in ("builtin.external_celery", "builtin.simulate"):
        out = _run({"training_runtime_id": runtime})
        texts = out["errors"] + out["warnings"] + out["hints"] + out["notes"]
        assert any("prepared/train.jsonl" in t for t in texts), texts
        assert not any(data_dir in t for t in texts), texts
    blocking = _run({"training_runtime_id": "builtin.external_celery"})
    assert blocking["ok"] is False
    assert any("No prepared training data yet" in e for e in blocking["errors"])
