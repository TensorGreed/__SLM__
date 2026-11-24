"""The quick real run on CPU (phase 7l): a short real LoRA run + the automatic lift check, no GPU.

The Train page's "Quick real run (CPU)" card (shown only when the server has no CUDA) creates a run with
the ``quick_cpu`` preset (``run_preset: "quick_cpu"``, ``max_steps: 60``, LoRA, ``adamw_torch``,
``training_runtime_id: builtin.local_process`` -- no Redis / Celery -- and
``auto_lift_max_new_tokens: "auto"``, a lift-check budget sized from the test split's answers). This
module holds what the server says about such a run before it exists (``quick_cpu_plan``: CUDA, the
base model's size, the rows the lift check scores, an honest time range) and the size guard the
preflight applies to a ``quick_cpu`` run (``quick_cpu_guard``). Nothing here changes a run without
the preset: it is opt-in, and generic (any small base model, any dataset).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from app.config import settings

QUICK_CPU_PRESET_ID = "quick_cpu"
QUICK_CPU_MAX_STEPS = 60
# Above this many parameters a CPU run of the preset stops being "quick": refused.
QUICK_CPU_MAX_PARAMS_B = 0.5

# Time model (seconds), fitted to a measured run on 2026-11-24 (an ARM workstation, CPU only, 8 threads at
# nice 19; SmolLM2-135M-Instruct, the support-faq sample on a fresh DATA_DIR, 21 test rows, 80 new tokens, no
# judge model): project -> verdict 185 s = training 90 s (trainer 82 s for 60 LoRA steps, ~1.4 s a step) + the
# lift check 93 s (base + fine-tuned, 21 rows each). Fixed costs (process start, model loads, Job polling)
# ~20 s; generation ~6 s per row pair at 128 new tokens. Scaled linearly by parameter count (vs 135M) and
# token budget (vs 128). The range shown is that figure x LAPTOP_RANGE: a laptop is usually slower than the
# measured box, never assumed faster. A heuristic, labelled "estimate" in the UI.
_REF_PARAMS_B = 0.135
_STARTUP_S = 20.0
_STEP_S = 1.4
_BASE_ROW_S_PER_128 = 3.5
_TUNED_ROW_S_PER_128 = 2.5
LAPTOP_RANGE = (1.0, 3.0)

_SIZE_IN_NAME = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*([bm])(?![a-z])", re.IGNORECASE)


def params_from_model_name(model_id: str) -> float | None:
    """Billions of parameters read from a model id ("SmolLM2-135M" -> 0.135, "Qwen2.5-1.5B" -> 1.5), or
    None. The largest size token wins ("...-8x7B" reads 7, a lower bound)."""
    sizes: list[float] = []
    for number, unit in _SIZE_IN_NAME.findall(str(model_id or "").rsplit("/", 1)[-1]):
        try:
            value = float(number)
        except ValueError:
            continue
        sizes.append(value if unit.lower() == "b" else value / 1000.0)
    return max(sizes) if sizes else None


def base_model_params_b(base_model: str | None) -> tuple[float | None, str]:
    """(billions of parameters, source) for ``base_model``: the model's own config when it is on disk
    (``introspect_hf_model`` without network), else the size in its name; (None, "unknown")."""
    model_id = str(base_model or "").strip()
    if not model_id:
        return None, "unknown"
    try:
        from app.services.model_introspection_service import introspect_hf_model

        info = introspect_hf_model(model_id=model_id, allow_network=False)
        value = info.get("params_estimate_b")
        if isinstance(value, (int, float)) and value > 0:
            return float(value), "config"
    except Exception:  # noqa: BLE001 - fall back to the name
        pass
    from_name = params_from_model_name(model_id)
    if from_name is not None:
        return from_name, "name"
    return None, "unknown"


def is_quick_cpu_run(config: dict[str, Any] | None) -> bool:
    return isinstance(config, dict) and str(config.get("run_preset") or "") == QUICK_CPU_PRESET_ID


def quick_cpu_guard(config: dict[str, Any] | None, base_model: str | None) -> tuple[list[str], list[str]]:
    """(errors, warnings) for a ``quick_cpu`` run; ([], []) for any other run."""
    if not is_quick_cpu_run(config):
        return [], []
    params_b, source = base_model_params_b(base_model)
    if params_b is None:
        return [], [
            f"Quick CPU run: the size of {base_model} is unknown, so the time estimate does not apply. The preset is "
            f"meant for models of about {int(QUICK_CPU_MAX_PARAMS_B * 1000)}M parameters or fewer."
        ]
    if params_b > QUICK_CPU_MAX_PARAMS_B:
        return [
            f"Quick CPU run: {base_model} has about {_size_text(params_b)} parameters (from its {source}); the quick "
            f"run is for models of about {int(QUICK_CPU_MAX_PARAMS_B * 1000)}M or fewer, which train and score in "
            "minutes on a CPU. Pick a smaller base model (e.g. HuggingFaceTB/SmolLM2-135M-Instruct), or train this "
            "one on a GPU."
        ], []
    return [], []


def _size_text(params_b: float) -> str:
    return f"{params_b:.1f}B" if params_b >= 1 else f"{int(round(params_b * 1000))}M"


def _cuda_state() -> tuple[bool, bool]:
    """(torch installed, CUDA available) -- the same probe the training preflight uses."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False, False
    try:
        return True, bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return True, False


def estimate_minutes(*, params_b: float | None, scored_rows: int, max_new_tokens: int) -> dict[str, Any]:
    """{"low", "high"} whole minutes on a typical laptop (an estimate; see the time model above)."""
    scale = max(1.0, (params_b or _REF_PARAMS_B) / _REF_PARAMS_B)
    token_scale = max(0.25, max_new_tokens / 128.0)
    box_seconds = (
        _STARTUP_S
        + QUICK_CPU_MAX_STEPS * _STEP_S * scale
        + scored_rows * token_scale * (_BASE_ROW_S_PER_128 + _TUNED_ROW_S_PER_128) * scale
    )
    low = max(1, math.floor(box_seconds * LAPTOP_RANGE[0] / 60.0))
    high = max(low + 1, math.ceil(box_seconds * LAPTOP_RANGE[1] / 60.0))
    return {"low": low, "high": high, "basis": "estimate"}


def quick_cpu_plan(project_id: int, base_model: str | None, project: Any = None) -> dict[str, Any]:
    """What the quick CPU card shows before the run exists (``project``: its row, for the lift row cap)."""
    from app.services.evaluation_service import _count_eval_rows
    from app.services.post_training_eval_service import (
        AUTO_TOKEN_BUDGET_CAP,
        longest_test_answer_chars,
        lift_max_samples,
        suggest_lift_max_new_tokens,
    )
    from app.services.training_local_runtime import active_local_run_ids
    from app.services.training_runtime_service import resolve_default_training_runtime_id

    torch_ok, cuda = _cuda_state()
    params_b, params_source = base_model_params_b(base_model)
    test_path = Path(settings.DATA_DIR) / "projects" / str(project_id) / "prepared" / "test.jsonl"
    test_rows = _count_eval_rows(test_path) if test_path.exists() else None
    chars = longest_test_answer_chars(project_id)
    max_new_tokens = suggest_lift_max_new_tokens(chars) if chars is not None else AUTO_TOKEN_BUDGET_CAP
    scored_rows = min(test_rows or 0, lift_max_samples(project))
    too_large = params_b is not None and params_b > QUICK_CPU_MAX_PARAMS_B
    return {
        "preset_id": QUICK_CPU_PRESET_ID,
        "torch_available": torch_ok,
        "cuda_available": cuda,
        "base_model": base_model,
        "params_b": params_b,
        "params_source": params_source,
        "max_params_b": QUICK_CPU_MAX_PARAMS_B,
        "too_large": too_large,
        "max_steps": QUICK_CPU_MAX_STEPS,
        "test_rows": test_rows,
        "scored_rows": scored_rows,
        "max_new_tokens": max_new_tokens,
        "estimate_minutes": estimate_minutes(params_b=params_b, scored_rows=scored_rows, max_new_tokens=max_new_tokens),
        "default_runtime_id": resolve_default_training_runtime_id(),
        "local_run_in_progress": active_local_run_ids(),
    }


__all__ = [
    "QUICK_CPU_MAX_PARAMS_B",
    "QUICK_CPU_MAX_STEPS",
    "QUICK_CPU_PRESET_ID",
    "base_model_params_b",
    "estimate_minutes",
    "is_quick_cpu_run",
    "params_from_model_name",
    "quick_cpu_guard",
    "quick_cpu_plan",
]
