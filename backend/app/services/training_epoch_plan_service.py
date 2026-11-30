"""The epoch / step plan a running trainer reports (phase 7i).

``auto_epochs`` (``training_epoch_policy``) and a step cap can make the trainer run a different number of
epochs than the run's form value (``config.num_epochs``): 108 rows at batch 4 run 8 epochs / 216 steps
while the form said 3, and the Train page showed "8.00 / 3". ``scripts/train.py`` emits
``SLM_EVENT {"event": "epoch_plan", "num_epochs": 8, "total_steps": 216}`` at train begin; the worker
publishes it to the Train page's websocket (``{"type": "epoch_plan", "payload": ...}``) and saves it on the
run (``Experiment.total_epochs`` / ``total_steps``, which the end-of-run report also writes), so a page
opened mid-run reads the same total.

The event also carries the batch settings the trainer runs with (``batch_size``,
``gradient_accumulation_steps``, ``gradient_checkpointing``): auto epochs forces accumulation to 1 and
``gradient_checkpointing: "auto"`` resolves at load, so the form's values can be stale. They are saved as
``config._runtime.trainer_plan`` (the end-of-run report's ``trainer_plan`` writes the same block) and the
Train page's "Why this plan" prefers them over the form values.
"""

from __future__ import annotations

import math
from typing import Any


def epoch_plan_from_event(event: dict[str, Any] | None) -> dict[str, Any]:
    """The usable part of an ``epoch_plan`` event: positive ``num_epochs`` / ``total_steps`` only."""
    if not isinstance(event, dict):
        return {}
    plan: dict[str, Any] = {}
    epochs = event.get("num_epochs")
    if isinstance(epochs, (int, float)) and not isinstance(epochs, bool) and math.isfinite(epochs) and epochs > 0:
        plan["num_epochs"] = int(epochs) if float(epochs).is_integer() else round(float(epochs), 4)
    steps = event.get("total_steps")
    if isinstance(steps, (int, float)) and not isinstance(steps, bool) and math.isfinite(steps) and steps > 0:
        plan["total_steps"] = int(steps)
    plan.update(trainer_settings_from(event))
    return plan


def trainer_settings_from(raw: dict[str, Any] | None) -> dict[str, Any]:
    """``batch_size`` / ``gradient_accumulation_steps`` (positive ints) and ``gradient_checkpointing`` (bool)
    from an ``epoch_plan`` event or a report's ``trainer_plan``; anything else is dropped."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in ("batch_size", "gradient_accumulation_steps"):
        value = raw.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            out[key] = value
    if isinstance(raw.get("gradient_checkpointing"), bool):
        out["gradient_checkpointing"] = raw["gradient_checkpointing"]
    return out


def epoch_total(value: Any) -> int | None:
    """The run's epoch total as stored and shown: the plan rounded UP to a whole epoch (one rule for the live
    plan, the end-of-run report and the Train page), so a step-capped 2.5-epoch plan reads "2.50 / 3", never
    "2.50 / 2". ``None`` for anything that is not a positive finite number."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        return None
    return int(math.ceil(number))


def epoch_plan_log_line(plan: dict[str, Any]) -> str:
    """``[event] training plan: 8 epochs, 216 optimizer steps`` for the Runner output."""
    parts = []
    if plan.get("num_epochs") is not None:
        epochs = plan["num_epochs"]
        parts.append(f"{epochs} epoch{'' if epochs == 1 else 's'}")
    if plan.get("total_steps") is not None:
        parts.append(f"{plan['total_steps']} optimizer steps")
    if plan.get("batch_size") is not None:
        accum = plan.get("gradient_accumulation_steps")
        parts.append(f"batch {plan['batch_size']}" + (f" x {accum} accumulation" if accum else ""))
    if isinstance(plan.get("gradient_checkpointing"), bool):
        parts.append(f"grad checkpointing {'on' if plan['gradient_checkpointing'] else 'off'}")
    return f"[event] training plan: {', '.join(parts)}" if parts else ""


async def record_epoch_plan(experiment_id: int, plan: dict[str, Any]) -> None:
    """Save the plan on the run (``total_epochs`` via ``epoch_total``, ``total_steps``, ``_runtime.trainer_plan``). Best effort: never disturbs the run."""
    if not plan:
        return
    try:
        from sqlalchemy import select

        from app.database import async_session_factory
        from app.models.experiment import Experiment

        async with async_session_factory() as db:
            exp = (await db.execute(select(Experiment).where(Experiment.id == int(experiment_id)))).scalar_one_or_none()
            if exp is None:
                return
            total = epoch_total(plan.get("num_epochs"))
            if total is not None:
                exp.total_epochs = total
            if plan.get("total_steps") is not None:
                exp.total_steps = int(plan["total_steps"])
            settings_used = trainer_settings_from(plan)
            if settings_used:
                config = dict(exp.config or {})
                runtime = dict(config.get("_runtime") or {})
                runtime["trainer_plan"] = settings_used
                config["_runtime"] = runtime
                exp.config = config
            await db.commit()
    except Exception as exc:  # noqa: BLE001 - a display hint never disturbs the run
        print(f"[epoch_plan] could not record the plan for experiment {experiment_id}: {exc}", flush=True)
