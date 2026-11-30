"""The model card (``model/README.md``) of a Hugging Face / Docker export that no specialised card covers
(span taggers: ``span_model_package_service``; passage readers: ``reader_model_package_service``).

Generic for any task: front matter (base model, library, pipeline tag, tags), an education-only /
no-expert-advice warning near the top, the base model and task, the held-out evaluation against the base
model when one is recorded (split, rows, metric, both scores, the change and its 95% interval, the
verdict -- copied from the eval summary, never re-derived), the prompt format and decoding the package
serves with, limitations, and a link back to BrewSLM. A run with no recorded comparison says so and makes
no score claim."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

BREWSLM_URL = "https://brewslm.com"
CARD_FILE = "README.md"

_VERDICT_TEXT = {
    "better": "better than the base model (the 95% interval of the change is above zero)",
    "worse": "worse than the base model (the 95% interval of the change is below zero)",
    "within_noise": "within noise of the base model (the 95% interval of the change includes zero)",
    "too_few_rows": "too few paired rows to decide",
}


def _is_hub_id(name: str | None) -> bool:
    if not name:
        return False
    return not (name.startswith(("/", ".", "~")) or "\\" in name) and name.count("/") <= 1


def _num(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) < 1000 else f"{value:.0f}"


def _signed(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return ("+" if value >= 0 else "") + f"{value:.3f}"


def pipeline_tag_for(model_dir: Path | None, task_type: str | None) -> str:
    """``text-classification`` for a sequence-classification head (its saved config says so), else
    ``text-generation``."""
    if model_dir is not None:
        try:
            config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            archs = config.get("architectures") if isinstance(config, dict) else None
            if isinstance(archs, list) and any("ForSequenceClassification" in str(a) for a in archs):
                return "text-classification"
        except (OSError, ValueError):
            pass
    return "text-generation"


def evaluation_from_summary(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """The card's evaluation block from ``eval_summary_service.build_eval_summary``: ``{split, rows,
    metric, base, tuned, delta, ci_low, ci_high, verdict, better, worse, same, eval_result_id}``; None
    when the summary carries no base-vs-fine-tuned headline."""
    if not isinstance(summary, dict):
        return None
    headline = summary.get("headline")
    if not isinstance(headline, dict) or headline.get("metric_id") is None:
        return None
    evidence = summary.get("evidence") if isinstance(summary.get("evidence"), dict) else {}
    return {
        "split": summary.get("dataset_name") or "test",
        "rows": evidence.get("n") if evidence.get("n") is not None else summary.get("evaluated_samples"),
        # True only when the count is the paired evidence's n; evaluated_samples is rows scored, not paired.
        "rows_paired": evidence.get("n") is not None,
        "metric": str(headline.get("metric_id")),
        "base": headline.get("baseline_value"),
        "tuned": headline.get("trained_value"),
        "delta": headline.get("absolute_delta"),
        "ci_low": evidence.get("ci_low"),
        "ci_high": evidence.get("ci_high"),
        "verdict": evidence.get("verdict"),
        "better": evidence.get("better"),
        "worse": evidence.get("worse"),
        "same": evidence.get("same"),
        "eval_result_id": summary.get("eval_result_id"),
        "judge": (summary.get("judge") or {}).get("model") if isinstance(summary.get("judge"), dict) else None,
    }


def build_generic_model_card(
    *,
    base_model: str | None,
    task: str | None,
    pipeline_tag: str = "text-generation",
    project_name: str | None = None,
    experiment_id: int | None = None,
    training_mode: str | None = None,
    merged_adapter: bool = False,
    evaluation: dict[str, Any] | None = None,
    chat_template: bool = True,
    greedy_decoding: bool = True,
    seed_selection: str | None = None,
    platform_version: str | None = None,
) -> str:
    """Markdown card with HF front matter. ``evaluation``: ``evaluation_from_summary``'s block or None."""
    lines: list[str] = ["---", "library_name: transformers", f"pipeline_tag: {pipeline_tag}"]
    if _is_hub_id(base_model):
        lines.append(f"base_model: {base_model}")
    lines += ["tags:", "- brewslm", "- fine-tuned", "---", ""]

    title = f"{project_name} (run #{experiment_id})" if project_name and experiment_id is not None else (
        project_name or (f"Fine-tuned model (run #{experiment_id})" if experiment_id is not None else "Fine-tuned model")
    )
    lines += [f"# {title}", ""]
    lines += [
        "> **For education and demonstration only.** Nothing this model outputs is professional or expert "
        "advice of any kind, and no subject-matter expert reviewed its answers. It can be "
        "wrong while sounding sure; check every output before you rely on it.",
        "",
    ]
    lines.append(
        "A small language model fine-tuned"
        + (f" from `{base_model}`" if base_model else "")
        + f" with [BrewSLM]({BREWSLM_URL})."
    )
    lines.append("")

    lines += ["## Model", ""]
    if base_model:
        lines.append(f"- **Base model:** `{base_model}`")
    if task:
        lines.append(f"- **Task:** {task}")
    if training_mode:
        lines.append(
            f"- **Training:** {training_mode}" + (" (LoRA adapter merged into the base weights)" if merged_adapter else "")
        )
    if seed_selection:
        lines.append(f"- **Seed selection:** {seed_selection}")
    lines.append("")

    lines += ["## Evaluation", ""]
    if evaluation and evaluation.get("metric"):
        rows = evaluation.get("rows")
        lines.append(
            f"Held-out **{evaluation.get('split') or 'test'}** split"
            + (
                f", {rows} {'paired rows' if evaluation.get('rows_paired', True) else 'rows evaluated'}"
                if rows is not None else ""
            )
            + ", this model against its base model on the same rows"
            + (f" (answers judged by {evaluation['judge']})" if evaluation.get("judge") else "")
            + "."
        )
        lines.append("")
        lines.append("| Metric | Base model | This model | Change | 95% interval |")
        lines.append("|---|---|---|---|---|")
        interval = (
            f"{_signed(evaluation.get('ci_low'))} to {_signed(evaluation.get('ci_high'))}"
            if evaluation.get("ci_low") is not None and evaluation.get("ci_high") is not None else "not computed"
        )
        lines.append(
            f"| {evaluation['metric']} | {_num(evaluation.get('base'))} | {_num(evaluation.get('tuned'))} | "
            f"{_signed(evaluation.get('delta'))} | {interval} |"
        )
        lines.append("")
        verdict = _VERDICT_TEXT.get(str(evaluation.get("verdict") or ""))
        if verdict:
            counts = ""
            if evaluation.get("better") is not None and evaluation.get("worse") is not None:
                counts = f" Rows better / worse / same: {evaluation.get('better')} / {evaluation.get('worse')} / {evaluation.get('same', 0)}."
            lines.append(f"**Verdict:** {verdict}.{counts}")
        else:
            lines.append("**Verdict:** no paired row evidence was recorded, so the change above is not a verdict.")
    else:
        lines.append(
            "No held-out comparison against the base model is recorded for this run, so this card makes no "
            "score claim."
        )
    lines.append("")

    lines += ["## How it was evaluated and how to use it", ""]
    lines.append(
        "- **Prompt format:** "
        + (
            "each request goes through the tokenizer's chat template (`apply_chat_template`, "
            "`add_generation_prompt=True`), as in evaluation."
            if chat_template else
            "prompts are sent as written, with no chat template, as in evaluation."
        )
    )
    lines.append(
        "- **Decoding:** "
        + (
            "greedy (`do_sample=False`, `repetition_penalty=1.0`), as evaluated; `generation_config.json` is set to it."
            if greedy_decoding else "the base model's `generation_config.json`."
        )
    )
    lines.append("")
    lines.append("```python")
    lines.append("from transformers import AutoModelForCausalLM, AutoTokenizer" if pipeline_tag == "text-generation"
                 else "from transformers import AutoModelForSequenceClassification, AutoTokenizer")
    lines.append("")
    lines.append('repo = "<this repo>"')
    lines.append("tok = AutoTokenizer.from_pretrained(repo)")
    if pipeline_tag == "text-generation":
        lines.append("model = AutoModelForCausalLM.from_pretrained(repo)")
        if chat_template:
            lines.append('messages = [{"role": "user", "content": "Your question here"}]')
            lines.append("inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors=\"pt\")")
        else:
            lines.append('inputs = tok("Your prompt here", return_tensors="pt")')
        lines.append("out = model.generate(**inputs, max_new_tokens=256, do_sample=False, repetition_penalty=1.0)")
        lines.append('print(tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))')
    else:
        lines.append("model = AutoModelForSequenceClassification.from_pretrained(repo)")
        lines.append('logits = model(**tok("Your text here", return_tensors="pt")).logits')
        lines.append("print(model.config.id2label[int(logits.argmax(-1))])")
    lines.append("```")
    lines.append("")
    lines.append("The export folder's `serve.py` serves the model the same way (`python serve.py`).")
    lines.append("")

    lines += ["## Limitations", ""]
    lines += [
        "- A small model: it can make up facts, miss context, and answer confidently when wrong.",
        "- The scores above come from one held-out split of the project's own data; other inputs may score "
        "differently.",
        "- No safety, bias or robustness review beyond that evaluation was done.",
        "",
    ]

    lines += ["## Provenance", ""]
    bits = []
    if experiment_id is not None:
        bits.append(f"run #{experiment_id}")
    if platform_version:
        bits.append(f"BrewSLM {platform_version}")
    lines.append(
        "Exported by BrewSLM" + (f" ({', '.join(bits)})" if bits else "")
        + ". Data sources, licences and every packaging step are in `brewslm/RELEASE_NOTES.md` and "
        "`brewslm/manifest.json` when published to the Hub (the export folder's `RELEASE_NOTES.md` and "
        "`manifest.json` otherwise)."
    )
    lines.append("")
    lines.append(f"Built with [BrewSLM]({BREWSLM_URL}).")
    lines.append("")
    return "\n".join(lines)


def _task_label(project_id: int, experiment: Any) -> str | None:
    try:
        from app.services.eval_task_handler_service import read_task_profile_from_manifest

        profile = read_task_profile_from_manifest(project_id)
    except Exception:  # noqa: BLE001
        profile = None
    if profile:
        return profile.replace("_", " ")
    cfg = experiment.config if isinstance(getattr(experiment, "config", None), dict) else {}
    task_type = str(cfg.get("task_type") or "").strip()
    return task_type.replace("_", " ") if task_type else None


async def package_generic_model_card(
    db: AsyncSession,
    *,
    project_id: int,
    experiment: Any,
    model_dir: Path,
    project_name: str | None = None,
    merged: bool = False,
    chat_template: bool = True,
    greedy_decoding: bool = True,
    seed_selection: dict[str, Any] | None = None,
    platform_version: str | None = None,
) -> dict[str, Any]:
    """Write ``model_dir/README.md`` and return the manifest ``model_card`` block ``{kind, model_card,
    evaluated, split, metric, verdict, rows, eval_result_id}``. A failing eval-summary read leaves the card
    without a score claim (never fails the export)."""
    evaluation: dict[str, Any] | None = None
    try:
        from app.services.eval_summary_service import build_eval_summary

        summary = await build_eval_summary(db, project_id, int(experiment.id))
        if summary.get("experiment_id") == experiment.id:
            evaluation = evaluation_from_summary(summary)
    except Exception:  # noqa: BLE001 - a summary problem never fails an export
        evaluation = None
    cfg = experiment.config if isinstance(getattr(experiment, "config", None), dict) else {}
    mode = getattr(getattr(experiment, "training_mode", None), "value", None) or getattr(experiment, "training_mode", None)
    card = build_generic_model_card(
        base_model=getattr(experiment, "base_model", None),
        task=_task_label(project_id, experiment),
        pipeline_tag=pipeline_tag_for(model_dir, cfg.get("task_type")),
        project_name=project_name,
        experiment_id=getattr(experiment, "id", None),
        training_mode=str(mode) if mode else None,
        merged_adapter=merged,
        evaluation=evaluation,
        chat_template=chat_template,
        greedy_decoding=greedy_decoding,
        seed_selection=(seed_selection or {}).get("text") if isinstance(seed_selection, dict) else None,
        platform_version=platform_version,
    )
    (model_dir / CARD_FILE).write_text(card, encoding="utf-8")
    return {
        "kind": "generic",
        "model_card": CARD_FILE,
        "evaluated": evaluation is not None,
        "split": (evaluation or {}).get("split"),
        "metric": (evaluation or {}).get("metric"),
        "verdict": (evaluation or {}).get("verdict"),
        "rows": (evaluation or {}).get("rows"),
        "eval_result_id": (evaluation or {}).get("eval_result_id"),
    }
