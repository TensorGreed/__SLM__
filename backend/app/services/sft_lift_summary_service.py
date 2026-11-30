"""Did SFT help? — baseline vs trained eval lift summary (Theme 8 Epic 4).

Pulls the project's latest baseline experiment (`config.is_baseline == True`,
created by the Quickstart baseline tile in Theme 8 Epic 1) and the most
recent non-baseline completed experiment, looks at their most recent
EvalResult rows, and computes:

  - per-metric absolute + relative lift (intersection of metric keys)
  - gate status against the project's resolved eval pack, bucketed as
    cleared / still_failing / regressed / always_passed

No LLM calls — this is purely a comparison view on data the
existing eval plumbing already wrote. Mounts in the frontend on the
Eval tab below FailureClustersPanel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.experiment import (
    EvalResult,
    Experiment,
    ExperimentStatus,
)
from app.models.project import Project
from app.services.evaluation_pack_service import (
    DEFAULT_EVALUATION_PACK_ID,
    get_evaluation_pack,
)


# Metric ids we'll surface as headline lift bars when present in both
# baseline + trained metric dicts. The first match in this list anchors
# the "the model went from X to Y" headline (used by the UI summary
# line). Everything else still renders, just below the anchor.
_PREFERRED_HEADLINE_METRICS: tuple[str, ...] = (
    # code-remediation: the share of patches that apply, still parse, resolve the
    # finding and cite only the passages they were given (exists only for that mode).
    "remediation_pass_rate",
    # code-remediation, opt-in (``score_code_examples``): held-out task->code rows whose code parses,
    # passes the code checks, cites only given passages and the judge calls correct. Only heads the
    # lift when the split has no remediation rows (remediation_pass_rate is absent then).
    "code_example_pass_rate",
    # structured-plan: the share of plans that are valid JSON, validate against the schema, match
    # every configured pointer and (when a rubric runs) pass it (exists only for that mode).
    "structured_plan_pass_rate",
    # tool-calling: the share of calls that select the right tool, are valid against the tool catalog
    # (when there is one) and match the expected arguments (exists only for that profile).
    "tool_call_pass_rate",
    # multi_option: rows passing the project's row_pass rule (top / any / all options pass the option
    # verifier); verifier-error rows are excluded (exists only for that mode).
    "multi_option_pass_rate",
    # opt-in SQL execution match: rows whose query returns the answer-key query's result on every
    # configured database (answer-key query errors are excluded; exists only when enabled).
    "exec_match_rate",
    # "Is the answer right" (LLM judge, long-answer tasks) outranks token
    # overlap when both evals have it — see answer_judge_service.
    "judge_correct",
    "f1",
    "exact_match",
    "accuracy",
    "macro_f1",
    "precision",
    "recall",
    "groundedness",
    "tool_success_rate",
    "llm_judge_pass_rate",
    "pass_rate",
    "perplexity",
)

# Metrics where a DROP is the improvement (a lower perplexity means the
# model predicts the domain's text better).
_LOWER_IS_BETTER: frozenset[str] = frozenset({
    "perplexity",
    "mean_nll",
    "bits_per_byte",
    "hallucination_rate",
    "eval_loss",
    # code-remediation: patches that make the detector report a NEW finding.
    "new_findings_rate",
    # structured / finding-set / remediation: failure rates (a drop is the improvement).
    "malformed_rate",
    "clean_chunk_fp_rate",
    "fp_total",
    "fn_total",
    "invalid_finding_count",
    "malformed_count",
    "clean_chunk_fp_count",
    # multi_option: options whose strategy is outside the project's taxonomy.
    "out_of_taxonomy_rate",
})


# Metric ids we should hide from the lift surface — they're either
# noisy artifacts or schema-mismatch sentinels that have no meaningful
# baseline-vs-trained comparison.
_HIDDEN_METRICS: frozenset[str] = frozenset({
    "schema_mismatch",
    # Scorer bookkeeping (an int stamp, not a quality metric).
    "span_set_scoring_version",
    "samples",
    "total",
    "correct",
    # Perplexity-eval bookkeeping (sizes, not quality).
    "eval_tokens",
    "eval_documents",
    # code-remediation bookkeeping (sizes, not quality).
    "code_checkable_count",
    "detector_evaluated_count",
    "detector_error_count",
    "rows_with_passages",
    "skipped_non_remediation_rows",
    "detector_blind_count",
    "code_example_count",
    "code_example_decided_count",
    "code_example_correct",
    "code_example_checkable_count",
    "code_example_not_checkable_count",
    "code_example_judged_count",
    "code_example_judge_unscored_count",
    "code_example_rows_with_passages",
    # prediction-dependent denominators (rows whose patch applied): informational, not lift;
    # ``issue_resolved_overall_rate`` (every scored row) is the lift metric.
    "issue_resolved_rate",
    "new_findings_rate",
    # multi_option bookkeeping (sizes, not quality).
    "verifier_error_rows",
    "rows_missing_verifier_payload",
    "option_verifier_failures",
    "options_scored",
    "skipped_non_multi_option_rows",
})


@dataclass
class _ExperimentEval:
    experiment: Experiment
    eval_result: EvalResult
    metrics: dict[str, float] = field(default_factory=dict)


# Built-in split names that read the same rows (``evaluation_service._dataset_types_for_name``).
_SPLIT_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("test", "gold_test"),
    ("validation", "val", "gold_dev", "dev"),
)


def _split_aliases(name: str) -> list[str]:
    """``name`` first, then the other names of the same built-in split; just ``[name]`` otherwise."""
    key = str(name or "").strip().lower()
    for group in _SPLIT_ALIAS_GROUPS:
        if key in group:
            return [name] + [alias for alias in group if alias != key]
    return [name]


async def _latest_baseline_experiment_eval(
    db: AsyncSession, project_id: int, base_model: str | None = None, dataset_name: str | None = None,
) -> _ExperimentEval | None:
    """Find the project's most recent baseline experiment + its latest
    eval result. Baselines are identified by `config.is_baseline=True`
    (set by `post_training_eval_service.find_or_create_baseline_experiment`).
    With ``base_model`` only that model's baseline qualifies — comparing a
    run against a different model's baseline isn't a lift."""
    rows = await db.execute(
        select(Experiment)
        .where(Experiment.project_id == project_id)
        .order_by(desc(Experiment.id))
    )
    candidates = list(rows.scalars().all())
    for exp in candidates:
        cfg = exp.config or {}
        if not isinstance(cfg, dict):
            continue
        if cfg.get("is_baseline") is True:
            if base_model and exp.base_model != base_model:
                continue
            er = await _latest_eval_result(db, exp.id, bar_only=True, dataset_name=dataset_name)
            if er is None:
                continue
            return _ExperimentEval(
                experiment=exp,
                eval_result=er,
                metrics=_normalize_metrics(er.metrics),
            )
    return None


async def _latest_trained_experiment_eval(
    db: AsyncSession, project_id: int, experiment_id: int | None = None, dataset_name: str | None = None,
) -> _ExperimentEval | None:
    """Find the project's most recent non-baseline experiment + its
    latest eval result. We don't require ExperimentStatus.COMPLETED
    because a long training that emitted an early eval is still
    legitimately "trained" for comparison purposes — but we DO skip
    rows that have no eval result yet."""
    query = (
        select(Experiment)
        .where(Experiment.project_id == project_id)
        .where(Experiment.status != ExperimentStatus.FAILED)
        .where(Experiment.status != ExperimentStatus.CANCELLED)
    )
    if experiment_id is not None:
        query = query.where(Experiment.id == experiment_id)
    rows = await db.execute(query.order_by(desc(Experiment.id)))
    for exp in rows.scalars().all():
        cfg = exp.config or {}
        if isinstance(cfg, dict) and cfg.get("is_baseline") is True:
            continue
        er = await _latest_eval_result(db, exp.id, dataset_name=dataset_name, own_weights_only=True)
        if er is None:
            continue
        return _ExperimentEval(
            experiment=exp,
            eval_result=er,
            metrics=_normalize_metrics(er.metrics),
        )
    return None


async def _prefer_test_split(db: AsyncSession, trained: _ExperimentEval) -> _ExperimentEval:
    """The run's newest own result on the test split when it has one: a validation eval run after it
    is not the verdict. Unchanged when the newest result already is on test or no test result exists."""
    from app.services.eval_set_service import is_test_split_name

    if is_test_split_name(trained.eval_result.dataset_name):
        return trained
    for name in ("test", "gold_test"):
        er = await _latest_eval_result(db, trained.experiment.id, dataset_name=name, own_weights_only=True)
        if er is not None:
            return _ExperimentEval(experiment=trained.experiment, eval_result=er, metrics=_normalize_metrics(er.metrics))
    return trained


async def _latest_eval_result(
    db: AsyncSession, experiment_id: int, *, bar_only: bool = False, dataset_name: str | None = None,
    own_weights_only: bool = False,
) -> EvalResult | None:
    """Newest eval result. ``bar_only`` (a baseline): the one the
    strongest-baseline rule picked (``details.baseline_bar.chosen_here``,
    exactly one at a time) when there is one — not a newer unmarked eval or
    the decoding it passed over; else the newest not passed over.

    ``own_weights_only`` (the fine-tuned side of the lift): skip results another
    model answered — an eval run with an explicit ``model_path`` that is not the
    run's base model is filed under the run with ``metrics.evaluated_model``
    (``evaluation_service._evaluated_model_record``), and its numbers are not
    the fine-tune's. The newest result the run's own weights answered is used.
    Any explicit ``model_path`` counts as another model, even one that names the
    run's own output dir (the eval cannot tell it is the same weights): score the
    run with no model path (Score this run › Fine-tuned) for its lift.

    Built-in sets only (decision D3) unless ``dataset_name`` names one set
    (e.g. ``eval_set:fresh@v1+native``): then only results on exactly it."""
    from app.services.eval_set_service import default_eval_results_clause

    query = (
        select(EvalResult)
        .where(EvalResult.experiment_id == experiment_id)
        .where(EvalResult.dataset_name == dataset_name if dataset_name else default_eval_results_clause())
        .order_by(desc(EvalResult.id))
    )
    if own_weights_only:
        # Page through newest first until one the run's own weights answered (JSON metrics: filtered here).
        offset = 0
        while True:
            page = list((await db.execute(query.offset(offset).limit(20))).scalars().all())
            if not page:
                return None
            for er in page:
                if not _answered_by_other_model(er):
                    return er
            offset += len(page)
    result = await db.execute(query.limit(20 if bar_only else 1))
    rows = list(result.scalars().all())
    if bar_only:
        # A base eval cut short by the opt-in early cutoff scored N rows only: never the base side.
        rows = [er for er in rows if not (isinstance(er.metrics, dict) and er.metrics.get("stopped_unanswered"))]
        chosen = next((er for er in rows if _baseline_bar(er).get("chosen_here") is True), None)
        if chosen is not None:
            return chosen
        rows = [er for er in rows if _baseline_bar(er).get("chosen_here") is not False]
    return rows[0] if rows else None


def _answered_by_other_model(er: EvalResult) -> bool:
    """True when ``metrics.evaluated_model`` names an explicit model path (not the run's own weights).
    A path to the run's own output dir is excluded too: only an eval with no model path counts as the run's own."""
    metrics = er.metrics if isinstance(er.metrics, dict) else {}
    model = metrics.get("evaluated_model")
    return isinstance(model, dict) and bool(str(model.get("model_path") or "").strip())


def _baseline_bar(er: EvalResult) -> dict[str, Any]:
    details = er.details if isinstance(er.details, dict) else {}
    bar = details.get("baseline_bar")
    return bar if isinstance(bar, dict) else {}


def _normalize_metrics(raw: Any) -> dict[str, float]:
    """Pull numeric metrics out of EvalResult.metrics and skip the
    schema-mismatch sentinels + hidden noise."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            continue
        if key in _HIDDEN_METRICS:
            continue
        if isinstance(value, bool):
            # JSON `false` deserializes to Python `False` which `isinstance(_, (int, float))` is True for —
            # skip explicitly so we don't render a bool as a metric.
            continue
        if isinstance(value, (int, float)):
            out[key] = float(value)
    return out


# Metric → which per-row score list (``EvalResult.details["row_scores"]``,
# written by ``run_heldout_evaluation``) it is the mean of. Other metrics
# (perplexity, macro-F1, …) aren't a mean of per-row values, so they get no
# row-level evidence.
_ROW_SCORE_FOR_METRIC: dict[str, str] = {
    "judge_correct": "judge_correct",
    "f1": "f1",
    "exact_match": "correct",
    "accuracy": "correct",
    "remediation_pass_rate": "remediation_pass",
    "code_example_pass_rate": "code_example_pass",
    "structured_plan_pass_rate": "structured_plan_pass",
    "tool_call_pass_rate": "tool_call_pass",
    "tool_call_strict_pass_rate": "tool_call_strict_pass",
    "multi_option_pass_rate": "multi_option_pass",
    "exec_match_rate": "sql_exec_pass",
}


def _row_scores_of(result: EvalResult, rekey: bool = False) -> Any:
    details = result.details if isinstance(result.details, dict) else {}
    rows = details.get("row_scores")
    if rekey:
        from app.services.eval_set_service import rekey_by_set_row

        return rekey_by_set_row(rows)
    return rows


def _paired_row_scores(
    baseline: EvalResult | None, trained: EvalResult | None, metric_id: str, rekey: bool = False,
) -> tuple[list[float], list[float]] | None:
    """Per-row scores of the base model and the fine-tuned run on the rows
    BOTH evaluated, in matching order. None when either result predates
    per-row capture or the metric isn't a per-row mean."""
    from app.services.paired_comparison_stats import pair_row_scores

    score_key = _ROW_SCORE_FOR_METRIC.get(metric_id)
    if score_key is None or baseline is None or trained is None:
        return None

    paired = pair_row_scores(_row_scores_of(baseline, rekey), _row_scores_of(trained, rekey), score_key)
    if paired is None:
        return None
    # Same keys in the same order pair positionally; otherwise by key
    # (first occurrence wins) and no shared scored row means no pairing.
    if paired["same_order"] or paired["before"]:
        return paired["before"], paired["after"]
    return None


def _paired_unscored(
    baseline: EvalResult | None, trained: EvalResult | None, metric_id: str, rekey: bool = False,
) -> int:
    """Rows both evals scored but at least one left without a score for this metric (e.g. unjudged):
    left out of the pairing. 0 when it can't be told."""
    from app.services.paired_comparison_stats import pair_row_scores

    score_key = _ROW_SCORE_FOR_METRIC.get(metric_id)
    if score_key is None or baseline is None or trained is None:
        return 0

    paired = pair_row_scores(_row_scores_of(baseline, rekey), _row_scores_of(trained, rekey), score_key)
    return int(paired.get("unscored") or 0) if paired else 0


# Metric -> the judge block (``EvalResult.metrics[...]``) whose verdicts it is computed from: such a
# metric is a mean over the JUDGED rows only, so a judge that left rows unjudged changes its base.
_JUDGE_BLOCK_FOR_METRIC: dict[str, str] = {
    "judge_correct": "judge",
    "code_example_pass_rate": "code_example_judge",
    # Unjudged plans pass or fail on the other checks alone; the rubric rates are over judged plans.
    "structured_plan_pass_rate": "rubric",
    "rubric_pass_rate": "rubric",
    "rubric_mean_score": "rubric",
}


def _attach_judged_subset(
    metric_lifts: list[dict[str, Any]], baseline: EvalResult, trained: EvalResult
) -> None:
    """Mark each judge-based lift row whose value (on either side) rests on the judged rows only:
    ``judged_subset = {baseline?: {judged, unjudged, outage}, trained?: {...}}``. Only results written
    with unjudged-row reasons qualify (``judge_call_guard.judged_subset``); nothing is added otherwise."""
    from app.services.judge_call_guard import judge_outage, judged_subset

    for row in metric_lifts:
        block_key = _JUDGE_BLOCK_FOR_METRIC.get(str(row.get("metric_id") or ""))
        if block_key is None:
            continue
        mark: dict[str, Any] = {}
        for side, result in (("baseline", baseline), ("trained", trained)):
            metrics = result.metrics if isinstance(result.metrics, dict) else {}
            block = metrics.get(block_key)
            subset = judged_subset(block)
            if subset is not None:
                mark[side] = {**subset, "outage": judge_outage(block)}
        if mark:
            row["judged_subset"] = mark


def _attach_row_evidence(
    metric_lifts: list[dict[str, Any]], baseline: EvalResult, trained: EvalResult, rekey: bool = False,
) -> None:
    """Give each lift row its ``evidence`` (``paired_comparison_stats``):
    rows better / worse / same vs the base model and whether the change is
    more than noise. None where it can't be computed — a bare delta on a
    handful of rows must not read as a result."""
    from app.services.eval_sizing_service import metric_label, paired_sizing
    from app.services.paired_comparison_stats import paired_difference_evidence

    for row in metric_lifts:
        metric_id = str(row.get("metric_id") or "")
        paired = _paired_row_scores(baseline, trained, metric_id, rekey)
        if paired is None:
            row["evidence"] = None
            continue
        evidence = paired_difference_evidence(*paired)
        evidence["metric_id"] = metric_id
        # Rows both evals ran but one left unscored (unjudged, a verifier error): not in ``n``.
        excluded = _paired_unscored(baseline, trained, metric_id, rekey)
        if excluded:
            evidence["excluded_unscored"] = excluded
        # Epic W2: the smallest change these paired rows reliably show and the
        # rows a TARGET_GAP change needs (eval_sizing_service; additive).
        evidence["sizing"] = paired_sizing(
            *paired, metric_id=metric_id, row_noun="paired rows", metric_label=metric_label(metric_id)
        )
        row["evidence"] = evidence


def _compute_metric_lifts(
    baseline_metrics: dict[str, float],
    trained_metrics: dict[str, float],
) -> list[dict[str, Any]]:
    """Per-metric lift rows for every metric that exists in both
    baseline + trained dicts, ordered by `_PREFERRED_HEADLINE_METRICS`
    (familiar metrics first) then by absolute delta descending."""
    shared = sorted(set(baseline_metrics) & set(trained_metrics))
    if not shared:
        return []

    def _sort_key(metric_id: str) -> tuple[int, float]:
        preferred_idx = (
            _PREFERRED_HEADLINE_METRICS.index(metric_id)
            if metric_id in _PREFERRED_HEADLINE_METRICS
            else len(_PREFERRED_HEADLINE_METRICS)
        )
        delta = trained_metrics[metric_id] - baseline_metrics[metric_id]
        # negative because we want largest absolute deltas first
        # within the same preference bucket
        return (preferred_idx, -abs(delta))

    rows: list[dict[str, Any]] = []
    for metric_id in sorted(shared, key=_sort_key):
        baseline = float(baseline_metrics[metric_id])
        trained = float(trained_metrics[metric_id])
        absolute_delta = trained - baseline
        if baseline > 0:
            relative_delta_pct = round((absolute_delta / baseline) * 100.0, 1)
        elif trained > 0:
            relative_delta_pct = None  # going from zero is "infinite" lift; skip
        else:
            relative_delta_pct = 0.0
        signed = -absolute_delta if metric_id in _LOWER_IS_BETTER else absolute_delta
        if signed > 0.0001:
            direction = "improved"
        elif signed < -0.0001:
            direction = "regressed"
        else:
            direction = "unchanged"
        rows.append(
            {
                "metric_id": metric_id,
                "baseline_value": round(baseline, 4),
                "trained_value": round(trained, 4),
                "absolute_delta": round(absolute_delta, 4),
                "relative_delta_pct": relative_delta_pct,
                "direction": direction,
                "is_headline": metric_id in _PREFERRED_HEADLINE_METRICS,
            }
        )
    return rows


def _evaluate_gate(
    gate: dict[str, Any],
    baseline_metrics: dict[str, float],
    trained_metrics: dict[str, float],
) -> dict[str, Any] | None:
    """Compare a single gate against both baseline + trained metrics.
    Returns a status row for the UI, or None when the metric is
    missing from BOTH eval results (gate not applicable)."""
    metric_id = str(gate.get("metric_id") or "").strip()
    if not metric_id:
        return None
    baseline_value = baseline_metrics.get(metric_id)
    trained_value = trained_metrics.get(metric_id)
    if baseline_value is None and trained_value is None:
        return None

    threshold_raw = gate.get("threshold")
    try:
        threshold = float(threshold_raw)
    except (TypeError, ValueError):
        return None
    operator = str(gate.get("operator") or "gte").lower()

    def _passes(value: float | None) -> bool | None:
        if value is None:
            return None
        if operator == "lte":
            return value <= threshold
        # default gte
        return value >= threshold

    baseline_passes = _passes(baseline_value)
    trained_passes = _passes(trained_value)

    if baseline_passes is False and trained_passes is True:
        status = "cleared"
    elif baseline_passes is True and trained_passes is False:
        status = "regressed"
    elif baseline_passes is False and trained_passes is False:
        status = "still_failing"
    elif baseline_passes is True and trained_passes is True:
        status = "always_passed"
    else:
        status = "incomplete"

    delta_to_threshold = (
        None
        if trained_value is None
        else round(trained_value - threshold, 4)
    )

    return {
        "gate_id": str(gate.get("gate_id") or metric_id),
        "metric_id": metric_id,
        "threshold": threshold,
        "operator": operator,
        "required": bool(gate.get("required", True)),
        "baseline_value": (
            None if baseline_value is None else round(float(baseline_value), 4)
        ),
        "trained_value": (
            None if trained_value is None else round(float(trained_value), 4)
        ),
        "baseline_passes": baseline_passes,
        "trained_passes": trained_passes,
        "delta_to_threshold": delta_to_threshold,
        "status": status,
    }


def _gates_from_general_default_pack(
    task_profile_hint: str | None,
) -> tuple[list[dict[str, Any]], str]:
    """Pull gates from `evalpack.general.default` for the task_profile
    that matches the trained experiment's recipe. We pin to the
    general pack (not the project's resolved pack) on purpose — the
    "did SFT help?" surface is a stable cross-project comparison
    against the platform's calibrated defaults, not against any
    domain-profile-derived dynamic gates the project might be using
    for its production promotion criteria. Mirrors the wording in
    ROADMAP-NEXT Theme 8 Epic 4."""
    pack = get_evaluation_pack(DEFAULT_EVALUATION_PACK_ID)
    if pack is None:
        return [], ""
    pack_id = str(pack.get("pack_id") or DEFAULT_EVALUATION_PACK_ID)
    task_specs = list(pack.get("task_specs") or [])
    chosen_spec: dict[str, Any] | None = None
    profile = (task_profile_hint or "").strip().lower()
    if profile:
        for spec in task_specs:
            if str(spec.get("task_profile") or "").lower() == profile:
                chosen_spec = spec
                break
    if chosen_spec is None:
        default_profile = str(pack.get("default_task_profile") or "").lower()
        for spec in task_specs:
            if str(spec.get("task_profile") or "").lower() == default_profile:
                chosen_spec = spec
                break
    if chosen_spec is None and task_specs:
        chosen_spec = task_specs[0]
    if chosen_spec is None:
        return [], pack_id

    gates = [g for g in (chosen_spec.get("gates") or []) if isinstance(g, dict)]
    return gates, pack_id


def _serialize_experiment(item: _ExperimentEval) -> dict[str, Any]:
    exp = item.experiment
    er = item.eval_result
    return {
        "experiment_id": exp.id,
        "experiment_name": exp.name,
        "base_model": exp.base_model,
        "training_mode": (
            exp.training_mode.value if exp.training_mode is not None else None
        ),
        "completed_at": (
            exp.completed_at.isoformat() if exp.completed_at else None
        ),
        "eval_result_id": er.id,
        "dataset_name": er.dataset_name,
        "eval_type": er.eval_type,
        "metrics": dict(item.metrics),
        "pass_rate": (
            float(er.pass_rate) if er.pass_rate is not None else None
        ),
        # A baseline: which decoding set the bar and both scores
        # (post_training_eval_service._baseline_bar); None otherwise.
        "decoding_bar": {k: v for k, v in _baseline_bar(er).items() if k != "chosen_here"} or None,
        # Opt-in checked decoding (verify-and-retry): present only when the eval ran with it.
        **_checked_block(er),
    }


def _checked_block(er: Any) -> dict[str, Any]:
    from app.services.checked_decoding_service import checked_decoding_summary

    summary = checked_decoding_summary(er.metrics if isinstance(er.metrics, dict) else {})
    return {"checked_decoding": summary} if summary is not None else {}


def _checked_policy_differs(baseline: Any, trained: Any) -> bool:
    """True when the two evals ran under different checked-decoding policies (the lift is then
    not like for like; a lift check runs both under one policy). A side whose engine skipped it
    (``skipped: "engine_unsupported"``, which still names the requested policy) ran unchecked:
    policy None, the way Compare reads the decoding record."""
    def policy(item: Any) -> Any:
        block = (_checked_block(item.eval_result).get("checked_decoding") or {}) if item is not None else {}
        return None if block.get("skipped") else block.get("policy")

    return policy(baseline) != policy(trained)


def span_set_version_mismatch(base_metrics: Any, tuned_metrics: Any) -> dict[str, Any] | None:
    """``{"base", "tuned", "message"}`` when a span_set lift pairs results
    scored under different ``span_set_scoring_version``s (a result without one
    predates version 2), else None. A note, not a block: the lift check re-runs
    the base under the current scorer (post_training_eval_service)."""
    a = base_metrics if isinstance(base_metrics, dict) else {}
    b = tuned_metrics if isinstance(tuned_metrics, dict) else {}
    if "span_set" not in (a.get("scoring_mode"), b.get("scoring_mode")):
        return None
    va, vb = a.get("span_set_scoring_version"), b.get("span_set_scoring_version")
    if va == vb:  # same scorer (both missing = both v1)
        return None
    label = lambda v: f"v{v}" if v is not None else "v1 (before versions were recorded)"  # noqa: E731
    stale = "the base-model result" if (va or 0) < (vb or 0) else "the run's result"
    return {
        "base": va,
        "tuned": vb,
        "message": (
            f"The base model and this run were scored by different span scorers ({label(va)} vs {label(vb)}), "
            f"so this lift is not like for like. Re-score {stale}: re-run the lift check (it scores the base "
            "model again under the current scorer) or evaluate the run again."
        ),
    }


async def compute_sft_lift_summary(
    db: AsyncSession,
    project_id: int,
    experiment_id: int | None = None,
    dataset_name: str | None = None,
    base_dataset_name: str | None = None,
) -> dict[str, Any]:
    """Build the "did SFT help?" summary payload for a project.

    ``base_dataset_name`` (optional, with ``dataset_name``): read the base leg on another prompt-format
    variant of the same eval-set version (``eval_set_service.cross_variant_pair``: same slug, version and
    content hash). Such a pair is paired on the rows both evaluated and carries ``cross_variant`` (its
    label says both the model and the prompt differ); any other mismatch stays ``not_comparable``.

    Status codes:
      - `ok`              — baseline + trained both have eval results;
                            metric_lifts and gate_status are populated.
      - `no_baseline`     — no baseline experiment with an eval result.
      - `no_trained`      — no non-baseline experiment with an eval result.
      - `no_overlap`      — both exist but share no comparable metrics.
      - `not_comparable`  — ``dataset_name`` names an eval set and the two
                            results differ in set / version / variant (or
                            the variant was redefined between them).

    ``dataset_name`` (optional): pair the base and fine-tuned evals on exactly
    this set, e.g. ``eval_set:fresh@v1+native``. Default: built-in sets only.
      - `project_not_found` — caller handles 404.
    """
    project_q = await db.execute(select(Project).where(Project.id == project_id))
    project = project_q.scalar_one_or_none()
    if project is None:
        raise ValueError(f"project_not_found:{project_id}")

    from app.services import eval_set_service

    trained = await _latest_trained_experiment_eval(db, project_id, experiment_id, dataset_name)
    if trained is not None and not dataset_name:
        trained = await _prefer_test_split(db, trained)
    cross_requested = bool(dataset_name and base_dataset_name and base_dataset_name != dataset_name)
    baseline = None
    like_for_like = bool(trained is not None and not dataset_name and trained.eval_result.dataset_name)
    if like_for_like:
        # Pair like for like: the base model's result on the split the fine-tuned side used (or one of
        # that split's aliases). No match -> no baseline: a base score on another split is not a lift bar.
        for split_alias in _split_aliases(str(trained.eval_result.dataset_name)):
            baseline = await _latest_baseline_experiment_eval(
                db, project_id, trained.experiment.base_model, split_alias,
            )
            if baseline is not None:
                break
    if baseline is None and not like_for_like:
        baseline = await _latest_baseline_experiment_eval(
            db, project_id, trained.experiment.base_model if trained else None,
            base_dataset_name if cross_requested else dataset_name,
        )
    set_field = {"dataset_name": dataset_name} if dataset_name else {}
    if trained is not None and not dataset_name:
        # Which built-in split the line reads; ``eval_split_is_test`` False makes the UI say so
        # ("validation examples, not the test split") instead of "the built-in test examples".
        split_name = str(trained.eval_result.dataset_name or "test")
        set_field["eval_split"] = split_name
        set_field["eval_split_label"] = eval_set_service.eval_dataset_label(split_name)
        set_field["eval_split_is_test"] = eval_set_service.is_test_split_name(split_name)
    if cross_requested:
        set_field["base_dataset_name"] = base_dataset_name

    if baseline is None:
        return {
            "status": "no_baseline",
            "project_id": project_id,
            **set_field,
            "message": (
                f"No base-model eval on {eval_set_service.human_label(dataset_name)} yet. Score it with the "
                "base model (Results > Verdict > Score this run: pick the set, then Base model or Both)."
                if dataset_name else
                "No base-model result on the built-in test examples yet (Results > "
                "Verdict > Score this run, Base model or Both, scores it; eval sets get "
                "their own line). It's evaluated automatically after each real training "
                "run (watch the notification bell), or run the Quickstart 'Baseline "
                "(untrained)' tile."
            ),
            "baseline": None,
            "trained": _serialize_experiment(trained) if trained else None,
            "metric_lifts": [],
            "gate_status": [],
        }
    if trained is None:
        return {
            "status": "no_trained",
            "project_id": project_id,
            **set_field,
            "message": (
                "No trained (non-baseline) eval results yet. Run "
                "'Train default config' and then evaluate it. Results another model "
                "answered (an explicit model path) are not the fine-tune's and do not count."
            ),
            "baseline": _serialize_experiment(baseline),
            "trained": None,
            "metric_lifts": [],
            "gate_status": [],
        }

    cross_variant = None
    if dataset_name:
        base_block = eval_set_service.eval_set_block(baseline.eval_result.details)
        tuned_block = eval_set_service.eval_set_block(trained.eval_result.details)
        reason = eval_set_service.eval_set_difference(base_block, tuned_block, allow_cross_variant=cross_requested)
        if reason is None and cross_requested:
            cross_variant = eval_set_service.cross_variant_pair(
                base_block, tuned_block, sides=("the base model", "the fine-tuned run")
            )
        if reason:
            return {
                "status": "not_comparable",
                "project_id": project_id,
                **set_field,
                "message": f"Base and fine-tuned evals cannot be paired: {reason}.",
                "baseline": _serialize_experiment(baseline),
                "trained": _serialize_experiment(trained),
                "metric_lifts": [],
                "gate_status": [],
            }

    from app.services.null_scoring import difference as _null_difference

    null_reason = _null_difference(baseline.metrics, trained.metrics)
    if null_reason:
        # Opt-in "null counts as absent": a base and a fine-tuned eval scored under different settings
        # are not paired (re-run one of them with the other setting).
        return {
            "status": "not_comparable",
            "project_id": project_id,
            **set_field,
            "message": f"Base and fine-tuned evals cannot be paired: {null_reason}.",
            "baseline": _serialize_experiment(baseline),
            "trained": _serialize_experiment(trained),
            "metric_lifts": [],
            "gate_status": [],
        }

    task_profile_hint = None
    selected = project.selected_recipe or {}
    if isinstance(selected, dict):
        task_profile_hint = str(selected.get("task_profile") or "").strip() or None

    metric_lifts = _compute_metric_lifts(baseline.metrics, trained.metrics)
    _attach_row_evidence(metric_lifts, baseline.eval_result, trained.eval_result, rekey=cross_variant is not None)
    if cross_variant is not None:
        set_field["cross_variant"] = cross_variant
    _attach_judged_subset(metric_lifts, baseline.eval_result, trained.eval_result)
    gates, eval_pack_id = _gates_from_general_default_pack(task_profile_hint)
    gate_status: list[dict[str, Any]] = []
    for gate in gates:
        row = _evaluate_gate(gate, baseline.metrics, trained.metrics)
        if row is not None:
            gate_status.append(row)

    if not metric_lifts:
        status = "no_overlap"
        message = (
            "Baseline and trained eval results don't share any comparable "
            "metrics. Re-run eval on both with the same task profile."
        )
    else:
        status = "ok"
        message = None

    return {
        "status": status,
        "project_id": project_id,
        **set_field,
        "message": message,
        "baseline": _serialize_experiment(baseline),
        "trained": _serialize_experiment(trained),
        "metric_lifts": metric_lifts,
        "gate_status": gate_status,
        "eval_pack_id": eval_pack_id,
        "task_profile_used": task_profile_hint,
        **({"checked_decoding_differs": True} if _checked_policy_differs(baseline, trained) else {}),
        **({"scoring_version_differs": mismatch} if (
            mismatch := span_set_version_mismatch(baseline.eval_result.metrics, trained.eval_result.metrics)
        ) else {}),
    }


__all__ = ["compute_sft_lift_summary"]
