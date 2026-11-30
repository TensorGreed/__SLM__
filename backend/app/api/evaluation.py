"""Evaluation API routes."""

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.project import Project
from app.schemas.evaluation import (
    EvalResultResponse,
    LLMJudgeRequest,
    RemediationPlanGenerateRequest,
    RemediationPlanIndexResponse,
    SeedGroupChildEvalResult,
    SeedGroupDrillDownResponse,
)
from app.services.evaluation_pack_service import (
    DEFAULT_EVALUATION_PACK_ID,
    DOMAIN_PROFILE_EVAL_PACK_ID,
    evaluate_experiment_auto_gates,
    is_supported_evaluation_pack_id,
    list_evaluation_packs,
    normalize_evaluation_pack_id,
    resolve_project_evaluation_pack,
)
from app.services.pack_generation_service import generate_starter_eval_pack
from app.services.evaluation_service import (
    evaluate_with_llm_judge,
    generate_safety_scorecard,
    get_eval_results,
    run_evaluation,
    run_heldout_evaluation,
)
from app.services.active_learning_service import (
    DEFAULT_PROPOSE_ROWS,
    MAX_PROPOSE_ROWS,
    promote_active_learning_batch,
    propose_active_learning_batch,
)
from app.services.evaluation_remediation_service import (
    RemediationPlanBlockedError,
    generate_remediation_plan,
    get_remediation_plan,
    list_remediation_plan_index,
)
from app.services.serve_runtime_service import list_serve_runs

router = APIRouter(prefix="/projects/{project_id}/evaluation", tags=["Evaluation"])


class EvalRunRequest(BaseModel):
    experiment_id: int
    dataset_name: str = Field(..., min_length=1, max_length=255)
    eval_type: Literal["exact_match", "f1", "safety"]
    predictions: list[dict]


class HeldoutEvalRunRequest(BaseModel):
    experiment_id: int
    dataset_name: str = Field(default="test", min_length=1, max_length=255)
    eval_type: Literal["exact_match", "f1", "llm_judge"] = "exact_match"
    max_samples: int = Field(default=100, ge=1, le=5000)
    # Upper bound fits long structured answers (multi_option menus run 3-6k tokens); handlers still clamp
    # their own modes (e.g. StructuredExtractionHandler caps plain JSON at MAX_NEW_TOKENS_HARDCAP).
    max_new_tokens: int = Field(default=128, ge=1, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    model_path: str | None = None
    judge_model: str = Field(default="meta-llama/Meta-Llama-3-70B-Instruct", min_length=1, max_length=255)
    # Multi-turn rows: replay every assistant turn from the gold history and judge each one
    # (result: metrics.dialogue_judge). Off by default — one generation + judge call per turn.
    dialogue_judge: bool = False
    # Checked decoding for this eval only (``checked_decoding_service``): {enabled, mode:
    # resample|repair, max_attempts 1..5, verifiers: [ids] | null, sample_temperature, seed,
    # resample_on_repeat}.
    # Omitted / null = the project's setting (runtime_config.inference.checked_decoding).
    checked_decoding: dict[str, Any] | None = None
    # A prompt-format variant of the eval set named by ``dataset_name`` (``eval_set:<slug>[@vN]``);
    # the name may carry it instead (``+<variant>``). Built-in sets have no variants (400).
    prompt_variant: str | None = Field(default=None, max_length=63)
    # Opt-in "null counts as absent" JSON scoring for this eval (``null_scoring``): true / false overrides
    # the project's setting, omitted / null follows it (default off).
    null_as_absent: bool | None = None
    # Opt-in early cutoff (JSON / tool-call scorers only): stop after the first N rows when none of them
    # parses with the scorer's own parser; the result is partial + metrics.stopped_unanswered. Omitted /
    # null = every row runs.
    stop_if_unanswered_after: int | None = Field(default=None, ge=1, le=5000)

    @field_validator("checked_decoding")
    @classmethod
    def _valid_checked_decoding(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        from app.services.checked_decoding_service import normalize_policy

        return normalize_policy(value)  # PolicyError is a ValueError -> 422


class CheckedDecodingSettings(BaseModel):
    """The project's checked-decoding setting (every field optional; defaults fill the rest)."""

    enabled: bool | None = None
    mode: str | None = None
    max_attempts: int | None = None
    verifiers: list[str] | None = None
    sample_temperature: float | None = None
    seed: int | None = None
    # Repair mode: when a retry repeats an earlier answer, the next try is a sampled one. Default off.
    resample_on_repeat: bool | None = None


class EvaluationPackPreferenceUpdateRequest(BaseModel):
    pack_id: str | None = Field(default=None, max_length=128)


class EvaluationPackGenerateRequest(BaseModel):
    blueprint_id: int | None = Field(default=None, ge=1)
    dataset_id: int | None = Field(default=None, ge=1)
    adapter_id: int | None = Field(default=None, ge=1)
    include_judge_rubric: bool = Field(default=True)


@router.post("/run", status_code=201)
async def run_eval(
    project_id: int,
    req: EvalRunRequest,
    db: AsyncSession = Depends(get_db),
):
    """Run an evaluation."""
    try:
        result = await run_evaluation(
            db,
            project_id,
            req.experiment_id,
            req.dataset_name,
            req.eval_type,
            req.predictions,
        )
        return EvalResultResponse.model_validate(result)
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.post("/llm-judge", status_code=201)
async def run_llm_judge_eval(
    project_id: int,
    req: LLMJudgeRequest,
    async_job: bool = False,
    db: AsyncSession = Depends(get_db),
):
    """Run LLM-as-a-judge evaluation.

    Pass ``?async_job=true`` to fire the eval as a background Job —
    the endpoint returns 202 + Job stub immediately and the
    notification bell tracks progress. LLM-judge calls the judge
    model once per prediction, so a 100-row eval against a remote
    judge can run multiple minutes."""
    predictions = [p.model_dump() for p in req.predictions]

    if async_job:
        from fastapi.responses import JSONResponse

        from app.services.jobs_service import serialize_job
        from app.services.eval_jobs_service import (
            ensure_no_in_flight_llm_judge_job,
            start_llm_judge_eval_job,
        )

        await ensure_no_in_flight_llm_judge_job(db, project_id, req.experiment_id)
        job = await start_llm_judge_eval_job(
            db,
            title=f"LLM-judge eval · experiment #{req.experiment_id}",
            project_id=project_id,
            experiment_id=req.experiment_id,
            dataset_name=req.dataset_name,
            judge_model=req.judge_model,
            predictions=predictions,
        )
        return JSONResponse(status_code=202, content=serialize_job(job))

    try:
        result = await evaluate_with_llm_judge(
            db,
            project_id,
            req.experiment_id,
            req.dataset_name,
            req.judge_model,
            predictions,
        )
        return EvalResultResponse.model_validate(result)
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.post("/run-heldout", status_code=201)
async def run_eval_on_heldout(
    project_id: int,
    req: HeldoutEvalRunRequest,
    async_job: bool = False,
    db: AsyncSession = Depends(get_db),
):
    """Run end-to-end evaluation by generating predictions from held-out dataset rows.

    Pass ``?async_job=true`` to fire the eval as a background Job —
    the endpoint returns 202 + Job stub immediately and the
    notification bell tracks progress via an elapsed-time heartbeat.
    Held-out eval on a 200-row gold set typically takes 10–20 min on
    a local GPU; in the sync path the browser holds the connection
    open the whole time, in the async path it doesn't."""
    if async_job:
        from fastapi.responses import JSONResponse

        from app.services.jobs_service import serialize_job
        from app.services.eval_jobs_service import (
            ensure_no_in_flight_heldout_job,
            start_heldout_eval_job,
        )

        from app.services import eval_set_service

        # Name the split the eval actually reads ("validation examples" for a validation eval).
        title = f"Eval on {eval_set_service.eval_dataset_label(req.dataset_name)} · experiment #{req.experiment_id}"
        if eval_set_service.is_eval_set_name(req.dataset_name):
            # Fail fast (before a Job starts) on an unknown set / version / variant; the title names it.
            try:
                _ds, _path, info = await eval_set_service.resolve_for_eval(
                    db, project_id, req.dataset_name, req.prompt_variant
                )
                if info.get("variant"):
                    from app.models.experiment import Experiment as _Exp

                    _exp = await db.get(_Exp, req.experiment_id)
                    reason = eval_set_service.variant_unsupported_reason(_exp, req.model_path) if _exp else None
                    if reason:
                        raise eval_set_service.EvalSetError(reason, code="EVAL_SET_VARIANT_UNSUPPORTED", status=400)
            except eval_set_service.EvalSetError as exc:
                raise HTTPException(exc.status, str(exc))
            title = f"Eval on {eval_set_service.human_label(info['label'])} · experiment #{req.experiment_id}"
        elif req.prompt_variant:
            raise HTTPException(400, "prompt_variant applies to eval sets only.")
        # Same model + set + prompt format already in flight -> 409; another target on this run (the base
        # leg of "Both", another set or prompt format) is queued and runs after it.
        await ensure_no_in_flight_heldout_job(
            db, project_id, req.experiment_id,
            target={"model_path": req.model_path, "dataset_name": req.dataset_name,
                    "prompt_variant": req.prompt_variant},
        )
        job = await start_heldout_eval_job(
            db,
            kind="heldout_evaluation",
            title=title,
            project_id=project_id,
            run_kwargs={
                "project_id": project_id,
                "experiment_id": req.experiment_id,
                "dataset_name": req.dataset_name,
                "eval_type": req.eval_type,
                "max_samples": req.max_samples,
                "max_new_tokens": req.max_new_tokens,
                "temperature": req.temperature,
                "model_path": req.model_path,
                "judge_model": req.judge_model,
                "dialogue_judge": req.dialogue_judge,
                # only when set, so a job's params read as before otherwise
                **({"checked_decoding": req.checked_decoding} if req.checked_decoding is not None else {}),
                **({"prompt_variant": req.prompt_variant} if req.prompt_variant else {}),
                **({"null_as_absent": req.null_as_absent} if req.null_as_absent is not None else {}),
                **({"stop_if_unanswered_after": req.stop_if_unanswered_after}
                   if req.stop_if_unanswered_after is not None else {}),
            },
        )
        return JSONResponse(status_code=202, content=serialize_job(job))

    try:
        result = await run_heldout_evaluation(
            db=db,
            project_id=project_id,
            experiment_id=req.experiment_id,
            dataset_name=req.dataset_name,
            eval_type=req.eval_type,
            max_samples=req.max_samples,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            model_path=req.model_path,
            judge_model=req.judge_model,
            dialogue_judge=req.dialogue_judge,
            checked_decoding=req.checked_decoding,
            **({"prompt_variant": req.prompt_variant} if req.prompt_variant else {}),
            **({"null_as_absent": req.null_as_absent} if req.null_as_absent is not None else {}),
            **({"stop_if_unanswered_after": req.stop_if_unanswered_after}
               if req.stop_if_unanswered_after is not None else {}),
        )
        return EvalResultResponse.model_validate(result)
    except ValueError as e:
        code = getattr(e, "status", 400)
        raise HTTPException(code if isinstance(code, int) else 400, str(e))


@router.get("/checked-decoding")
async def get_checked_decoding(project_id: int, db: AsyncSession = Depends(get_db)):
    """The project's checked-decoding setting (``runtime_config.inference.checked_decoding``,
    defaults filled in) plus the verifier ids and modes it accepts. Held-out evals and lift
    checks use it unless a request overrides it."""
    from app.services import checked_decoding_service as cds

    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, f"Project {project_id} not found")
    return _checked_decoding_payload(cds.project_policy(project.runtime_config))


@router.put("/checked-decoding")
async def put_checked_decoding(
    project_id: int, body: CheckedDecodingSettings, db: AsyncSession = Depends(get_db)
):
    """Save the project's checked-decoding setting. A partial update: the fields the body
    names are merged over the saved setting (an explicit ``null`` resets that field to its
    default; ``verifiers: null`` = auto) and the merged result is validated — 422 on a bad
    value (mode not resample / repair, max_attempts outside 1..5, unknown verifier id,
    sample_temperature outside (0, 2], negative seed)."""
    from app.services import checked_decoding_service as cds

    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, f"Project {project_id} not found")
    partial = body.model_dump(exclude_unset=True)
    try:
        merged = cds.merged_project_policy(project.runtime_config, partial)
        project.runtime_config = cds.with_project_policy(project.runtime_config, merged)
    except cds.PolicyError as exc:
        raise HTTPException(422, str(exc)) from exc
    await db.commit()
    await db.refresh(project)
    return _checked_decoding_payload(cds.project_policy(project.runtime_config))


def _checked_decoding_payload(policy: dict[str, Any]) -> dict[str, Any]:
    from app.services import checked_decoding_service as cds

    record = cds.policy_record(policy)
    return {
        "settings": policy,
        "label": cds.policy_label(record),
        "modes": list(cds.MODES),
        "verifier_ids": list(cds.VERIFIER_IDS),
        "max_attempts_limit": cds.MAX_ATTEMPTS_LIMIT,
    }


@router.get("/local-judge/serve-runs")
async def list_local_judge_serve_runs(
    project_id: int,
    limit: int = 30,
):
    """List serve runs that can be selected as local LLM-judge backends."""
    payload = await list_serve_runs(project_id=project_id, limit=limit, logs_tail=0)
    runs = [item for item in list(payload.get("runs") or []) if isinstance(item, dict)]
    candidates: list[dict] = []
    for run in runs:
        telemetry = dict(run.get("telemetry") or {})
        smoke_url = str(telemetry.get("smoke_url") or "").strip()
        first_token_url = str(telemetry.get("first_token_url") or "").strip()
        if not (smoke_url or first_token_url):
            continue
        candidates.append(
            {
                "run_id": str(run.get("run_id") or "").strip(),
                "status": str(run.get("status") or "").strip(),
                "source": str(run.get("source") or "").strip(),
                "template_id": str(run.get("template_id") or "").strip(),
                "template_name": str(run.get("template_name") or "").strip(),
                "export_id": run.get("export_id"),
                "model_id": run.get("model_id"),
                "smoke_url": smoke_url or None,
                "first_token_url": first_token_url or None,
                "first_healthy_at": telemetry.get("first_healthy_at"),
                "startup_latency_ms": telemetry.get("startup_latency_ms"),
            }
        )
    return {
        "project_id": project_id,
        "count": len(candidates),
        "runs": candidates,
    }


@router.get("/packs")
async def list_eval_packs(
    project_id: int,
    include_gates: bool = False,
    db: AsyncSession = Depends(get_db),
):
    """List built-in evaluation packs and project-resolved active pack."""
    try:
        resolved = await resolve_project_evaluation_pack(db, project_id)
    except ValueError as e:
        raise HTTPException(404, str(e))

    packs = list_evaluation_packs(include_gates=include_gates)
    if bool(resolved.get("dynamic_pack_available")):
        dynamic = await resolve_project_evaluation_pack(
            db,
            project_id,
            preferred_pack_id=DOMAIN_PROFILE_EVAL_PACK_ID,
        )
        if str(dynamic.get("active_pack_id") or "") == DOMAIN_PROFILE_EVAL_PACK_ID:
            dynamic_pack = dict(dynamic.get("pack") or {})
            dynamic_pack["gate_count"] = len(list(dynamic_pack.get("gates") or []))
            if not include_gates:
                dynamic_pack.pop("gates", None)
            packs.append(dynamic_pack)

    return {
        "project_id": project_id,
        "default_pack_id": DEFAULT_EVALUATION_PACK_ID,
        "domain_profile_pack_id": DOMAIN_PROFILE_EVAL_PACK_ID,
        "active_pack_id": resolved.get("active_pack_id"),
        "active_pack_source": resolved.get("source"),
        "dynamic_pack_available": bool(resolved.get("dynamic_pack_available")),
        "warnings": list(resolved.get("warnings") or []),
        "packs": packs,
    }


_PACK_GENERATE_ERROR_STATUS: dict[str, int] = {
    "project_not_found": 404,
    "blueprint_not_found": 404,
    "dataset_not_found": 404,
    "adapter_not_found": 404,
}


@router.post("/packs/generate", status_code=201)
async def generate_eval_pack(
    project_id: int,
    req: EvaluationPackGenerateRequest,
    db: AsyncSession = Depends(get_db),
):
    """Auto-generate a starter evaluation pack from blueprint + dataset + adapter.

    Input identifiers are optional — omitting `blueprint_id` uses the latest
    blueprint revision for the project, omitting `dataset_id` picks the most
    recent project dataset (if any), and omitting `adapter_id` skips the
    adapter-driven task-profile override.
    """
    try:
        pack = await generate_starter_eval_pack(
            db,
            project_id=project_id,
            blueprint_id=req.blueprint_id,
            dataset_id=req.dataset_id,
            adapter_id=req.adapter_id,
            include_judge_rubric=req.include_judge_rubric,
        )
    except ValueError as e:
        reason = str(e)
        status = _PACK_GENERATE_ERROR_STATUS.get(reason, 400)
        raise HTTPException(status, reason)
    return pack


@router.get("/pack-scaffold")
async def get_pack_scaffold(
    project_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Recipe-aware eval-pack scaffold (E5).

    Returns a draft pack tailored to the project's selected recipe +
    gold-set shape. NOT persisted — the frontend lets the user edit
    the draft inline + POST to /pack-scaffold to save.

    Errors:
      * 404 — project not found.
      * 400 — project has no recipe selected.
    """
    from app.services.eval_pack_scaffold_service import scaffold_pack_for_project

    try:
        return await scaffold_pack_for_project(db, project_id=project_id)
    except ValueError as exc:
        code = str(exc)
        if code == "project_not_found":
            raise HTTPException(404, code)
        raise HTTPException(400, code)


class _PackScaffoldSaveRequest(BaseModel):
    draft_pack: dict[str, Any] = Field(...)


@router.post("/pack-scaffold", status_code=201)
async def save_pack_scaffold(
    project_id: int,
    payload: _PackScaffoldSaveRequest,
    db: AsyncSession = Depends(get_db),
):
    """Persist the user's edited scaffold draft (E5). Flips
    ``evaluation_preferred_pack_id`` to ``evalpack.project.scaffolded``
    so the new pack becomes the active one on the next eval run.

    Errors:
      * 404 — project not found.
      * 400 — draft is missing required keys (e.g. no task_specs) or
        a gate has an invalid operator / unknown metric / duplicate
        gate_id / out-of-range threshold (Gap-#5 slice 1).
    """
    from app.services.eval_pack_scaffold_service import save_scaffolded_pack

    try:
        return await save_scaffolded_pack(
            db,
            project_id=project_id,
            draft_pack=payload.draft_pack,
        )
    except ValueError as exc:
        code = str(exc)
        if code == "project_not_found":
            raise HTTPException(404, code)
        raise HTTPException(400, code)


class _AdoptGateFromClusterRequest(BaseModel):
    cluster_id: int = Field(..., gt=0)
    # Optional overrides — if the FE wants to override the catalog's
    # default starter values before the gate is persisted. Mirrors the
    # ScaffoldGate fields. ``metric_id`` is the load-bearing one; the
    # rest fall back to the suggestion derived from the cluster's
    # reason_code.
    metric_id: str | None = None
    operator: str | None = None
    threshold: float | None = None
    required: bool | None = None
    gate_id: str | None = None


@router.post("/adopt-gate-from-cluster", status_code=201)
async def adopt_gate_from_cluster_endpoint(
    project_id: int,
    payload: _AdoptGateFromClusterRequest,
    db: AsyncSession = Depends(get_db),
):
    """Gap-#5 slice 3 — one-click "Adopt this gate" CTA on failure
    clusters. Derives a starter gate from the cluster's reason_code,
    appends it to the project's scaffolded eval pack (or scaffolds a
    fresh one if none is persisted), and returns the updated pack +
    the new gate's full shape so the FE can deep-link to the editor.

    Errors:
      * 404 — project / cluster missing.
      * 400 — reason_code has no catalog suggestion AND no metric_id
        override was supplied, OR the resulting pack fails the
        slice-1 validator (e.g. ``duplicate_gate_id:<id>``).
    """
    from app.services.eval_pack_scaffold_service import adopt_gate_from_cluster

    overrides: dict[str, Any] = {}
    for field in ("metric_id", "operator", "threshold", "required", "gate_id"):
        value = getattr(payload, field)
        if value is not None:
            overrides[field] = value
    try:
        return await adopt_gate_from_cluster(
            db,
            project_id=project_id,
            cluster_id=payload.cluster_id,
            overrides=overrides,
        )
    except ValueError as exc:
        code = str(exc)
        if code in {"project_not_found", "cluster_not_found"}:
            raise HTTPException(404, code)
        raise HTTPException(400, code)


@router.get("/per-class-metric-options")
async def get_per_class_metric_options(
    project_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Gap #6 slice 1 — return the per-class metric IDs the project's
    latest classification eval is currently emitting.

    The static gate-options catalog can't enumerate per-class metrics
    because class names are project-specific (and even shift between
    eval runs). This endpoint discovers them dynamically from the
    project's latest classification-shaped eval result so the eval
    pack editor's gate dropdown can group ``precision_<class>`` /
    ``recall_<class>`` / ``f1_<class>`` under a "Per-class" section.

    Errors:
      * 404 — project not found.
    """
    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, "project_not_found")

    from app.services.evaluation_gate_catalog import build_per_class_metric_options

    return await build_per_class_metric_options(db, project_id=project_id)


@router.get("/gate-options")
async def get_gate_options(
    project_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Recipe-aware gate editor catalog (Gap-#5 slice 1).

    Returns the operators the eval engine implements and the metrics
    a user can pick when adding/editing a custom gate, with the
    ``recommended`` flag set for the metrics that match the project's
    selected recipe. The frontend gate editor uses this as the single
    source of truth for its dropdowns + 'recommended' badges.

    Errors:
      * 404 — project not found.
    """
    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, "project_not_found")

    from app.services.evaluation_gate_catalog import build_gate_options

    selected = project.selected_recipe or {}
    recipe_id = str(selected.get("recipe_id") or "").strip().lower() or None
    return build_gate_options(recipe_id)


@router.get("/pack-preference")
async def get_eval_pack_preference(
    project_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Read project evaluation pack preference and resolved effective pack."""
    project_result = await db.execute(select(Project).where(Project.id == project_id))
    project = project_result.scalar_one_or_none()
    if project is None:
        raise HTTPException(404, f"Project {project_id} not found")

    resolved = await resolve_project_evaluation_pack(db, project_id)
    return {
        "project_id": project_id,
        "preferred_pack_id": normalize_evaluation_pack_id(project.evaluation_preferred_pack_id),
        "active_pack_id": resolved.get("active_pack_id"),
        "active_pack_source": resolved.get("source"),
        "dynamic_pack_available": bool(resolved.get("dynamic_pack_available")),
        "default_pack_id": DEFAULT_EVALUATION_PACK_ID,
        "domain_profile_pack_id": DOMAIN_PROFILE_EVAL_PACK_ID,
        "warnings": list(resolved.get("warnings") or []),
        "active_pack": resolved.get("pack"),
    }


@router.put("/pack-preference")
async def set_eval_pack_preference(
    project_id: int,
    req: EvaluationPackPreferenceUpdateRequest,
    db: AsyncSession = Depends(get_db),
):
    """Persist project evaluation pack preference."""
    project_result = await db.execute(select(Project).where(Project.id == project_id))
    project = project_result.scalar_one_or_none()
    if project is None:
        raise HTTPException(404, f"Project {project_id} not found")

    normalized = normalize_evaluation_pack_id(req.pack_id)
    if normalized is not None and not is_supported_evaluation_pack_id(normalized):
        builtin = ", ".join(sorted(item["pack_id"] for item in list_evaluation_packs(include_gates=False)))
        raise HTTPException(
            400,
            (
                f"Unsupported evaluation pack '{normalized}'. "
                f"Allowed values: {builtin}, {DOMAIN_PROFILE_EVAL_PACK_ID}, or null to clear."
            ),
        )

    project.evaluation_preferred_pack_id = normalized
    await db.flush()

    resolved = await resolve_project_evaluation_pack(db, project_id)
    return {
        "project_id": project_id,
        "preferred_pack_id": normalize_evaluation_pack_id(project.evaluation_preferred_pack_id),
        "active_pack_id": resolved.get("active_pack_id"),
        "active_pack_source": resolved.get("source"),
        "dynamic_pack_available": bool(resolved.get("dynamic_pack_available")),
        "default_pack_id": DEFAULT_EVALUATION_PACK_ID,
        "domain_profile_pack_id": DOMAIN_PROFILE_EVAL_PACK_ID,
        "warnings": list(resolved.get("warnings") or []),
        "active_pack": resolved.get("pack"),
    }


@router.get("/gates/{experiment_id}")
async def evaluate_gates_for_experiment(
    project_id: int,
    experiment_id: int,
    pack_id: str | None = None,
    task_profile: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Evaluate experiment metrics against active/requested evaluation pack gates.

    Optional `task_profile` lets clients force a specific task-aware spec from
    the evaluation contract v2 pack.
    """
    normalized_pack = normalize_evaluation_pack_id(pack_id)
    if normalized_pack is not None and not is_supported_evaluation_pack_id(normalized_pack):
        builtin = ", ".join(sorted(item["pack_id"] for item in list_evaluation_packs(include_gates=False)))
        raise HTTPException(
            400,
            f"Unsupported pack_id '{normalized_pack}'. Allowed values: {builtin}, {DOMAIN_PROFILE_EVAL_PACK_ID}.",
        )

    try:
        return await evaluate_experiment_auto_gates(
            db,
            project_id=project_id,
            experiment_id=experiment_id,
            pack_id=normalized_pack,
            task_profile=task_profile,
            seed_group_fallback=True,
        )
    except ValueError as e:
        raise HTTPException(404, str(e))


def scorecard_decision(
    report: dict,
    policy: dict,
    *,
    simulated: bool = False,
    seed_group_leader: bool = False,
    eval_set_labels: list[str] | None = None,
) -> dict:
    """The scorecard's verdict follows the gates, whatever the project policy says.

    ``SHIP`` only when at least one gate was measured, every required gate passed and no
    required metric is missing. ``NOT EVALUATED`` when no gate has a measured value (a
    simulated run, or a run nobody evaluated yet). Otherwise ``NO-SHIP``. The project
    ``gate_policy`` (``must_pass`` / ``blocked_if_missing``) decides only whether export is
    blocked (``export_service``); it never turns a failing or unmeasured scorecard into SHIP.
    ``enforced`` says whether that policy blocks export, and ``policy_note`` says so when it does not.
    The NOT EVALUATED reason blames simulation only when ``simulated``; a multi-seed leader
    (``seed_group_leader``, no seed run evaluated yet) is told to evaluate its seed runs.
    """
    checks = [c for c in list(report.get("checks") or []) if isinstance(c, dict)]
    failed_gates = list(report.get("failed_gate_ids") or [])
    missing_metrics = list(report.get("missing_required_metrics") or [])
    measured = [c for c in checks if c.get("actual") is not None]
    must_pass = bool(policy.get("must_pass", True))
    blocked_if_missing = bool(policy.get("blocked_if_missing", True))
    enforced = must_pass or blocked_if_missing

    reasons: list[str] = []
    if not measured:
        decision = "NOT EVALUATED"
        if simulated:
            hint = "This is a simulated run: it trains no weights, so it cannot be evaluated."
        elif seed_group_leader and report.get("evaluated_on") is None:
            hint = "None of its seed runs has been evaluated yet: evaluate them on the test split first."
        elif seed_group_leader:
            seed_run = (report.get("evaluated_on") or {}).get("experiment_id")
            hint = (
                f"Its seed run #{seed_run} was evaluated, but none of its metrics is one this rule set checks."
            )
        elif eval_set_labels:
            hint = (
                f"It was evaluated on eval sets only ({', '.join(eval_set_labels)}); the pass/fail rules read the "
                "built-in test split, so evaluate it there for a verdict."
            )
        else:
            hint = "Evaluate it on the test split first."
        reasons.append(f"No pass/fail rule has a measured value for this run. {hint}")
    else:
        if failed_gates:
            reasons.append(f"Failed {len(failed_gates)} required pass/fail rules.")
        if missing_metrics:
            reasons.append(f"Missing {len(missing_metrics)} required metrics.")
        if not report.get("passed") and not reasons:
            reasons.append("The pass/fail rules did not pass.")
        decision = "SHIP" if not reasons else "NO-SHIP"

    policy_note = None
    if not enforced:
        policy_note = "Advisory policy: this verdict does not block export."
    return {
        "is_ship": decision == "SHIP",
        "decision": decision,
        "reasons": reasons,
        "failed_gates": failed_gates,
        "missing_metrics": missing_metrics,
        "enforced": enforced,
        "policy_note": policy_note,
    }


@router.get("/scorecard/{experiment_id}")
async def experiment_scorecard(
    project_id: int,
    experiment_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Detailed scorecard for a specific experiment including Ship/No-Ship decision.

    ``decision`` is ``SHIP`` only when a pass/fail rule was measured, every required rule passed and
    no required metric is missing; ``NOT EVALUATED`` when no rule has a measured value; otherwise
    ``NO-SHIP``. The project's gate policy never turns a failing scorecard into SHIP: it only says
    whether export is blocked (``enforced``; ``policy_note`` when it is advisory). A multi-seed
    leader with no eval of its own is scored on its median seed run (``gate_report.evaluated_on``)."""
    try:
        report = await evaluate_experiment_auto_gates(
            db,
            project_id=project_id,
            experiment_id=experiment_id,
            seed_group_fallback=True,
        )

        project_stmt = select(Project).where(Project.id == project_id)
        project_res = await db.execute(project_stmt)
        project = project_res.scalar_one_or_none()
        if not project:
            raise HTTPException(404, "Project not found")

        policy = project.gate_policy or {}
        from app.models.experiment import Experiment
        from app.services.post_training_eval_service import is_seed_group_leader, is_simulated_run

        exp = await db.get(Experiment, experiment_id)
        from app.services.eval_set_service import eval_set_results_for_run

        on_sets = await eval_set_results_for_run(db, experiment_id)
        verdict = scorecard_decision(
            report,
            policy,
            simulated=exp is not None and is_simulated_run(exp),
            seed_group_leader=exp is not None and is_seed_group_leader(exp),
            eval_set_labels=[str(r["label"]) for r in on_sets],
        )
        return {
            "experiment_id": experiment_id,
            **verdict,
            "gate_report": report,
            "policy": policy,
        }
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.get("/results/{experiment_id}", response_model=list[EvalResultResponse])
async def get_results(
    project_id: int,
    experiment_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get evaluation results for an experiment."""
    try:
        results = await get_eval_results(db, project_id, experiment_id)
        out = []
        for r in results:
            item = EvalResultResponse.model_validate(r)
            if isinstance(item.details, dict) and "row_predictions" in item.details:
                # Row-level arrays live in the per-result side file, never in the list response
                # (older results stored them inline).
                item.details = {k: v for k, v in item.details.items() if k != "row_predictions"}
            out.append(item)
        return out
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.get(
    "/seed-group/{seed_group_id}",
    response_model=SeedGroupDrillDownResponse,
)
async def get_seed_group_drilldown(
    project_id: int,
    seed_group_id: str,
    dataset_name: str | None = None,
    eval_type: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Quality-Lift phase 8 slice 1 — per-seed drill-down for an
    aggregate EvalResult.

    The EvalPanel renders an AggregateRunBadge in the result header
    when the row is ``is_aggregate=True``. This endpoint surfaces the
    underlying per-seed scalars so the user can verify the mean ± std
    against the individual seeds that produced it (picked-data-
    provenance rule).

    ``dataset_name`` + ``eval_type`` are optional filters. When the
    leader has multiple aggregate rows (e.g. one per eval pack), the
    caller passes the pair to scope the drill-down to the same row
    the badge surfaced. When omitted we return every child's scalar
    rows unfiltered.
    """
    from app.models.experiment import EvalResult, Experiment
    from app.services.experiment_aggregation_service import (
        _find_leader,
        _siblings_for_group,
    )

    # Project-scope guard: refuse to leak siblings across projects
    # even though the seed_group_id is unique in practice.
    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, f"Project {project_id} not found")

    leader = await _find_leader(db, seed_group_id)
    if leader is None or leader.project_id != project_id:
        raise HTTPException(
            404, f"No seed group {seed_group_id!r} in project {project_id}"
        )

    children = await _siblings_for_group(db, seed_group_id)

    # Pull the leader's aggregate EvalResult that matches the
    # dataset/eval_type the badge clicked from. None when filters
    # aren't supplied OR when the aggregate hasn't been written yet
    # (children still in flight) — the response shape stays the
    # same so the frontend can render a "pending" hint.
    aggregate_eval_result_id: int | None = None
    if dataset_name is not None and eval_type is not None:
        agg = (await db.execute(
            select(EvalResult).where(
                EvalResult.experiment_id == leader.id,
                EvalResult.seed_group_id == seed_group_id,
                EvalResult.is_aggregate.is_(True),
                EvalResult.dataset_name == dataset_name,
                EvalResult.eval_type == eval_type,
            ).order_by(EvalResult.created_at.desc()).limit(1)
        )).scalar_one_or_none()
        if agg is not None:
            aggregate_eval_result_id = int(agg.id)

    rows: list[SeedGroupChildEvalResult] = []
    for child in children:
        child_results = (await db.execute(
            select(EvalResult).where(
                EvalResult.experiment_id == child.id,
                EvalResult.is_aggregate.is_(False),
                *(
                    [EvalResult.dataset_name == dataset_name]
                    if dataset_name is not None else []
                ),
                *(
                    [EvalResult.eval_type == eval_type]
                    if eval_type is not None else []
                ),
            ).order_by(EvalResult.created_at.desc())
        )).scalars().all()
        if not child_results:
            # Picked-data-provenance rule — still surface the child
            # so the user can see WHY a seed is missing from the
            # mean (eval may have failed even though training
            # completed). Empty metrics dict signals "no eval yet".
            rows.append(SeedGroupChildEvalResult(
                eval_result_id=-1,
                experiment_id=int(child.id),
                seed_value=child.seed_value,
                experiment_status=str(child.status.value),
                metrics={},
                pass_rate=None,
            ))
            continue
        for er in child_results:
            rows.append(SeedGroupChildEvalResult(
                eval_result_id=int(er.id),
                experiment_id=int(child.id),
                seed_value=child.seed_value,
                experiment_status=str(child.status.value),
                metrics=dict(er.metrics or {}),
                pass_rate=er.pass_rate,
            ))

    rows.sort(key=lambda r: (r.seed_value if r.seed_value is not None else 0))

    return SeedGroupDrillDownResponse(
        seed_group_id=seed_group_id,
        dataset_name=dataset_name or "",
        eval_type=eval_type or "",
        aggregate_eval_result_id=aggregate_eval_result_id,
        leader_experiment_id=int(leader.id),
        children=rows,
    )


@router.get("/safety-scorecard/{experiment_id}")
async def safety_scorecard(
    project_id: int,
    experiment_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Generate safety scorecard for an experiment."""
    try:
        return await generate_safety_scorecard(db, project_id, experiment_id)
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.get("/compare")
async def compare_two_experiments(
    project_id: int,
    a: int,
    b: int,
    dataset_name: str | None = None,
    eval_a: int | None = None,
    eval_b: int | None = None,
    cross_variant: bool = False,
    base_dataset_name: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Side-by-side eval comparison for two experiments (E3).

    ``base_dataset_name`` (opt-in): with one side a baseline run, read the base side on that label (another
    prompt-format variant of the same eval-set version; implies ``cross_variant``). 400 without a baseline side.

    Eval sets (hardening Phase 3, optional): ``dataset_name`` (e.g.
    ``eval_set:fresh@v1+native``) compares each run's newest eval on exactly
    that set; ``eval_a`` / ``eval_b`` pick result ids. Default: the newest
    eval on a built-in set, as before. Different set / version / variant →
    ``row_evidence.verdict = not_comparable`` with the reason. ``cross_variant=true`` (opt-in): two
    variants of the SAME eval-set version (same content hash) are paired on the rows both evaluated,
    labelled ``row_evidence.cross_variant`` (both the model and the prompt differ); without it such a
    pair stays refused, its difference marked ``cross_variant_available``.

    Returns per-metric deltas, failure-cluster diff (only-in-A,
    only-in-B, shared with delta), and a config diff (primary fields
    always present, other changed fields surfaced). The ``regressed``
    flag fires when B's pass_rate is below A's — drives the
    "Fix the gap" CTA in the comparison page.

    Epic W1 (additive): ``row_evidence`` pairs the two evals' per-row
    scores by row key — rows better / worse / same for B vs A, the 95%
    interval of the mean per-row change, rows only in A / only in B, and
    a verdict (better / worse / within_noise / too_few_rows /
    not_comparable). Different answer key, judge or scoring mode →
    ``not_comparable`` with the differences listed and a ``rescore``
    offer (the lift check on the older run). Each side carries
    ``provenance`` (eval result id, split version, judge, scoring).

    Epic W2 (additive): ``row_evidence.sizing`` (and each
    ``metrics[].sizing``) gives the smallest change the paired rows
    reliably show (95% confidence, 80% power) and the rows a 5-pt change
    needs, with a plain ``line``.

    400 — same experiment passed for a + b (no comparison to make).
    404 — either experiment missing / not in the project.
    """
    if a == b:
        raise HTTPException(
            400, "Pick two different experiments — comparing an experiment to itself is a no-op."
        )

    from app.services.experiment_comparison_service import CompareRequestError, compare_experiments

    try:
        return await compare_experiments(
            db, project_id=project_id, exp_a_id=a, exp_b_id=b,
            dataset_name=dataset_name or None, eval_a_id=eval_a, eval_b_id=eval_b,
            allow_cross_variant=bool(cross_variant), base_dataset_name=base_dataset_name or None,
        )
    except CompareRequestError as e:
        raise HTTPException(400, str(e))
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.get("/{eval_result_id}/failure-clusters")
async def failure_clusters(
    project_id: int,  # noqa: ARG001 — scoped by router prefix, used for route matching
    eval_result_id: int,
    max_failures: int = 200,
    max_exemplars_per_cluster: int = 3,
    db: AsyncSession = Depends(get_db),
):
    """Cluster row-level eval failures by `(reason_code, output_pattern)` (P12)."""
    from app.services.failure_cluster_service import cluster_eval_result_failures

    try:
        return await cluster_eval_result_failures(
            db,
            eval_result_id=eval_result_id,
            max_failures=max_failures,
            max_exemplars_per_cluster=max_exemplars_per_cluster,
        )
    except ValueError as exc:
        detail = str(exc)
        if detail == "eval_result_not_found":
            raise HTTPException(404, detail) from exc
        raise HTTPException(400, detail) from exc


@router.get("/{eval_result_id}/reroute-analysis")
async def get_reroute_analysis(
    project_id: int,
    eval_result_id: int,
    refresh: bool = False,
    db: AsyncSession = Depends(get_db),
):
    """USER-SUCCESS Epic 7 Phase 7a — post-eval decision-engine analysis.

    Inspects the eval, the project brief, and the gold-set shape and
    returns a categorical reroute recommendation
    (try_rag / try_prompt_engineering / expand_data / stay_the_course)
    plus the three signal verdicts that drove it.

    Result is cached on ``EvalResult.details["reroute_analysis"]``.
    Pass ``?refresh=true`` to recompute and overwrite the cache.
    """
    from app.models.experiment import EvalResult, Experiment
    from app.services.post_eval_decision_engine_service import (
        analyze_eval_for_reroute,
    )

    eval_result = await db.get(EvalResult, eval_result_id)
    if eval_result is None:
        raise HTTPException(404, f"EvalResult {eval_result_id} not found")
    experiment = await db.get(Experiment, eval_result.experiment_id)
    if experiment is None:
        raise HTTPException(404, "experiment_not_found")
    if experiment.project_id != project_id:
        raise HTTPException(400, "eval_result_not_in_project")

    try:
        return await analyze_eval_for_reroute(
            db,
            eval_result_id=eval_result_id,
            use_cache=not refresh,
        )
    except ValueError as exc:
        detail = str(exc)
        if detail in {"eval_result_not_found", "project_not_found", "experiment_not_found"}:
            raise HTTPException(404, detail) from exc
        raise HTTPException(400, detail) from exc


@router.post("/remediation-plans/generate", status_code=201)
async def generate_eval_remediation_plan(
    project_id: int,
    req: RemediationPlanGenerateRequest,
    db: AsyncSession = Depends(get_db),
):
    """Generate and persist a remediation plan from evaluation failures."""
    try:
        return await generate_remediation_plan(
            db,
            project_id=project_id,
            experiment_id=req.experiment_id,
            evaluation_result_id=req.evaluation_result_id,
            max_failures=req.max_failures,
        )
    except RemediationPlanBlockedError as e:
        raise HTTPException(e.status_code, e.detail)
    except ValueError as e:
        detail = str(e)
        status_code = 404 if "not found" in detail.lower() else 400
        raise HTTPException(status_code, detail)


@router.get("/remediation-plans", response_model=RemediationPlanIndexResponse)
async def list_eval_remediation_plans(
    project_id: int,
    experiment_id: int | None = None,
    evaluation_result_id: int | None = None,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    """List persisted remediation plans for project/experiment/evaluation scopes."""
    try:
        plans = await list_remediation_plan_index(
            db,
            project_id=project_id,
            experiment_id=experiment_id,
            evaluation_result_id=evaluation_result_id,
            limit=limit,
        )
        return RemediationPlanIndexResponse(
            project_id=project_id,
            count=len(plans),
            plans=plans,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/remediation-plans/{plan_id}")
async def get_eval_remediation_plan(
    project_id: int,
    plan_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Fetch a previously generated remediation plan by plan id."""
    payload = await get_remediation_plan(
        db,
        project_id=project_id,
        plan_id=plan_id,
    )
    if payload is None:
        raise HTTPException(404, f"Remediation plan '{plan_id}' not found in project {project_id}")
    return payload


# ── Active-learning recommender (Theme 8 Epic 2) ────────────────────


class ActiveLearningPromoteRequest(BaseModel):
    row_indexes: list[int] = Field(
        default_factory=list,
        description=(
            "Row indexes (into the eval result's predictions array) "
            "to promote into the synthetic training dataset. The "
            "service ignores duplicates / out-of-range indexes; "
            "already-promoted rows are reported as skipped."
        ),
    )


@router.get("/active-learning/{experiment_id}/proposal")
async def get_active_learning_proposal(
    project_id: int,
    experiment_id: int,
    max_rows: int = DEFAULT_PROPOSE_ROWS,
    db: AsyncSession = Depends(get_db),
):
    """Propose up to `max_rows` failed eval rows for the given
    experiment, ranked by failure severity. Used by the
    'Add these N examples to improve most' panel on the Eval tab."""
    capped = max(1, min(MAX_PROPOSE_ROWS, int(max_rows or DEFAULT_PROPOSE_ROWS)))
    return await propose_active_learning_batch(
        db,
        project_id=project_id,
        experiment_id=experiment_id,
        max_rows=capped,
    )


@router.post("/active-learning/{experiment_id}/promote", status_code=201)
async def promote_active_learning_rows(
    project_id: int,
    experiment_id: int,
    data: ActiveLearningPromoteRequest,
    db: AsyncSession = Depends(get_db),
):
    """Append the selected rows' gold answers to the project's
    SYNTHETIC dataset JSONL. Idempotent — re-running with the same
    indexes is a no-op."""
    try:
        result = await promote_active_learning_batch(
            db,
            project_id=project_id,
            experiment_id=experiment_id,
            row_indexes=list(data.row_indexes or []),
        )
    except ValueError as e:
        detail = str(e)
        if detail.startswith("project_not_found:") or detail.startswith("eval_result_not_found:"):
            raise HTTPException(404, detail)
        raise HTTPException(400, detail)
    return {
        "status": "ok",
        "experiment_id": experiment_id,
        **result,
    }


# ── Per-cluster failure explanations (Theme 8 Epic 3) ───────────────


@router.post("/{eval_result_id}/clusters/{cluster_id}/explain", status_code=200)
async def explain_failure_cluster_endpoint(
    project_id: int,
    eval_result_id: int,
    cluster_id: str,
    force: bool = False,
    max_exemplars: int = 5,
    judge_model: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Generate (or return cached) a one-line LLM-judge explanation
    for a failure cluster. Used by the Eval tab's
    `FailureClustersPanel` when the user expands a cluster.

    Returns 200 with `status="judge_unavailable"` when no judge
    model is configured — the UI then renders a soft fallback
    rather than breaking the expand interaction.
    """
    # Local import to avoid the circular dep at module load time
    # (cluster_explanation_service depends on evaluation_service).
    from app.services.cluster_explanation_service import (
        explain_failure_cluster,
    )

    try:
        payload = await explain_failure_cluster(
            db,
            project_id=project_id,
            eval_result_id=eval_result_id,
            cluster_id=cluster_id,
            max_exemplars=max(1, min(20, int(max_exemplars))),
            force_refresh=bool(force),
            judge_model=judge_model,
        )
    except ValueError as e:
        detail = str(e)
        if detail.startswith("eval_result_not_found:"):
            raise HTTPException(404, detail)
        raise HTTPException(400, detail)
    return {
        "project_id": project_id,
        "eval_result_id": eval_result_id,
        **payload,
    }


@router.post("/{eval_result_id}/clusters/{cluster_id}/augment", status_code=200)
async def augment_failure_cluster_endpoint(
    project_id: int,
    eval_result_id: int,
    cluster_id: str,
    target_count: int = 30,
    backend: str | None = None,
    async_job: bool = False,
    db: AsyncSession = Depends(get_db),
):
    """Generate cluster-targeted synthetic training data for a
    specific failure cluster (USER-SUCCESS Epic 2b).

    Calls the CLUSTER_TARGETED playbook for the project's recipe with
    the cluster's exemplars + reason code as context. Generated rows
    land in the project's synthetic dataset with provenance
    ``synth_source = "playbook:<recipe>:cluster_targeted:cluster=<cluster_id>"``
    and ``review_status = "pending"`` so they pass through the synth
    review queue before entering training.

    Returns the PlaybookResult dict (rows + backend_used +
    elapsed_sec + prompt_snippet).

    Hardening — pass ``?async_job=true`` to fire the generation as a
    background Job. Endpoint returns 202 + Job stub immediately; the
    bell tracks progress with an elapsed-time heartbeat and flips to
    FAILED when 0 rows are produced (silent-failure guard).

    503 when no synth backend is reachable. 404 when the eval /
    cluster / project isn't found. 400 for everything else.
    """
    from app.services.active_learning_service import augment_from_cluster
    from app.services.synth_backends import SynthBackendError

    if target_count < 1 or target_count > 500:
        raise HTTPException(400, "target_count must be between 1 and 500")

    if async_job:
        import asyncio
        import time

        from fastapi.responses import JSONResponse

        from app.services.jobs_service import (
            JobProgressHandle,
            serialize_job,
            start_job,
        )

        async def _runner(handle: JobProgressHandle) -> dict:
            # Elapsed-time heartbeat — matches the synth-playbook
            # pattern so the bell never sits on a stale message
            # while Ollama / the teacher backend is mid-call.
            started = time.monotonic()
            stop_heartbeat = asyncio.Event()

            async def _heartbeat() -> None:
                while not stop_heartbeat.is_set():
                    try:
                        await asyncio.wait_for(
                            stop_heartbeat.wait(), timeout=5.0,
                        )
                        return
                    except asyncio.TimeoutError:
                        elapsed = int(time.monotonic() - started)
                        await handle.set_progress(
                            message=(
                                f"Augmenting cluster {cluster_id} "
                                f"({target_count} rows) · {elapsed}s elapsed"
                            ),
                        )

            heartbeat_task = asyncio.create_task(_heartbeat())
            try:
                await handle.set_progress(
                    message=(
                        f"Augmenting cluster {cluster_id} · "
                        f"{target_count} rows requested"
                    ),
                )
                from app.database import async_session_factory

                async with async_session_factory() as runner_db:
                    result = await augment_from_cluster(
                        runner_db,
                        project_id=project_id,
                        eval_result_id=eval_result_id,
                        cluster_id=cluster_id,
                        target_count=target_count,
                        backend=backend,
                    )
                    await runner_db.commit()
            finally:
                stop_heartbeat.set()
                try:
                    await heartbeat_task
                except Exception:  # noqa: BLE001 — heartbeat best-effort
                    pass

            row_count = len(result.get("rows") or [])
            backend_used = result.get("backend_used") or "auto"
            elapsed_sec = result.get("elapsed_sec") or 0
            prompt_snippet = result.get("prompt_snippet") or ""

            # 0-rows-succeeded is a silent failure (parse / validate
            # rejected everything). Raise so the Job lands as FAILED
            # with an actionable diagnostic — matches the synth
            # playbook guard from earlier.
            if row_count == 0:
                raise RuntimeError(
                    f"Cluster-augment produced 0 accepted rows via "
                    f"{backend_used} in {elapsed_sec:.1f}s. The LLM "
                    f"returned output that didn't parse OR every "
                    f"generated row failed cluster validation (e.g. "
                    f"hard-negative emitted with the target class "
                    f"again). Check the server logs for the backend's "
                    f"raw response. Prompt (first 200 chars): "
                    f"{prompt_snippet[:200]!r}"
                )
            await handle.set_progress(
                fraction=1.0,
                message=(
                    f"Generated {row_count} rows via {backend_used} "
                    f"in {elapsed_sec:.1f}s · queued for review"
                ),
            )
            return {
                "rows_generated": row_count,
                "backend_used": backend_used,
                "elapsed_sec": elapsed_sec,
                "cluster_id": cluster_id,
                "eval_result_id": eval_result_id,
                "target_count": target_count,
            }

        job = await start_job(
            db,
            kind="synth_augment_from_cluster",
            title=(
                f"Augment cluster {cluster_id[:16]} · "
                f"{target_count} rows"
            ),
            runner=_runner,
            project_id=project_id,
            params={
                "eval_result_id": eval_result_id,
                "cluster_id": cluster_id,
                "target_count": target_count,
                "backend": backend,
            },
        )
        return JSONResponse(
            status_code=202,
            content=serialize_job(job),
        )

    try:
        return await augment_from_cluster(
            db,
            project_id=project_id,
            eval_result_id=eval_result_id,
            cluster_id=cluster_id,
            target_count=target_count,
            backend=backend,
        )
    except SynthBackendError as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        message = str(e)
        if "not found" in message.lower():
            raise HTTPException(404, message)
        raise HTTPException(400, message)


# ── "Did SFT help?" lift summary (Theme 8 Epic 4) ───────────────────


@router.get("/summary")
async def get_eval_summary(
    project_id: int,
    experiment_id: int | None = None,
    db: AsyncSession = Depends(get_db),
):
    """The Eval tab's default card: better than the base model? by how
    much? five failing examples. ``experiment_id`` defaults to the latest
    completed trained run.

    Epic W2 (additive): ``sizing`` is a conservative (unpaired) bound for
    comparing two runs on the run's test rows — the smallest gap reliably
    detectable at 95% confidence / 80% power and the rows a 5-pt change
    needs; ``evidence.sizing`` is the paired figure for the lift. Both carry a plain ``line``; null without per-row scores."""
    from app.services.eval_summary_service import build_eval_summary

    summary = await build_eval_summary(db, project_id, experiment_id=experiment_id)
    judge = summary.get("judge") if isinstance(summary, dict) else None
    if isinstance(judge, dict) and judge.get("judge"):
        # Judge calibration V4: how far this judge can be trusted (additive; never fails the summary).
        try:
            import asyncio

            from app.services import eval_judge_calibration_service as ecal

            project = await db.get(Project, project_id)
            live = await ecal.live_result_ids(db, project_id)
            judge["trust"] = await asyncio.to_thread(
                ecal.trust_for, project_id, str(judge["judge"]), getattr(project, "runtime_config", None), "verdict", live,
            )
        except Exception:  # noqa: BLE001
            pass
    return summary


@router.get("/{eval_result_id}/predictions")
async def get_eval_predictions(
    project_id: int,
    eval_result_id: int,
    offset: int = 0,
    limit: int = 50,
    judged_only: bool = False,
    db: AsyncSession = Depends(get_db),
):
    """Every scored row of one eval (``eval_predictions/<id>.jsonl``), paginated (``limit`` <= 500):
    prompt, reference, prediction, the judge's verdict / score / reason and rubric pass, the judge label
    and the ``row_scores`` key. ``available`` is false for an eval stored before rows were kept."""
    import asyncio

    from app.models.experiment import EvalResult, Experiment
    from app.services import eval_predictions_service

    found = (
        await db.execute(
            select(EvalResult.id).join(Experiment, Experiment.id == EvalResult.experiment_id)
            .where(EvalResult.id == eval_result_id, Experiment.project_id == project_id)
        )
    ).scalar_one_or_none()
    if found is None:
        raise HTTPException(404, "eval_result_not_found")
    if offset < 0 or not 1 <= limit <= eval_predictions_service.PAGE_MAX:
        raise HTTPException(400, f"offset must be >= 0 and limit between 1 and {eval_predictions_service.PAGE_MAX}.")
    return await asyncio.to_thread(
        eval_predictions_service.read_page, project_id, eval_result_id, offset=offset, limit=limit, judged_only=judged_only,
    )


class CheckSeedsRequest(BaseModel):
    experiment_id: int
    num_seeds: int = Field(3, ge=2, le=10)


class LiftCheckRequest(BaseModel):
    experiment_id: int
    # Checked decoding for this lift check (both the base-model and the fine-tuned evals use it);
    # omitted / null = the project's setting.
    checked_decoding: dict[str, Any] | None = None

    @field_validator("checked_decoding")
    @classmethod
    def _valid_checked_decoding(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        from app.services.checked_decoding_service import normalize_policy

        return normalize_policy(value)  # PolicyError is a ValueError -> 422


@router.post("/summary/lift-check", status_code=202)
async def rerun_lift_check(
    project_id: int,
    data: LiftCheckRequest,
    db: AsyncSession = Depends(get_db),
):
    """Run (or re-run) the lift check for a trained run as a background Job:
    base model + fine-tuned run on the test examples, paired row by row —
    the same Job the training watcher spawns. Re-running picks up a judge
    model configured since (``answer_judge_service``) and re-evaluates the
    base model when its cached result was not judged by the same judge.
    ``checked_decoding`` overrides the project's checked-decoding setting for
    both evals (a cached base result is reused only under the same policy);
    422 when it is enabled for a run trained with retrieved passages (the
    passages comparison has no checked decoding; with only the project
    setting on, the Job result carries ``checked_decoding.skipped =
    "run_type_unsupported"``).
    409 when a lift check for that run is already queued or running."""
    from app.models.experiment import Experiment
    from app.services.post_training_eval_service import (
        checked_decoding_unsupported_reason,
        is_seed_group_leader,
        start_post_training_lift_job,
    )

    if data.checked_decoding is not None and data.checked_decoding.get("enabled"):
        exp = await db.get(Experiment, data.experiment_id)
        if exp is not None and exp.project_id == project_id and not is_seed_group_leader(exp):
            reason = checked_decoding_unsupported_reason(exp)
            if reason is not None:
                raise HTTPException(
                    422,
                    f"Checked decoding can't apply to run #{data.experiment_id}: it was trained with retrieved "
                    "passages, and that lift check is scored by the passages comparison, which has no "
                    "checked decoding. Re-run without checked decoding.",
                )
    extra = {"checked_decoding": data.checked_decoding} if data.checked_decoding is not None else {}
    result = await start_post_training_lift_job(
        db, project_id=project_id, experiment_id=data.experiment_id, manual=True, **extra
    )
    await db.commit()
    if not result.get("started"):
        reason = str(result.get("skipped_reason") or "unknown")
        if reason == "already_running":
            raise HTTPException(
                409, f"A lift check for run #{data.experiment_id} is already running (job #{result.get('job_id')})."
            )
        status = 404 if reason == "experiment_missing" else 400
        raise HTTPException(status, f"Lift check not started: {reason}")
    return result


@router.post("/summary/check-seeds", status_code=201)
async def check_lift_across_seeds(
    project_id: int,
    data: CheckSeedsRequest,
    db: AsyncSession = Depends(get_db),
):
    """The multi-seed option for the lift check: re-train ``experiment_id``'s
    exact config with ``num_seeds`` different seeds as one seed group. When
    the group finishes, the automatic lift check scores every seed against
    the base model and reports whether the lift holds across seeds (the
    row-level "within noise" check only covers which rows were sampled).
    Returns the new leader run; the bell tracks training and the check."""
    from app.api.training import start as start_experiment
    from app.models.experiment import Experiment
    from app.services.training_service import create_experiment

    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, f"Project {project_id} not found")
    original = (
        await db.execute(
            select(Experiment).where(
                Experiment.id == data.experiment_id, Experiment.project_id == project_id
            )
        )
    ).scalar_one_or_none()
    if original is None:
        raise HTTPException(404, f"Experiment {data.experiment_id} not found")
    config = dict(original.config or {})
    if config.get("is_baseline") is True:
        raise HTTPException(400, "Pick a trained run, not the base-model baseline.")
    # Same recipe, N seeds. Drop the launch-time stamps and any seed-group
    # marker so the clone fans out fresh.
    for key in ("_runtime", "_warm_start", "_curriculum_auto_defaulted", "_auto_rag_auto_defaulted", "_seed_group"):
        config.pop(key, None)
    config["num_seeds"] = int(data.num_seeds)
    config["seeds"] = None
    name = f"{original.name} · {data.num_seeds} seeds"[:255]
    try:
        leader = await create_experiment(
            db,
            project_id,
            name,
            str(original.base_model),
            config,
            f"Multi-seed lift check of run #{original.id}.",
            original.training_mode,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    await db.commit()
    start_result = await start_experiment(project_id, leader.id, db)
    return {
        "status": "training_started",
        "experiment_id": leader.id,
        "experiment_name": leader.name,
        "source_experiment_id": original.id,
        "num_seeds": data.num_seeds,
        "start_result": start_result,
    }


@router.get("/sft-lift-summary")
async def get_sft_lift_summary(
    project_id: int,
    experiment_id: int | None = None,
    dataset_name: str | None = None,
    base_dataset_name: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Compute the baseline → trained lift summary for this project.
    ``base_dataset_name`` (optional, with ``dataset_name``): the base leg's label when it ran on another
    prompt-format variant of the same eval-set version (paired on the shared rows, labelled ``cross_variant``:
    both the model and the prompt differ); another set / version stays ``not_comparable``.
    ``dataset_name`` (optional, e.g. ``eval_set:fresh@v1+native``) pairs the
    two evals on exactly that eval set + version + variant (``not_comparable``
    with a reason otherwise); default = the built-in sets, as before.
    Used by the Eval tab's "Did SFT help?" panel. Returns
    `status="no_baseline"` / `"no_trained"` / `"no_overlap"` when
    the comparison can't be built — never 404 unless the project is
    missing — so the UI can render an informative fallback."""
    from app.services.sft_lift_summary_service import compute_sft_lift_summary

    try:
        return await compute_sft_lift_summary(
            db, project_id, experiment_id=experiment_id,
            **({"dataset_name": dataset_name} if dataset_name else {}),
            **({"base_dataset_name": base_dataset_name} if base_dataset_name else {}),
        )
    except ValueError as e:
        detail = str(e)
        if detail.startswith("project_not_found:"):
            raise HTTPException(404, detail)
        raise HTTPException(400, detail)


@router.get("/student-teacher-comparison/{experiment_id}")
async def get_student_teacher_comparison(
    project_id: int,
    experiment_id: int,
    teacher_run_id: int | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Compare a student experiment's eval results against a teacher baseline
    run (Track 1 Epic A slice 3). Returns `quality_retained = student/teacher`
    per metric + per slice. Reuses stored EvalResult rows — no new model calls.

    `?teacher_run_id=` overrides the teacher resolved from the student
    experiment's config or the project's eval pack. Non-ready states come back
    as `status` (`no_teacher_baseline` / `no_student_eval` / `no_teacher_eval`
    / `no_overlap`) so the UI renders a soft fallback; 404 only for a missing
    project or experiment."""
    from app.services.student_teacher_comparison_service import (
        compute_student_teacher_comparison,
    )

    try:
        return await compute_student_teacher_comparison(
            db, project_id, experiment_id, teacher_baseline_run_id=teacher_run_id
        )
    except ValueError as e:
        detail = str(e)
        if detail.startswith(("project_not_found:", "experiment_not_found:")):
            raise HTTPException(404, detail)
        raise HTTPException(400, detail)


@router.get("/frontier-comparison/{experiment_id}")
async def get_frontier_comparison(
    project_id: int,
    experiment_id: int,
    frontier_model_id: str | None = None,
    frontier_run_id: int | None = None,
    db: AsyncSession = Depends(get_db),
):
    """SLM-vs-frontier benchmark report (Track 1 Epic D): "X% as good as
    gpt-4o-mini at Y% cost, Z× latency" + a per-metric table.

    Quality is a pure ratio over stored EvalResult rows and needs a frontier
    baseline eval on the same set (resolved from `?frontier_run_id=`, the
    experiment's `config.frontier_baseline_run_id`, or the eval pack); without
    one it soft-falls-back to `no_frontier_eval` (we never fabricate quality).
    Cost + latency always render with explicit provenance (published frontier
    reference vs the project's benchmark-sweep estimate). `?frontier_model_id=`
    picks the frontier model (default gpt-4o-mini). 404 only for a missing
    project or experiment."""
    from app.services.frontier_comparison_service import compute_frontier_comparison

    try:
        return await compute_frontier_comparison(
            db,
            project_id,
            experiment_id,
            frontier_model_id=frontier_model_id,
            frontier_baseline_run_id=frontier_run_id,
        )
    except ValueError as e:
        detail = str(e)
        if detail.startswith(("project_not_found:", "experiment_not_found:")):
            raise HTTPException(404, detail)
        raise HTTPException(400, detail)
