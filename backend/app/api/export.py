"""Export API routes."""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.export import ExportFormat
from app.schemas.export import (
    OptimizationMatrixRunResponse,
    OptimizationMatrixStartRequest,
    OptimizationRequest,
    OptimizationResponse,
)
from app.services.deployment_target_service import (
    default_deployment_targets_for_format,
    list_deployment_targets,
)
from app.services.export_service import (
    build_export_deploy_plan,
    create_export,
    execute_export_deploy_plan,
    get_optimization_matrix_recommendations,
    get_optimization_matrix_run,
    list_exports,
    optimize_for_target,
    run_export,
    start_optimization_matrix_run,
    validate_export_deployment,
)
from app.services.serve_runtime_service import (
    get_serve_run_status,
    start_serve_run,
    stop_serve_run,
)
from app.services.serve_service import build_export_serve_plan, select_serve_template

router = APIRouter(prefix="/projects/{project_id}/export", tags=["Export"])


class ExportCreateRequest(BaseModel):
    experiment_id: int
    export_format: ExportFormat
    quantization: str | None = None


class ExportRunRequest(BaseModel):
    eval_report: dict | None = None
    safety_scorecard: dict | None = None
    benchmark_report: dict | None = None
    deployment_targets: list[str] | None = None
    run_smoke_tests: bool = True


class ExportPublishHubRequest(BaseModel):
    repo_id: str
    private: bool = False
    token: str | None = None
    license: str | None = "mit"
    commit_message: str | None = None


class ExportSmokeTestRequest(BaseModel):
    prompt: str | None = None


class ExportDeploymentValidateRequest(BaseModel):
    deployment_targets: list[str] | None = None
    run_smoke_tests: bool = True


class ExportServePlanRequest(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    smoke_test_prompt: str = "Hello from BrewSLM!"
    target_ids: list[str] | None = None


class ExportServeRunStartRequest(ExportServePlanRequest):
    template_id: str


class ExportDeployPlanRequest(BaseModel):
    target_id: str
    endpoint_name: str | None = None
    region: str | None = None
    instance_type: str | None = None


class ExportDeployExecuteRequest(BaseModel):
    target_id: str
    endpoint_name: str | None = None
    region: str | None = None
    instance_type: str | None = None
    dry_run: bool = True
    hf_token: str | None = None
    managed_api_url: str | None = None
    managed_api_token: str | None = None
    sagemaker_role_arn: str | None = None
    sagemaker_image_uri: str | None = None
    sagemaker_model_data_url: str | None = None


_WEIGHTLESS_WHY = {
    "simulated_run": "a simulated run",
    "baseline_experiment": "a baseline run scores the base model and trains nothing",
}


async def _refuse_weightless_run(db: AsyncSession, project_id: int, experiment_id: int) -> None:
    """400 for a run with nothing to package (simulated, or no saved weights): the same rule as the
    eval summary's ``_INTRINSIC_SKIP_REASONS``. A baseline run (a base-model eval, no training) saves no
    weights either, so it is refused the same way (7h follow-up, gap G2); one that does hold weights is
    left to the export. An unknown run falls through to the usual 404."""
    from app.models.experiment import Experiment
    from app.models.project import Project
    from app.services.eval_summary_service import _INTRINSIC_SKIP_REASONS
    from app.services.post_training_eval_service import _model_dir_has_weights, auto_lift_skip_reason

    exp = await db.get(Experiment, experiment_id)
    if exp is None or exp.project_id != project_id:
        return
    reason = auto_lift_skip_reason(exp, await db.get(Project, project_id), manual=True)
    weightless_baseline = reason == "baseline_experiment" and not _model_dir_has_weights(exp.output_dir)
    if reason in _INTRINSIC_SKIP_REASONS or weightless_baseline:
        raise HTTPException(400, {
            "error_code": "RUN_HAS_NO_WEIGHTS",
            "message": (
                f"Run #{experiment_id} has no model weights to export "
                f"({_WEIGHTLESS_WHY.get(reason or '', 'it saved none')}). "
                "Train a real run and export that one."
            ),
            "metadata": {"experiment_id": experiment_id, "reason": reason},
        })


@router.post("/create", status_code=201)
async def create(
    project_id: int,
    req: ExportCreateRequest,
    db: AsyncSession = Depends(get_db),
):
    """Create a new export."""
    await _refuse_weightless_run(db, project_id, req.experiment_id)
    try:
        export = await create_export(
            db, project_id, req.experiment_id, req.export_format, req.quantization,
        )
        return {
            "id": export.id,
            "format": export.export_format.value,
            "status": export.status.value,
            "output_path": export.output_path,
            "file_size_bytes": export.file_size_bytes,
        }
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.post("/{export_id}/run")
async def run(
    project_id: int,
    export_id: int,
    req: ExportRunRequest | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Execute the export process."""
    payload = req or ExportRunRequest()
    try:
        export = await run_export(
            db,
            project_id,
            export_id,
            payload.eval_report,
            payload.safety_scorecard,
            benchmark_report=payload.benchmark_report,
            deployment_targets=payload.deployment_targets,
            run_smoke_tests=bool(payload.run_smoke_tests),
        )
        return {
            "id": export.id,
            "status": export.status.value,
            "output_path": export.output_path,
            "run_id": (export.manifest or {}).get("run_id"),
            "file_size_bytes": export.file_size_bytes,
            "manifest": export.manifest,
            "deployment": (export.manifest or {}).get("deployment"),
        }
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.post("/{export_id}/publish-hub")
async def publish_hub(
    project_id: int,
    export_id: int,
    req: ExportPublishHubRequest,
    db: AsyncSession = Depends(get_db),
):
    """Publish a completed Hugging Face-format export to the Hugging Face
    Hub (model/ as the repo root, manifest + release notes under brewslm/).
    The token is used for this call only, never stored."""
    from app.services.hub_publish_service import HubPublishError, publish_export_to_hub

    try:
        return await publish_export_to_hub(
            db,
            project_id,
            export_id,
            repo_id=req.repo_id,
            private=req.private,
            token=req.token,
            license=req.license,
            commit_message=req.commit_message,
        )
    except HubPublishError as e:
        raise HTTPException(400, str(e))
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:  # noqa: BLE001 — hub/network errors, reported as-is
        raise HTTPException(502, f"Hugging Face Hub refused the publish: {e}")


@router.post("/{export_id}/smoke-test")
async def smoke_test_export(
    project_id: int,
    export_id: int,
    req: ExportSmokeTestRequest | None = None,
    async_job: bool = False,
    db: AsyncSession = Depends(get_db),
):
    """Opt-in smoke test of a completed GGUF export on the configured Ollama (``OLLAMA_HOST``, shared
    with synthetic data and the judge): a temporary model from the package's Modelfile answers one
    prompt, then is removed. Inline: 200 with ``ok: false`` + ``message`` when Ollama is unreachable or
    the model fails. ``?async_job=true``: 202 + an ``export_smoke_test`` Job (the UI's path); the Job
    fails with that message when the test fails. Either way the result lands on the export manifest as
    ``smoke_test``. 400 for a non-GGUF / unfinished export; 404 for an unknown export."""
    from app.services.export_service import (
        SmokeTestUnsupported,
        check_export_smoke_testable,
        run_export_smoke_test,
    )

    prompt = req.prompt if req else None
    if not async_job:
        try:
            return await run_export_smoke_test(db, project_id, export_id, prompt=prompt)
        except SmokeTestUnsupported as e:
            raise HTTPException(400, str(e))
        except ValueError as e:
            raise HTTPException(404, str(e))

    try:
        await check_export_smoke_testable(db, project_id, export_id)
    except SmokeTestUnsupported as e:
        raise HTTPException(400, str(e))
    except ValueError as e:
        raise HTTPException(404, str(e))

    from fastapi.responses import JSONResponse

    from app.database import async_session_factory
    from app.services.jobs_service import JobProgressHandle, serialize_job, start_job

    async def _runner(handle: JobProgressHandle) -> dict:
        async def progress(fraction: float, message: str) -> None:
            await handle.set_progress(fraction=fraction, message=message)

        async with async_session_factory() as session:
            result = await run_export_smoke_test(session, project_id, export_id, prompt=prompt, progress=progress)
            await session.commit()
        if not result.get("ok"):
            # Recorded on the manifest above; the Job says it failed (never a silent "Done").
            raise RuntimeError(result.get("message") or "The smoke test failed.")
        return result

    job = await start_job(
        db,
        kind="export_smoke_test",
        title=f"Smoke test export #{export_id} · project #{project_id}",
        runner=_runner,
        project_id=project_id,
        params={"project_id": project_id, "export_id": export_id, "prompt": prompt},
    )
    return JSONResponse(status_code=202, content=serialize_job(job))


@router.get("/deployment-targets")
async def deployment_targets(
    project_id: int,
    export_format: ExportFormat | None = None,
    db: AsyncSession = Depends(get_db),
):
    """List Deployment Target SDK catalog and format-specific defaults."""
    # Project id is retained for consistency and future project-aware target policy.
    _ = db, project_id
    payload = list_deployment_targets(export_format=export_format)
    if export_format is not None:
        payload["default_target_ids"] = default_deployment_targets_for_format(export_format)
    return payload


@router.post("/{export_id}/deployment-validate")
async def validate_deployment(
    project_id: int,
    export_id: int,
    req: ExportDeploymentValidateRequest | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Run deployment target validation/smoke checks on an existing export run."""
    payload = req or ExportDeploymentValidateRequest()
    try:
        report = await validate_export_deployment(
            db,
            project_id,
            export_id,
            deployment_targets=payload.deployment_targets,
            run_smoke_tests=bool(payload.run_smoke_tests),
        )
        return {
            "export_id": export_id,
            "project_id": project_id,
            "deployment": report,
        }
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.post("/{export_id}/deploy-as-api")
async def build_deploy_plan(
    project_id: int,
    export_id: int,
    req: ExportDeployPlanRequest,
    db: AsyncSession = Depends(get_db),
):
    """Build managed API deploy plan or mobile SDK reference bundle from an export run."""
    try:
        return await build_export_deploy_plan(
            db,
            project_id=project_id,
            export_id=export_id,
            target_id=req.target_id,
            endpoint_name=req.endpoint_name,
            region=req.region,
            instance_type=req.instance_type,
        )
    except ValueError as e:
        detail = str(e)
        if "not found" in detail:
            raise HTTPException(404, detail)
        raise HTTPException(400, detail)


@router.post("/{export_id}/deploy-as-api/execute")
async def execute_deploy_plan(
    project_id: int,
    export_id: int,
    req: ExportDeployExecuteRequest,
    db: AsyncSession = Depends(get_db),
):
    """Execute managed deploy target action (or dry-run) for an export run."""
    try:
        return await execute_export_deploy_plan(
            db,
            project_id=project_id,
            export_id=export_id,
            target_id=req.target_id,
            endpoint_name=req.endpoint_name,
            region=req.region,
            instance_type=req.instance_type,
            dry_run=bool(req.dry_run),
            hf_token=req.hf_token,
            managed_api_url=req.managed_api_url,
            managed_api_token=req.managed_api_token,
            sagemaker_role_arn=req.sagemaker_role_arn,
            sagemaker_image_uri=req.sagemaker_image_uri,
            sagemaker_model_data_url=req.sagemaker_model_data_url,
        )
    except ValueError as e:
        detail = str(e)
        if "not found" in detail:
            raise HTTPException(404, detail)
        raise HTTPException(400, detail)


@router.post("/optimize", response_model=OptimizationResponse)
async def optimize(
    project_id: int,
    req: OptimizationRequest,
    db: AsyncSession = Depends(get_db),
):
    """Search for optimal quantization + runtime combinations for a target."""
    try:
        return await optimize_for_target(db, project_id, req.target_id)
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.post("/optimize/matrix/start", response_model=OptimizationMatrixRunResponse)
async def optimize_matrix_start(
    project_id: int,
    req: OptimizationMatrixStartRequest | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Start a benchmark matrix run across candidates x target profiles."""
    payload = req or OptimizationMatrixStartRequest()
    try:
        return await start_optimization_matrix_run(
            db,
            project_id=project_id,
            target_ids=payload.target_ids,
            max_probe_candidates_per_target=payload.max_probe_candidates_per_target,
        )
    except ValueError as e:
        detail = str(e)
        status_code = 404 if "not found" in detail.lower() else 400
        raise HTTPException(status_code, detail)


@router.get("/optimize/matrix/{run_id}", response_model=OptimizationMatrixRunResponse)
async def optimize_matrix_status(
    project_id: int,
    run_id: str,
):
    """Fetch benchmark matrix run metadata and status."""
    try:
        return get_optimization_matrix_run(project_id=project_id, run_id=run_id)
    except ValueError as e:
        detail = str(e)
        status_code = 404 if "not found" in detail.lower() else 400
        raise HTTPException(status_code, detail)


@router.get("/optimize/matrix/{run_id}/recommendations")
async def optimize_matrix_recommendations(
    project_id: int,
    run_id: str,
    target_id: str | None = None,
    top_k: int = 3,
):
    """Fetch ranked optimization recommendations from a matrix run."""
    try:
        return get_optimization_matrix_recommendations(
            project_id=project_id,
            run_id=run_id,
            target_id=target_id,
            top_k=top_k,
        )
    except ValueError as e:
        detail = str(e)
        status_code = 404 if ("not found" in detail.lower() or "was not evaluated" in detail.lower()) else 400
        raise HTTPException(status_code, detail)


@router.get("/list")
async def list_all(
    project_id: int,
    db: AsyncSession = Depends(get_db),
):
    """List all exports for a project."""
    exports = await list_exports(db, project_id)
    return [
        {
            "id": e.id,
            "format": e.export_format.value,
            "export_format": e.export_format.value,
            "experiment_id": e.experiment_id,
            "status": e.status.value,
            "quantization": e.quantization,
            "output_path": e.output_path,
            "run_id": (e.manifest or {}).get("run_id"),
            "hub_publish": (e.manifest or {}).get("hub_publish"),
            "file_size_bytes": e.file_size_bytes,
            "created_at": e.created_at.isoformat(),
            "completed_at": e.completed_at.isoformat() if e.completed_at else None,
            # The Releases row's manifest viewer, its model-card line and the latest smoke test read it.
            "manifest": e.manifest if isinstance(e.manifest, dict) else None,
        }
        for e in exports
    ]


@router.post("/{export_id}/serve-plan")
async def serve_plan(
    project_id: int,
    export_id: int,
    req: ExportServePlanRequest | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Generate local serve launch templates + health/smoke curl snippets for an export."""
    payload = req or ExportServePlanRequest()
    try:
        return await build_export_serve_plan(
            db,
            project_id=project_id,
            export_id=export_id,
            host=payload.host,
            port=payload.port,
            smoke_test_prompt=payload.smoke_test_prompt,
            target_ids=payload.target_ids,
        )
    except ValueError as e:
        detail = str(e)
        if "not found" in detail:
            raise HTTPException(404, detail)
        raise HTTPException(400, detail)


@router.post("/{export_id}/serve-runs/start")
async def start_export_serve_run(
    project_id: int,
    export_id: int,
    req: ExportServeRunStartRequest,
    db: AsyncSession = Depends(get_db),
):
    """Start a local serve process for a selected export serve template."""
    try:
        plan = await build_export_serve_plan(
            db,
            project_id=project_id,
            export_id=export_id,
            host=req.host,
            port=req.port,
            smoke_test_prompt=req.smoke_test_prompt,
            target_ids=req.target_ids,
        )
        template = select_serve_template(plan, req.template_id)
        return await start_serve_run(
            project_id=project_id,
            source="export",
            export_id=export_id,
            model_id=None,
            template=template,
        )
    except ValueError as e:
        detail = str(e)
        if "not found" in detail:
            raise HTTPException(404, detail)
        raise HTTPException(400, detail)


@router.get("/serve-runs/{run_id}")
async def export_serve_run_status(
    project_id: int,
    run_id: str,
    logs_tail: int = 200,
):
    """Read live status/log tail for a serve run."""
    try:
        return await get_serve_run_status(
            project_id=project_id,
            run_id=run_id,
            logs_tail=logs_tail,
        )
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.post("/serve-runs/{run_id}/stop")
async def export_serve_run_stop(
    project_id: int,
    run_id: str,
):
    """Request stop for a running serve process."""
    try:
        return await stop_serve_run(project_id=project_id, run_id=run_id)
    except ValueError as e:
        raise HTTPException(404, str(e))
