"""Export & runtime packaging service."""

import asyncio
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import sys
import uuid
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models.export import Export, ExportFormat, ExportStatus
from app.models.experiment import Experiment
from app.models.project import Project
from app.schemas.export import (
    OptimizationCandidate,
    OptimizationMatrixRunResponse,
    OptimizationMetric,
    OptimizationResponse,
    OptimizationRunEvidence,
)
from app.services import target_profile_service
from app.services.portable_paths import portable_paths
from app.services.adapter_merge_service import (
    adapter_base_model,
    merge_adapter,
    read_adapter_config,
)
from app.services.decoding_settings import align_exported_generation_config
from app.services.deployment_target_service import (
    build_deploy_target_plan,
    execute_deploy_target_plan,
    run_deployment_target_suite,
)

logger = logging.getLogger(__name__)

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
_BENCHMARK_SCRIPT = _BACKEND_DIR / "scripts" / "benchmark.py"
_MODEL_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt"}
_OPTIMIZATION_PROMPT_SET_ID = "optimization.default.v1"
_OPTIMIZATION_DEFAULT_PROMPTS: list[str] = [
    "Summarize the key differences between supervised and unsupervised learning.",
    "Write a short troubleshooting guide for a web service returning HTTP 503 errors.",
    "Convert this requirement into a test case: user can reset password with email OTP.",
    "Explain how quantization reduces model size and what tradeoffs it introduces.",
    "Provide a concise answer: what is overfitting and how can we detect it?",
]


def _export_dir(project_id: int, export_id: int) -> Path:
    d = settings.DATA_DIR / "exports" / str(project_id) / str(export_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sha256_file(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _artifact_manifest_entry(file_path: Path, root_dir: Path) -> dict:
    return {
        "path": str(file_path.relative_to(root_dir)),
        "size_bytes": file_path.stat().st_size,
        "sha256": _sha256_file(file_path),
    }


def _project_dir(project_id: int) -> Path:
    return settings.DATA_DIR / "projects" / str(project_id)


def _sanitize_token(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash_json_payload(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _optimization_dir(project_id: int) -> Path:
    directory = _project_dir(project_id) / "optimization"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _optimization_runs_dir(project_id: int) -> Path:
    directory = _optimization_dir(project_id) / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _optimization_matrix_runs_dir(project_id: int) -> Path:
    directory = _optimization_dir(project_id) / "matrix_runs"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _optimization_matrix_latest_pointer(project_id: int) -> Path:
    return _optimization_dir(project_id) / "latest_matrix_run.json"


def _safe_package_version(package_name: str) -> str | None:
    try:
        return str(importlib_metadata.version(package_name))
    except Exception:
        return None


def _runtime_gpu_fingerprint() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "available": False,
        "provider": "none",
        "count": 0,
        "devices": [],
        "cuda_version": None,
    }
    try:
        import torch  # type: ignore

        payload["provider"] = "torch"
        payload["torch_version"] = str(getattr(torch, "__version__", "") or "")
        if bool(torch.cuda.is_available()):
            device_count = int(torch.cuda.device_count())
            payload["available"] = True
            payload["count"] = device_count
            payload["devices"] = [
                str(torch.cuda.get_device_name(idx))
                for idx in range(device_count)
            ]
            payload["cuda_version"] = str(getattr(torch.version, "cuda", "") or "")
    except Exception as exc:  # pragma: no cover - environment dependent
        payload["provider"] = "unknown"
        payload["error"] = str(exc)
    return payload


def _runtime_fingerprint() -> dict[str, Any]:
    toolchain = {
        "benchmark_script_path": str(_BENCHMARK_SCRIPT),
        "benchmark_script_exists": bool(_BENCHMARK_SCRIPT.exists()),
        "torch_version": _safe_package_version("torch"),
        "transformers_version": _safe_package_version("transformers"),
        "onnxruntime_version": _safe_package_version("onnxruntime"),
        "optimum_version": _safe_package_version("optimum"),
        "llama_cpp_python_version": _safe_package_version("llama-cpp-python"),
    }
    gpu = _runtime_gpu_fingerprint()
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": str(sys.version).strip(),
            "implementation": str(platform.python_implementation()),
            "executable": str(Path(sys.executable).expanduser()),
        },
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": int(os.cpu_count() or 0),
        },
        "gpu": gpu,
        "toolchain": toolchain,
        "python_version": str(sys.version).strip(),
        "python_executable": str(Path(sys.executable).expanduser()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "benchmark_script_path": toolchain["benchmark_script_path"],
        "benchmark_script_exists": bool(toolchain["benchmark_script_exists"]),
        "external_command_timeout_seconds": int(settings.EXTERNAL_COMMAND_TIMEOUT_SECONDS),
    }


def _prompt_set_hash(prompts: list[str]) -> str:
    normalized = [str(item or "").strip() for item in prompts if str(item or "").strip()]
    blob = "\n".join(normalized).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _ensure_optimization_prompt_set(project_id: int) -> dict[str, Any]:
    prompts_dir = _optimization_dir(project_id) / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = prompts_dir / f"{_OPTIMIZATION_PROMPT_SET_ID}.txt"
    if not prompt_file.exists():
        prompt_file.write_text(
            "\n".join(_OPTIMIZATION_DEFAULT_PROMPTS) + "\n",
            encoding="utf-8",
        )
    prompt_hash = _prompt_set_hash(_OPTIMIZATION_DEFAULT_PROMPTS)
    return {
        "prompt_set_id": _OPTIMIZATION_PROMPT_SET_ID,
        "prompt_set_hash": prompt_hash,
        "prompt_file_path": str(prompt_file),
        "prompt_count": len(_OPTIMIZATION_DEFAULT_PROMPTS),
    }


def _matches_quantization(file_name: str, quantization: str | None) -> bool:
    if not quantization:
        return True
    normalized = str(quantization).strip().lower()
    if normalized in {"none", "null", "false", "off", "no"}:
        return True
    quant_norm = _sanitize_token(quantization)
    name_norm = _sanitize_token(file_name)
    if not quant_norm:
        return True
    if quant_norm in name_norm:
        return True

    digits = "".join(ch for ch in quant_norm if ch.isdigit())
    if digits:
        for token in (f"{digits}bit", f"q{digits}", f"int{digits}"):
            if token in name_norm:
                return True
    return False


COMPRESSED_EXPORT_FORMATS = frozenset({ExportFormat.GGUF, ExportFormat.ONNX, ExportFormat.TENSORRT})


def _collect_compressed_files(
    project_id: int,
    export_format: ExportFormat,
    quantization: str | None,
    experiment_id: int | None = None,
) -> list[Path]:
    # Only the exported run's own compression outputs
    # (``compressed/exp-<id>/``, written by compression_service when the
    # source model lives under that experiment). The project-wide
    # ``compressed/`` root mixes runs, so it's never searched — shipping
    # another experiment's model under this one's name is worse than
    # failing.
    if experiment_id is None:
        return []
    compressed_dir = _project_dir(project_id) / "compressed" / f"exp-{int(experiment_id)}"
    if not compressed_dir.exists():
        return []

    import re

    from app.services.compression_service import (
        CONVERT_LOCK_NAME,
        CONVERT_OK_SUFFIX,
        CONVERT_TMP_PREFIX,
        is_complete_conversion,
    )

    # Never a temp / partial file of an in-progress conversion (``.convert-<id>/``, ``*.partial``), the lock
    # or success markers, nor a ``quantized_<bits>bit.<fmt>`` file without its success marker / report
    # (truncated by a killed job, or still being written).
    all_files = [
        p for p in compressed_dir.rglob("*")
        if p.is_file()
        and not any(part.startswith(CONVERT_TMP_PREFIX) for part in p.relative_to(compressed_dir).parts)
        and not p.name.endswith((".partial", ".tmp", CONVERT_OK_SUFFIX))
        and p.name != CONVERT_LOCK_NAME
        and (not re.fullmatch(r"quantized_\d+bit\.(gguf|onnx)", p.name) or is_complete_conversion(p))
    ]

    if export_format == ExportFormat.ONNX:
        onnx_files = [
            p for p in all_files
            if p.suffix.lower() == ".onnx" and _matches_quantization(p.name, quantization)
        ]
        if not onnx_files:
            return []

        selected: set[Path] = set(onnx_files)
        metadata_names = {
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "vocab.txt",
            "merges.txt",
            "added_tokens.json",
            "preprocessor_config.json",
        }
        for onnx_file in onnx_files:
            parent = onnx_file.parent
            for sibling in parent.iterdir():
                if not sibling.is_file():
                    continue
                if sibling.name in {"quantize_report.json", "quantize_result.json", "benchmark_report.json", "benchmark_results.json"}:
                    continue
                # Include sidecar data files and tokenizer/config metadata.
                if sibling.name.endswith(CONVERT_OK_SUFFIX) or sibling.name == CONVERT_LOCK_NAME:
                    continue
                if sibling.name in metadata_names or sibling.name.startswith(f"{onnx_file.name}."):
                    selected.add(sibling)
        return sorted(selected, key=lambda p: p.stat().st_mtime, reverse=True)

    extension_map = {
        ExportFormat.GGUF: {".gguf"},
        ExportFormat.TENSORRT: {".engine", ".plan"},
    }
    allowed_ext = extension_map.get(export_format)

    files = all_files
    if allowed_ext:
        files = [p for p in files if p.suffix.lower() in allowed_ext]
    else:
        files = [
            p for p in files
            if not p.name.endswith("_report.json")
            and p.name not in {"benchmark_results.json", "benchmark_report.json"}
        ]

    filtered = [p for p in files if _matches_quantization(p.name, quantization)]
    return sorted(filtered, key=lambda p: p.stat().st_mtime, reverse=True)


def _copy_files_preserve_structure(
    files: list[Path],
    dest_dir: Path,
    source_root: Path,
) -> list[Path]:
    copied: list[Path] = []
    for src in files:
        target = dest_dir / src.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        copied.append(target)
    return copied


def _copy_files(files: list[Path], dest_dir: Path) -> list[Path]:
    copied: list[Path] = []
    used_names: set[str] = set()
    for src in files:
        base_name = src.name
        stem = src.stem
        suffix = src.suffix
        candidate = base_name
        idx = 1
        while candidate in used_names or (dest_dir / candidate).exists():
            candidate = f"{stem}_{idx}{suffix}"
            idx += 1
        target = dest_dir / candidate
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        copied.append(target)
        used_names.add(candidate)
    return copied


def _resolve_source_model_files(
    project_id: int,
    experiment: Experiment,
    export_format: ExportFormat,
    quantization: str | None,
) -> tuple[str, list[Path], Path | None]:
    if export_format in COMPRESSED_EXPORT_FORMATS:
        # A GGUF/ONNX/TensorRT export is only ever its converted artifact —
        # never the raw HF weights relabelled.
        compressed_files = _collect_compressed_files(
            project_id, export_format, quantization, getattr(experiment, "id", None)
        )
        if compressed_files:
            return "compressed", compressed_files, None
        return "none", [], None

    output_dir = Path(experiment.output_dir).expanduser() if experiment.output_dir else None
    if output_dir and output_dir.exists():
        model_dir = output_dir / "model"
        if model_dir.exists() and model_dir.is_dir():
            model_files = [p for p in model_dir.rglob("*") if p.is_file()]
            if model_files:
                return "experiment_model_dir", model_files, model_dir

        direct_model_files = [
            p for p in output_dir.rglob("*")
            if p.is_file() and p.name not in {"training_config.json", "training_report.json", "external_training.log"}
        ]
        if direct_model_files:
            return "experiment_output_dir", direct_model_files, output_dir

    return "none", [], None


def _resolve_export_run_dir_from_export(export: Export) -> Path | None:
    manifest = export.manifest if isinstance(export.manifest, dict) else {}
    output_path = Path(export.output_path).expanduser() if export.output_path else None
    run_dir = manifest.get("run_dir")
    if isinstance(run_dir, str) and run_dir.strip() and run_dir.strip() != ".":
        # New manifests store the run dir's name (relative to the export
        # dir) so nothing machine-specific travels with the package; older
        # ones hold an absolute path.
        candidate = Path(run_dir.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = output_path / candidate if output_path is not None else None
        if candidate is not None and candidate.exists() and candidate.is_dir():
            return candidate

    if output_path is None or not output_path.exists():
        return None

    latest_run = output_path / "LATEST_RUN"
    if latest_run.exists():
        token = latest_run.read_text(encoding="utf-8").strip()
        if token:
            candidate = output_path / f"run-{token}"
            if candidate.exists() and candidate.is_dir():
                return candidate
    return None


def _runtime_template_for_export_format(export_format: ExportFormat | str) -> str:
    token = str(export_format.value if isinstance(export_format, ExportFormat) else export_format).strip().lower()
    if token == "docker":
        return "huggingface"
    return token or "huggingface"


def _build_optimization_artifact_identifier(candidate: dict[str, Any]) -> str:
    artifact_path = Path(str(candidate.get("artifact_path") or candidate.get("model_ref") or "")).expanduser()
    try:
        artifact_token = artifact_path.resolve().as_posix()
    except Exception:
        artifact_token = artifact_path.as_posix()
    payload = {
        "artifact_path": artifact_token,
        "runtime_template": str(candidate.get("runtime_template") or ""),
        "quantization": str(candidate.get("quantization") or ""),
        "size_bytes": int(candidate.get("size_bytes") or 0),
        "file_count": int(candidate.get("file_count") or 0),
    }
    return _hash_json_payload(payload)[:24]


def _persist_optimization_run(
    *,
    project_id: int,
    target_id: str,
    target_device: str,
    preferred_formats: set[str],
    candidates: list[OptimizationCandidate],
    discovered_by_id: dict[str, dict[str, Any]],
    prompt_set: dict[str, Any],
) -> OptimizationRunEvidence:
    run_id = f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_path = _optimization_runs_dir(project_id) / f"{run_id}.json"
    created_at = datetime.now(timezone.utc).isoformat()
    recommended_candidate_id = next(
        (row.id for row in candidates if row.is_recommended),
        None,
    )

    candidate_rows: list[dict[str, Any]] = []
    measured_count = 0
    mixed_count = 0
    estimated_count = 0
    for row in candidates:
        source_candidate = dict(discovered_by_id.get(str(row.id)) or {})
        measurement = dict(row.measurement or {})
        artifact_identifier = _build_optimization_artifact_identifier(
            source_candidate if source_candidate else {
                "artifact_path": measurement.get("artifact_path"),
                "model_ref": measurement.get("model_ref"),
                "runtime_template": row.runtime_template,
                "quantization": row.quantization,
                "size_bytes": measurement.get("model_size_bytes") or 0,
                "file_count": measurement.get("file_count") or 0,
            }
        )
        metric_source = str(row.metric_source or "estimated").strip().lower() or "estimated"
        if metric_source == "measured":
            measured_count += 1
        elif metric_source == "mixed":
            mixed_count += 1
            estimated_count += 1
        else:
            estimated_count += 1

        candidate_rows.append(
            {
                "id": row.id,
                "name": row.name,
                "runtime_template": row.runtime_template,
                "quantization": row.quantization,
                "artifact_identifier": artifact_identifier,
                "artifact_path": measurement.get("artifact_path") or source_candidate.get("artifact_path"),
                "model_ref": measurement.get("model_ref") or source_candidate.get("model_ref"),
                "metrics": row.metrics.model_dump(),
                "metric_source": row.metric_source,
                "metric_sources": dict(row.metric_sources or {}),
                "measurement": measurement,
                "confidence": dict(row.confidence or {}),
                "is_recommended": bool(row.is_recommended),
                "reasons": list(row.reasons or []),
            }
        )

    payload: dict[str, Any] = {
        "schema": "slm.optimization-evidence/v1",
        "run_id": run_id,
        "created_at": created_at,
        "project_id": project_id,
        "target_id": target_id,
        "target_device": target_device,
        "preferred_formats": sorted(preferred_formats),
        "prompt_set": dict(prompt_set),
        "candidate_count": len(candidate_rows),
        "measured_candidate_count": measured_count,
        "estimated_candidate_count": estimated_count,
        "mixed_candidate_count": mixed_count,
        "recommended_candidate_id": recommended_candidate_id,
        "candidates": candidate_rows,
    }
    payload["run_hash"] = _hash_json_payload(payload)
    run_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    latest_pointer = _optimization_dir(project_id) / "latest_run.json"
    latest_pointer.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "run_path": str(run_path),
                "run_hash": payload["run_hash"],
                "updated_at": created_at,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return OptimizationRunEvidence(
        run_id=run_id,
        created_at=created_at,
        run_path=str(run_path),
        run_hash=str(payload["run_hash"]),
        prompt_set_id=str(prompt_set.get("prompt_set_id") or _OPTIMIZATION_PROMPT_SET_ID),
        prompt_set_hash=str(prompt_set.get("prompt_set_hash") or ""),
        candidate_count=len(candidate_rows),
        measured_candidate_count=measured_count,
        estimated_candidate_count=estimated_count,
        mixed_candidate_count=mixed_count,
        recommended_candidate_id=recommended_candidate_id,
    )


def _load_latest_optimization_run(project_id: int) -> dict[str, Any] | None:
    latest_pointer = _optimization_dir(project_id) / "latest_run.json"
    if not latest_pointer.exists():
        return None
    try:
        pointer = json.loads(latest_pointer.read_text(encoding="utf-8"))
    except Exception:
        return None

    run_path_token = str(pointer.get("run_path") or "").strip()
    if not run_path_token:
        return None
    run_path = Path(run_path_token).expanduser()
    if not run_path.exists() or not run_path.is_file():
        return None
    try:
        payload = json.loads(run_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    payload["_run_path"] = str(run_path)
    return payload


def _build_export_optimization_evidence(
    *,
    project_id: int,
    export_format: ExportFormat,
    quantization: str | None,
) -> dict[str, Any] | None:
    run = _load_latest_optimization_run(project_id)
    if not isinstance(run, dict):
        return None

    candidates = [item for item in list(run.get("candidates") or []) if isinstance(item, dict)]
    if not candidates:
        return None

    runtime_template = _runtime_template_for_export_format(export_format)
    desired_quantization = _normalize_quantization_token(quantization)
    selected = next(
        (
            item for item in candidates
            if str(item.get("runtime_template") or "").strip().lower() == runtime_template
            and _normalize_quantization_token(item.get("quantization")) == desired_quantization
        ),
        None,
    )
    if selected is None:
        selected = next(
            (
                item for item in candidates
                if str(item.get("runtime_template") or "").strip().lower() == runtime_template
            ),
            None,
        )

    return {
        "schema": "slm.optimization-evidence.export/v1",
        "run_id": run.get("run_id"),
        "run_path": run.get("_run_path"),
        "run_hash": run.get("run_hash"),
        "created_at": run.get("created_at"),
        "prompt_set_id": (run.get("prompt_set") or {}).get("prompt_set_id"),
        "prompt_set_hash": (run.get("prompt_set") or {}).get("prompt_set_hash"),
        "recommended_candidate_id": run.get("recommended_candidate_id"),
        "candidate_count": run.get("candidate_count"),
        "measured_candidate_count": run.get("measured_candidate_count"),
        "estimated_candidate_count": run.get("estimated_candidate_count"),
        "mixed_candidate_count": run.get("mixed_candidate_count"),
        "selected_candidate": selected,
    }


def _normalize_gate_policy(payload: Any) -> dict[str, Any]:
    policy = {
        "must_pass": False,
        "min_score": 0.0,
        "blocked_if_missing": False,
    }
    if not isinstance(payload, dict):
        return policy

    if "must_pass" in payload:
        policy["must_pass"] = bool(payload.get("must_pass"))
    if "blocked_if_missing" in payload:
        policy["blocked_if_missing"] = bool(payload.get("blocked_if_missing"))

    try:
        score = float(payload.get("min_score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    policy["min_score"] = max(0.0, min(1.0, score))
    return policy


def _gate_score_from_report(report: dict[str, Any]) -> float | None:
    checks = [item for item in list(report.get("checks") or []) if isinstance(item, dict)]
    scored = [bool(item.get("passed")) for item in checks if item.get("actual") is not None]
    if not scored:
        return None
    return round(sum(1 for ok in scored if ok) / float(len(scored)), 6)


async def create_export(
    db: AsyncSession,
    project_id: int,
    experiment_id: int,
    export_format: ExportFormat,
    quantization: str | None = None,
) -> Export:
    """Create a new export record."""
    exp_result = await db.execute(
        select(Experiment).where(
            Experiment.id == experiment_id,
            Experiment.project_id == project_id,
        )
    )
    if not exp_result.scalar_one_or_none():
        raise ValueError(f"Experiment {experiment_id} not found in project {project_id}")

    export = Export(
        project_id=project_id,
        experiment_id=experiment_id,
        export_format=export_format,
        quantization=quantization,
        status=ExportStatus.PENDING,
    )
    db.add(export)
    await db.flush()
    await db.refresh(export)

    output_dir = _export_dir(project_id, export.id)
    export.output_path = str(output_dir)
    await db.flush()

    return export


# A tokenizer "max length" above this is the library's unlimited sentinel
# (DeBERTa-v3 ships ~1e30), not a real window.
_UNLIMITED_TOKENIZER_LENGTH = 1_000_000


def _experiment_max_seq_length(experiment: Any) -> int:
    cfg = experiment.config if isinstance(getattr(experiment, "config", None), dict) else {}
    try:
        return max(16, int(cfg.get("max_seq_length") or 512))
    except (TypeError, ValueError):
        return 512


def cap_token_classifier_window(model_dir: Path, max_length: int) -> dict[str, Any] | None:
    """For an exported token-classification model (config.json architecture
    ``*ForTokenClassification``) whose ``tokenizer_config.json`` claims an
    unlimited ``model_max_length``, write the run's training window instead.
    Without it the HF pipeline never windows a long text — ``stride`` is
    ignored and the whole document goes to an encoder trained on 512
    tokens (measured on run #58: F1 0.59 on ~800-token documents vs 0.82
    windowed). Runs trained after windowing landed already save the right
    value. Returns what changed, or None."""
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    archs = config.get("architectures") or []
    if not any(str(a).endswith("ForTokenClassification") for a in archs):
        return None
    tok_path = model_dir / "tokenizer_config.json"
    try:
        tok_cfg = json.loads(tok_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    current = tok_cfg.get("model_max_length")
    try:
        current_value = float(current) if current is not None else None
    except (TypeError, ValueError):
        current_value = None
    if current_value is not None and current_value <= _UNLIMITED_TOKENIZER_LENGTH:
        return None
    tok_cfg["model_max_length"] = int(max_length)
    tok_path.write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"model_max_length": int(max_length), "was": current}


async def run_export(
    db: AsyncSession,
    project_id: int,
    export_id: int,
    eval_report: dict | None = None,
    safety_scorecard: dict | None = None,
    benchmark_report: dict | None = None,
    deployment_targets: list[str] | None = None,
    run_smoke_tests: bool = True,
) -> Export:
    """Execute the export process."""
    result = await db.execute(
        select(Export).where(
            Export.id == export_id,
            Export.project_id == project_id,
        )
    )
    export = result.scalar_one_or_none()
    if not export:
        raise ValueError(f"Export {export_id} not found in project {project_id}")

    exp_result = await db.execute(
        select(Experiment).where(
            Experiment.id == export.experiment_id,
            Experiment.project_id == project_id,
        )
    )
    experiment = exp_result.scalar_one_or_none()
    if not experiment:
        raise ValueError(f"Experiment {export.experiment_id} not found in project {project_id}")

    export.status = ExportStatus.IN_PROGRESS
    await db.flush()

    # Check mandatory quality gates
    from app.services.evaluation_pack_service import evaluate_experiment_auto_gates
    project_stmt = select(Project).where(Project.id == project_id)
    project_res = await db.execute(project_stmt)
    project = project_res.scalar_one_or_none()
    
    if project:
        policy = _normalize_gate_policy(project.gate_policy)
        must_pass = bool(policy.get("must_pass"))
        blocked_if_missing = bool(policy.get("blocked_if_missing"))
        min_score = float(policy.get("min_score") or 0.0)

        if must_pass or blocked_if_missing or min_score > 0.0:
            gate_report = await evaluate_experiment_auto_gates(
                db,
                project_id=project_id,
                experiment_id=experiment.id,
            )
            gate_score = _gate_score_from_report(gate_report)
            gate_report["aggregate_gate_score"] = gate_score

            is_blocked = False
            reasons: list[str] = []
            if must_pass and not gate_report.get("passed"):
                is_blocked = True
                reasons.append("Mandatory quality gates failed.")
            if blocked_if_missing and gate_report.get("missing_required_metrics"):
                is_blocked = True
                reasons.append(f"Missing required metrics: {', '.join(gate_report.get('missing_required_metrics', []))}")
            if min_score > 0.0 and (gate_score is None or gate_score < min_score):
                is_blocked = True
                if gate_score is None:
                    reasons.append("Gate score unavailable because no comparable metrics were evaluated.")
                else:
                    reasons.append(f"Gate score {gate_score:.3f} is below min_score {min_score:.3f}.")

            if is_blocked:
                export.status = ExportStatus.FAILED
                message = f"Export blocked by deployment gates: {'; '.join(reasons)}"
                export.error_message = message
                export.manifest = {
                    "error": message,
                    "gate_policy": policy,
                    "gate_report": gate_report,
                }
                await db.flush()
                return export

    deployment_report: dict | None = None
    run_dir: Path | None = None
    stale_compressed: dict | None = None
    try:
        now = datetime.now(timezone.utc)
        run_id = now.strftime("%Y%m%dT%H%M%SZ")

        output_dir = Path(export.output_path or _export_dir(project_id, export.id))
        output_dir.mkdir(parents=True, exist_ok=True)
        run_dir = output_dir / f"run-{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        artifacts: list[dict] = []

        # T3: never package a converted file this run did not produce -- one written before the run's row
        # existed belongs to a deleted run with the same (reused) id; it is moved aside, and the export then
        # converts this run itself (or explains the Compression step).
        if export.export_format in COMPRESSED_EXPORT_FORMATS and getattr(experiment, "id", None) is not None:
            stale_compressed = await _archive_compression_files_predating_run(project_id, experiment)

        # Copy actual model artifacts into export package.
        model_source, source_files, source_root = _resolve_source_model_files(
            project_id=project_id,
            experiment=experiment,
            export_format=export.export_format,
            quantization=export.quantization,
        )
        auto_conversion: dict | None = None
        if not source_files and export.export_format in COMPRESSED_EXPORT_FORMATS:
            # No converted file for this run yet: convert it now (what Compression -> Quantize does),
            # so the default GGUF export works without a separate step.
            auto_conversion = await _auto_convert_for_export(project_id, experiment, export)
            if auto_conversion is not None and auto_conversion.get("ok"):
                model_source, source_files, source_root = _resolve_source_model_files(
                    project_id=project_id,
                    experiment=experiment,
                    export_format=export.export_format,
                    quantization=export.quantization,
                )
        if not source_files:
            if export.export_format in COMPRESSED_EXPORT_FORMATS:
                fmt = export.export_format.value.upper()
                quant = f" {export.quantization}" if export.quantization else ""
                why = f" Converting it here failed: {auto_conversion['error']}" if auto_conversion else ""
                raise ValueError(
                    f"No{quant} {fmt} artifact for run #{experiment.id}.{why} Open Compression, "
                    f"pick run #{experiment.id}, and convert it to {fmt}{quant} first — "
                    "export packages that run's converted file, never the raw weights."
                )
            raise ValueError(
                f"No model artifacts found for run #{experiment.id}. "
                "Complete training before exporting."
            )

        model_dir = run_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        merge_info: dict | None = None
        adapter_cfg = (
            read_adapter_config(source_root)
            if source_root is not None and export.export_format not in COMPRESSED_EXPORT_FORMATS
            else None
        )
        if adapter_cfg is not None:
            # LoRA runs save only the adapter; a HuggingFace/Docker export
            # must be a standalone model that vLLM/TGI/serve.py can load.
            try:
                merge_info = await asyncio.to_thread(
                    merge_adapter,
                    source_root,
                    model_dir,
                    base_model=experiment.base_model,
                )
            except Exception as merge_error:  # noqa: BLE001
                raise ValueError(
                    f"Run #{experiment.id} is a LoRA adapter and merging it into "
                    f"{adapter_base_model(source_root, experiment.base_model)} failed: {merge_error}"
                ) from merge_error
            model_source = "merged_lora"
            copied_model_files = [p for p in model_dir.rglob("*") if p.is_file()]
        elif source_root is not None:
            copied_model_files = _copy_files_preserve_structure(source_files, model_dir, source_root)
        else:
            copied_model_files = _copy_files(source_files, model_dir)
        window_note = cap_token_classifier_window(
            model_dir, _experiment_max_seq_length(experiment),
        )
        # The shipped model decodes the way BrewSLM evaluated it: greedy, no
        # repetition penalty / top-k / top-p inherited from the base model.
        decoding_note = (
            align_exported_generation_config(model_dir)
            if export.export_format not in COMPRESSED_EXPORT_FORMATS
            else None
        )
        # A GGUF package carries the same decoding as an Ollama Modelfile + serve.py defaults.
        gguf_file = pick_gguf([p for p in copied_model_files if p.suffix.lower() == ".gguf"], export.quantization)
        quantization_label = (
            packaged_quantization_label(export, [gguf_file] if gguf_file is not None else copied_model_files)
            if export.export_format in COMPRESSED_EXPORT_FORMATS else (export.quantization or "none")
        )
        # How serve.py (and the model card) format prompts: the way held-out eval formatted them. A GGUF
        # package's Modelfile follows the same decision (``gguf_package_template``).
        serve_chat = serve_chat_template_default(project_id, experiment)
        gguf_decoding = None
        gguf_params: dict[str, Any] | None = None
        if export.export_format == ExportFormat.GGUF and gguf_file is not None:
            gguf_params, gguf_source = await gguf_decoding_params(db, experiment.id)
            exp_cfg = experiment.config if isinstance(experiment.config, dict) else {}
            gguf_template = gguf_package_template(serve_chat, experiment)
            gguf_decoding = write_gguf_decoding(
                run_dir, gguf_file, gguf_params, gguf_source,
                template=gguf_template,
                num_ctx=gguf_num_ctx(
                    _experiment_max_seq_length(experiment) if exp_cfg.get("max_seq_length") else None,
                    gguf_params.get("num_predict") if isinstance(gguf_params, dict) else None,
                ),
            )
            artifacts.append(_artifact_manifest_entry(run_dir / gguf_decoding["modelfile"], run_dir))
        # A span tagger ships with a model card (evidence-only) and the
        # per-type thresholds its scored decoder reads.
        # A seed picked from a multi-seed group says how it was picked.
        from app.services.seed_selection_service import selection_for_experiment

        seed_selection = await selection_for_experiment(db, experiment)
        span_package = None
        reader_package = None
        generic_card = None
        if export.export_format not in COMPRESSED_EXPORT_FORMATS:
            from app.services.span_model_package_service import package_token_classifier

            span_package = await package_token_classifier(
                db,
                project_id=project_id,
                experiment=experiment,
                model_dir=model_dir,
                project_name=project.name if project else None,
                seed_selection=seed_selection,
            )
            if span_package:
                known = {p.resolve() for p in copied_model_files}
                for name in (span_package["model_card"], span_package["thresholds"]):
                    path = model_dir / name
                    if path.is_file() and path.resolve() not in known:
                        copied_model_files.append(path)
            else:
                # A run trained with retrieved passages ships an evidence-only
                # reader card (its lift check, data, training, prompt layout).
                from app.services.reader_model_package_service import package_passage_reader, seed_siblings

                reader_package = package_passage_reader(
                    seed_runs=await seed_siblings(db, project_id, experiment),
                    project_id=project_id,
                    experiment=experiment,
                    model_dir=model_dir,
                    project_name=project.name if project else None,
                    merged=model_source == "merged_lora",
                    seed_selection=seed_selection,
                )
                if reader_package is None:
                    # Any other task: a generic card (base model, task, held-out verdict, decoding, limits).
                    from app.services.model_card_service import package_generic_model_card

                    generic_card = await package_generic_model_card(
                        db,
                        project_id=project_id,
                        experiment=experiment,
                        model_dir=model_dir,
                        project_name=project.name if project else None,
                        merged=model_source == "merged_lora",
                        chat_template=bool(serve_chat["apply"]),
                        greedy_decoding=decoding_note is not None,
                        seed_selection=seed_selection,
                        platform_version=settings.APP_VERSION,
                    )
                card_name = (reader_package or generic_card or {}).get("model_card")
                card_path = model_dir / card_name if card_name else None
                if card_path is not None and card_path.resolve() not in {p.resolve() for p in copied_model_files}:
                    copied_model_files.append(card_path)
        for copied in copied_model_files:
            artifacts.append(_artifact_manifest_entry(copied, run_dir))
        model_size_bytes = sum(p.stat().st_size for p in copied_model_files)

        # Save eval report
        if eval_report:
            export.eval_report = eval_report
            eval_path = run_dir / "eval_report.json"
            with open(eval_path, "w", encoding="utf-8") as f:
                json.dump(eval_report, f, indent=2)
            artifacts.append(_artifact_manifest_entry(eval_path, run_dir))

        # Save safety scorecard
        if safety_scorecard:
            export.safety_scorecard = safety_scorecard
            safety_path = run_dir / "safety_scorecard.json"
            with open(safety_path, "w", encoding="utf-8") as f:
                json.dump(safety_scorecard, f, indent=2)
            artifacts.append(_artifact_manifest_entry(safety_path, run_dir))

        # Save benchmark report
        if benchmark_report:
            benchmark_path = run_dir / "benchmark_report.json"
            with open(benchmark_path, "w", encoding="utf-8") as f:
                json.dump(benchmark_report, f, indent=2)
            artifacts.append(_artifact_manifest_entry(benchmark_path, run_dir))

        # Generate Dockerfile template
        dockerfile_content = _generate_dockerfile(export.export_format)
        dockerfile_path = run_dir / "Dockerfile"
        with open(dockerfile_path, "w", encoding="utf-8") as f:
            f.write(dockerfile_content)
        artifacts.append(_artifact_manifest_entry(dockerfile_path, run_dir))

        # Generate inference script template: prompts formatted the way held-out eval formatted them.
        inference_script = _generate_inference_script(
            export.export_format,
            gguf_name=gguf_file.relative_to(model_dir).as_posix() if gguf_file is not None else None,
            gguf_params=gguf_params,
            chat_template=bool(serve_chat["apply"]),
        )
        serve_path = run_dir / "serve.py"
        with open(serve_path, "w", encoding="utf-8") as f:
            f.write(inference_script)
        artifacts.append(_artifact_manifest_entry(serve_path, run_dir))

        # Licence & provenance ledger: where the training data came from and under
        # which licences. Warnings (unknown / non-commercial) never block the export.
        from app.services import provenance_service

        try:
            data_provenance = await provenance_service.export_provenance(db, project_id, experiment.id)
        except Exception as exc:  # noqa: BLE001 - a ledger read must not fail an export
            logger.warning("export %s: provenance block skipped: %s", export.id, exc)
            data_provenance = {"counts_from": None, "sources": [], "licences": {}, "warnings": []}

        release_notes_path = run_dir / "RELEASE_NOTES.md"
        release_notes_path.write_text(
            (
                f"# Export Release {run_id}\n\n"
                f"- Export ID: {export.id}\n"
                f"- Project ID: {project_id}\n"
                f"- Experiment ID: {experiment.id}\n"
                f"- Format: {export.export_format.value}\n"
                f"- Quantization: {quantization_label}\n"
                f"- Model source: {model_source}\n"
                f"- Model artifacts: {len(copied_model_files)} files\n"
                f"- Model bytes: {model_size_bytes}\n"
                f"- Generated at: {now.isoformat()}\n"
                f"- Platform version: {settings.APP_VERSION}\n"
                + (
                    f"- Token window: tokenizer model_max_length set to {window_note['model_max_length']} "
                    "(the training window; long texts: pipeline(..., stride=128))\n"
                    if window_note else ""
                )
                + (
                    f"- Span model: README.md model card ({', '.join(span_package['evaluations']) or 'no evaluation recorded'}) "
                    f"+ thresholds.json; HF pipeline stride={span_package['pipeline_stride']}\n"
                    if span_package else ""
                )
                + (
                    "- Passage reader: README.md model card ("
                    + (
                        f"{reader_package['split']} split, judged by {reader_package['judge']}, verdict {reader_package['verdict']}"
                        if reader_package["evaluated"] else "no lift check recorded"
                    )
                    + ")\n"
                    if reader_package else ""
                )
                + (
                    "- Model card: README.md ("
                    + (
                        f"{generic_card['split']} split, {generic_card['metric']}, verdict {generic_card['verdict'] or 'none'}"
                        if generic_card["evaluated"] else "no held-out comparison recorded; no score claim"
                    )
                    + ")\n"
                    if generic_card else ""
                )
                + (
                    "- Decoding: generation_config.json set to greedy with no repetition penalty, "
                    "top-k or top-p (as evaluated); replaced from the base model: "
                    + (", ".join(f"{k}={v}" for k, v in decoding_note["replaced"].items()) or "nothing")
                    + "\n"
                    if decoding_note else ""
                )
                + (
                    "- Decoding: Modelfile (Ollama) and serve.py set to the evaluated decoding ("
                    + ", ".join(f"{k}={v}" for k, v in gguf_decoding["written"].items())
                    + f"; from {gguf_decoding['source']})\n"
                    if gguf_decoding else ""
                )
                + (
                    (
                        (
                            "- Chat template: none -- the Modelfile TEMPLATE passes the prompt through as written "
                            f"(system message, blank line, prompt), like serve.py ({gguf_decoding['template'].get('reason')})\n"
                        )
                        if gguf_decoding["template"].get("family") == "raw"
                        else f"- Chat template: Modelfile TEMPLATE written from the tokenizer's chat template the run was "
                        f"trained with ({gguf_decoding['template']['family']}"
                        + (", with its default system message" if gguf_decoding["template"].get("default_system") else "")
                        + ")\n"
                        if gguf_decoding["template"].get("written")
                        else f"- Chat template: {gguf_decoding['template']['note']}\n"
                    )
                    if gguf_decoding and isinstance(gguf_decoding.get("template"), dict) else ""
                )
                + (
                    f"- Converted: run #{experiment.id} was converted to {export.export_format.value.upper()} "
                    f"{auto_conversion['label']} ({auto_conversion['bits']}-bit) by "
                    + ("another export of this run, reused" if auto_conversion.get("reused") else
                       f"this export ({auto_conversion['duration_seconds']} s)")
                    + "\n"
                    if auto_conversion and auto_conversion.get("ok") else ""
                )
                + (f"- Seed selection: {seed_selection['text']}\n" if seed_selection else "")
                + serving_release_note(export.export_format, serve_chat)
                + provenance_service.release_notes_section(data_provenance)
            ),
            encoding="utf-8",
        )
        artifacts.append(_artifact_manifest_entry(release_notes_path, run_dir))

        # Generate version manifest
        manifest = {
            "token_window": window_note,
            "decoding": decoding_note or gguf_decoding,
            "auto_conversion": (
                {k: auto_conversion.get(k) for k in ("bits", "label", "output_format", "duration_seconds", "reused")}
                if auto_conversion and auto_conversion.get("ok") else None
            ),
            "stale_artifacts_moved": stale_compressed,
            "span_package": span_package,
            "reader_package": reader_package,
            "model_card": generic_card,
            "seed_selection": seed_selection,
            "serving": {
                "chat_template": bool(serve_chat["apply"]),
                "chat_template_reason": serve_chat["reason"],
                "host_default": "127.0.0.1",
                "docker_host": "0.0.0.0",
            },
            "provenance": data_provenance,
            "run_id": run_id,
            "export_id": export.id,
            "project_id": export.project_id,
            "experiment_id": export.experiment_id,
            "format": export.export_format.value,
            "quantization": export.quantization,
            "quantization_label": quantization_label,
            "created_at": now.isoformat(),
            "platform_version": settings.APP_VERSION,
            "run_dir": run_dir.name,
            "experiment": {
                "name": experiment.name,
                "status": experiment.status.value,
                "training_mode": experiment.training_mode.value,
                "base_model": experiment.base_model,
                "final_train_loss": experiment.final_train_loss,
                "final_eval_loss": experiment.final_eval_loss,
            },
            "model_artifacts": {
                "source": model_source,
                "count": len(copied_model_files),
                "size_bytes": model_size_bytes,
                "path": "model",
                "experiment_id": experiment.id,
                "merged_from_adapter": merge_info,
            },
            "artifacts": artifacts,
        }
        # Constrained-decoding hint for a serving layer (code-findings projects).
        guided_json = (
            (project.runtime_config or {}).get("guided_json")
            if project is not None and isinstance(project.runtime_config, dict)
            else None
        )
        if isinstance(guided_json, dict) and guided_json:
            manifest["guided_json"] = guided_json
        optimization_evidence = _build_export_optimization_evidence(
            project_id=project_id,
            export_format=export.export_format,
            quantization=export.quantization,
        )
        if optimization_evidence is not None:
            manifest["optimization_evidence"] = optimization_evidence

        deployment_report = run_deployment_target_suite(
            run_dir=run_dir,
            export_format=export.export_format,
            deployment_targets=deployment_targets,
            run_smoke_tests=run_smoke_tests,
        )
        manifest["deployment"] = deployment_report
        # Paths inside the run dir become relative, the home dir "~": the
        # manifest ships with the model (Hub publish uploads it).
        manifest = portable_paths(manifest, run_dir)
        manifest["run_dir"] = run_dir.name
        if not bool((deployment_report.get("summary") or {}).get("deployable_artifact")):
            errors = list((deployment_report.get("artifact_validation") or {}).get("errors") or [])
            preview = "; ".join(str(item) for item in errors[:4]) or "artifact validation failed"
            raise ValueError(
                "Deployment validation failed for requested export format. "
                f"Details: {preview}"
            )

        run_manifest_path = run_dir / "manifest.json"
        with open(run_manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        # Keep root manifest as the latest export run for backward compatibility.
        root_manifest_path = output_dir / "manifest.json"
        with open(root_manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        (output_dir / "LATEST_RUN").write_text(run_id, encoding="utf-8")

        export.status = ExportStatus.COMPLETED
        export.manifest = manifest
        export.output_path = str(output_dir)
        export.file_size_bytes = model_size_bytes
        export.completed_at = now

    except Exception as e:
        export.status = ExportStatus.FAILED
        failed_manifest = export.manifest if isinstance(export.manifest, dict) else {}
        failed_manifest = dict(failed_manifest)
        if run_dir is not None:
            failed_manifest.setdefault("run_dir", run_dir.name)
        if isinstance(deployment_report, dict):
            failed_manifest["deployment"] = deployment_report
        from app.services.id_reuse_guard import move_failed_message

        error_text = move_failed_message(e) or str(e)
        if stale_compressed:
            # T3: the check moved a file this run did not write (an earlier run with the same id did): say so,
            # or the user sees a GGUF in the folder and a "convert first" error with no reason.
            failed_manifest["stale_artifacts_moved"] = stale_compressed
            error_text += (
                f" Note: {len(stale_compressed.get('files') or [])} file(s) from an earlier run with this id "
                f"(written before run #{export.experiment_id} existed) were moved to "
                f"{Path(str(stale_compressed.get('to'))).name}/ -- nothing was deleted."
            )
        failed_manifest["error"] = error_text
        if run_dir is not None:
            failed_manifest = portable_paths(failed_manifest, run_dir)
            failed_manifest["run_dir"] = run_dir.name
        export.manifest = failed_manifest

    await db.flush()
    await db.refresh(export)

    # P31: emit a RunEvent reflecting the final state of the export. We
    # emit a single completion event (not a separate "started" event) to
    # keep the timeline tight — the started state is already implied by
    # the create endpoint and the export row's created_at.
    try:
        from app.models.run_event import (
            SEVERITY_ERROR,
            SEVERITY_INFO,
            STAGE_EXPORT,
        )
        from app.services.run_event_service import emit_event

        is_failed = export.status == ExportStatus.FAILED
        await emit_event(
            db,
            project_id=project_id,
            run_id=f"export-{export_id}",
            parent_run_id=(
                f"exp-{export.experiment_id}"
                if export.experiment_id is not None
                else None
            ),
            stage=STAGE_EXPORT,
            severity=SEVERITY_ERROR if is_failed else SEVERITY_INFO,
            reason_code="export_run_failed" if is_failed else None,
            summary=(
                f"Export failed: {export.export_format.value}"
                if is_failed
                else f"Export completed: {export.export_format.value}"
            ),
            payload={
                "export_id": export_id,
                "experiment_id": export.experiment_id,
                "format": export.export_format.value,
                "status": export.status.value,
                "output_path": export.output_path,
                "file_size_bytes": export.file_size_bytes,
            },
        )
        await db.flush()
    except Exception as event_exc:
        print(
            f"[run_event] export_emit_failed export_id={export_id}: {event_exc}",
            flush=True,
        )

    return export


async def list_exports(
    db: AsyncSession, project_id: int
) -> list[Export]:
    """List all exports for a project."""
    result = await db.execute(
        select(Export)
        .where(Export.project_id == project_id)
        .order_by(Export.created_at.desc())
    )
    return list(result.scalars().all())


async def validate_export_deployment(
    db: AsyncSession,
    project_id: int,
    export_id: int,
    *,
    deployment_targets: list[str] | None = None,
    run_smoke_tests: bool = True,
) -> dict:
    """Validate deployability for an existing export run."""
    result = await db.execute(
        select(Export).where(
            Export.id == export_id,
            Export.project_id == project_id,
        )
    )
    export = result.scalar_one_or_none()
    if not export:
        raise ValueError(f"Export {export_id} not found in project {project_id}")

    run_dir = _resolve_export_run_dir_from_export(export)
    if run_dir is None:
        raise ValueError("Export run directory not found. Run export first.")

    report = run_deployment_target_suite(
        run_dir=run_dir,
        export_format=export.export_format,
        deployment_targets=deployment_targets,
        run_smoke_tests=run_smoke_tests,
    )

    manifest = dict(export.manifest) if isinstance(export.manifest, dict) else {}
    manifest["deployment"] = portable_paths(report, run_dir)
    export.manifest = manifest
    await db.flush()
    await db.refresh(export)
    return report


class SmokeTestUnsupported(ValueError):
    """The export is not something the Ollama smoke test can run (not GGUF / not completed)."""


async def check_export_smoke_testable(db: AsyncSession, project_id: int, export_id: int) -> tuple[Export, Path]:
    """The export + its run folder, or ValueError (not found) / SmokeTestUnsupported (not a completed
    GGUF export). The async endpoint calls it before starting the Job, so a bad request is a 4xx."""
    export = (
        await db.execute(select(Export).where(Export.id == export_id, Export.project_id == project_id))
    ).scalar_one_or_none()
    if not export:
        raise ValueError(f"Export {export_id} not found in project {project_id}")
    if export.export_format != ExportFormat.GGUF:
        raise SmokeTestUnsupported(
            f"The smoke test runs a GGUF export through Ollama; export {export_id} is "
            f"{export.export_format.value}."
        )
    if export.status != ExportStatus.COMPLETED:
        raise SmokeTestUnsupported(f"Export {export_id} is {export.status.value}; smoke-test a completed export.")
    run_dir = _resolve_export_run_dir_from_export(export)
    if run_dir is None:
        raise SmokeTestUnsupported("Export run directory not found. Run the export again.")
    return export, run_dir


async def run_export_smoke_test(
    db: AsyncSession, project_id: int, export_id: int, *, prompt: str | None = None, transport: Any = None,
    progress: Any = None,
) -> dict[str, Any]:
    """Opt-in Ollama smoke test of a completed GGUF export (``ollama_smoke_service``): a temporary model
    from the package's Modelfile, one prompt, a non-empty answer, the model removed. The result is kept on
    the export manifest as ``smoke_test`` (the latest run). ValueError: export not found. It loads the
    model into the configured ``OLLAMA_HOST`` -- the same Ollama synthetic data and the judge use."""
    from app.services.ollama_smoke_service import run_ollama_smoke_test

    export, run_dir = await check_export_smoke_testable(db, project_id, export_id)
    result = await run_ollama_smoke_test(
        run_dir, prompt=prompt, model_name=f"brewslm-smoke-e{export_id}-{uuid.uuid4().hex[:8]}", transport=transport,
        progress=progress,
    )
    result["export_id"] = export_id
    manifest = dict(export.manifest) if isinstance(export.manifest, dict) else {}
    manifest["smoke_test"] = portable_paths(result, run_dir)
    export.manifest = manifest
    await db.flush()
    return result


async def build_export_deploy_plan(
    db: AsyncSession,
    project_id: int,
    export_id: int,
    *,
    target_id: str,
    endpoint_name: str | None = None,
    region: str | None = None,
    instance_type: str | None = None,
) -> dict:
    """Build deployment/mobile SDK plan for an existing export run."""
    result = await db.execute(
        select(Export).where(
            Export.id == export_id,
            Export.project_id == project_id,
        )
    )
    export = result.scalar_one_or_none()
    if not export:
        raise ValueError(f"Export {export_id} not found in project {project_id}")

    run_dir = _resolve_export_run_dir_from_export(export)
    if run_dir is None:
        raise ValueError("Export run directory not found. Run export first.")

    model_name = str((export.manifest or {}).get("source_model") or f"project-{project_id}-export-{export_id}")
    plan = build_deploy_target_plan(
        run_dir=run_dir,
        export_format=export.export_format,
        target_id=target_id,
        model_name=model_name,
        endpoint_name=endpoint_name,
        region=region,
        instance_type=instance_type,
    )
    return {
        "project_id": project_id,
        "export_id": export_id,
        "export_format": export.export_format.value,
        "run_dir": str(run_dir),
        **plan,
    }


async def execute_export_deploy_plan(
    db: AsyncSession,
    project_id: int,
    export_id: int,
    *,
    target_id: str,
    endpoint_name: str | None = None,
    region: str | None = None,
    instance_type: str | None = None,
    dry_run: bool = True,
    hf_token: str | None = None,
    managed_api_url: str | None = None,
    managed_api_token: str | None = None,
    sagemaker_role_arn: str | None = None,
    sagemaker_image_uri: str | None = None,
    sagemaker_model_data_url: str | None = None,
) -> dict:
    """Execute managed deploy action (or dry-run) for an existing export run."""
    result = await db.execute(
        select(Export).where(
            Export.id == export_id,
            Export.project_id == project_id,
        )
    )
    export = result.scalar_one_or_none()
    if not export:
        raise ValueError(f"Export {export_id} not found in project {project_id}")

    run_dir = _resolve_export_run_dir_from_export(export)
    if run_dir is None:
        raise ValueError("Export run directory not found. Run export first.")

    model_name = str((export.manifest or {}).get("source_model") or f"project-{project_id}-export-{export_id}")
    result_payload = await execute_deploy_target_plan(
        run_dir=run_dir,
        export_format=export.export_format,
        target_id=target_id,
        model_name=model_name,
        endpoint_name=endpoint_name,
        region=region,
        instance_type=instance_type,
        dry_run=dry_run,
        hf_token=hf_token,
        managed_api_url=managed_api_url,
        managed_api_token=managed_api_token,
        sagemaker_role_arn=sagemaker_role_arn,
        sagemaker_image_uri=sagemaker_image_uri,
        sagemaker_model_data_url=sagemaker_model_data_url,
    )

    # Copy out of the JSON column rather than mutating in place — SQLAlchemy's
    # default JSON type uses identity-equality to detect a dirty column, so
    # `export.manifest = export.manifest` (same dict reference) would not
    # mark the row for UPDATE and the change would be silently dropped.
    existing_manifest = (
        export.manifest if isinstance(export.manifest, dict) else {}
    )
    manifest = dict(existing_manifest)
    history = list(manifest.get("deploy_execution_history") or [])
    execution = result_payload.get("execution") if isinstance(result_payload, dict) else {}
    history.append(
        {
            "target_id": str(result_payload.get("target_id") or target_id),
            "target_kind": str(result_payload.get("target_kind") or ""),
            "dry_run": bool((execution or {}).get("dry_run", dry_run)),
            "status": str((execution or {}).get("status") or ""),
            "started_at": (execution or {}).get("started_at"),
            "finished_at": (execution or {}).get("finished_at"),
        }
    )
    manifest["deploy_execution_history"] = history[-30:]
    manifest["last_deploy_execution"] = portable_paths(execution, run_dir)
    export.manifest = manifest
    await db.flush()
    await db.refresh(export)

    # Persist a deployment-version row (priority.md P25) for non-dry-run
    # executes so the promote / reject / rollback flow has something to
    # operate on. Capture is best-effort: a failure here must not break
    # the deploy execute itself, since the runtime artifact has already
    # been produced.
    deployment_version_id: int | None = None
    if not dry_run:
        try:
            from app.services.deployment_version_service import (
                record_deployment_version,
            )
            from app.models.registry import ModelRegistryEntry

            # Resolve the latest ModelRegistryEntry for this export's
            # underlying experiment. Stamping it on the deployment-version
            # row lets the promote/rollback path keep `registry.promoted_at`
            # in lockstep with the new lifecycle without breaking the
            # legacy registry view (priority.md P25 design note).
            registry_entry_id: int | None = None
            if export.experiment_id is not None:
                registry_lookup = await db.execute(
                    select(ModelRegistryEntry)
                    .where(
                        ModelRegistryEntry.project_id == project_id,
                        ModelRegistryEntry.experiment_id == export.experiment_id,
                    )
                    .order_by(ModelRegistryEntry.id.desc())
                    .limit(1)
                )
                registry_entry = registry_lookup.scalar_one_or_none()
                if registry_entry is not None:
                    registry_entry_id = registry_entry.id

            dv = await record_deployment_version(
                db,
                project_id=project_id,
                export_id=export_id,
                target_id=str(result_payload.get("target_id") or target_id),
                target_kind=str(result_payload.get("target_kind") or "")
                or None,
                endpoint_name=endpoint_name,
                endpoint_handle=str(
                    (execution or {}).get("endpoint_handle") or ""
                )
                or None,
                region=region,
                instance_type=instance_type,
                registry_entry_id=registry_entry_id,
                plan_payload={
                    "target_id": str(
                        result_payload.get("target_id") or target_id
                    ),
                    "target_kind": str(
                        result_payload.get("target_kind") or ""
                    ),
                    "endpoint_name": endpoint_name,
                    "region": region,
                    "instance_type": instance_type,
                    "dry_run": False,
                    "status": str((execution or {}).get("status") or ""),
                    "started_at": (execution or {}).get("started_at"),
                    "finished_at": (execution or {}).get("finished_at"),
                },
            )
            deployment_version_id = dv.id
            await db.flush()
        except Exception as exc:  # pragma: no cover - defensive
            print(
                f"[deployment_version] capture_failed export={export_id} "
                f"target={target_id} err={exc!r}"
            )

    payload = {
        "project_id": project_id,
        "export_id": export_id,
        "export_format": export.export_format.value,
        "run_dir": str(run_dir),
        **result_payload,
    }
    if deployment_version_id is not None:
        payload["deployment_version_id"] = deployment_version_id
    return payload


def _generate_dockerfile(export_format: ExportFormat) -> str:
    """Generate a Dockerfile for the inference server."""
    if export_format == ExportFormat.GGUF:
        return """FROM python:3.11-slim
WORKDIR /app
RUN pip install llama-cpp-python fastapi uvicorn
COPY . .
# serve.py binds HOST (default 127.0.0.1); inside a container it must listen on every interface.
ENV HOST=0.0.0.0
EXPOSE 8080
CMD ["python", "serve.py"]
"""
    elif export_format == ExportFormat.ONNX:
        return """FROM python:3.11-slim
WORKDIR /app
RUN pip install "optimum[onnxruntime]" transformers fastapi uvicorn
COPY . .
# serve.py binds HOST (default 127.0.0.1); inside a container it must listen on every interface.
ENV HOST=0.0.0.0
EXPOSE 8080
CMD ["python", "serve.py"]
"""
    elif export_format == ExportFormat.HUGGINGFACE:
        return """FROM python:3.11-slim
WORKDIR /app
RUN pip install torch transformers accelerate fastapi uvicorn
COPY . .
# serve.py binds HOST (default 127.0.0.1); inside a container it must listen on every interface.
ENV HOST=0.0.0.0
EXPOSE 8080
CMD ["python", "serve.py"]
"""
    else:
        return """FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
# serve.py binds HOST (default 127.0.0.1); inside a container it must listen on every interface.
ENV HOST=0.0.0.0
EXPOSE 8080
CMD ["python", "serve.py"]
"""


async def _archive_compression_files_predating_run(project_id: int, experiment: Any) -> dict | None:
    """T3 export-time check (``id_reuse_guard.archive_compression_files_predating_run``) under the run's
    conversion lock, so no conversion writes into ``compressed/exp-<id>/`` while files are moved. No lock
    (and no folder created) when the run has no compressed folder."""
    from app.services import compression_service
    from app.services.id_reuse_guard import archive_compression_files_predating_run

    eid = int(experiment.id)
    created_at = getattr(experiment, "created_at", None)
    if not (settings.DATA_DIR / "projects" / str(int(project_id)) / "compressed" / f"exp-{eid}").is_dir():
        return None
    async with compression_service.run_conversion_lock(project_id, eid):
        return archive_compression_files_predating_run(project_id, eid, created_at)


async def _auto_convert_for_export(project_id: int, experiment: Any, export: Export) -> dict | None:
    """Convert the run to the export's GGUF / ONNX format in this request when no converted file exists.
    ``{"ok": True, bits, label, output_format, duration_seconds}`` on success (``reused: True`` when another
    export of the same run converted it while this one waited on ``run_conversion_lock``), ``{"ok": False,
    "error"}`` when the conversion ran and failed or the quantization label names no conversion BrewSLM runs
    (``Q4_0`` is refused, never converted to ``Q4_K_M``), None when it cannot run here (TensorRT, no external
    backend, no run model): the caller then explains the Compression step as before."""
    from app.services import compression_service

    fmt = export.export_format.value.lower()
    if export.export_format not in (ExportFormat.GGUF, ExportFormat.ONNX) or not compression_service.can_convert_inline():
        return None
    try:
        plan = compression_service.quantization_plan(export.quantization, fmt)
    except compression_service.QuantizationLabelError as exc:
        return {"ok": False, "error": str(exc)}
    bits = int(plan["bits"])
    output_dir = Path(experiment.output_dir).expanduser() if getattr(experiment, "output_dir", None) else None
    if output_dir is None or not output_dir.is_dir():
        return None
    model_path = output_dir / "model" if (output_dir / "model").is_dir() else output_dir
    async with compression_service.run_conversion_lock(project_id, int(experiment.id)):
        # Another export of this run may have converted it while this one waited: reuse its file -- only the
        # one at the requested bit width (an F16 export never reuses a Q4 file), and only a finished one.
        wanted = compression_service.experiment_compression_dir(project_id, int(experiment.id)) / f"quantized_{bits}bit.{fmt}"
        if wanted.is_file() and compression_service.is_complete_conversion(wanted):
            return {"ok": True, "reused": True, "bits": bits, "label": plan["label"], "output_format": fmt,
                    "duration_seconds": 0}
        try:
            execution = await compression_service.convert_run_for_export(
                project_id, int(experiment.id), str(model_path), bits, fmt,
            )
        except Exception as exc:  # noqa: BLE001 - explained in the export error
            return {"ok": False, "error": str(exc)[:500]}
    if execution.get("returncode") != 0 or not Path(execution["output_model_path"]).is_file():
        tail = (str(execution.get("stderr") or execution.get("stdout") or "").strip().splitlines() or [""])[-1]
        return {"ok": False, "error": f"the conversion exited with code {execution.get('returncode')}" + (f" ({tail[:300]})" if tail else "")}
    return {"ok": True, "bits": bits, "label": plan["label"], "output_format": fmt,
            "duration_seconds": execution.get("duration_seconds")}


async def gguf_decoding_params(db: AsyncSession, experiment_id: int) -> tuple[dict[str, Any], str]:
    """The decoding a GGUF package carries: the run's newest built-in eval's recorded decoding
    (``metrics.inference.decoding`` + ``details.inference.max_new_tokens``) mapped to llama.cpp / Ollama names
    (do_sample false -> temperature 0; repetition_penalty -> repeat_penalty; top_k / top_p / min_p;
    max_new_tokens -> num_predict), over ``GGUF_EXPORT_PARAMS`` for anything it does not record. Returns
    ``(params, source)``; source ``"eval #<id>"`` or ``"default"`` (no eval recorded its decoding)."""
    from app.models.experiment import EvalResult
    from app.services.decoding_settings import GGUF_EXPORT_PARAMS
    from app.services.eval_set_service import default_eval_results_clause

    params: dict[str, Any] = dict(GGUF_EXPORT_PARAMS)
    latest = (
        await db.execute(
            select(EvalResult).where(EvalResult.experiment_id == experiment_id).where(default_eval_results_clause())
            .order_by(EvalResult.id.desc()).limit(1)
        )
    ).scalar_one_or_none()
    metrics = latest.metrics if latest is not None and isinstance(latest.metrics, dict) else {}
    details = latest.details if latest is not None and isinstance(latest.details, dict) else {}
    inference = metrics.get("inference") if isinstance(metrics.get("inference"), dict) else {}
    decoding = inference.get("decoding") if isinstance(inference.get("decoding"), dict) else None
    if not decoding:
        decoding = ((details.get("inference") or {}).get("decoding")) if isinstance(details.get("inference"), dict) else None
    if not isinstance(decoding, dict) or not decoding:
        return params, "default"

    def num(key: str) -> float | None:
        value = decoding.get(key)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    sample = decoding.get("do_sample") is True
    params["temperature"] = (num("temperature") or 0) if sample else 0
    if num("repetition_penalty") is not None:
        params["repeat_penalty"] = num("repetition_penalty")
    if sample:
        for key in ("top_k", "top_p", "min_p"):
            if num(key) is not None:
                params[key] = int(num(key)) if key == "top_k" else num(key)
    max_new = (details.get("inference") or {}).get("max_new_tokens") if isinstance(details.get("inference"), dict) else None
    if isinstance(max_new, int) and max_new > 0:
        params["num_predict"] = max_new
    return params, f"eval #{latest.id}"


def packaged_quantization_label(export: Export, files: list[Path]) -> str:
    """What the package's model file is, read from the converted file BrewSLM wrote
    (``quantized_<bits>bit.gguf`` -> ``Q4_K_M``...; ``quantized_8bit.onnx`` -> ``int8 (dynamic)``), else
    the export's own quantization label, else ``none``. An ONNX export is int8 even with no label set."""
    import re

    from app.services.compression_service import GGUF_TYPE_BY_BITS

    fmt = export.export_format.value.lower()
    for path in files:
        m = re.fullmatch(r"quantized_(\d+)bit\.(gguf|onnx)", path.name)
        if not m or m.group(2) != fmt:
            continue
        bits = int(m.group(1))
        if fmt == "onnx" and bits == 8:
            return "int8 (dynamic)"
        if fmt == "gguf" and bits in GGUF_TYPE_BY_BITS:
            return GGUF_TYPE_BY_BITS[bits] + (" (unquantized)" if bits == 16 else "")
    return export.quantization or "none"


def pick_gguf(gguf_files: list[Path], quantization: str | None) -> Path | None:
    """The packaged GGUF the export's quantization asks for: ``quantized_<bits>bit.gguf`` when the label maps
    to a bit width (``compression_service.quantization_plan``), else the first file (newest)."""
    if not gguf_files:
        return None
    from app.services.compression_service import QuantizationLabelError, quantization_plan

    try:
        bits = quantization_plan(quantization, "gguf")["bits"]
    except QuantizationLabelError:
        bits = None
    if bits is not None:
        for path in gguf_files:
            if path.name == f"quantized_{bits}bit.gguf":
                return path
    return gguf_files[0]


def training_chat_wrap(experiment: Any) -> str | None:
    """How training rendered the rows, as the run's ``training_report.json`` records it
    (``runtime_environment.chat_template_rewrap``: "tokenizer_chat_template" / "raw_prompt" / "preset:<name>");
    None when not recorded."""
    out = str(getattr(experiment, "output_dir", "") or "").strip()
    if not out:
        return None
    for path in (Path(out).expanduser() / "training_report.json", Path(out).expanduser() / "model" / "training_report.json"):
        try:
            if path.is_file():
                env = (json.loads(path.read_text(encoding="utf-8")) or {}).get("runtime_environment") or {}
                value = env.get("chat_template_rewrap") if isinstance(env, dict) else None
                return str(value) if value else None
        except (OSError, ValueError):
            continue
    return None


GGUF_NUM_CTX_FLOOR = 2048
GGUF_DEFAULT_GENERATION_TOKENS = 256


def gguf_num_ctx(max_seq_length: int | None, num_predict: Any) -> int | None:
    """Ollama ``num_ctx`` for the package: room for a prompt as long as the training window plus the
    evaluated generation budget (``num_predict``, else serve.py's 256), rounded up to 256 and never below
    Ollama's 2048 default, so a prompt that fit the eval is never shifted out of context. None when the run
    recorded no ``max_seq_length`` (nothing is guessed)."""
    if not isinstance(max_seq_length, int) or max_seq_length <= 0:
        return None
    gen = num_predict if isinstance(num_predict, int) and num_predict > 0 else GGUF_DEFAULT_GENERATION_TOKENS
    need = max_seq_length + gen
    return max(GGUF_NUM_CTX_FLOOR, -(-need // 256) * 256)


def gguf_template_dirs(experiment: Any) -> list[Path]:
    """Where the run's tokenizer files live (its saved model dir, then its output dir)."""
    out = str(getattr(experiment, "output_dir", "") or "").strip()
    if not out:
        return []
    root = Path(out).expanduser()
    return [root / "model", root]


def write_gguf_decoding(
    run_dir: Path, gguf_file: Path, params: dict[str, Any] | None = None, source: str = "default",
    *, template: dict[str, Any] | None = None, num_ctx: int | None = None,
) -> dict[str, Any]:
    """Write ``Modelfile`` (Ollama) next to ``model/`` with the decoding BrewSLM evaluated with (``params``
    from ``gguf_decoding_params``; default ``GGUF_EXPORT_PARAMS``: greedy, no repetition penalty, no top-k /
    top-p / min-p filter). ``template`` (``gguf_chat_template.modelfile_template``): the chat template the
    run was trained with as ``TEMPLATE`` / ``SYSTEM`` / ``stop`` lines, or a note saying why there is none.
    ``num_ctx``: the run's ``max_seq_length``. Returns the manifest ``decoding`` block."""
    from app.services.decoding_settings import GGUF_EXPORT_PARAMS

    params = dict(params or GGUF_EXPORT_PARAMS)
    if isinstance(num_ctx, int) and num_ctx > 0:
        params["num_ctx"] = num_ctx
    rel = gguf_file.relative_to(run_dir).as_posix()
    lines = [
        f"# Generated by BrewSLM: decodes the way the model was evaluated ({source}).",
        "# ollama create <name> -f Modelfile",
    ]
    if template is not None and not template.get("written") and template.get("note"):
        lines.append(f"# {template['note']}")
    lines.append(f"FROM {json.dumps('./' + rel)}")
    if template is not None and template.get("written"):
        lines += list(template.get("lines") or [])
    lines += [f"PARAMETER {key} {value}" for key, value in params.items()]
    (run_dir / "Modelfile").write_text("\n".join(lines) + "\n", encoding="utf-8")
    block: dict[str, Any] = {"modelfile": "Modelfile", "written": params, "source": source, "replaced": {}}
    if template is not None:
        block["template"] = {k: v for k, v in template.items() if k != "lines"}
    return block


_SERVE_PROMPT_FORMAT = '''# Prompt format: the same as BrewSLM's held-out evaluation. A request's turns go through the
# tokenizer's chat template (add_generation_prompt) when the model has one; else the raw prompt
# (a system message ahead of it, or "role: content" lines + "assistant: " for a dialogue).
# CHAT_TEMPLATE=off (or "raw": true on a request) sends the prompt exactly as written.
PACKAGE_CHAT_DEFAULT = "__CHAT_DEFAULT__" == "on"
APPLY_CHAT_TEMPLATE = os.getenv("CHAT_TEMPLATE", "__CHAT_DEFAULT__").strip().lower() not in {"off", "0", "false", "no", "raw"}


class InferenceRequest(BaseModel):
    prompt: str = ""
    system: str | None = None
    messages: list[dict] | None = None
    raw: bool = False
    max_tokens: int = __DEFAULT_MAX_TOKENS__
    temperature: float = __DEFAULT_TEMPERATURE__


def chat_messages(req) -> list[dict]:
    if req.messages:
        msgs = [{"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")} for m in req.messages]
    else:
        msgs = [{"role": "user", "content": req.prompt}]
    if req.system and not any(m["role"] == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": req.system})
    return msgs


def plain_prompt(req, messages) -> str:
    if req.messages:
        return "".join(f"{m['role']}: {m['content']}\\n" for m in messages) + "assistant: "
    if req.system:
        return f"{req.system}\\n\\n{req.prompt}"
    return req.prompt


def require_input(req) -> None:
    """422 when the request has neither a prompt nor messages (nothing to answer)."""
    if not (req.prompt or "").strip() and not req.messages:
        raise HTTPException(status_code=422, detail="Send a non-empty `prompt` or `messages`.")


def raw_reason(req) -> str | None:
    """Why a request is sent as written although the package defaults to the chat template (None: it is not)."""
    if not APPLY_CHAT_TEMPLATE:
        return "CHAT_TEMPLATE is off"
    if req.raw:
        return "the request asked for raw"
    return None


def format_prompt(req, tok) -> tuple[str, str, str | None]:
    """(text the model is given, "chat_template" | "raw", why it fell back to raw or None)."""
    messages = chat_messages(req)
    note = raw_reason(req)
    if note is None:
        if not (getattr(tok, "chat_template", None) and hasattr(tok, "apply_chat_template")):
            note = "the tokenizer has no chat template; sent as written"
        else:
            try:
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                if isinstance(text, str) and text.strip():
                    return text, "chat_template", None
                note = "the chat template rendered empty text; sent as written"
            except Exception as exc:
                note = f"the chat template failed ({type(exc).__name__}); sent as written"
    # CHAT_TEMPLATE off as the package's own default (the task builds its own prompt) is not a fallback.
    return plain_prompt(req, messages), "raw", (note if PACKAGE_CHAT_DEFAULT else None)
'''


def _serve_prompt_format(*, chat_template: bool, max_tokens: str, temperature: str) -> str:
    return (
        _SERVE_PROMPT_FORMAT.replace("__CHAT_DEFAULT__", "on" if chat_template else "off")
        .replace("__DEFAULT_MAX_TOKENS__", max_tokens)
        .replace("__DEFAULT_TEMPERATURE__", temperature)
    )


RAW_PROMPT_MODELFILE_TEMPLATE = "{{ if .System }}{{ .System }}\n\n{{ end }}{{ .Prompt }}"


def gguf_package_template(serve_chat: dict[str, Any], experiment: Any) -> dict[str, Any]:
    """The ONE chat-template decision of a GGUF package: serve.py's default (``CHAT_TEMPLATE``), the
    Modelfile's TEMPLATE and so the Ollama smoke test (which loads that Modelfile) all follow it.

    ``serve_chat`` (``serve_chat_template_default``, eval's rule) decides. Chat template on -> the Modelfile
    carries the run's chat template (``gguf_chat_template.modelfile_template``), or a note when it cannot
    (Ollama then uses the GGUF's own template, as serve.py does). Off (the task builds its own prompt) -> a
    pass-through TEMPLATE, so Ollama also sends the prompt as written (system message, blank line, prompt:
    serve.py's ``plain_prompt``) instead of the GGUF's chat template. Returns the template block
    ``write_gguf_decoding`` takes, plus ``chat_template`` (bool) and ``serve_reason``."""
    from app.services.gguf_chat_template import modelfile_template

    if not serve_chat.get("apply"):
        return {
            "written": True, "family": "raw", "source": "prompt as written", "default_system": False,
            "reason": str(serve_chat.get("reason") or ""),
            "lines": [f'TEMPLATE """{RAW_PROMPT_MODELFILE_TEMPLATE}"""'],
            "chat_template": False, "serve_reason": serve_chat.get("reason"),
        }
    cfg = experiment.config if isinstance(getattr(experiment, "config", None), dict) else {}
    block = modelfile_template(
        gguf_template_dirs(experiment),
        use_tokenizer_chat_template=cfg.get("use_tokenizer_chat_template") is not False,
        chat_wrap=training_chat_wrap(experiment),
    )
    return {**block, "chat_template": True, "serve_reason": serve_chat.get("reason")}


def serving_release_note(export_format: ExportFormat, serve_chat: dict[str, Any]) -> str:
    """RELEASE_NOTES "Serving" lines: how serve.py formats prompts and where it listens."""
    if export_format not in {ExportFormat.HUGGINGFACE, ExportFormat.DOCKER, ExportFormat.ONNX, ExportFormat.GGUF}:
        return (
            "- Serving: serve.py is a stub for this format (integrate your runtime); it listens on HOST "
            "(default 127.0.0.1) and PORT (default 8080).\n"
        )
    gguf = export_format == ExportFormat.GGUF
    who = "`python serve.py` and the Modelfile (Ollama) both" if gguf else "`python serve.py`"
    fmt = (
        ("wrap" if gguf else "wraps") + " each request in the model's chat template, as evaluated"
        + (" (serve.py uses the GGUF file's own template)" if gguf else "")
        if serve_chat.get("apply")
        else ("send" if gguf else "sends") + f" prompts as written ({serve_chat.get('reason')})"
    )
    return (
        f"- Serving: {who} {fmt}; CHAT_TEMPLATE=off makes serve.py send raw prompts. serve.py listens on HOST "
        "(default 127.0.0.1, this machine only) and PORT (default 8080); the Dockerfile sets HOST=0.0.0.0 so "
        "the container is reachable. Greedy decoding by default, as evaluated.\n"
    )


def serve_chat_template_default(project_id: int, experiment: Any) -> dict[str, Any]:
    """Whether the package's serve.py wraps prompts in the chat template by default -- the rule held-out
    evaluation uses (``evaluation_service``): yes, unless the task's handler builds its own complete prompt
    (``handler_wraps_own_prompt``, e.g. label classification). ``{apply, reason}``; unreadable -> apply
    (eval's default)."""
    try:
        from app.services.eval_task_handler_service import build_eval_context, handler_wraps_own_prompt

        cfg = experiment.config if isinstance(getattr(experiment, "config", None), dict) else {}
        ctx, handler = build_eval_context(
            project_id=project_id, experiment_id=int(getattr(experiment, "id", 0) or 0), eval_type="export",
            dataset_name="test", experiment_task_type=str(cfg.get("task_type") or "").strip() or None,
        )
        if handler_wraps_own_prompt(handler, getattr(ctx, "manifest", None)):
            return {"apply": False, "reason": f"the {handler.profile_id} task builds its own prompt (evaluated without a chat template)"}
        return {"apply": True, "reason": "evaluated through the tokenizer's chat template"}
    except Exception as exc:  # noqa: BLE001 - never fail an export over this
        return {"apply": True, "reason": f"task not readable ({exc}); chat template on, as evaluation defaults"}


def _generate_inference_script(
    export_format: ExportFormat, gguf_name: str | None = None, gguf_params: dict[str, Any] | None = None,
    *, chat_template: bool = True,
) -> str:
    """Generate an inference server script tailored to export format. ``gguf_name``: the packaged GGUF
    file under ``model/`` (the server's default path). ``chat_template``: whether requests are wrapped in
    the model's chat template by default (``serve_chat_template_default``; ``CHAT_TEMPLATE`` env overrides).
    Every script binds ``HOST`` (default 127.0.0.1) and ``PORT`` (default 8080); the Dockerfile sets
    ``HOST=0.0.0.0``."""
    if export_format in {ExportFormat.HUGGINGFACE, ExportFormat.DOCKER}:
        return _HF_SERVE_SCRIPT.replace(
            "__PROMPT_FORMAT__", _serve_prompt_format(chat_template=chat_template, max_tokens="256", temperature="0.0"),
        )

    if export_format == ExportFormat.GGUF:
        from app.services.decoding_settings import GGUF_EXPORT_PARAMS

        params = {**GGUF_EXPORT_PARAMS, **(gguf_params or {})}
        values = {
            "__PROMPT_FORMAT__": _serve_prompt_format(
                chat_template=chat_template, max_tokens="__MAX_TOKENS__", temperature="__TEMPERATURE__",
            ),
            "__GGUF_PATH__": json.dumps(f"./model/{gguf_name or 'model.gguf'}"),
            "__TEMPERATURE__": repr(float(params.get("temperature") or 0.0)),
            "__REPEAT_PENALTY__": repr(float(params.get("repeat_penalty", 1.0))),
            "__TOP_K__": repr(int(params.get("top_k", 0))),
            "__TOP_P__": repr(float(params.get("top_p", 1.0))),
            "__MIN_P__": repr(float(params.get("min_p", 0.0))),
            "__MAX_TOKENS__": repr(int(params.get("num_predict") or 256)),
        }
        script = _GGUF_SERVE_SCRIPT
        for key, value in values.items():
            script = script.replace(key, value)
        return script
    return _generate_other_inference_script(export_format, chat_template=chat_template)


_HF_SERVE_SCRIPT = '''"""Auto-generated inference server for exported SLM model."""
import json
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="SLM Inference Server")
MODEL_PATH = os.getenv("MODEL_PATH", "./model")
model = None
tokenizer = None
load_error = None


__PROMPT_FORMAT__

class InferenceResponse(BaseModel):
    text: str
    tokens_used: int
    prompt_format: str = "raw"
    # Why the prompt went in as written although the package defaults to the chat template.
    prompt_format_note: str | None = None


@app.on_event("startup")
async def startup():
    global model, tokenizer, load_error
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        if torch.cuda.is_available():
            model = model.to("cuda")
        model.eval()
    except Exception as e:
        load_error = str(e)


@app.post("/generate", response_model=InferenceResponse)
async def generate(req: InferenceRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail=f"Model not ready: {load_error}")
    import torch

    require_input(req)
    text_in, prompt_format, prompt_note = format_prompt(req, tokenizer)
    inputs = tokenizer(text_in, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature if req.temperature > 0 else 1.0,
            do_sample=req.temperature > 0,
            num_beams=1,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            **({"top_k": 0, "top_p": 1.0} if req.temperature > 0 else {}),
        )
    prompt_tokens = inputs["input_ids"].shape[-1]
    generated_tokens = output_ids[0][prompt_tokens:]
    text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return InferenceResponse(
        text=text, tokens_used=int(generated_tokens.shape[-1]), prompt_format=prompt_format,
        prompt_format_note=prompt_note,
    )


@app.get("/health")
async def health():
    with open("manifest.json") as f:
        manifest = json.load(f)
    return {
        "status": "ok" if model is not None else "degraded",
        "format": "huggingface",
        "chat_template": APPLY_CHAT_TEMPLATE,
        "model_path": MODEL_PATH,
        "load_error": load_error,
        "manifest": manifest,
    }


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8080")))
'''


_GGUF_SERVE_SCRIPT = '''"""Auto-generated GGUF inference server (greedy decoding by default, as evaluated)."""
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="SLM Inference Server")
MODEL_PATH = os.getenv("MODEL_PATH", __GGUF_PATH__)
llm = None
load_error = None


__PROMPT_FORMAT__

class InferenceResponse(BaseModel):
    text: str
    tokens_used: int
    prompt_format: str = "raw"
    # Why the prompt went in as written although the package defaults to the chat template.
    prompt_format_note: str | None = None


def gguf_chat_template(model) -> str | None:
    """The chat template the GGUF file carries (llama.cpp reads it from the file's metadata)."""
    meta = getattr(model, "metadata", None) or {}
    value = meta.get("tokenizer.chat_template") if isinstance(meta, dict) else None
    return value if isinstance(value, str) and value.strip() else None


@app.on_event("startup")
async def startup():
    global llm, load_error
    try:
        from llama_cpp import Llama
        model_path = Path(MODEL_PATH)
        if not model_path.exists():
            candidates = sorted(Path("./model").glob("*.gguf"))
            if candidates:
                model_path = candidates[0]
        if not model_path.exists():
            raise RuntimeError("No .gguf model file found under ./model")
        llm = Llama(model_path=str(model_path), n_ctx=4096)
    except Exception as e:
        load_error = str(e)


@app.post("/generate", response_model=InferenceResponse)
async def generate(req: InferenceRequest):
    if llm is None:
        raise HTTPException(status_code=503, detail=f"Model not ready: {load_error}")
    require_input(req)
    sampling = dict(
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        repeat_penalty=__REPEAT_PENALTY__,
        top_k=__TOP_K__,
        top_p=__TOP_P__,
        min_p=__MIN_P__,
    )
    messages = chat_messages(req)
    note = raw_reason(req)
    if note is None and not gguf_chat_template(llm):
        note = "the GGUF file carries no chat template; sent as written"
    if note is None:
        # The GGUF's own chat template renders the turns, as evaluation rendered them.
        out = llm.create_chat_completion(messages=messages, **sampling)
        choice = out.get("choices", [{}])[0]
        text, prompt_format = (choice.get("message") or {}).get("content") or "", "chat_template"
    else:
        out = llm(plain_prompt(req, messages), **sampling)
        choice = out.get("choices", [{}])[0]
        text, prompt_format = choice.get("text", ""), "raw"
    usage = out.get("usage", {})
    return InferenceResponse(
        text=text,
        tokens_used=int(usage.get("total_tokens", 0)),
        prompt_format=prompt_format,
        # CHAT_TEMPLATE=off is the package's own choice when the task builds its own prompt: no note then.
        prompt_format_note=note if PACKAGE_CHAT_DEFAULT else None,
    )


@app.get("/health")
async def health():
    with open("manifest.json") as f:
        manifest = json.load(f)
    return {
        "status": "ok" if llm is not None else "degraded",
        "format": "gguf",
        "chat_template": APPLY_CHAT_TEMPLATE,
        "model_path": MODEL_PATH,
        "load_error": load_error,
        "manifest": manifest,
    }


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8080")))
'''


def _generate_other_inference_script(export_format: ExportFormat, *, chat_template: bool = True) -> str:
    if export_format == ExportFormat.ONNX:
        return _ONNX_SERVE_SCRIPT.replace(
            "__PROMPT_FORMAT__", _serve_prompt_format(chat_template=chat_template, max_tokens="128", temperature="0.0"),
        )
    return _STUB_SERVE_SCRIPT


_ONNX_SERVE_SCRIPT = '''"""Auto-generated ONNX inference server."""
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="SLM ONNX Inference Server")
MODEL_PATH = os.getenv("MODEL_PATH", "./model")
model = None
tokenizer = None
load_error = None
resolved_model_dir = MODEL_PATH


__PROMPT_FORMAT__

class InferenceResponse(BaseModel):
    text: str
    tokens_used: int
    prompt_format: str = "raw"
    # Why the prompt went in as written although the package defaults to the chat template.
    prompt_format_note: str | None = None


@app.on_event("startup")
async def startup():
    global model, tokenizer, load_error, resolved_model_dir
    try:
        from optimum.onnxruntime import ORTModelForCausalLM
        from transformers import AutoTokenizer

        base_path = Path(MODEL_PATH)
        model_dir = base_path
        file_name = None
        if base_path.exists():
            candidates = sorted(base_path.rglob("*.onnx"))
            if candidates:
                file_name = candidates[0].name
                model_dir = candidates[0].parent
        resolved_model_dir = str(model_dir)
        tokenizer = AutoTokenizer.from_pretrained(resolved_model_dir, trust_remote_code=True)
        model = ORTModelForCausalLM.from_pretrained(resolved_model_dir, file_name=file_name)
    except Exception as e:
        load_error = str(e)


@app.post("/generate", response_model=InferenceResponse)
async def generate(req: InferenceRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail=f"Model not ready: {load_error}")
    require_input(req)
    text_in, prompt_format, prompt_note = format_prompt(req, tokenizer)
    inputs = tokenizer(text_in, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=req.max_tokens,
        temperature=req.temperature if req.temperature > 0 else 1.0,
        do_sample=req.temperature > 0,
        num_beams=1,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        **({"top_k": 0, "top_p": 1.0} if req.temperature > 0 else {}),
    )
    prompt_tokens = inputs["input_ids"].shape[-1]
    generated_tokens = output_ids[0][prompt_tokens:]
    text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return InferenceResponse(
        text=text, tokens_used=int(generated_tokens.shape[-1]), prompt_format=prompt_format,
        prompt_format_note=prompt_note,
    )


@app.get("/health")
async def health():
    with open("manifest.json") as f:
        manifest = json.load(f)
    return {
        "status": "ok" if model is not None else "degraded",
        "format": "onnx",
        "chat_template": APPLY_CHAT_TEMPLATE,
        "model_path": MODEL_PATH,
        "resolved_model_dir": resolved_model_dir,
        "load_error": load_error,
        "manifest": manifest,
    }


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8080")))
'''

_STUB_SERVE_SCRIPT = '''"""Auto-generated inference server (manual runtime integration required)."""
import json
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="SLM Inference Server")


class InferenceRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7


class InferenceResponse(BaseModel):
    text: str
    tokens_used: int


@app.post("/generate", response_model=InferenceResponse)
async def generate(req: InferenceRequest):
    raise HTTPException(
        status_code=501,
        detail="Inference runtime not auto-generated for this export format. Integrate your runtime engine in serve.py.",
    )


@app.get("/health")
async def health():
    with open("manifest.json") as f:
        manifest = json.load(f)
    return {"status": "degraded", "manifest": manifest}


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8080")))
'''


def _resolve_optimizer_target_context(target_id: str) -> dict[str, Any]:
    target = target_profile_service.get_target_by_id(target_id)
    if not target:
        raise ValueError(f"Target profile {target_id} not found")
    preferred_formats = {
        str(item or "").strip().lower()
        for item in list(target.constraints.preferred_formats or [])
        if str(item or "").strip()
    }
    target_device = target_profile_service.resolve_target_device(target.id, fallback="laptop")
    target_memory_budget_gb = _coerce_float_positive(target.constraints.min_vram_gb)
    return {
        "target": target,
        "preferred_formats": preferred_formats,
        "target_device": target_device,
        "target_memory_budget_gb": target_memory_budget_gb,
    }


def _select_probe_candidate_ids(
    *,
    discovered: list[dict[str, Any]],
    preferred_formats: set[str],
    max_probe_candidates: int,
) -> set[str]:
    limit = max(1, int(max_probe_candidates))
    rows = [
        item
        for item in sorted(
            discovered,
            key=lambda item: (
                0 if item["runtime_template"] in preferred_formats else 1,
                item["size_bytes"],
                str(item["id"]),
            ),
        )
        if bool(item.get("probe_supported"))
    ][:limit]
    return {str(item["id"]) for item in rows}


async def _evaluate_optimizer_candidates_for_target(
    *,
    project_id: int,
    target_id: str,
    discovered: list[dict[str, Any]],
    max_probe_candidates: int = 3,
    probe_cache: dict[str, tuple[dict[str, Any] | None, str]] | None = None,
) -> dict[str, Any]:
    context = _resolve_optimizer_target_context(target_id)
    preferred_formats = set(context["preferred_formats"])
    target_device = str(context["target_device"])
    target_memory_budget_gb = _coerce_float_positive(context.get("target_memory_budget_gb"))
    benchmark_probe_ids = _select_probe_candidate_ids(
        discovered=discovered,
        preferred_formats=preferred_formats,
        max_probe_candidates=max_probe_candidates,
    )
    local_probe_cache = probe_cache if probe_cache is not None else {}

    candidates: list[OptimizationCandidate] = []
    for candidate in discovered:
        candidate_id = str(candidate["id"])
        fallback_reason = ""
        measured_report: dict[str, Any] | None = None
        if candidate_id in benchmark_probe_ids:
            cached = local_probe_cache.get(candidate_id)
            if cached is None:
                measured_report, fallback_reason = await _run_optimizer_benchmark_probe(
                    project_id=project_id,
                    candidate=candidate,
                )
                local_probe_cache[candidate_id] = (measured_report, fallback_reason)
            else:
                measured_report, fallback_reason = cached
        elif not bool(candidate.get("probe_supported")):
            fallback_reason = (
                f"Runtime probe is not available for format '{candidate['runtime_template']}'."
            )
        else:
            fallback_reason = "Candidate skipped for runtime probe budget; metrics estimated from artifact profile."

        if measured_report is not None:
            metric, metric_source, metric_sources, measurement = _build_measured_candidate_metrics(
                candidate=candidate,
                report=measured_report,
            )
        else:
            metric, metric_source, metric_sources, measurement = _build_estimated_candidate_metrics(
                candidate=candidate,
                target_device=target_device,
                fallback_reason=fallback_reason or "Runtime probe did not complete.",
            )
        confidence = _metric_confidence(metric_source, metric_sources)
        measurement = dict(measurement or {})
        measurement["confidence"] = dict(confidence)

        reasons: list[str] = []
        if candidate["runtime_template"] in preferred_formats:
            reasons.append("Matches target preferred runtime format.")
        elif preferred_formats:
            preferred_label = ", ".join(sorted(preferred_formats))
            reasons.append(f"Not a preferred target format ({preferred_label}); kept for tradeoff comparison.")

        if metric_source != "measured":
            fallback_text = str(measurement.get("fallback_reason") or "").strip()
            if fallback_text:
                reasons.append(fallback_text)
            remediation_hint = str(measurement.get("fallback_remediation_hint") or "").strip()
            if remediation_hint:
                reasons.append(f"Remediation: {remediation_hint}")
        else:
            reasons.append("Latency and quality proxy measured from a live local benchmark probe.")

        if (
            target_memory_budget_gb is not None
            and float(metric.memory_gb) > float(target_memory_budget_gb)
        ):
            reasons.append(
                (
                    f"Estimated memory footprint {metric.memory_gb:.3f} GB exceeds target baseline "
                    f"{target_memory_budget_gb:.3f} GB."
                )
            )

        candidates.append(
            OptimizationCandidate(
                id=candidate_id,
                name=str(candidate["name"]),
                quantization=str(candidate["quantization"]),
                runtime_template=str(candidate["runtime_template"]),
                metrics=metric,
                reasons=reasons,
                metric_source=metric_source,
                metric_sources=metric_sources,
                measurement=measurement,
                confidence=confidence,
            )
        )

    candidates.sort(
        key=lambda row: _optimization_rank_key(
            candidate=row,
            preferred_formats=preferred_formats,
            target_memory_budget_gb=target_memory_budget_gb,
        )
    )
    if candidates:
        candidates[0].is_recommended = True
        candidates[0].reasons.append("Best measured/estimated latency-quality tradeoff for this target.")

    source_counts = {"measured": 0, "mixed": 0, "estimated": 0}
    for row in candidates:
        token = str(row.metric_source or "estimated").strip().lower() or "estimated"
        if token in source_counts:
            source_counts[token] += 1
        else:
            source_counts["estimated"] += 1

    return {
        "target_id": target_id,
        "target_device": target_device,
        "preferred_formats": preferred_formats,
        "target_memory_budget_gb": target_memory_budget_gb,
        "probe_candidate_ids": sorted(benchmark_probe_ids),
        "candidates": candidates,
        "source_counts": source_counts,
        "probe_cache": local_probe_cache,
    }


def _matrix_run_path(project_id: int, run_id: str) -> Path:
    return _optimization_matrix_runs_dir(project_id) / f"{run_id}.json"


def _persist_matrix_run_payload(project_id: int, payload: dict[str, Any]) -> Path:
    run_id = str(payload.get("run_id") or "").strip()
    if not run_id:
        raise ValueError("Matrix run payload missing run_id.")
    run_path = _matrix_run_path(project_id, run_id)
    payload["run_hash"] = _hash_json_payload(payload)
    run_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    pointer = {
        "run_id": run_id,
        "run_path": str(run_path),
        "run_hash": str(payload.get("run_hash") or ""),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _optimization_matrix_latest_pointer(project_id).write_text(
        json.dumps(pointer, indent=2),
        encoding="utf-8",
    )
    return run_path


def _load_matrix_run_payload(project_id: int, run_id: str) -> dict[str, Any]:
    token = str(run_id or "").strip()
    if not token:
        raise ValueError("run_id is required.")
    path = _matrix_run_path(project_id, token)
    if not path.exists() or not path.is_file():
        raise ValueError(f"Optimization matrix run '{token}' not found.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse optimization matrix run '{token}': {exc}") from exc
    payload["_run_path"] = str(path)
    return payload


async def optimize_for_target(
    db: AsyncSession, project_id: int, target_id: str
) -> OptimizationResponse:
    _ = db
    discovered = _discover_optimizer_candidates(project_id=project_id)
    if not discovered:
        raise ValueError(
            (
                "No model artifacts were found for optimization. "
                "Create at least one trained model (or compressed artifact) before running target optimization."
            )
        )
    discovered_by_id = {
        str(item["id"]): dict(item)
        for item in discovered
        if str(item.get("id") or "").strip()
    }
    prompt_set = _ensure_optimization_prompt_set(project_id)
    eval_payload = await _evaluate_optimizer_candidates_for_target(
        project_id=project_id,
        target_id=target_id,
        discovered=discovered,
        max_probe_candidates=3,
        probe_cache={},
    )
    candidates = list(eval_payload["candidates"])

    optimization_run = _persist_optimization_run(
        project_id=project_id,
        target_id=target_id,
        target_device=str(eval_payload["target_device"]),
        preferred_formats=set(eval_payload["preferred_formats"]),
        candidates=candidates,
        discovered_by_id=discovered_by_id,
        prompt_set=prompt_set,
    )
    return OptimizationResponse(
        project_id=project_id,
        target_id=target_id,
        candidates=candidates,
        optimization_run=optimization_run,
    )


async def start_optimization_matrix_run(
    db: AsyncSession,
    *,
    project_id: int,
    target_ids: list[str] | None = None,
    max_probe_candidates_per_target: int = 3,
) -> OptimizationMatrixRunResponse:
    _ = db
    discovered = _discover_optimizer_candidates(project_id=project_id)
    if not discovered:
        raise ValueError(
            (
                "No model artifacts were found for optimization. "
                "Create at least one trained model (or compressed artifact) before running matrix optimization."
            )
        )
    discovered_by_id = {
        str(item["id"]): dict(item)
        for item in discovered
        if str(item.get("id") or "").strip()
    }
    available_targets = [row for row in target_profile_service.list_targets() if str(row.id or "").strip()]
    available_ids = [str(row.id).strip().lower() for row in available_targets]
    requested_ids = [
        str(item or "").strip().lower()
        for item in list(target_ids or [])
        if str(item or "").strip()
    ]
    resolved_target_ids = requested_ids or available_ids
    if not resolved_target_ids:
        raise ValueError("No target profiles are available for matrix optimization.")
    missing = [item for item in resolved_target_ids if item not in available_ids]
    if missing:
        raise ValueError(f"Unknown target profile(s) for matrix optimization: {', '.join(sorted(set(missing)))}")

    prompt_set = _ensure_optimization_prompt_set(project_id)
    run_id = f"matrix-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    started_at = datetime.now(timezone.utc).isoformat()
    run_payload: dict[str, Any] = {
        "schema": "slm.optimization-matrix/v1",
        "run_id": run_id,
        "project_id": project_id,
        "status": "running",
        "started_at": started_at,
        "completed_at": None,
        "target_ids": list(resolved_target_ids),
        "prompt_set": dict(prompt_set),
        "runtime_fingerprint": _runtime_fingerprint(),
        "summary": {},
        "targets": [],
        "error": None,
    }
    _persist_matrix_run_payload(project_id, dict(run_payload))

    probe_cache: dict[str, tuple[dict[str, Any] | None, str]] = {}
    target_rows: list[dict[str, Any]] = []
    measured_total = 0
    mixed_total = 0
    estimated_total = 0
    candidate_eval_total = 0
    try:
        for target_id in resolved_target_ids:
            eval_payload = await _evaluate_optimizer_candidates_for_target(
                project_id=project_id,
                target_id=target_id,
                discovered=discovered,
                max_probe_candidates=max_probe_candidates_per_target,
                probe_cache=probe_cache,
            )
            probe_cache = dict(eval_payload.get("probe_cache") or {})
            candidates = [row for row in list(eval_payload.get("candidates") or []) if isinstance(row, OptimizationCandidate)]
            source_counts = dict(eval_payload.get("source_counts") or {})
            measured_total += int(source_counts.get("measured") or 0)
            mixed_total += int(source_counts.get("mixed") or 0)
            estimated_total += int(source_counts.get("estimated") or 0)
            candidate_eval_total += len(candidates)

            serialized_candidates: list[dict[str, Any]] = []
            for rank, row in enumerate(candidates, start=1):
                source_candidate = dict(discovered_by_id.get(str(row.id)) or {})
                measurement = dict(row.measurement or {})
                artifact_identifier = _build_optimization_artifact_identifier(
                    source_candidate if source_candidate else {
                        "artifact_path": measurement.get("artifact_path"),
                        "model_ref": measurement.get("model_ref"),
                        "runtime_template": row.runtime_template,
                        "quantization": row.quantization,
                        "size_bytes": measurement.get("model_size_bytes") or 0,
                        "file_count": measurement.get("file_count") or 0,
                    }
                )
                rank_score = _optimization_rank_key(
                    candidate=row,
                    preferred_formats=set(eval_payload["preferred_formats"]),
                    target_memory_budget_gb=_coerce_float_positive(eval_payload.get("target_memory_budget_gb")),
                )
                serialized_candidates.append(
                    {
                        "rank": rank,
                        "rank_score": list(rank_score),
                        "id": row.id,
                        "name": row.name,
                        "runtime_template": row.runtime_template,
                        "quantization": row.quantization,
                        "artifact_identifier": artifact_identifier,
                        "metrics": row.metrics.model_dump(),
                        "metric_source": row.metric_source,
                        "metric_sources": dict(row.metric_sources or {}),
                        "measurement": measurement,
                        "confidence": dict(row.confidence or {}),
                        "is_recommended": bool(row.is_recommended),
                        "reasons": list(row.reasons or []),
                    }
                )

            target_rows.append(
                {
                    "target_id": target_id,
                    "target_device": eval_payload["target_device"],
                    "preferred_formats": sorted(set(eval_payload["preferred_formats"])),
                    "target_memory_budget_gb": eval_payload["target_memory_budget_gb"],
                    "probe_candidate_ids": list(eval_payload["probe_candidate_ids"]),
                    "candidate_count": len(serialized_candidates),
                    "measured_candidate_count": int(source_counts.get("measured") or 0),
                    "mixed_candidate_count": int(source_counts.get("mixed") or 0),
                    "estimated_candidate_count": int(source_counts.get("estimated") or 0),
                    "recommended_candidate_id": next(
                        (row["id"] for row in serialized_candidates if bool(row.get("is_recommended"))),
                        None,
                    ),
                    "candidates": serialized_candidates,
                }
            )
        run_payload["status"] = "completed"
        run_payload["completed_at"] = datetime.now(timezone.utc).isoformat()
        run_payload["targets"] = target_rows
        run_payload["summary"] = {
            "target_count": len(target_rows),
            "candidate_evaluation_count": candidate_eval_total,
            "measured_candidate_count": measured_total,
            "mixed_candidate_count": mixed_total,
            "estimated_candidate_count": estimated_total,
            "max_probe_candidates_per_target": int(max_probe_candidates_per_target),
        }
        run_payload["error"] = None
    except Exception as exc:
        run_payload["status"] = "failed"
        run_payload["completed_at"] = datetime.now(timezone.utc).isoformat()
        run_payload["targets"] = target_rows
        run_payload["summary"] = {
            "target_count": len(target_rows),
            "candidate_evaluation_count": candidate_eval_total,
            "measured_candidate_count": measured_total,
            "mixed_candidate_count": mixed_total,
            "estimated_candidate_count": estimated_total,
            "max_probe_candidates_per_target": int(max_probe_candidates_per_target),
        }
        run_payload["error"] = str(exc)
    run_path = _persist_matrix_run_payload(project_id, run_payload)
    result_payload = dict(run_payload)
    result_payload["run_path"] = str(run_path)
    return OptimizationMatrixRunResponse(**result_payload)


def get_optimization_matrix_run(
    *,
    project_id: int,
    run_id: str,
) -> OptimizationMatrixRunResponse:
    payload = _load_matrix_run_payload(project_id, run_id)
    payload["run_path"] = str(payload.get("_run_path") or "")
    return OptimizationMatrixRunResponse(**payload)


def get_optimization_matrix_recommendations(
    *,
    project_id: int,
    run_id: str,
    target_id: str | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    payload = _load_matrix_run_payload(project_id, run_id)
    targets = [item for item in list(payload.get("targets") or []) if isinstance(item, dict)]
    target_token = str(target_id or "").strip().lower()
    if target_token:
        targets = [item for item in targets if str(item.get("target_id") or "").strip().lower() == target_token]
        if not targets:
            raise ValueError(
                f"Target '{target_token}' was not evaluated in matrix run '{run_id}'."
            )
    safe_top_k = max(1, int(top_k))
    by_target: list[dict[str, Any]] = []
    for row in targets:
        candidates = [item for item in list(row.get("candidates") or []) if isinstance(item, dict)]
        candidates.sort(
            key=lambda item: (
                int(item.get("rank") or 10_000),
                str(item.get("id") or ""),
            )
        )
        by_target.append(
            {
                "target_id": str(row.get("target_id") or ""),
                "target_device": str(row.get("target_device") or ""),
                "recommended_candidate_id": row.get("recommended_candidate_id"),
                "recommendations": candidates[:safe_top_k],
            }
        )
    return {
        "project_id": project_id,
        "run_id": str(payload.get("run_id") or run_id),
        "status": str(payload.get("status") or "unknown"),
        "target_id": target_token or None,
        "recommendations_by_target": by_target,
    }


def _coerce_float_positive(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed <= 0:
        return None
    return float(parsed)


def _artifact_size_bytes(path: Path) -> int:
    if path.is_file():
        return int(path.stat().st_size)
    if path.is_dir():
        return int(sum(item.stat().st_size for item in path.rglob("*") if item.is_file()))
    return 0


def _artifact_file_count(path: Path) -> int:
    if path.is_file():
        return 1
    if path.is_dir():
        return int(sum(1 for item in path.rglob("*") if item.is_file()))
    return 0


def _normalize_quantization_token(value: str | None) -> str:
    token = str(value or "").strip().lower()
    if not token:
        return "none"
    return token


def _detect_quantization_from_name(name: str) -> str:
    token = str(name or "").strip().lower()
    if not token:
        return "none"
    patterns = (
        (r"q(?:uantized[_-]?)?([248])(?:bit)?", "{bits}bit"),
        (r"int([248])", "{bits}bit"),
        (r"([248])bit", "{bits}bit"),
    )
    for pattern, template in patterns:
        match = re.search(pattern, token)
        if match:
            bits = match.group(1)
            return template.format(bits=bits)
    if "awq" in token:
        return "awq"
    if "gptq" in token:
        return "gptq"
    if "fp16" in token or "f16" in token:
        return "fp16"
    return "none"


def _candidate_id(*, format_token: str, model_ref: Path, quantization: str) -> str:
    digest = hashlib.sha256(
        f"{format_token}|{model_ref.resolve().as_posix()}|{quantization}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{format_token}-{digest}"


def _coerce_quality_hint_from_eval_loss(value: Any) -> float | None:
    try:
        eval_loss = float(value)
    except (TypeError, ValueError):
        return None
    if eval_loss <= 0:
        return None
    score = 1.0 / (1.0 + eval_loss)
    return round(max(0.0, min(score, 1.0)), 4)


def _load_experiment_quality_hint(experiment_dir: Path) -> float | None:
    report_path = experiment_dir / "training_report.json"
    if report_path.exists() and report_path.is_file():
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        return _coerce_quality_hint_from_eval_loss(payload.get("final_eval_loss"))
    return None


def _discover_optimizer_candidates(project_id: int) -> list[dict[str, Any]]:
    from app.services.id_reuse_guard import in_archived_folder, is_archived_name

    project_root = _project_dir(project_id)
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    experiments_root = project_root / "experiments"
    if experiments_root.exists():
        experiment_dirs = [
            item
            for item in experiments_root.iterdir()
            # Skip run dirs moved aside (`<id>.stale.<stamp>` / `<id>.deleted.<stamp>`) or backed up (`<id>.bak.<stamp>`).
            if item.is_dir() and not is_archived_name(item.name)
        ]
        experiment_dirs.sort(key=lambda item: item.stat().st_mtime, reverse=True)
        for experiment_dir in experiment_dirs:
            model_dir = experiment_dir / "model"
            if not model_dir.exists() or not model_dir.is_dir():
                continue
            config_path = model_dir / "config.json"
            has_weights = any(
                file_path.suffix.lower() in _MODEL_WEIGHT_SUFFIXES
                for file_path in model_dir.rglob("*")
                if file_path.is_file()
            )
            if not config_path.exists() or not has_weights:
                continue
            quantization = _detect_quantization_from_name(model_dir.name)
            candidate_id = _candidate_id(
                format_token="huggingface",
                model_ref=model_dir,
                quantization=quantization,
            )
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            quality_hint = _load_experiment_quality_hint(experiment_dir)
            size_bytes = _artifact_size_bytes(model_dir)
            file_count = _artifact_file_count(model_dir)
            candidates.append(
                {
                    "id": candidate_id,
                    "name": f"HUGGINGFACE ({quantization})",
                    "runtime_template": "huggingface",
                    "quantization": quantization,
                    "model_ref": model_dir,
                    "artifact_path": model_dir,
                    "size_bytes": size_bytes,
                    "file_count": file_count,
                    "probe_supported": True,
                    "quality_hint": quality_hint,
                    "source": "experiment_model_dir",
                }
            )

    compressed_root = project_root / "compressed"
    if compressed_root.exists():
        compressed_files = [
            item
            for item in compressed_root.rglob("*")
            if item.is_file() and item.suffix.lower() in {".gguf", ".onnx", ".engine", ".plan"}
            # Skip files moved aside with their folder (`exp-<id>.stale.<stamp>` / `exp-<id>.deleted.<stamp>`, T3).
            and not in_archived_folder(item, compressed_root)
        ]
        compressed_files.sort(key=lambda item: item.stat().st_mtime, reverse=True)
        for artifact in compressed_files:
            suffix = artifact.suffix.lower()
            format_token = {
                ".gguf": "gguf",
                ".onnx": "onnx",
                ".engine": "tensorrt",
                ".plan": "tensorrt",
            }.get(suffix)
            if not format_token:
                continue
            quantization = _detect_quantization_from_name(artifact.name)
            model_ref = artifact if format_token == "gguf" else artifact.parent
            candidate_id = _candidate_id(
                format_token=format_token,
                model_ref=model_ref,
                quantization=quantization,
            )
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            size_target = artifact if artifact.is_file() else model_ref
            size_bytes = _artifact_size_bytes(size_target)
            file_count = _artifact_file_count(size_target)
            candidates.append(
                {
                    "id": candidate_id,
                    "name": f"{format_token.upper()} ({quantization})",
                    "runtime_template": format_token,
                    "quantization": quantization,
                    "model_ref": model_ref,
                    "artifact_path": artifact,
                    "size_bytes": size_bytes,
                    "file_count": file_count,
                    "probe_supported": format_token in {"gguf"},
                    "quality_hint": None,
                    "source": "compressed_artifact",
                }
            )

    return candidates


async def _run_optimizer_benchmark_probe(
    *,
    project_id: int,
    candidate: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    if not bool(candidate.get("probe_supported")):
        return None, (
            f"Runtime probe is not available for format '{candidate.get('runtime_template')}'."
        )
    if not _BENCHMARK_SCRIPT.exists():
        return None, "Benchmark script is not available on this runtime."

    model_ref = Path(str(candidate.get("model_ref") or "")).expanduser()
    if not model_ref.exists():
        return None, f"Model artifact path for benchmark probe does not exist: {model_ref}"

    optimization_dir = _project_dir(project_id) / "optimization" / "benchmarks"
    optimization_dir.mkdir(parents=True, exist_ok=True)
    report_path = optimization_dir / f"{candidate['id']}.json"
    prompt_set = _ensure_optimization_prompt_set(project_id)
    command = [
        str(Path(sys.executable).expanduser()),
        str(_BENCHMARK_SCRIPT),
        "--project",
        str(project_id),
        "--model",
        str(model_ref),
        "--samples",
        "2",
        "--max-new-tokens",
        "24",
        "--warmup",
        "0",
        "--runtime",
        "auto",
        "--prompt-file",
        str(prompt_set["prompt_file_path"]),
        "--out",
        str(report_path),
    ]
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except Exception as exc:
        return None, f"Failed to start benchmark probe: {exc}"

    timeout_seconds = max(30, min(int(settings.EXTERNAL_COMMAND_TIMEOUT_SECONDS), 180))
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError:
        process.kill()
        await process.communicate()
        return None, f"Benchmark probe timed out after {timeout_seconds} seconds."

    stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip() if stdout_bytes else ""
    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip() if stderr_bytes else ""
    if process.returncode != 0:
        message = stderr_text or stdout_text or "benchmark probe failed"
        return None, f"Benchmark probe failed: {message}"

    if not report_path.exists():
        return None, "Benchmark probe completed without generating a report."

    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"Failed to parse benchmark report: {exc}"

    payload["report_path"] = str(report_path)
    payload["report_sha256"] = _sha256_file(report_path)
    payload.setdefault("prompt_set", {})
    if isinstance(payload.get("prompt_set"), dict):
        payload["prompt_set"].setdefault("prompt_set_id", prompt_set["prompt_set_id"])
        payload["prompt_set"].setdefault("prompt_set_hash", prompt_set["prompt_set_hash"])
        payload["prompt_set"].setdefault("prompt_file_path", prompt_set["prompt_file_path"])
        payload["prompt_set"].setdefault("prompt_count", prompt_set["prompt_count"])
    if stdout_text:
        payload["probe_stdout"] = stdout_text
    return payload, ""


def _derive_quality_proxy_from_probe(report: dict[str, Any]) -> float | None:
    sample_rows = [item for item in list(report.get("sample_outputs") or []) if isinstance(item, dict)]
    if not sample_rows:
        return None

    outputs = [str(item.get("output_preview") or "").strip() for item in sample_rows]
    non_empty = [text for text in outputs if text]
    non_empty_ratio = len(non_empty) / max(1, len(outputs))
    avg_chars = sum(len(text) for text in non_empty) / max(1, len(non_empty))
    length_score = min(1.0, avg_chars / 120.0)
    unique_ratio = len({text.lower() for text in non_empty}) / max(1, len(non_empty))

    score = (0.55 * non_empty_ratio) + (0.30 * length_score) + (0.15 * unique_ratio)
    return round(max(0.0, min(score, 1.0)), 4)


def _resolve_metric_source(metric_sources: dict[str, str]) -> str:
    normalized = {
        str(value or "").strip().lower()
        for value in metric_sources.values()
        if str(value or "").strip()
    }
    if normalized == {"measured"}:
        return "measured"
    if "measured" in normalized:
        return "mixed"
    return "estimated"


def _metric_confidence(metric_source: str, metric_sources: dict[str, str]) -> dict[str, Any]:
    source_token = str(metric_source or "").strip().lower()
    base_score = {
        "measured": 0.92,
        "mixed": 0.68,
        "estimated": 0.42,
    }.get(source_token, 0.4)

    measured_ratio = 0.0
    if metric_sources:
        normalized = [
            str(value or "").strip().lower()
            for value in metric_sources.values()
            if str(value or "").strip()
        ]
        if normalized:
            measured_ratio = sum(1 for item in normalized if item == "measured") / float(len(normalized))
            base_score = max(base_score, 0.45 + (0.45 * measured_ratio))

    score = round(max(0.05, min(base_score, 0.99)), 4)
    if score >= 0.8:
        band = "high"
    elif score >= 0.6:
        band = "medium"
    else:
        band = "low"
    return {
        "score": score,
        "band": band,
        "measured_ratio": round(measured_ratio, 4),
    }


def _fallback_remediation_hint(fallback_reason: str) -> str:
    token = str(fallback_reason or "").strip().lower()
    if not token:
        return "Install benchmark runtime dependencies and rerun optimization."
    if "not available for format" in token:
        return (
            "Generate a probe-supported artifact format (for example GGUF/HuggingFace) "
            "or add runtime support for this format."
        )
    if "timed out" in token:
        return "Increase EXTERNAL_COMMAND_TIMEOUT_SECONDS or use a smaller artifact for probing."
    if "failed to start" in token or "failed" in token:
        return "Verify benchmark dependencies and local runtime health, then rerun optimization."
    if "skipped for runtime probe budget" in token:
        return "Increase max_probe_candidates_per_target in matrix runs to probe more candidates."
    return "Resolve benchmark probe availability and rerun optimization for measured metrics."


def _optimization_rank_key(
    *,
    candidate: OptimizationCandidate,
    preferred_formats: set[str],
    target_memory_budget_gb: float | None,
) -> tuple[float, float, float, float, float, str]:
    format_penalty = 0.0 if candidate.runtime_template in preferred_formats else 1.0
    memory_penalty = 0.0
    if target_memory_budget_gb is not None and candidate.metrics.memory_gb > target_memory_budget_gb:
        memory_penalty = 1.0
    source_priority = {
        "measured": 0.0,
        "mixed": 0.5,
        "estimated": 1.0,
    }.get(str(candidate.metric_source).strip().lower(), 1.0)
    return (
        memory_penalty,
        format_penalty,
        source_priority,
        float(candidate.metrics.latency_ms),
        -float(candidate.metrics.quality_score),
        str(candidate.id),
    )


def _estimate_latency_from_artifact(
    *,
    size_bytes: int,
    runtime_template: str,
    target_device: str,
) -> float:
    size_gb = max(float(size_bytes) / float(1024 ** 3), 0.001)
    base_by_device = {
        "mobile": 220.0,
        "laptop": 130.0,
        "server": 80.0,
    }
    runtime_factor = {
        "huggingface": 1.0,
        "gguf": 0.85 if target_device == "mobile" else 1.1,
        "onnx": 0.9,
        "tensorrt": 0.7,
    }.get(runtime_template, 1.0)
    base = base_by_device.get(target_device, 130.0)
    latency = base * runtime_factor * (1.0 + min(size_gb, 24.0) * 0.35)
    return round(max(latency, 1.0), 3)


def _quantization_penalty(quantization: str) -> float:
    token = _normalize_quantization_token(quantization)
    penalty = {
        "none": 0.0,
        "fp16": 0.01,
        "8bit": 0.03,
        "4bit": 0.08,
        "awq": 0.06,
        "gptq": 0.07,
    }.get(token, 0.05)
    return float(penalty)


def _build_measured_candidate_metrics(
    *,
    candidate: dict[str, Any],
    report: dict[str, Any],
) -> tuple[OptimizationMetric, str, dict[str, str], dict[str, Any]]:
    latency_summary = dict((report.get("metrics") or {}).get("latency") or {})
    latency_ms = _coerce_float_positive(latency_summary.get("p50_ms"))
    if latency_ms is None:
        latency_ms = _coerce_float_positive(latency_summary.get("avg_ms"))
    if latency_ms is None:
        latency_ms = _estimate_latency_from_artifact(
            size_bytes=int(candidate["size_bytes"]),
            runtime_template=str(candidate["runtime_template"]),
            target_device="laptop",
        )
        latency_source = "estimated"
    else:
        latency_source = "measured"

    model_size_bytes = int(report.get("model_size_bytes") or candidate["size_bytes"])
    memory_gb = round(float(model_size_bytes) / float(1024 ** 3), 4)
    memory_source = "measured"

    quality_score = _derive_quality_proxy_from_probe(report)
    if quality_score is None:
        hint = candidate.get("quality_hint")
        if isinstance(hint, (int, float)):
            quality_score = round(max(0.0, min(float(hint), 1.0)), 4)
            quality_source = "estimated"
        else:
            quality_score = round(max(0.0, 0.72 - _quantization_penalty(str(candidate["quantization"]))), 4)
            quality_source = "estimated"
    else:
        quality_source = "measured"

    metric = OptimizationMetric(
        latency_ms=round(float(latency_ms), 3),
        memory_gb=round(float(memory_gb), 4),
        quality_score=round(float(quality_score), 4),
    )
    metric_sources = {
        "latency_ms": latency_source,
        "memory_gb": memory_source,
        "quality_score": quality_source,
    }
    measurement = {
        "mode": "measured",
        "source": str(candidate.get("source") or ""),
        "model_ref": str(candidate.get("model_ref") or ""),
        "artifact_path": str(candidate.get("artifact_path") or ""),
        "report_path": report.get("report_path"),
        "report_sha256": report.get("report_sha256"),
        "runtime": report.get("runtime"),
        "benchmark_samples": report.get("benchmark_samples"),
        "latency_summary": latency_summary,
        "prompt_set": report.get("prompt_set"),
    }
    return metric, _resolve_metric_source(metric_sources), metric_sources, measurement


def _build_estimated_candidate_metrics(
    *,
    candidate: dict[str, Any],
    target_device: str,
    fallback_reason: str,
) -> tuple[OptimizationMetric, str, dict[str, str], dict[str, Any]]:
    size_bytes = int(candidate["size_bytes"])
    memory_gb = round(float(size_bytes) / float(1024 ** 3), 4)
    latency_ms = _estimate_latency_from_artifact(
        size_bytes=size_bytes,
        runtime_template=str(candidate["runtime_template"]),
        target_device=target_device,
    )
    hint = candidate.get("quality_hint")
    if isinstance(hint, (int, float)):
        quality_score = round(max(0.0, min(float(hint), 1.0)) - _quantization_penalty(str(candidate["quantization"])), 4)
        quality_score = round(max(0.0, min(quality_score, 1.0)), 4)
        quality_source = "estimated"
    else:
        quality_score = round(max(0.0, 0.72 - _quantization_penalty(str(candidate["quantization"]))), 4)
        quality_source = "estimated"

    metric = OptimizationMetric(
        latency_ms=round(float(latency_ms), 3),
        memory_gb=round(float(memory_gb), 4),
        quality_score=round(float(quality_score), 4),
    )
    metric_sources = {
        "latency_ms": "estimated",
        "memory_gb": "measured",
        "quality_score": quality_source,
    }
    normalized_reason = str(fallback_reason or "").strip() or "Runtime probe unavailable."
    measurement = {
        "mode": "estimated",
        "source": str(candidate.get("source") or ""),
        "model_ref": str(candidate.get("model_ref") or ""),
        "artifact_path": str(candidate.get("artifact_path") or ""),
        "fallback_reason": normalized_reason,
        "fallback_remediation_hint": _fallback_remediation_hint(normalized_reason),
    }
    return metric, _resolve_metric_source(metric_sources), metric_sources, measurement
