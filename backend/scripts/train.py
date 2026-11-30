#!/usr/bin/env python3
"""External training runtime for real SLM finetuning.

This script runs supervised finetuning against prepared JSONL datasets.
It includes:
- trainer backend abstraction (`hf_trainer`, optional `trl_sft`)
- native TRL pairwise alignment objective trainers (`DPOTrainer`, `ORPOTrainer`)
- task/data adapter contract (`causal_lm`, `seq2seq`, `classification`)
- runtime planner with CUDA OOM auto-retry
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
# The runtime launches this file as ``python scripts/train.py``, which puts
# ``scripts/`` (not ``backend/``) on sys.path — so the lazy ``from app...``
# imports below (auto-epochs policy, distillation, eval handlers) raised
# "No module named 'app'" and every real run failed.
_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))
DEFAULT_DATA_DIR = REPO_ROOT / "data"

SUPPORTED_TASK_TYPES = {"causal_lm", "seq2seq", "classification", "token_classification"}
SUPPORTED_TRAINER_BACKENDS = {"auto", "hf_trainer", "trl_sft"}

TRAINING_METRIC_PREFIX = "SLM_METRIC "
TRAINING_EVENT_PREFIX = "SLM_EVENT "


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run external SLM finetuning workflow")
    parser.add_argument("--project", type=int, required=True, help="Project ID")
    parser.add_argument("--experiment", type=int, required=True, help="Experiment ID")
    parser.add_argument("--output", type=str, required=True, help="Experiment output directory")
    parser.add_argument("--base-model", type=str, required=True, help="HF base model id/path")
    parser.add_argument("--config", type=str, default="", help="Path to training config JSON")
    parser.add_argument("--train-file", type=str, default="", help="Path to train JSONL file")
    parser.add_argument("--val-file", type=str, default="", help="Path to validation JSONL file")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Root data directory")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional train row cap for dry runs")
    parser.add_argument("--max-eval-samples", type=int, default=0, help="Optional eval row cap for dry runs")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Training config must be a JSON object: {path}")
    return payload


def _resolve_dataset_paths(args: argparse.Namespace) -> tuple[Path, Path | None]:
    data_dir = Path(args.data_dir).expanduser().resolve()
    project_dir = data_dir / "projects" / str(args.project) / "prepared"
    train_file = (
        Path(args.train_file).expanduser().resolve()
        if args.train_file
        else project_dir / "train.jsonl"
    )
    val_file = (
        Path(args.val_file).expanduser().resolve()
        if args.val_file
        else project_dir / "val.jsonl"
    )
    if not train_file.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_file}. "
            "Run dataset split before training."
        )
    return train_file, val_file if val_file.exists() else None


def _emit_runtime_event(event: str, payload: dict[str, Any] | None = None) -> None:
    body = {"event": event}
    if isinstance(payload, dict):
        body.update(payload)
    print(f"{TRAINING_EVENT_PREFIX}{json.dumps(body, ensure_ascii=False)}", flush=True)


def _epoch_plan_event(args: Any, state: Any) -> dict[str, Any]:
    """``{"num_epochs", "total_steps"}`` the trainer will run, read at train begin (phase 7i).

    ``num_epochs`` is ``args.num_train_epochs`` unless a step cap (``max_steps > 0``) decides the
    length, in which case the trainer's own ``state.num_train_epochs`` is used. Empty when neither
    is a positive number."""
    plan: dict[str, Any] = {}
    max_steps_arg = getattr(args, "max_steps", None)
    capped = isinstance(max_steps_arg, int) and max_steps_arg > 0
    epochs = getattr(state, "num_train_epochs", None) if capped else getattr(args, "num_train_epochs", None)
    try:
        epochs_value = float(epochs)
    except (TypeError, ValueError):
        epochs_value = 0.0
    if epochs_value > 0:
        plan["num_epochs"] = int(epochs_value) if epochs_value.is_integer() else round(epochs_value, 4)
    total_steps = getattr(state, "max_steps", None)
    if isinstance(total_steps, int) and total_steps > 0:
        plan["total_steps"] = total_steps
    plan.update(_trainer_settings(args))
    return plan


def _trainer_settings(args: Any) -> dict[str, Any]:
    """The batch settings the trainer actually runs with, read from its ``TrainingArguments``.

    ``auto_epochs`` can force gradient accumulation to 1, the micro-batch plan can shrink the batch, and
    ``gradient_checkpointing: "auto"`` resolves at load time, so the run's form values can differ. The
    Train page's "Why this plan" reads these (``batch_size``, ``gradient_accumulation_steps``,
    ``gradient_checkpointing``). Missing / non-positive values are left out."""
    settings_out: dict[str, Any] = {}
    batch = getattr(args, "per_device_train_batch_size", None)
    if isinstance(batch, int) and not isinstance(batch, bool) and batch > 0:
        settings_out["batch_size"] = batch
    accum = getattr(args, "gradient_accumulation_steps", None)
    if isinstance(accum, int) and not isinstance(accum, bool) and accum > 0:
        settings_out["gradient_accumulation_steps"] = accum
    checkpointing = getattr(args, "gradient_checkpointing", None)
    if isinstance(checkpointing, bool):
        settings_out["gradient_checkpointing"] = checkpointing
    return settings_out


def resolve_max_steps(config: dict[str, Any]) -> int | None:
    """The run's optimizer-step cap (config ``max_steps``), or None when unset / not a positive int."""
    raw = (config or {}).get("max_steps")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _coerce_int(value: Any, default: int, minimum: int | None = None) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = int(default)
    if minimum is not None and parsed < minimum:
        return minimum
    return parsed


def _coerce_float(value: Any, default: float, minimum: float | None = None) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = float(default)
    if minimum is not None and parsed < minimum:
        return minimum
    return parsed


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"1", "true", "yes", "on"}:
            return True
        if token in {"0", "false", "no", "off", ""}:
            return False
    return bool(default)


def _safe_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _pick_first_text(row: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


_IMAGE_FIELD_CANDIDATES = ["image_path", "image", "image_url", "image_file", "path"]
_AUDIO_FIELD_CANDIDATES = ["audio_path", "audio", "audio_url", "audio_file", "path"]
_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".avif",
}
_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a",
    ".aac",
    ".opus",
    ".webm",
    ".aiff",
}


def _extract_multimodal_paths(row: dict[str, Any]) -> tuple[str, str]:
    image_path = _pick_first_text(row, _IMAGE_FIELD_CANDIDATES)
    audio_path = _pick_first_text(row, _AUDIO_FIELD_CANDIDATES)
    if image_path and audio_path and image_path == audio_path:
        # Disambiguate shared "path" aliases using extension hints when possible.
        suffix = Path(image_path).suffix.strip().lower()
        if suffix in _AUDIO_EXTENSIONS:
            image_path = ""
        elif suffix in _IMAGE_EXTENSIONS:
            audio_path = ""
        else:
            # Avoid ambiguous shared aliases resolving both modalities to one token.
            audio_path = ""
    return image_path, audio_path


def _infer_input_modality(
    *,
    text: str,
    image_path: str,
    audio_path: str,
) -> str:
    if image_path and audio_path:
        return "multimodal"
    if image_path:
        return "vision_language"
    if audio_path:
        return "audio_text"
    token = str(text or "").strip().lower()
    has_image_marker = "<image:" in token
    has_audio_marker = "<audio:" in token
    if has_image_marker and has_audio_marker:
        return "multimodal"
    if has_image_marker:
        return "vision_language"
    if has_audio_marker:
        return "audio_text"
    return "text"


def _attach_multimodal_fields(row: dict[str, Any], mapped: dict[str, Any]) -> dict[str, Any]:
    payload = dict(mapped or {})
    image_path, audio_path = _extract_multimodal_paths(row)
    if image_path:
        payload["image_path"] = image_path
    if audio_path:
        payload["audio_path"] = audio_path
    payload["input_modality"] = _infer_input_modality(
        text=str(payload.get("text") or ""),
        image_path=image_path,
        audio_path=audio_path,
    )
    return payload


PREFERENCE_PROMPT_KEYS = [
    "prompt",
    "question",
    "instruction",
    "input",
    "query",
]
PREFERENCE_CHOSEN_KEYS = [
    "chosen",
    "preferred",
    "accepted",
    "better",
    "response_chosen",
    "answer_chosen",
    "completion_chosen",
]
PREFERENCE_REJECTED_KEYS = [
    "rejected",
    "dispreferred",
    "worse",
    "response_rejected",
    "answer_rejected",
    "completion_rejected",
]


def _adapt_record_to_preference(row: dict[str, Any]) -> dict[str, str]:
    prompt = _pick_first_text(row, PREFERENCE_PROMPT_KEYS)
    chosen = _pick_first_text(row, PREFERENCE_CHOSEN_KEYS)
    rejected = _pick_first_text(row, PREFERENCE_REJECTED_KEYS)
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }


def _is_valid_preference_row(row: dict[str, Any]) -> bool:
    prompt = str(row.get("prompt", "")).strip()
    chosen = str(row.get("chosen", "")).strip()
    rejected = str(row.get("rejected", "")).strip()
    if not prompt or not chosen or not rejected:
        return False
    return chosen != rejected


def _qa_to_chat_text(question: str, answer: str, template_name: str) -> str:
    q = question.strip()
    a = answer.strip()
    if not q or not a:
        return ""
    if template_name == "llama3":
        return (
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{q}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{a}<|eot_id|>"
        )
    if template_name == "chatml":
        return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>"
    if template_name == "zephyr":
        return f"<|user|>\n{q}</s>\n<|assistant|>\n{a}</s>"
    if template_name == "phi3":
        return f"<|user|>\n{q}<|end|>\n<|assistant|>\n{a}<|end|>"
    return f"User: {q}\nAssistant: {a}"


def _load_jsonl_splits(load_dataset: Any, train_file: Any, val_file: Any = None) -> dict[str, Any]:
    """Load the train and validation JSONL files in SEPARATE ``load_dataset``
    calls. One call over ``{"train": …, "validation": …}`` casts both files to
    the first file's Arrow schema and dies with ``CastError: column names
    don't match`` when the files carry different columns — which they do
    since the validation split became eval-only answer-key rows (no ``id`` /
    ``synth_*`` / ``status`` columns next to synthetic training rows). The
    row-level adapters only read the fields they need, so per-file schemas
    are fine."""
    splits: dict[str, Any] = {"train": load_dataset("json", data_files={"train": str(train_file)}, split="train")}
    if val_file is not None:
        splits["validation"] = load_dataset(
            "json", data_files={"validation": str(val_file)}, split="validation"
        )
    return splits


def _build_data_adapter_contract(task_type: str, chat_template: str) -> dict[str, Any]:
    task = task_type.strip().lower()
    if task not in SUPPORTED_TASK_TYPES:
        task = "causal_lm"
    if task == "seq2seq":
        return {
            "task_type": "seq2seq",
            "input_fields": ["source", "input", "question", "prompt", "instruction", "text", "content"],
            "target_fields": ["target", "answer", "output", "completion", "response", "label_text"],
            "render_mode": f"chat:{chat_template}",
        }
    if task == "classification":
        return {
            "task_type": "classification",
            "input_fields": ["text", "content", "input", "question", "prompt", "instruction"],
            "label_fields": [
                "label",
                "class",
                "category",
                "output_label",
                "target",
                "answer",
                "completion",
                "output",
            ],
            "render_mode": "label_instruction",
        }
    return {
        "task_type": "causal_lm",
        "input_fields": ["text", "content", "question", "prompt", "instruction"],
        "target_fields": ["answer", "completion", "output", "response"],
        "render_mode": f"chat:{chat_template}",
    }


def _adapt_record_to_text(
    row: dict[str, Any],
    contract: dict[str, Any],
    chat_template: str,
) -> dict[str, Any]:
    task_type = str(contract.get("task_type", "causal_lm"))

    if task_type == "seq2seq":
        source = _pick_first_text(row, list(contract.get("input_fields", [])))
        target = _pick_first_text(row, list(contract.get("target_fields", [])))
        if source and target:
            return _attach_multimodal_fields(row, {
                "text": _qa_to_chat_text(source, target, chat_template),
                "source_text": source,
                "target_text": target,
            })
        if source:
            return _attach_multimodal_fields(
                row,
                {"text": source, "source_text": source, "target_text": ""},
            )
        return _attach_multimodal_fields(
            row,
            {"text": "", "source_text": "", "target_text": ""},
        )

    if task_type == "classification":
        # β-fix tail — the data adapter (classification-label) writes
        # ``source_text`` wrapped with the production prompt the
        # ClassificationHandler builds at eval time
        # (``"Classify the following text. Reply with exactly one of:
        # …\nText: …\nLabel:"``). If we re-derive a different format
        # here, the model never sees the eval-time scaffold and
        # produces unparseable completions on held-out data. So when
        # the prepared row already carries an adapter-wrapped
        # ``source_text`` + ``target_text``, pass it through
        # untouched — the tokenizer renders one string and the same
        # string the handler will rebuild at inference time.
        prepared_source = row.get("source_text")
        prepared_target = row.get("target_text")
        if (
            isinstance(prepared_source, str)
            and prepared_source.lstrip().startswith("Classify the following text")
            and isinstance(prepared_target, str)
            and prepared_target.strip()
        ):
            return _attach_multimodal_fields(row, {
                # Tokenizer sees prompt + target as one sequence; loss
                # is masked off the prompt span by the trainer's
                # ``DataCollatorForCompletionOnlyLM`` (or equivalent
                # response_template-based masking).
                "text": f"{prepared_source}{prepared_target}",
                "source_text": prepared_source,
                "target_text": prepared_target,
            })
        source = _pick_first_text(row, list(contract.get("input_fields", [])))
        label_raw = ""
        for key in list(contract.get("label_fields", [])):
            if key not in row:
                continue
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                label_raw = value.strip()
                break
            if isinstance(value, (int, float, bool)):
                label_raw = str(value)
                break
        if source and label_raw:
            return _attach_multimodal_fields(row, {
                "text": f"Text: {source}\nLabel: {label_raw}",
                "source_text": source,
                "target_text": label_raw,
            })
        if source:
            return _attach_multimodal_fields(
                row,
                {"text": source, "source_text": source, "target_text": ""},
            )
        return _attach_multimodal_fields(
            row,
            {"text": "", "source_text": "", "target_text": ""},
        )

    # ζ-fix tail — when the data adapter (structured-extraction)
    # already wrote an adapter-wrapped ``source_text`` matching the
    # StructuredExtractionHandler's prompt format ("Extract the
    # following fields as JSON: …\nInput: …\nOutput:"), pass it
    # through instead of letting the direct-text branch overwrite
    # it with the raw input. Same shape as the classification
    # branch above. Generalised loose check on the
    # ``"Extract …"`` prefix the handler declares in
    # ``expected_prompt_prefixes``.
    prepared_source_struct = row.get("source_text")
    prepared_target_struct = row.get("target_text")
    if (
        isinstance(prepared_source_struct, str)
        and (
            prepared_source_struct.lstrip().startswith(
                "Extract the following fields as JSON"
            )
            or prepared_source_struct.lstrip().startswith(
                "Extract the relevant fields from the input"
            )
        )
        and isinstance(prepared_target_struct, str)
        and prepared_target_struct.strip()
    ):
        return _attach_multimodal_fields(row, {
            "text": f"{prepared_source_struct}{prepared_target_struct}",
            "source_text": prepared_source_struct,
            "target_text": prepared_target_struct,
        })

    # η-fix tail — same passthrough for the rag-grounded adapter.
    # Detect via the RAGHandler's grounded-prompt prefix ("Answer
    # the question using only the context"); without this the
    # direct-text branch would overwrite the wrapped prompt with
    # the raw ``text`` field (which η now also writes byte-for-byte
    # against the handler, but pinning the source/target shape
    # here keeps the trainer's view consistent regardless of which
    # field the chat-template path consumes).
    prepared_source_rag = row.get("source_text")
    prepared_target_rag = row.get("target_text")
    if (
        isinstance(prepared_source_rag, str)
        and prepared_source_rag.lstrip().startswith(
            "Answer the question using only the context"
        )
        and isinstance(prepared_target_rag, str)
        and prepared_target_rag.strip()
    ):
        return _attach_multimodal_fields(row, {
            "text": f"{prepared_source_rag}{prepared_target_rag}",
            "source_text": prepared_source_rag,
            "target_text": prepared_target_rag,
        })

    # θ-fix tail — same passthrough for seq2seq-pair. Detect via
    # any of the Seq2SeqHandler's three subtask prefixes
    # (Translate / Summarize: / Paraphrase). Adapter writes one
    # of these byte-for-byte; train.py must not overwrite with
    # the raw source/target shape. Same shape as β-tail /
    # ζ-tail / η-tail.
    prepared_source_s2s = row.get("source_text")
    prepared_target_s2s = row.get("target_text")
    if (
        isinstance(prepared_source_s2s, str)
        and (
            prepared_source_s2s.lstrip().startswith("Translate the following to")
            or prepared_source_s2s.lstrip().startswith("Summarize the following text")
            or prepared_source_s2s.lstrip().startswith("Paraphrase the following text")
        )
        and isinstance(prepared_target_s2s, str)
        and prepared_target_s2s.strip()
    ):
        return _attach_multimodal_fields(row, {
            "text": f"{prepared_source_s2s}{prepared_target_s2s}",
            "source_text": prepared_source_s2s,
            "target_text": prepared_target_s2s,
        })

    # ι-fix tail — vision-language-pair. Captioning rows start with
    # "Describe the image:"; VQA rows start with "Question: " AND
    # contain the "\nImage: <image:" placeholder marker (the
    # tighter signal lets us distinguish VQA from a plain
    # "Question: …" QA row that other adapters might write).
    prepared_source_vl = row.get("source_text")
    prepared_target_vl = row.get("target_text")
    if (
        isinstance(prepared_source_vl, str)
        and isinstance(prepared_target_vl, str)
        and prepared_target_vl.strip()
        and (
            prepared_source_vl.lstrip().startswith("Describe the image:")
            or (
                prepared_source_vl.lstrip().startswith("Question:")
                and "\nImage: <image:" in prepared_source_vl
            )
        )
    ):
        return _attach_multimodal_fields(row, {
            "text": f"{prepared_source_vl}{prepared_target_vl}",
            "source_text": prepared_source_vl,
            "target_text": prepared_target_vl,
        })

    # κ-fix tail — audio-transcript. Mirror of vision-language:
    # transcription rows start with "Transcribe the audio:";
    # audio_qa rows start with "Question: " AND contain
    # "\nAudio: <audio:" — same tight signal as ι's VQA detector
    # so a plain Q/A row isn't misrouted.
    prepared_source_au = row.get("source_text")
    prepared_target_au = row.get("target_text")
    if (
        isinstance(prepared_source_au, str)
        and isinstance(prepared_target_au, str)
        and prepared_target_au.strip()
        and (
            prepared_source_au.lstrip().startswith("Transcribe the audio:")
            or (
                prepared_source_au.lstrip().startswith("Question:")
                and "\nAudio: <audio:" in prepared_source_au
            )
        )
    ):
        return _attach_multimodal_fields(row, {
            "text": f"{prepared_source_au}{prepared_target_au}",
            "source_text": prepared_source_au,
            "target_text": prepared_target_au,
        })

    # Prompt→completion pairs win over a raw ``text`` field. Adapters
    # (qa-pair, default-canonical, chat) also write a display-oriented
    # ``text`` ("Question: …\nAnswer: …", or just the question), and
    # letting that shadow the pair trained the model on the whole
    # string as plain text — or, for default-canonical rows, on the
    # question alone with the answer silently dropped.
    # Any other handler-wrapped prompt (e.g. classification-label rows
    # trained generatively under causal_lm) passes through byte-for-byte
    # — its handler builds exactly this string at eval.
    wrapped_source = row.get("source_text")
    wrapped_target = row.get("target_text")
    if (
        isinstance(wrapped_source, str)
        and isinstance(wrapped_target, str)
        and wrapped_target.strip()
        and _is_wraps_own_prompt_row(row)
    ):
        return _attach_multimodal_fields(row, {
            "text": f"{wrapped_source}{wrapped_target}",
            "source_text": wrapped_source,
            "target_text": wrapped_target,
        })

    # Multi-turn chat rows (system message, >1 assistant turn or >2
    # messages): the messages ride along as JSON and the causal-LM
    # tokenizer renders them with the chat template, loss on assistant
    # tokens only (``_encode_multi_turn_example``). ``text`` stays the
    # row's display text (packing / length estimates read it).
    if task_type == "causal_lm":
        chat = _multi_turn_messages(row)
        if chat is not None:
            display = _pick_first_text(row, ["text", "content"]) or "".join(
                f"{m['role']}: {m['content']}\n" for m in chat
            ).strip()
            return _attach_multimodal_fields(row, {
                "text": display,
                "source_text": "",
                "target_text": "",
                CHAT_MESSAGES_COLUMN: json.dumps(chat, ensure_ascii=False),
            })

    pair = _extract_prompt_completion(row)
    if pair is not None:
        question, answer = pair
        return _attach_multimodal_fields(row, {
            "text": _qa_to_chat_text(question, answer, chat_template),
            "source_text": question,
            "target_text": answer,
        })

    direct_text = _pick_first_text(row, ["text", "content"])
    if direct_text:
        return _attach_multimodal_fields(
            row,
            {"text": direct_text, "source_text": direct_text, "target_text": ""},
        )

    question = _pick_first_text(row, ["question", "prompt", "instruction", "input"])
    if question:
        return _attach_multimodal_fields(
            row,
            {"text": question, "source_text": question, "target_text": ""},
        )

    return _attach_multimodal_fields(
        row,
        {"text": "", "source_text": "", "target_text": ""},
    )


_COMPLETION_FIELDS: list[str] = [
    "answer",
    "completion",
    "output",
    "response",
    "chosen",
    "preferred",
    "accepted",
    "response_chosen",
]


def _extract_prompt_completion(row: dict[str, Any]) -> tuple[str, str] | None:
    """Return ``(prompt, completion)`` for a supervised causal-LM row, or
    ``None`` when the row is plain text (language modelling).

    Precedence: the adapter-written ``source_text``/``target_text`` pair,
    then question/prompt/instruction (+ Alpaca-style ``input`` context)
    against answer/completion/output/response. ``messages`` rows with
    more than two messages are never a single pair (causal-LM rows of that
    shape take the assistant-only path, ``_multi_turn_messages``).
    """
    messages = row.get("messages")
    if isinstance(messages, list) and len(messages) > 2:
        return None

    source = row.get("source_text")
    target = row.get("target_text")
    if (
        isinstance(source, str)
        and source.strip()
        and isinstance(target, str)
        and target.strip()
    ):
        return source.strip(), target.strip()

    answer = _pick_first_text(row, _COMPLETION_FIELDS)
    if not answer:
        return None
    instruction = _pick_first_text(row, ["question", "prompt", "instruction"])
    context = _pick_first_text(row, ["input"])
    if instruction and context and context != instruction:
        prompt = f"{instruction}\n\n{context}"
    else:
        prompt = instruction or context
    if not prompt:
        # ``{text, answer}`` rows: ``text`` is the prompt unless it is a
        # rendered composite that already embeds the answer.
        text = _pick_first_text(row, ["text", "content"])
        if text and answer not in text:
            prompt = text
    if not prompt:
        return None
    return prompt, answer


def _row_has_text(value: Any) -> bool:
    return bool(str(value or "").strip())


# Prefixes the β/ζ/η/θ/ι/κ adapter-wrap tails write into
# ``source_text``. Used by the chat-template re-wrap pass to
# distinguish wraps_own_prompt rows (already byte-aligned to their
# canonical handler) from QA-family rows (which need the tokenizer-
# chat-template re-wrap when the opt-in flag is set). Adding a new
# wrap-true handler means adding its prefix here AND extending the
# `_adapt_record_to_text` tail above with the corresponding
# passthrough — both layers stay in sync.
_WRAPS_OWN_PROMPT_PREFIXES: tuple[str, ...] = (
    "Classify the following text",
    "Extract the following fields as JSON",
    "Extract the relevant fields from the input",
    "Answer the question using only the context",
    "Translate the following to",
    "Summarize the following text",
    "Paraphrase the following text",
    "Describe the image:",
    "Transcribe the audio:",
)


def _is_wraps_own_prompt_row(row: dict[str, Any]) -> bool:
    """True when ``source_text`` starts with any handler-wrap prefix
    a β/ζ/η/θ/ι/κ adapter tail would have produced. Used by the
    chat-template re-wrap pass to skip rows that are already
    byte-aligned to their canonical handler — applying the chat
    template on top would double-wrap and diverge from the eval
    format.

    VL/Audio VQA rows (``Question: …\nImage:`` / ``Question: …\nAudio:``)
    are also wraps_own_prompt-shaped; their multimodal placeholder
    is the disambiguator vs a plain QA ``Question: …`` row that
    other adapters write. The ι/κ trainer tails use the same
    marker test; we mirror it here.
    """
    src = row.get("source_text")
    if not isinstance(src, str):
        return False
    stripped = src.lstrip()
    if stripped.startswith(_WRAPS_OWN_PROMPT_PREFIXES):
        return True
    if stripped.startswith("Question:") and (
        "\nImage: <image:" in src or "\nAudio: <audio:" in src
    ):
        return True
    return False


def _render_system_plain(system: str, prompt: str) -> str:
    """Copy of ``row_context_service.render_system_plain`` (train.py runs standalone;
    ``tests/test_row_context_service.py`` pins that both agree)."""
    return f"{system}\n\n{prompt}"


# A split whose rows carry ``row_context`` gets this column on every adapted row: the row's
# ``row_context.system`` ("" when none). Only rows with ``row_context`` (new, opt-in data) read it.
ROW_CONTEXT_SYSTEM_COLUMN = "row_context_system"


def _row_context_system(row: dict[str, Any]) -> str:
    """The row's ``row_context.system`` ("" when none); the legacy ``system_prompt`` field is not read.
    Prepared splits store ``row_context`` as a JSON string (``row_context_service.encode``: a per-row
    object column breaks Arrow schema inference); an object is read as-is."""
    ctx = row.get("row_context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except ValueError:
            ctx = None
    value = ctx.get("system") if isinstance(ctx, dict) else None
    return value.strip() if isinstance(value, str) else ""


def _with_leading_system(messages: list[dict[str, str]], system: str) -> list[dict[str, str]]:
    """Copy of ``row_context_service.with_leading_system`` (pinned by
    ``tests/test_row_context_service.py``): ``system`` replaces or becomes the leading system turn."""
    rest = [dict(m) for m in messages]
    if rest and rest[0].get("role") == "system":
        rest = rest[1:]
    return [{"role": "system", "content": system}, *rest]


def _tokenizer_has_chat_template(tokenizer: Any) -> bool:
    return hasattr(tokenizer, "apply_chat_template") and bool(
        getattr(tokenizer, "chat_template", None)
    )


def _rewrap_prompt_completion_row(row: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    """Re-render a prompt→completion row in the exact prompt shape the
    held-out eval builds (``evaluation_service._apply_chat_template_if_present``):
    the tokenizer's chat template when it has one, otherwise the raw
    prompt. wraps_own_prompt rows and plain-text rows pass through."""
    if _is_wraps_own_prompt_row(row):
        # A row that builds its own complete prompt is never chat-wrapped. Its ``row_context.system``
        # (``ROW_CONTEXT_SYSTEM_COLUMN``) leads the prompt as plain text, exactly as held-out eval renders
        # it; a legacy ``system_prompt`` field alone passes through unrendered, as before row_context
        # (eval does not render it either: ``row_context_service.eval_system``).
        system_prompt = str(row.get(ROW_CONTEXT_SYSTEM_COLUMN) or "").strip()
        source = row.get("source_text")
        if not system_prompt or not isinstance(source, str):
            return row
        target = str(row.get("target_text") or "")
        wrapped = _render_system_plain(system_prompt, source)
        return {**row, "text": f"{wrapped}{target}", "source_text": wrapped}
    question = str(row.get("source_text") or "").strip()
    answer = str(row.get("target_text") or "").strip()
    if not question or not answer:
        return row
    # Passage-prompt rows: the retrieved passages are the system message,
    # exactly as serving and the auto-RAG harness send them.
    system_prompt = str(row.get("system_prompt") or "").strip()
    messages = [{"role": "user", "content": question}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    wrapped = f"{system_prompt}\n\n{question}\n" if system_prompt else f"{question}\n"
    if _tokenizer_has_chat_template(tokenizer):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            rendered = None
        if isinstance(rendered, str) and rendered:
            wrapped = rendered
    return {
        **row,
        "text": f"{wrapped}{answer}",
        "source_text": wrapped,
        "target_text": answer,
    }


# ── Multi-turn chat rows: assistant-only loss ───────────────────────
# A row whose ``messages`` (or ``conversations``) has a system message, more
# than one assistant turn, or more than two messages trains on the chat
# template's full render with the loss on assistant tokens only. Exactly one
# user→assistant exchange with no system stays on the prompt→completion path
# above (byte-identical). Before 2026-10-27 these rows trained as plain
# "role: content" text with loss on every token.

_CHAT_ROLE_ALIASES = {"human": "user", "gpt": "assistant", "model": "assistant"}

# Per-row stats column the causal-LM tokenizer emits next to input_ids when
# the split carries chat messages; aggregated into ``multi_turn`` and removed
# before training.
MULTI_TURN_STATS_COLUMN = "multi_turn_stats"
CHAT_MESSAGES_COLUMN = "chat_messages"


def _normalize_chat_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Same normalisation as ``data_adapter_service._messages_from_record``
    (copied: train.py runs standalone; ``tests/test_multi_turn_masking.py``
    pins that both agree): ``messages`` else ``conversations``; role from
    ``role``/``from`` (human → user, gpt/model → assistant); content from
    ``content``/``value``/``text``; entries without role or content dropped."""
    raw = row.get("messages")
    if not isinstance(raw, list):
        raw = row.get("conversations")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role_raw = item.get("role") or item.get("from")
        content_raw = item.get("content") or item.get("value") or item.get("text")
        role = ("" if role_raw is None else str(role_raw).strip()).lower()
        content = "" if content_raw is None else str(content_raw).strip()
        if not role or not content:
            continue
        out.append({"role": _CHAT_ROLE_ALIASES.get(role, role), "content": content})
    return out


def _multi_turn_messages(row: dict[str, Any]) -> list[dict[str, str]] | None:
    """The row's messages when it takes the assistant-only path, else None.
    Messages after the last assistant turn carry no loss and are trimmed."""
    messages = _normalize_chat_messages(row)
    assistant_turns = sum(1 for m in messages if m["role"] == "assistant")
    if assistant_turns == 0:
        return None
    has_system = any(m["role"] == "system" for m in messages)
    if not (has_system or assistant_turns > 1 or len(messages) > 2):
        return None
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    trimmed = messages[: last + 1]
    # A row's own ``row_context.system`` is the chat's leading system turn (held-out eval renders the
    # same history). Rows without row_context are unchanged.
    system = _row_context_system(row)
    return _with_leading_system(trimmed, system) if system else trimmed


def _render_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    use_template: bool,
    add_generation_prompt: bool = False,
) -> str:
    """The tokenizer's chat template, or "role: content" lines (one per
    message, generation prompt ``assistant: ``) when there is none."""
    if use_template:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt,
        )
        if not isinstance(rendered, str):
            raise TypeError("chat template did not render a string")
        return rendered
    text = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
    return text + ("assistant: " if add_generation_prompt else "")


def _assistant_char_spans(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    use_template: bool,
) -> tuple[str, list[tuple[int, int]], bool]:
    """``(full_render, assistant_spans, fell_back)``.

    Prefix rendering: for assistant message i, ``start`` = len(render(
    messages[:i], add_generation_prompt=True)) and ``end`` = len(render(
    messages[:i+1])) — so whatever the template emits right after the
    assistant content (``<|im_end|>\\n``, ``<|eot_id|>``, ``</s>``) is inside
    the span and trained. Every prefix must be a string prefix of the full
    render; any failure (template raises, rewrites earlier turns, a generation
    prompt that differs from the rendered assistant header) → one span from
    the last occurrence of the final assistant content to the end of the
    render (``fell_back`` True)."""
    try:
        full = _render_chat(tokenizer, messages, use_template=use_template)
    except Exception:  # noqa: BLE001
        full = _render_chat(tokenizer, messages, use_template=False)
        return full, _final_turn_span(full, messages), True
    spans: list[tuple[int, int]] = []
    try:
        for i, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prefix = (
                _render_chat(tokenizer, messages[:i], use_template=use_template, add_generation_prompt=True)
                if i > 0 else None
            )
            through = _render_chat(tokenizer, messages[: i + 1], use_template=use_template)
            if prefix is None:
                # Assistant speaks first: everything before its content is header.
                at = through.find(message["content"])
                if at < 0:
                    raise ValueError("assistant content not in render")
                start = at
            else:
                if not through.startswith(prefix):
                    raise ValueError("generation prompt is not a prefix of the turn")
                start = len(prefix)
            end = len(through)
            if not full.startswith(through):
                # Templates that append the EOS token after the LAST message (Phi-3 style) render
                # it only for the final turn: drop exactly that EOS and re-check — an
                # exact-suffix rule, not a common-prefix guess, so a template that rewrites
                # earlier turns still falls back.
                eos = getattr(tokenizer, "eos_token", None)
                if isinstance(eos, str) and eos and through.endswith(eos) and full.startswith(through[: -len(eos)]):
                    end = len(through) - len(eos)
                else:
                    raise ValueError("turn render is not a prefix of the full render")
            if end <= start:
                raise ValueError("turn render is not a prefix of the full render")
            if spans and start < spans[-1][1]:
                raise ValueError("overlapping assistant spans")
            spans.append((start, end))
    except Exception:  # noqa: BLE001
        return full, _final_turn_span(full, messages), True
    return full, spans, False


def _final_turn_span(text: str, messages: list[dict[str, str]]) -> list[tuple[int, int]]:
    final = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
    idx = text.rfind(final) if final else -1
    return [(idx, len(text))] if idx >= 0 else []


def _call_tokenizer(tokenizer: Any, text: str, **kwargs: Any) -> Any:
    """Tokenizer call that tolerates minimal callables without
    ``add_special_tokens``."""
    try:
        return tokenizer(text, truncation=False, padding=False, **kwargs)
    except TypeError:
        return tokenizer(text, truncation=False, padding=False)


def _tokenize_with_spans(
    tokenizer: Any,
    text: str,
    spans: list[tuple[int, int]],
    *,
    add_special_tokens: bool,
) -> tuple[list[int], list[int]]:
    """``(input_ids, labels)``: a token is trainable when its character
    span overlaps an assistant span (a BPE merge across the boundary keeps
    the token trainable, like the single-turn path); everything else and
    zero-width special tokens are -100. Slow tokenizers (no offsets)
    tokenize segment by segment instead."""
    try:
        if not getattr(tokenizer, "is_fast", False):
            raise TypeError("slow tokenizer")
        encoded = tokenizer(
            text, truncation=False, padding=False,
            add_special_tokens=add_special_tokens, return_offsets_mapping=True,
        )
        ids = list(encoded["input_ids"])
        offsets = list(encoded["offset_mapping"])
        labels = []
        for token_id, (s, e) in zip(ids, offsets):
            inside = e > s and any(max(s, a) < min(e, b) for a, b in spans)
            labels.append(int(token_id) if inside else -100)
        return ids, labels
    except (TypeError, NotImplementedError, KeyError, ValueError):
        pass
    points = sorted({0, len(text), *[p for span in spans for p in span]})
    ids: list[int] = []
    labels: list[int] = []
    for a, b in zip(points, points[1:]):
        if b <= a:
            continue
        seg_ids = list(_call_tokenizer(tokenizer, text[a:b], add_special_tokens=False)["input_ids"])
        inside = any(a >= s and b <= e for s, e in spans)
        ids.extend(seg_ids)
        labels.extend(seg_ids if inside else [-100] * len(seg_ids))
    return ids, labels


def _exchange_groups(messages: list[dict[str, str]]) -> list[list[int]]:
    """Indices of non-system messages grouped into exchanges: a user turn
    and everything up to the next user turn (a leading non-user run is its
    own oldest group)."""
    groups: list[list[int]] = []
    for i, m in enumerate(messages):
        if m["role"] == "system":
            continue
        if m["role"] == "user" or not groups:
            groups.append([i])
        else:
            groups[-1].append(i)
    return groups


def _encode_multi_turn_example(
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_seq_length: int,
    *,
    use_template: bool = True,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Tokenize one multi-turn row with assistant-only labels.

    With a chat template no EOS is appended — the template's end-of-turn after each assistant
    message is part of that turn's span. Without one, the final assistant turn gets a trained EOS
    (as a single-turn row does). Too long for ``max_seq_length`` →
    drop the oldest whole exchanges (system messages always kept, the final
    exchange always kept); still too long → the row comes back with every
    label masked (callers drop it) and ``dropped`` True. Never cuts mid-turn.
    """
    use_template = bool(use_template and _tokenizer_has_chat_template(tokenizer))
    groups = _exchange_groups(messages)
    dropped_messages = 0
    current = list(messages)
    while True:
        text, spans, fell_back = _assistant_char_spans(tokenizer, current, use_template=use_template)
        ids, labels = _tokenize_with_spans(tokenizer, text, spans, add_special_tokens=not use_template)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if not use_template and spans and eos_id is not None and (not ids or ids[-1] != eos_id):
            # No chat template supplies an end-of-turn: the final assistant turn gets a trained EOS,
            # like a single-turn row, so the model learns where its answer ends.
            ids.append(int(eos_id))
            labels.append(int(eos_id))
        if len(ids) <= max_seq_length or len(groups) <= 1:
            break
        dropped_messages += len(groups.pop(0))
        # Rebuild from the original list so indices in ``groups`` stay valid.
        keep = {i for g in groups for i in g} | {
            i for i, m in enumerate(messages) if m["role"] == "system"
        }
        current = [m for i, m in enumerate(messages) if i in keep]
    # Too long even with only the final exchange, or nothing maskable
    # (a fallback whose final assistant content isn't in the render).
    dropped = len(ids) > max_seq_length or not spans
    if dropped:
        ids = ids[:max_seq_length]
        labels = [-100] * len(ids)
    trained = sum(1 for label in labels if label != -100)
    info = {
        "assistant_turns": 0 if dropped else (1 if fell_back else len(spans)),
        "trained_tokens": 0 if dropped else trained,
        "total_tokens": 0 if dropped else len(ids),
        "truncated": bool(dropped_messages) and not dropped,
        "dropped_turns": dropped_messages,
        "dropped": dropped,
        "fallback": bool(fell_back) and not dropped,
    }
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}, info


def _summarize_multi_turn(infos: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The ``multi_turn`` report block over per-row encode infos, or None
    when no multi-turn rows were seen. ``assistant_token_share`` = trained
    tokens / all (non-pad) tokens over the multi-turn rows that trained."""
    if not infos:
        return None
    kept = [i for i in infos if not i.get("dropped")]
    total = sum(int(i.get("total_tokens") or 0) for i in kept)
    trained = sum(int(i.get("trained_tokens") or 0) for i in kept)
    return {
        "rows": len(kept),
        "assistant_token_share": round(trained / total, 4) if total else None,
        "assistant_turns": sum(int(i.get("assistant_turns") or 0) for i in kept),
        "truncated_rows": sum(1 for i in kept if i.get("truncated")),
        "dropped_turns": sum(int(i.get("dropped_turns") or 0) for i in infos),
        "dropped_rows": len(infos) - len(kept),
        "mask_fallback_rows": sum(1 for i in kept if i.get("fallback")),
    }


def _encode_text_row(
    tokenizer: Any,
    text: str,
    target: str | None,
    chat_messages: str | None,
    max_seq_length: int,
    *,
    use_template: bool = True,
) -> tuple[dict[str, list[int]], dict[str, Any] | None]:
    """One causal-LM row → ``(example, multi_turn_info | None)``. Rows that
    carry ``chat_messages`` (JSON, set by ``_adapt_record_to_text`` for
    multi-turn rows) take the assistant-only path; every other row goes
    through ``_encode_causal_lm_example`` unchanged."""
    if chat_messages:
        try:
            messages = json.loads(chat_messages)
        except (TypeError, ValueError):
            messages = None
        if isinstance(messages, list) and messages:
            return _encode_multi_turn_example(
                tokenizer, messages, max_seq_length, use_template=use_template,
            )
    return _encode_causal_lm_example(tokenizer, text, target, max_seq_length), None


def _resolve_pairwise_trainer(trl_module: Any, training_mode: str) -> tuple[Any, Any]:
    """``(TrainerClass, ConfigClass)`` for DPO / ORPO. trl ≥ 1.0 moved ORPO
    out of the top level into ``trl.experimental.orpo``; the top-level name
    wins when present. Either may be None when the install has neither."""
    trainer_name = "DPOTrainer" if training_mode == "dpo" else "ORPOTrainer"
    config_name = "DPOConfig" if training_mode == "dpo" else "ORPOConfig"
    trainer_cls = getattr(trl_module, trainer_name, None)
    config_cls = getattr(trl_module, config_name, None)
    if training_mode == "orpo" and (trainer_cls is None or config_cls is None):
        try:
            import importlib

            experimental = importlib.import_module("trl.experimental.orpo")
        except Exception:  # noqa: BLE001
            experimental = None
        if experimental is not None:
            trainer_cls = trainer_cls or getattr(experimental, trainer_name, None)
            config_cls = config_cls or getattr(experimental, config_name, None)
    return trainer_cls, config_cls


def _longest_row_tokens(dataset: Any, tokenizer: Any, max_seq_length: int, *, sample: int = 2000) -> int | None:
    """Longest training row in tokens (over the first ``sample`` rows),
    capped at ``max_seq_length`` — the activation-memory input of the
    gradient-checkpointing policy. None when it can't be measured."""
    if dataset is None or tokenizer is None:
        return None
    try:
        texts = dataset["text"][:sample]
    except Exception:  # noqa: BLE001
        return None
    longest = 0
    for text in texts:
        if isinstance(text, str) and text:
            try:
                longest = max(longest, len(tokenizer(text, truncation=False, padding=False)["input_ids"]))
            except Exception:  # noqa: BLE001
                return None
    return min(longest, int(max_seq_length)) if longest else None



# Passage-prompt runs raise max_seq_length up to this to fit their longest row.
PASSAGE_MAX_SEQ_CAP = 4096


def _fit_passage_seq_length(config: dict[str, Any], dataset: Any, tokenizer: Any, max_seq_length: int) -> dict[str, Any] | None:
    """Passage-prompt runs (``passage_prompts``) with
    ``passage_prompts_fit_max_seq_length`` (default on): raise — never lower —
    ``max_seq_length`` to the longest training row (+1 for EOS, rounded up
    to 64), at most ``PASSAGE_MAX_SEQ_CAP``. Rows still longer are counted
    (they lose their answer and drop out of the loss). None when it doesn't
    apply or can't be measured."""
    if not _coerce_bool(config.get("passage_prompts"), False):
        return None
    if not _coerce_bool(config.get("passage_prompts_fit_max_seq_length"), True):
        return None
    longest = _longest_row_tokens(dataset, tokenizer, 10**9, sample=100000)
    if not longest:
        return None
    needed = ((int(longest) + 1 + 63) // 64) * 64
    target = max(int(max_seq_length), min(PASSAGE_MAX_SEQ_CAP, needed))
    over = 0
    if needed > PASSAGE_MAX_SEQ_CAP:
        try:
            over = sum(
                1 for text in dataset["text"]
                if isinstance(text, str) and len(tokenizer(text, truncation=False, padding=False)["input_ids"]) + 1 > target
            )
        except Exception:  # noqa: BLE001
            over = -1
    return {
        "from": int(max_seq_length),
        "to": int(target),
        "longest_row_tokens": int(longest),
        "cap": PASSAGE_MAX_SEQ_CAP,
        "rows_over_cap": over,
        "reason": (
            f"passage-prompt rows up to {longest} tokens: {max_seq_length} → {target}"
            + (f" (cap {PASSAGE_MAX_SEQ_CAP}; {over} row(s) still longer)" if over else "")
            if target != max_seq_length else f"longest passage-prompt row {longest} tokens fits {max_seq_length}"
        ),
    }


def _resolve_use_lora(config: dict[str, Any]) -> tuple[bool, str | None]:
    """``(use_lora, reason-when-defaulted)``. An explicit ``use_lora`` always
    wins (a full fine-tune is ``use_lora: false``). Passage-prompt runs
    (``passage_prompts``: ~1k-token prompts) default to LoRA — a full
    fine-tune of a 1.5B model on those rows sat near 90 GB on 2026-10-19.
    Anything else keeps the old unset default (full fine-tune)."""
    if "use_lora" in config and config.get("use_lora") is not None:
        return _coerce_bool(config.get("use_lora"), False), None
    if _coerce_bool(config.get("passage_prompts"), False):
        return True, "passage-prompt run with no use_lora set: LoRA (long prompts make a full fine-tune memory-heavy)"
    return False, None


# Rows longer than this many tokens train in micro-batches of 1 when the
# config leaves batch_size unset (same threshold as gradient checkpointing).
LONG_ROW_TOKENS = 1024


def _resolve_micro_batch(
    config: dict[str, Any], *, batch_size: int, gradient_accumulation_steps: int, sequence_tokens: int | None,
) -> dict[str, Any] | None:
    """Same effective batch, micro-batches of 1, for long rows when the
    config didn't set ``batch_size``. None = keep the batch as it is."""
    if config.get("batch_size") is not None or not sequence_tokens or sequence_tokens <= LONG_ROW_TOKENS:
        return None
    if batch_size <= 1:
        return None
    effective = batch_size * gradient_accumulation_steps
    return {
        "batch_size": 1,
        "gradient_accumulation_steps": effective,
        "effective_batch": effective,
        "sequence_tokens": int(sequence_tokens),
        "reason": (
            f"training rows up to {sequence_tokens} tokens (> {LONG_ROW_TOKENS}): batch {batch_size} × "
            f"accumulation {gradient_accumulation_steps} → 1 × {effective} (same effective batch, ~1/{batch_size} the logits memory)"
        ),
    }


def _encode_causal_lm_example(
    tokenizer: Any,
    text: str,
    target: str | None,
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Tokenize one causal-LM row with completion-only labels + EOS.

    ``target`` is the completion substring at the end of ``text``; every
    token before it is masked (-100) so loss lands on the answer only.
    Plain-text rows (no target) train on every token. An EOS id is
    appended so the model learns where answers end. Rows whose answer is
    fully truncated come back with every label masked (callers drop them).
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    budget = max(1, max_seq_length - 1) if eos_id is not None else max_seq_length
    ids = list(
        tokenizer(text, truncation=True, max_length=budget, padding=False)["input_ids"]
    )
    # A truncated row didn't really end, so it gets no EOS — otherwise
    # the model learns to stop mid-answer.
    truncated = len(ids) >= budget
    if eos_id is not None and not truncated and (not ids or ids[-1] != eos_id):
        ids.append(int(eos_id))
    labels = list(ids)

    target = target or ""
    if target.strip():
        idx = text.rfind(target)
        if idx < 0:
            idx = text.rfind(target.strip())
        if idx > 0:
            prefix_ids = list(
                tokenizer(text[:idx], truncation=False, padding=False)["input_ids"]
            )
            # Longest shared token prefix: if BPE merges across the
            # prompt/answer boundary, the answer's first token stays
            # trainable rather than being masked.
            shared = 0
            for a, b in zip(prefix_ids, ids):
                if a != b:
                    break
                shared += 1
            if truncated and len(prefix_ids) >= len(ids):
                labels = [-100] * len(ids)
            else:
                labels[:shared] = [-100] * shared
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def _pack_lm_blocks(
    token_lists: list[list[int]],
    block_size: int,
    eos_id: int | None,
    *,
    min_tail_fraction: float = 0.25,
) -> list[dict[str, list[int]]]:
    """Continued-pretraining packing: join documents (each followed by EOS)
    into one stream and cut it into ``block_size`` blocks, loss on every
    token. One padded, truncated sequence per short passage wasted most of
    the compute on padding and threw away the tail of long ones. A final
    partial block shorter than ``min_tail_fraction`` of a block is dropped
    (too little context to learn from)."""
    stream: list[int] = []
    for ids in token_lists:
        if not ids:
            continue
        stream.extend(ids)
        if eos_id is not None and ids[-1] != eos_id:
            stream.append(int(eos_id))
    blocks: list[dict[str, list[int]]] = []
    for start in range(0, len(stream), block_size):
        chunk = stream[start:start + block_size]
        if len(chunk) < block_size and blocks and len(chunk) < block_size * min_tail_fraction:
            break
        blocks.append({"input_ids": chunk, "attention_mask": [1] * len(chunk), "labels": list(chunk)})
    return blocks


def _class_weights(
    label_ids: list[int],
    num_labels: int,
    *,
    min_imbalance: float = 3.0,
    cap: float = 10.0,
) -> list[float] | None:
    """Inverse-frequency class weights (mean 1, capped) for an imbalanced
    training set, or ``None`` when classes are roughly balanced (largest /
    smallest present class < ``min_imbalance``). Classes absent from the
    training rows get weight 1."""
    counts = [0] * max(num_labels, 0)
    for label in label_ids:
        if 0 <= int(label) < num_labels:
            counts[int(label)] += 1
    present = [c for c in counts if c > 0]
    if len(present) < 2 or max(present) / min(present) < min_imbalance:
        return None
    total = sum(present)
    raw = [(total / (len(present) * c)) if c > 0 else None for c in counts]
    known = [w for w in raw if w is not None]
    mean = sum(known) / len(known)
    return [min(cap, w / mean) if w is not None else 1.0 for w in raw]


class CausalLMCompletionCollator:
    """Right-pads ``input_ids`` / ``attention_mask`` / ``labels`` by
    position. Padding labels are -100; real EOS labels are never touched
    even when ``pad_token_id == eos_token_id``."""

    def __init__(self, *, pad_token_id: int, torch_module: Any) -> None:
        self.pad_token_id = int(pad_token_id)
        self.torch = torch_module

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        width = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad = width - len(f["input_ids"])
            input_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad)
            attention_mask.append(list(f["attention_mask"]) + [0] * pad)
            labels.append(list(f["labels"]) + [-100] * pad)
        tensor = self.torch.tensor
        return {
            "input_ids": tensor(input_ids, dtype=self.torch.long),
            "attention_mask": tensor(attention_mask, dtype=self.torch.long),
            "labels": tensor(labels, dtype=self.torch.long),
        }


def _is_valid_adapted_row(row: dict[str, Any], task_type: str) -> bool:
    task = str(task_type or "causal_lm").strip().lower()
    if task == "causal_lm":
        return _row_has_text(row.get("text"))
    if task in {"seq2seq", "classification"}:
        return _row_has_text(row.get("source_text")) and _row_has_text(row.get("target_text"))
    return _row_has_text(row.get("text"))


def _summarize_adapted_modalities(
    rows,
    *,
    sample_limit: int = 512,
) -> dict[str, Any]:
    counts: dict[str, int] = {
        "text": 0,
        "vision_language": 0,
        "audio_text": 0,
        "multimodal": 0,
    }
    total = 0
    if rows is None:
        return {"total": 0, "counts": counts, "dominant": "text"}

    try:
        row_count = int(len(rows))
    except Exception:
        row_count = 0
    if row_count <= 0:
        return {"total": 0, "counts": counts, "dominant": "text"}

    max_items = max(1, min(row_count, int(sample_limit)))
    for idx in range(max_items):
        try:
            item = rows[idx]
        except Exception:
            continue
        if not isinstance(item, dict):
            continue
        image_path = str(item.get("image_path") or "").strip()
        audio_path = str(item.get("audio_path") or "").strip()
        modality = str(item.get("input_modality") or "").strip().lower() or _infer_input_modality(
            text=str(item.get("text") or ""),
            image_path=image_path,
            audio_path=audio_path,
        )
        if modality not in counts:
            modality = "text"
        counts[modality] += 1
        total += 1

    if total == 0:
        return {"total": 0, "counts": counts, "dominant": "text"}

    dominant = max(counts.items(), key=lambda item: item[1])[0]
    return {"total": total, "counts": counts, "dominant": dominant}


def _resolve_media_path(
    value: str,
    *,
    search_roots: list[Path],
) -> Path | None:
    token = str(value or "").strip()
    if not token:
        return None
    lowered = token.lower()
    if lowered.startswith("http://") or lowered.startswith("https://"):
        return None
    candidate = Path(token).expanduser()
    if candidate.is_absolute():
        return candidate.resolve() if candidate.exists() else None
    for root in search_roots:
        try:
            resolved = (root / candidate).expanduser().resolve()
        except Exception:
            continue
        if resolved.exists():
            return resolved
    try:
        resolved = candidate.resolve()
    except Exception:
        return None
    return resolved if resolved.exists() else None


def _extract_label_space(
    train_rows,
    eval_rows,
) -> tuple[list[str], dict[str, int], dict[int, str]]:
    labels: list[str] = []
    seen: set[str] = set()
    for dataset in [train_rows, eval_rows]:
        if dataset is None:
            continue
        for value in dataset["target_text"]:
            label = str(value or "").strip()
            if not label or label in seen:
                continue
            seen.add(label)
            labels.append(label)
    if not labels:
        raise ValueError("Classification task requires at least one non-empty label.")
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    return labels, label_to_id, id_to_label


def _last_metric_value(log_history: list[dict[str, Any]], key: str) -> float | None:
    for row in reversed(log_history):
        value = row.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _build_checkpoint_index(output_dir: Path, log_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    checkpoints: list[dict[str, Any]] = []
    checkpoint_dirs = sorted(
        [p for p in output_dir.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else 0,
    )

    for ck_dir in checkpoint_dirs:
        suffix = ck_dir.name.split("-", 1)[1]
        if not suffix.isdigit():
            continue
        step = int(suffix)
        epoch = None
        train_loss = None
        eval_loss = None
        for row in reversed(log_history):
            row_step = row.get("step")
            if not isinstance(row_step, (int, float)):
                continue
            if int(row_step) > step:
                continue
            if epoch is None and isinstance(row.get("epoch"), (int, float)):
                epoch = int(row["epoch"]) if row["epoch"] else 1
            if train_loss is None and isinstance(row.get("loss"), (int, float)):
                train_loss = float(row["loss"])
            if eval_loss is None and isinstance(row.get("eval_loss"), (int, float)):
                eval_loss = float(row["eval_loss"])
            if epoch is not None and train_loss is not None and eval_loss is not None:
                break
        checkpoints.append(
            {
                "step": step,
                "epoch": epoch or 1,
                "train_loss": train_loss,
                "eval_loss": eval_loss,
                "file_path": str(ck_dir),
                "is_best": False,
            }
        )

    best_eval = None
    best_idx = None
    for idx, ck in enumerate(checkpoints):
        loss = ck.get("eval_loss")
        if isinstance(loss, (int, float)):
            if best_eval is None or float(loss) < best_eval:
                best_eval = float(loss)
                best_idx = idx
    if best_idx is not None:
        checkpoints[best_idx]["is_best"] = True

    return checkpoints


def _latest_checkpoint_dir(output_dir: Path) -> Path | None:
    checkpoint_dirs = []
    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        suffix = path.name.split("-", 1)[1] if "-" in path.name else ""
        if not suffix.isdigit():
            continue
        checkpoint_dirs.append((int(suffix), path))
    if not checkpoint_dirs:
        return None
    checkpoint_dirs.sort(key=lambda item: item[0])
    return checkpoint_dirs[-1][1]


class CheckpointCompatibilityError(RuntimeError):
    """Raised when an auto-discovered checkpoint's adapter_config is
    incompatible with the current run's LoRA / base-model config.

    Surfaced to the user with an actionable message instead of letting
    torch crash later with a cryptic shape stack trace. Recovery is
    one of:
      - delete / archive the stale checkpoint dir
      - set ``resume_from_checkpoint`` explicitly to a compatible path
      - bring the current config back in line with the checkpoint's
        ``lora_r`` / ``base_model_name_or_path``
    """


def _read_checkpoint_adapter_config(checkpoint: Path) -> dict[str, Any] | None:
    """Read the PEFT ``adapter_config.json`` next to a checkpoint dir.
    Returns ``None`` when the file is missing / unreadable (not a LoRA
    checkpoint; nothing to gate)."""
    path = checkpoint / "adapter_config.json"
    if not path.exists():
        return None
    try:
        import json as _json
        return _json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _check_checkpoint_compatibility(
    checkpoint: Path,
    *,
    current_config: dict[str, Any],
    current_base_model: str | None,
) -> tuple[bool, str | None]:
    """Compare a checkpoint's adapter_config against the current run's
    config. Returns ``(ok, mismatch_message)``. ``ok=True`` means safe
    to resume; ``ok=False`` means the caller should refuse and surface
    the message.

    Conservative on purpose — only refuses when there's a CLEAR shape-
    or family-level mismatch. Unknown / missing fields default to
    "compatible" so we don't false-positive on non-LoRA checkpoints or
    older PEFT versions."""
    adapter_cfg = _read_checkpoint_adapter_config(checkpoint)
    if adapter_cfg is None:
        return True, None

    issues: list[str] = []

    # base_model_name_or_path mismatch is the hardest break: weights
    # won't load at all on a different model architecture.
    ckpt_base = adapter_cfg.get("base_model_name_or_path")
    if (
        isinstance(ckpt_base, str)
        and current_base_model
        and ckpt_base.strip()
        and ckpt_base.strip() != current_base_model.strip()
    ):
        issues.append(
            f"base_model: checkpoint={ckpt_base!r} vs current={current_base_model!r}"
        )

    # lora_r drives the (rank, hidden) shape of every adapter tensor;
    # any change here surfaces as the shape-mismatch error.
    ckpt_r = adapter_cfg.get("r")
    cur_r = current_config.get("lora_r")
    if (
        isinstance(ckpt_r, int)
        and isinstance(cur_r, int)
        and ckpt_r != cur_r
    ):
        issues.append(f"lora_r: checkpoint={ckpt_r} vs current={cur_r}")

    # target_modules drives which layers carry adapter tensors. A
    # config that targets {q_proj, v_proj} loaded against a checkpoint
    # built for {q_proj, k_proj, v_proj, o_proj} produces a tensor-
    # set mismatch.
    ckpt_targets = adapter_cfg.get("target_modules")
    cur_targets = current_config.get("target_modules")
    if (
        isinstance(ckpt_targets, list)
        and isinstance(cur_targets, list)
        and set(ckpt_targets) != set(cur_targets)
    ):
        issues.append(
            f"target_modules: checkpoint={sorted(ckpt_targets)} "
            f"vs current={sorted(cur_targets)}"
        )

    if not issues:
        return True, None

    message = (
        f"Checkpoint at {checkpoint} is incompatible with the current run's "
        f"config. Differences: " + "; ".join(issues) + ". "
        "Fix by deleting / archiving the stale checkpoint dir, OR by "
        "setting resume_from_checkpoint to a compatible path, OR by "
        "matching the current config to the checkpoint's adapter."
    )
    return False, message


def _resolve_resume_checkpoint(
    output_dir: Path,
    resume_value: Any,
    warnings: list[str],
    *,
    current_config: dict[str, Any] | None = None,
    current_base_model: str | None = None,
) -> Path | None:
    """Pick a checkpoint to resume from + validate it's compatible
    with the current config.

    Behavior change (Story 1.7 — checkpoint-resume compatibility gate):
    - When ``resume_value`` is ``None`` / missing from config, we no
      longer auto-resume. Stale checkpoints in ``output_dir`` are
      ignored unless the caller explicitly opts in via ``"auto"``,
      ``"latest"``, etc. This prevents the failure mode where a brand-
      new experiment row reuses a directory that happens to contain a
      pre-existing checkpoint from a different config.
    - When a checkpoint IS selected, its ``adapter_config.json`` gets
      diffed against the current ``lora_r`` / ``base_model`` /
      ``target_modules``. A mismatch raises
      :class:`CheckpointCompatibilityError` with an actionable message
      instead of letting torch surface a shape stack trace 23s later.
    """
    current_config = current_config or {}

    def _validate(candidate: Path | None) -> Path | None:
        if candidate is None:
            return None
        ok, message = _check_checkpoint_compatibility(
            candidate,
            current_config=current_config,
            current_base_model=current_base_model,
        )
        if not ok:
            raise CheckpointCompatibilityError(message)
        return candidate

    if resume_value is None:
        # Stricter default: don't auto-resume when the config didn't
        # explicitly request it. Pre-existing checkpoints from other
        # runs in this output_dir would otherwise silently match.
        return None

    if isinstance(resume_value, bool):
        return _validate(
            _latest_checkpoint_dir(output_dir) if resume_value else None
        )

    token = str(resume_value).strip()
    if not token:
        return None

    lowered = token.lower()
    if lowered in {"0", "false", "no", "off", "none", "null", "disable", "disabled"}:
        return None
    if lowered in {"1", "true", "yes", "on", "auto", "latest"}:
        return _validate(_latest_checkpoint_dir(output_dir))

    if token.isdigit():
        candidate = output_dir / f"checkpoint-{token}"
        if candidate.exists() and candidate.is_dir():
            return _validate(candidate)
        warnings.append(
            f"Configured resume checkpoint step does not exist: {candidate}. Falling back to latest checkpoint."
        )
        return _validate(_latest_checkpoint_dir(output_dir))

    candidate = Path(token).expanduser()
    if not candidate.is_absolute():
        candidate = (output_dir / candidate).resolve()
    if candidate.exists() and candidate.is_dir():
        return _validate(candidate)

    warnings.append(
        f"Configured resume checkpoint path not found: {candidate}. Falling back to latest checkpoint."
    )
    return _validate(_latest_checkpoint_dir(output_dir))


def _coerce_constructor_kwargs(
    kwargs: dict[str, Any],
    constructor_owner: type,
    *,
    alias_pairs: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    accepted = inspect.signature(constructor_owner.__init__).parameters
    normalized = dict(kwargs)
    for old_name, new_name in list(alias_pairs or []):
        if old_name in normalized and old_name not in accepted and new_name in accepted:
            normalized[new_name] = normalized.pop(old_name)

    filtered: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in normalized.items():
        if key in accepted:
            filtered[key] = value
        else:
            dropped.append(key)
    return filtered, sorted(dropped)


def _coerce_training_arguments_kwargs(
    kwargs: dict[str, Any],
    training_args_cls: type,
) -> tuple[dict[str, Any], list[str]]:
    return _coerce_constructor_kwargs(
        kwargs,
        training_args_cls,
        alias_pairs=[
            ("evaluation_strategy", "eval_strategy"),
            ("eval_strategy", "evaluation_strategy"),
            # transformers removed warmup_ratio (5.19 rejects it); warmup_steps
            # takes a float in [0, 1) as a ratio of total steps (5.x). Dropping
            # the key instead silently trained without warmup.
            ("warmup_ratio", "warmup_steps"),
        ],
    )


def _coerce_trainer_kwargs(
    kwargs: dict[str, Any],
    trainer_cls: type,
) -> tuple[dict[str, Any], list[str]]:
    return _coerce_constructor_kwargs(
        kwargs,
        trainer_cls,
        alias_pairs=[
            ("tokenizer", "processing_class"),
            ("processing_class", "tokenizer"),
        ],
    )


def _normalize_task_type(task_type: str | None, warnings: list[str]) -> str:
    candidate = str(task_type or "causal_lm").strip().lower()
    if candidate in SUPPORTED_TASK_TYPES:
        return candidate
    warnings.append(f"Unknown task_type '{candidate}', defaulting to causal_lm.")
    return "causal_lm"


def _normalize_trainer_backend(trainer_backend: str | None, warnings: list[str]) -> str:
    candidate = str(trainer_backend or "auto").strip().lower()
    if candidate in SUPPORTED_TRAINER_BACKENDS:
        return candidate
    warnings.append(f"Unknown trainer_backend '{candidate}', defaulting to auto.")
    return "auto"


def _normalize_requested_backend(
    requested_backend: str,
    warnings: list[str],
) -> str:
    if requested_backend == "auto":
        return "hf_trainer"
    if requested_backend == "trl_sft":
        try:
            import trl  # noqa: F401
            return "trl_sft"
        except ImportError:
            raise RuntimeError(
                "trainer_backend=trl_sft requested but trl is not installed. "
                "Install trl or use trainer_backend=hf_trainer/auto."
            )
    return "hf_trainer"


def _is_cuda_oom_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        ("out of memory" in message and "cuda" in message)
        or "cudaerrormemoryallocation" in message
    )


def _next_oom_retry_config(
    current_config: dict[str, Any],
    *,
    seq_shrink: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg = dict(current_config)
    changes: list[dict[str, Any]] = []

    batch_size = _coerce_int(cfg.get("batch_size"), 1, minimum=1)
    grad_accum = _coerce_int(cfg.get("gradient_accumulation_steps"), 1, minimum=1)
    if batch_size > 1:
        new_batch = max(1, batch_size // 2)
        if new_batch < batch_size:
            cfg["batch_size"] = new_batch
            changes.append({"field": "batch_size", "from": batch_size, "to": new_batch})
            factor = max(1, batch_size // max(1, new_batch))
            new_grad_accum = min(1024, grad_accum * factor)
            if new_grad_accum != grad_accum:
                cfg["gradient_accumulation_steps"] = new_grad_accum
                changes.append(
                    {
                        "field": "gradient_accumulation_steps",
                        "from": grad_accum,
                        "to": new_grad_accum,
                    }
                )
            return cfg, changes

    max_seq_length = _coerce_int(cfg.get("max_seq_length"), 512, minimum=128)
    new_seq = max(128, int(max_seq_length * seq_shrink))
    if new_seq < max_seq_length:
        cfg["max_seq_length"] = new_seq
        changes.append({"field": "max_seq_length", "from": max_seq_length, "to": new_seq})
        return cfg, changes

    if bool(cfg.get("sequence_packing", True)):
        cfg["sequence_packing"] = False
        changes.append({"field": "sequence_packing", "from": True, "to": False})
        return cfg, changes

    if bool(cfg.get("flash_attention", True)):
        cfg["flash_attention"] = False
        changes.append({"field": "flash_attention", "from": True, "to": False})
        return cfg, changes

    lora_r = _coerce_int(cfg.get("lora_r"), 8, minimum=1)
    if bool(cfg.get("use_lora", False)) and lora_r > 4:
        new_lora_r = max(4, lora_r // 2)
        if new_lora_r < lora_r:
            cfg["lora_r"] = new_lora_r
            changes.append({"field": "lora_r", "from": lora_r, "to": new_lora_r})
            return cfg, changes

    return cfg, changes


def _parse_supported_sm_values(arch_list: list[str]) -> list[int]:
    values: list[int] = []
    for token in arch_list:
        item = str(token).strip().lower()
        if not item.startswith("sm_"):
            continue
        suffix = item.removeprefix("sm_")
        if not suffix.isdigit():
            continue
        values.append(int(suffix))
    return values


def _init_cuda_context_early(torch_mod, use_cuda: bool, warnings: list[str]) -> bool:
    """Create the CUDA context before the base model is loaded on the CPU.

    On unified-memory machines the context needs free system memory. Loading a large
    model on the CPU fills memory with the weights plus the page cache of the weight
    files (which the GPU driver does not reclaim), so a context created after the load
    can fail with "CUDA error: out of memory" before step 1. Creating it first avoids
    that and changes nothing else. No-op without CUDA.
    """
    if not use_cuda:
        return False
    try:
        torch_mod.cuda.init()
        torch_mod.empty(1, device="cuda")
        return True
    except Exception as exc:  # pragma: no cover - surfaced later by the real CUDA path
        warnings.append(f"early CUDA context init failed: {exc}")
        return False


def _collect_runtime_environment(torch_mod, use_cuda: bool, warnings: list[str]) -> dict[str, Any]:
    runtime_env: dict[str, Any] = {
        "torch_version": getattr(torch_mod, "__version__", "unknown"),
        "torch_cuda_version": str(getattr(getattr(torch_mod, "version", object()), "cuda", None)),
        "cuda_available": bool(use_cuda),
        "device_name": None,
        "device_capability": None,
        "supported_sm": [],
        "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }
    if not use_cuda:
        return runtime_env

    try:
        capability = torch_mod.cuda.get_device_capability(0)
        cap_val = int(capability[0]) * 10 + int(capability[1])
        runtime_env["device_capability"] = f"sm_{cap_val}"
    except Exception:
        capability = None

    try:
        runtime_env["device_name"] = torch_mod.cuda.get_device_name(0)
    except Exception:
        pass

    try:
        arch_list = torch_mod.cuda.get_arch_list()
    except Exception:
        arch_list = []

    if isinstance(arch_list, list):
        runtime_env["supported_sm"] = [str(x) for x in arch_list]
        supported_vals = _parse_supported_sm_values(arch_list)
        if capability and supported_vals:
            cap_val = int(capability[0]) * 10 + int(capability[1])
            max_supported = max(supported_vals)
            if cap_val > max_supported:
                warnings.append(
                    (
                        "GPU capability appears newer than the max arch in this torch build "
                        f"(device sm_{cap_val}, wheel max sm_{max_supported}). "
                        "Training may run with warnings or reduced stability/performance."
                    )
                )

    return runtime_env


def _load_training_runtime_dependencies() -> dict[str, Any]:
    try:
        import torch
        import transformers as hf_transformers
        from datasets import load_dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            DataCollatorForSeq2Seq,
            DataCollatorWithPadding,
            Trainer,
            TrainerCallback,
            TrainingArguments,
            set_seed,
        )
    except ImportError as e:
        raise RuntimeError(
            "Missing training dependencies. Install torch, datasets, transformers, and accelerate."
        ) from e

    return {
        "torch": torch,
        "transformers_module": hf_transformers,
        "load_dataset": load_dataset,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoModelForSeq2SeqLM": AutoModelForSeq2SeqLM,
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoTokenizer": AutoTokenizer,
        "DataCollatorForLanguageModeling": DataCollatorForLanguageModeling,
        "DataCollatorForSeq2Seq": DataCollatorForSeq2Seq,
        "DataCollatorWithPadding": DataCollatorWithPadding,
        "Trainer": Trainer,
        "TrainerCallback": TrainerCallback,
        "TrainingArguments": TrainingArguments,
        "set_seed": set_seed,
    }


CUBLAS_DETERMINISTIC_WORKSPACE = ":4096:8"
# The caching allocator's default carves fixed-size segments; a run whose rows
# all have different lengths (micro-batch 1 over long passage prompts) keeps
# reserving new segments it cannot reuse — run #154 (Qwen2.5-1.5B LoRA, 3092
# rows of ~2k tokens) stepped 19 → 33 GB reserved in its first ten minutes and
# held it, for a working set under 20 GB. Expandable segments grow in place.
# Must be set before the first CUDA allocation; an explicit env value wins.
CUDA_ALLOC_CONF_DEFAULT = "expandable_segments:True"


def configure_cuda_allocator(env: Any) -> str:
    """Pure over ``env`` (an os.environ-like mapping): set the allocator
    default unless the caller chose one. Returns the effective value."""
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", CUDA_ALLOC_CONF_DEFAULT)
    return str(env.get("PYTORCH_CUDA_ALLOC_CONF") or "")


def enable_deterministic_training(torch_module: Any, enabled: bool) -> dict[str, Any]:
    """Pin the kernels so one config + one dataset gives the same weights.

    ``set_seed`` alone is not enough on a GPU: the SDPA attention backward
    (memory-efficient and flash) defaults to an atomic-add algorithm whose
    summation order can change between runs. Strict
    ``use_deterministic_algorithms`` switches it to the deterministic
    backward (and refuses any op that has none); cuBLAS needs a fixed
    workspace for the same guarantee. Must run before the first GPU matmul
    — cuBLAS reads the workspace setting when its handle is created.
    """
    if not enabled:
        # Process-global: a retry without the pin must switch it back off.
        torch_module.use_deterministic_algorithms(False)
        return {"deterministic": False}
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_DETERMINISTIC_WORKSPACE)
    torch_module.use_deterministic_algorithms(True)
    backends = getattr(torch_module, "backends", None)
    cudnn = getattr(backends, "cudnn", None)
    if cudnn is not None:
        cudnn.deterministic = True
        cudnn.benchmark = False
    return {
        "deterministic": True,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def file_sha256(path: Path | str | None) -> str | None:
    import hashlib

    if not path or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_sha256(model_dir: Path | str) -> str | None:
    """One hash over the saved weight files (sorted by name), so two runs'
    reports say at a glance whether they produced the same model."""
    import hashlib

    root = Path(model_dir)
    if not root.is_dir():
        return None
    files = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix in {".safetensors", ".bin"} and p.name != "training_args.bin"
    )
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(bytes.fromhex(file_sha256(path) or ""))
    return digest.hexdigest()


def reproducibility_block(
    *, seed: int, determinism: dict[str, Any], train_file: Path, val_file: Path | None, model_dir: Path
) -> dict[str, Any]:
    return {
        "seed": int(seed),
        **determinism,
        "train_file_sha256": file_sha256(train_file),
        "val_file_sha256": file_sha256(val_file),
        "weights_sha256": weights_sha256(model_dir),
    }


def _is_determinism_error(exc: BaseException) -> bool:
    """torch refuses an op with no deterministic implementation under strict
    ``use_deterministic_algorithms`` (``"... does not have a deterministic
    implementation ..."``)."""
    return "deterministic" in str(exc).lower() and isinstance(exc, RuntimeError)


def needs_fp32_master_weights(*, use_cuda: bool, half_precision: bool, use_lora: bool, task_type: str) -> bool:
    """Load the model in fp32 (the Trainer's bf16 / fp16 flag autocasts the
    compute) when non-adapter weights train: a full fine-tune, or a fresh
    classification head (trained in full even under LoRA). Half-precision
    master weights lose fine-tuning-sized updates to rounding."""
    return bool(use_cuda and half_precision and (not use_lora or task_type == "classification"))


def _run_training_attempt(
    args: argparse.Namespace,
    *,
    config: dict[str, Any],
    output_dir: Path,
    model_dir: Path,
    config_path: Path,
    train_file: Path,
    val_file: Path | None,
    started_at: str,
    attempt_index: int,
    total_attempts: int,
    retry_history: list[dict[str, Any]],
) -> dict[str, Any]:
    training_mode = str(config.get("training_mode", "sft")).strip().lower() or "sft"
    chat_template = str(config.get("chat_template", "llama3"))
    task_type = str(config.get("task_type", "causal_lm"))
    trainer_backend = str(config.get("trainer_backend", "auto"))
    max_seq_length = _coerce_int(config.get("max_seq_length"), 2048, minimum=128)
    batch_size = _coerce_int(config.get("batch_size"), 4, minimum=1)
    grad_accum = _coerce_int(config.get("gradient_accumulation_steps"), 4, minimum=1)
    learning_rate = _coerce_float(config.get("learning_rate"), 2e-4, minimum=1e-12)
    num_epochs = float(config.get("num_epochs", 3))
    weight_decay = _coerce_float(config.get("weight_decay"), 0.01, minimum=0.0)
    warmup_ratio = _coerce_float(config.get("warmup_ratio"), 0.03, minimum=0.0)
    save_steps = _coerce_int(config.get("save_steps"), 100, minimum=1)
    eval_steps = _coerce_int(config.get("eval_steps"), 100, minimum=1)
    from app.services.training_epoch_policy import (
        AUTO_EVAL_CHECKS,
        auto_eval_cadence,
        eval_steps_auto_requested,
    )

    # A step-capped run (``max_steps``, e.g. the quick CPU preset) keeps its stored cadence: the auto
    # cadence over a 60-step run would validate + checkpoint every few steps.
    auto_eval_cadence_on = eval_steps_auto_requested(config) and resolve_max_steps(config) is None and (
        str(config.get("run_preset") or "") != "quick_cpu"
    )
    lr_scheduler = str(config.get("lr_scheduler", "cosine"))
    optimizer = str(config.get("optimizer", "adamw_torch"))
    seed = _coerce_int(config.get("seed"), args.seed, minimum=0)
    use_lora, lora_default_reason = _resolve_use_lora(config)
    lora_r = _coerce_int(config.get("lora_r"), 16, minimum=1)
    lora_alpha = _coerce_int(config.get("lora_alpha"), 32, minimum=1)
    lora_dropout = _coerce_float(config.get("lora_dropout"), 0.05, minimum=0.0)
    target_modules = config.get("target_modules", "auto")
    # "auto" is resolved after the model is loaded (needs its parameter count).
    gradient_checkpointing_requested = config.get("gradient_checkpointing", "auto")
    gradient_checkpointing = (
        True if gradient_checkpointing_requested == "auto"
        else _coerce_bool(gradient_checkpointing_requested, True)
    )
    want_flash_attention = _coerce_bool(config.get("flash_attention"), True)
    want_fp16 = _coerce_bool(config.get("fp16"), False)
    want_bf16 = _coerce_bool(config.get("bf16"), True)
    sequence_packing = _coerce_bool(config.get("sequence_packing"), True)
    max_train_samples = args.max_train_samples
    max_eval_samples = args.max_eval_samples
    distillation_enabled = _coerce_bool(config.get("distillation_enabled"), False)
    distillation_teacher_model = str(config.get("distillation_teacher_model") or "").strip()
    distillation_alpha = float(config.get("distillation_alpha", 0.6))
    distillation_temperature = _coerce_float(
        config.get("distillation_temperature"),
        2.0,
        minimum=0.1,
    )
    distillation_hidden_state_weight = _coerce_float(
        config.get("distillation_hidden_state_weight"),
        0.0,
        minimum=0.0,
    )
    distillation_hidden_state_loss = str(
        config.get("distillation_hidden_state_loss", "mse")
    ).strip().lower() or "mse"
    # Offline KD (Track 1 Epic A slice 2): teacher distribution comes from the
    # slice-1 capture artifact, not a live teacher. Triggered by
    # training_mode=distillation or an explicit distillation_offline flag.
    distillation_offline = _coerce_bool(config.get("distillation_offline"), False) or (
        training_mode == "distillation"
    )
    distillation_capture_path = str(config.get("distillation_capture_path") or "").strip()
    distillation_offline_top_k = _coerce_int(
        config.get("distillation_offline_top_k"), 8, minimum=1
    )
    observability_enabled = _coerce_bool(config.get("observability_enabled"), True)
    observability_log_steps = _coerce_int(config.get("observability_log_steps"), 50, minimum=5)
    observability_max_layers = _coerce_int(config.get("observability_max_layers"), 12, minimum=1)
    observability_probe_attention = _coerce_bool(config.get("observability_probe_attention"), True)
    observability_probe_top_k = _coerce_int(config.get("observability_probe_top_k"), 6, minimum=1)
    observability_probe_prompt = str(
        config.get("observability_probe_prompt") or "Summarize domain policy facts accurately."
    ).strip() or "Summarize domain policy facts accurately."

    deps = _load_training_runtime_dependencies()
    torch = deps["torch"]
    hf_transformers = deps["transformers_module"]
    load_dataset = deps["load_dataset"]
    AutoModelForCausalLM = deps["AutoModelForCausalLM"]
    AutoModelForSeq2SeqLM = deps["AutoModelForSeq2SeqLM"]
    AutoModelForSequenceClassification = deps["AutoModelForSequenceClassification"]
    AutoTokenizer = deps["AutoTokenizer"]
    DataCollatorForLanguageModeling = deps["DataCollatorForLanguageModeling"]
    DataCollatorForSeq2Seq = deps["DataCollatorForSeq2Seq"]
    DataCollatorWithPadding = deps["DataCollatorWithPadding"]
    Trainer = deps["Trainer"]
    TrainerCallback = deps["TrainerCallback"]
    TrainingArguments = deps["TrainingArguments"]
    set_seed = deps["set_seed"]

    determinism = enable_deterministic_training(torch, _coerce_bool(config.get("deterministic"), True))

    warnings: list[str] = []
    if training_mode not in {"sft", "domain_pretrain", "dpo", "orpo", "distillation"}:
        warnings.append(f"Unknown training_mode '{training_mode}', defaulting to sft.")
        training_mode = "sft"
    normalized_task_type = _normalize_task_type(task_type, warnings)
    if normalized_task_type == "token_classification":
        # Span extraction with exact offsets: an encoder + token-classification
        # head on BIO labels from the rows' character spans
        # (scripts/train_token_classification.py). None of the causal-LM
        # machinery below applies.
        from train_token_classification import run_token_classification

        report = run_token_classification(
            base_model=args.base_model,
            config=config,
            output_dir=output_dir,
            model_dir=model_dir,
            train_file=train_file,
            val_file=val_file,
            started_at=started_at,
            config_path=config_path,
            max_train_samples=int(getattr(args, "max_train_samples", 0) or 0),
            max_eval_samples=int(getattr(args, "max_eval_samples", 0) or 0),
            seed=int(getattr(args, "seed", 42) or 42),
            emit_metric=lambda entry: print(f"{TRAINING_METRIC_PREFIX}{json.dumps(entry, ensure_ascii=False)}", flush=True),
        )
        report["warnings"] = [*warnings, *report.get("warnings", [])]
        report["reproducibility"] = reproducibility_block(
            seed=int(getattr(args, "seed", 42) or 42), determinism=determinism,
            train_file=train_file, val_file=val_file, model_dir=model_dir,
        )
        report["attempt_index"] = attempt_index + 1
        report["retry_history"] = list(retry_history)
        (output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    normalized_backend = _normalize_trainer_backend(trainer_backend, warnings)
    resolved_backend = _normalize_requested_backend(normalized_backend, warnings)
    if training_mode in {"dpo", "orpo"} and normalized_task_type != "causal_lm":
        raise ValueError(
            f"training_mode={training_mode} requires task_type=causal_lm."
        )
    if distillation_enabled and training_mode in {"dpo", "orpo"}:
        raise ValueError(
            "distillation_enabled is incompatible with DPO/ORPO pairwise objectives."
        )
    if distillation_enabled and normalized_task_type != "causal_lm":
        raise ValueError(
            "distillation_enabled currently supports task_type=causal_lm only."
        )
    if distillation_enabled and not distillation_teacher_model:
        raise ValueError(
            "distillation_enabled=true requires distillation_teacher_model."
        )
    if distillation_hidden_state_loss not in {"mse", "cosine"}:
        warnings.append(
            f"Unknown distillation_hidden_state_loss='{distillation_hidden_state_loss}', defaulting to mse."
        )
        distillation_hidden_state_loss = "mse"
    distillation_alpha = max(0.0, min(float(distillation_alpha), 1.0))
    if resolved_backend == "trl_sft" and normalized_task_type != "causal_lm":
        warnings.append(
            (
                "trainer_backend=trl_sft supports causal_lm only; "
                f"falling back to hf_trainer for task_type={normalized_task_type}."
            )
        )
        resolved_backend = "hf_trainer"
    if training_mode in {"dpo", "orpo"}:
        resolved_backend = f"trl_{training_mode}"
    if distillation_offline:
        # Offline KD is a causal-LM objective with a custom compute_loss; route
        # it through the plain HF Trainer (not TRL-SFT) and gate on the capture
        # artifact before the GPU spins up (mirrors the repo's other
        # incident-driven pre-train gates).
        from app.services.distillation.kd_capture import verify_capture_artifact

        if distillation_enabled:
            raise ValueError(
                "training_mode=distillation (offline KD) is incompatible with "
                "distillation_enabled (live-teacher KD). Pick one."
            )
        if not distillation_capture_path:
            distillation_capture_path = str(
                Path(args.data_dir).expanduser().resolve()
                / "projects"
                / str(args.project)
                / "distillation"
                / "teacher_capture.jsonl"
            )
        capture_gate = verify_capture_artifact(distillation_capture_path)
        if not capture_gate["ok"]:
            raise ValueError(capture_gate["message"])
        if normalized_task_type != "causal_lm":
            warnings.append(
                "Offline KD supports task_type=causal_lm only; forcing causal_lm."
            )
            normalized_task_type = "causal_lm"
        resolved_backend = "hf_trainer"
    set_seed(seed)

    data_contract = _build_data_adapter_contract(normalized_task_type, chat_template)

    # Load JSONL datasets.
    raw_ds = _load_jsonl_splits(load_dataset, train_file, val_file)

    train_ds = raw_ds["train"]
    eval_ds = raw_ds.get("validation")
    if max_train_samples > 0:
        train_ds = train_ds.select(range(min(len(train_ds), max_train_samples)))
    if eval_ds is not None and max_eval_samples > 0:
        eval_ds = eval_ds.select(range(min(len(eval_ds), max_eval_samples)))

    train_text = None
    eval_text = None
    # Assistant-only loss on multi-turn chat rows (set by the causal-LM tokenize step).
    multi_turn_report: dict[str, Any] | None = None
    single_turn_rows = 0
    train_preference = None
    eval_preference = None
    if training_mode in {"dpo", "orpo"}:
        data_contract = {
            "task_type": "preference_pair",
            "required_fields": ["prompt", "chosen", "rejected"],
            "render_mode": "trl_pairwise",
        }

        def to_preference_record(row: dict[str, Any]) -> dict[str, str]:
            return _adapt_record_to_preference(row)

        train_preference = train_ds.map(to_preference_record, remove_columns=train_ds.column_names)
        train_preference = train_preference.filter(_is_valid_preference_row)
        if len(train_preference) == 0:
            raise ValueError(
                (
                    "No valid prompt/chosen/rejected rows for alignment training. "
                    "Verify preference pair fields before DPO/ORPO training."
                )
            )

        if eval_ds is not None:
            eval_preference = eval_ds.map(to_preference_record, remove_columns=eval_ds.column_names)
            eval_preference = eval_preference.filter(_is_valid_preference_row)
            if len(eval_preference) == 0:
                eval_preference = None
    else:
        # Passage-prompt rows (passage_prompts_service) carry the retrieved
        # passages as ``system_prompt``; it rides along so the chat-template
        # re-wrap can render it as the system message serving sends. Only
        # added when the file has the column (other datasets keep their shape).
        carries_system_prompt = "system_prompt" in train_ds.column_names
        # Rows with their own ``row_context.system``: a handler-built prompt renders it as a plain-text
        # lead (``_rewrap_prompt_completion_row``). Only splits that carry row_context get the column.
        carries_row_context = "row_context" in train_ds.column_names

        def _text_record_mapper(dataset: Any) -> Any:
            # Splits with chat messages get a ``chat_messages`` column on
            # every row ("" for rows that aren't multi-turn) — Arrow needs
            # one schema per split.
            carries_messages = any(
                key in dataset.column_names for key in ("messages", "conversations")
            )

            def to_text_record(row: dict[str, Any]) -> dict[str, Any]:
                mapped = _adapt_record_to_text(row, data_contract, chat_template)
                if carries_system_prompt:
                    mapped["system_prompt"] = str(row.get("system_prompt") or "")
                if carries_row_context:
                    mapped[ROW_CONTEXT_SYSTEM_COLUMN] = _row_context_system(row)
                if carries_messages:
                    mapped.setdefault(CHAT_MESSAGES_COLUMN, "")
                return mapped

            return to_text_record

        train_text = train_ds.map(_text_record_mapper(train_ds), remove_columns=train_ds.column_names)
        train_text = train_text.filter(lambda row: _is_valid_adapted_row(row, normalized_task_type))

        if len(train_text) == 0:
            raise ValueError(
                (
                    f"No valid training rows after '{normalized_task_type}' adapter normalization. "
                    "Verify required fields are present for the selected task type."
                )
            )

        if eval_ds is not None:
            eval_text = eval_ds.map(_text_record_mapper(eval_ds), remove_columns=eval_ds.column_names)
            eval_text = eval_text.filter(lambda row: _is_valid_adapted_row(row, normalized_task_type))
            if len(eval_text) == 0:
                eval_text = None

    train_modality_summary = _summarize_adapted_modalities(train_text)
    eval_modality_summary = _summarize_adapted_modalities(eval_text)
    train_modality_counts = dict(train_modality_summary.get("counts") or {})
    eval_modality_counts = dict(eval_modality_summary.get("counts") or {})
    train_modality_dominant = str(train_modality_summary.get("dominant") or "text")
    has_multimodal_rows = any(
        int(train_modality_counts.get(key) or 0) > 0
        for key in ("vision_language", "audio_text", "multimodal")
    )
    multimodal_native_beta = _coerce_bool(config.get("multimodal_native_beta"), True)
    multimodal_media_loading = _coerce_bool(config.get("multimodal_media_loading"), True)
    multimodal_require_media = _coerce_bool(config.get("multimodal_require_media"), False)
    use_multimodal_collator = bool(
        has_multimodal_rows
        and multimodal_native_beta
        and training_mode not in {"dpo", "orpo"}
        and normalized_task_type in {"causal_lm", "seq2seq"}
    )
    if has_multimodal_rows and multimodal_require_media:
        if training_mode in {"dpo", "orpo"}:
            raise ValueError(
                (
                    "multimodal_require_media=true is incompatible with training_mode "
                    f"{training_mode}; use SFT/domain_pretrain for multimodal batches."
                )
            )
        if normalized_task_type not in {"causal_lm", "seq2seq"}:
            raise ValueError(
                (
                    "multimodal_require_media=true currently supports multimodal rows "
                    "for task_type causal_lm/seq2seq only."
                )
            )
        if not multimodal_native_beta:
            raise ValueError(
                "multimodal_require_media=true requires multimodal_native_beta=true."
            )
        if not multimodal_media_loading:
            raise ValueError(
                "multimodal_require_media=true requires multimodal_media_loading=true."
            )
        if not use_multimodal_collator:
            raise ValueError(
                "multimodal_require_media=true requires multimodal collator runtime support."
            )
    if has_multimodal_rows and not multimodal_native_beta:
        warnings.append(
            "Detected multimodal rows, but multimodal_native_beta=false; using text-marker fallback path."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    processor = None
    processor_tokenizer = tokenizer
    if use_multimodal_collator:
        auto_processor_cls = getattr(hf_transformers, "AutoProcessor", None)
        if auto_processor_cls is None:
            if multimodal_require_media:
                raise ValueError(
                    (
                        "multimodal_require_media=true requires transformers AutoProcessor, "
                        "but runtime does not expose AutoProcessor."
                    )
                )
            warnings.append(
                "transformers runtime does not expose AutoProcessor; using tokenizer-only multimodal fallback."
            )
        else:
            try:
                processor = auto_processor_cls.from_pretrained(args.base_model, trust_remote_code=True)
                processor_candidate = getattr(processor, "tokenizer", None)
                if processor_candidate is not None:
                    processor_tokenizer = processor_candidate
                elif hasattr(processor, "pad_token_id"):
                    processor_tokenizer = processor
            except Exception as processor_error:  # noqa: BLE001
                if multimodal_require_media:
                    raise ValueError(
                        (
                            "multimodal_require_media=true requires loading AutoProcessor for multimodal batches. "
                            f"Details: {processor_error}"
                        )
                    ) from processor_error
                warnings.append(
                    f"AutoProcessor load failed for multimodal beta path; using tokenizer fallback. Details: {processor_error}"
                )
                processor = None
                processor_tokenizer = tokenizer
    if getattr(processor_tokenizer, "pad_token", None) is None:
        eos_token = getattr(processor_tokenizer, "eos_token", None)
        if eos_token:
            processor_tokenizer.pad_token = eos_token
        elif hasattr(processor_tokenizer, "add_special_tokens"):
            processor_tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    model_kwargs: dict[str, Any] = {"trust_remote_code": True}
    label_space: list[str] = []
    label_to_id: dict[str, int] = {}
    id_to_label: dict[int, str] = {}
    if normalized_task_type == "classification":
        label_space, label_to_id, id_to_label = _extract_label_space(train_text, eval_text)
        model_kwargs["num_labels"] = len(label_space)
        model_kwargs["label2id"] = dict(label_to_id)
        model_kwargs["id2label"] = dict(id_to_label)

    use_cuda = torch.cuda.is_available()
    runtime_environment = _collect_runtime_environment(torch, use_cuda, warnings)
    runtime_environment["cuda_context_before_load"] = _init_cuda_context_early(torch, use_cuda, warnings)
    runtime_environment["use_lora"] = {
        "enabled": bool(use_lora),
        "requested": config.get("use_lora"),
        "auto": lora_default_reason is not None,
        "reason": lora_default_reason or ("explicit setting" if config.get("use_lora") is not None else "default"),
    }
    if lora_default_reason:
        warnings.append(f"LoRA: {lora_default_reason}")
    runtime_environment["distillation_enabled"] = bool(distillation_enabled)
    runtime_environment["observability_enabled"] = bool(observability_enabled)
    runtime_environment["observability_log_steps"] = int(observability_log_steps)
    runtime_environment["observability_max_layers"] = int(observability_max_layers)
    runtime_environment["observability_probe_attention"] = bool(observability_probe_attention)
    runtime_environment["observability_probe_top_k"] = int(observability_probe_top_k)
    runtime_environment["train_modality"] = train_modality_dominant
    runtime_environment["train_modality_counts"] = train_modality_counts
    runtime_environment["eval_modality_counts"] = eval_modality_counts
    runtime_environment["multimodal_native_beta"] = bool(multimodal_native_beta)
    runtime_environment["multimodal_media_loading"] = bool(multimodal_media_loading)
    runtime_environment["multimodal_require_media"] = bool(multimodal_require_media)
    runtime_environment["multimodal_processor_loaded"] = bool(processor is not None)
    runtime_environment["multimodal_processor_class"] = (
        processor.__class__.__name__ if processor is not None else None
    )
    runtime_environment["multimodal_adapter_collator"] = bool(use_multimodal_collator)
    if distillation_enabled:
        runtime_environment["distillation_teacher_model"] = distillation_teacher_model
        runtime_environment["distillation_alpha"] = round(distillation_alpha, 4)
        runtime_environment["distillation_temperature"] = round(distillation_temperature, 4)
        runtime_environment["distillation_hidden_state_weight"] = round(
            distillation_hidden_state_weight,
            4,
        )
        runtime_environment["distillation_hidden_state_loss"] = distillation_hidden_state_loss
    if normalized_task_type == "classification":
        runtime_environment["label_space_size"] = len(label_space)
        runtime_environment["label_space_preview"] = label_space[:50]

    # Train on the prompt format eval + serving use. Held-out eval wraps
    # QA-family prompts with ``tokenizer.apply_chat_template`` (raw prompt
    # when the tokenizer has none), so the trainer re-shapes those rows the
    # same way. The hardcoded ``chat_template`` preset is only a fallback
    # when this is switched off.
    if (
        train_text is not None
        and normalized_task_type == "causal_lm"
        and _coerce_bool(config.get("use_tokenizer_chat_template"), True)
    ):
        def _rewrap(row: dict[str, Any]) -> dict[str, Any]:
            return _rewrap_prompt_completion_row(row, processor_tokenizer)

        train_text = train_text.map(_rewrap)
        if eval_text is not None:
            eval_text = eval_text.map(_rewrap)
        runtime_environment["chat_template_rewrap"] = (
            "tokenizer_chat_template"
            if _tokenizer_has_chat_template(processor_tokenizer)
            else "raw_prompt"
        )
    else:
        runtime_environment["chat_template_rewrap"] = f"preset:{chat_template}"

    # Continued pretraining (domain_pretrain): pack every document into
    # full ``max_seq_length`` blocks, loss on all tokens.
    packed_train = None
    packed_eval = None
    if (
        train_text is not None
        and training_mode == "domain_pretrain"
        and sequence_packing
        and normalized_task_type == "causal_lm"
        and not use_multimodal_collator
    ):
        from datasets import Dataset as _PackedDataset

        eos_for_packing = getattr(processor_tokenizer, "eos_token_id", None)

        def _doc_tokens(dataset: Any) -> list[list[int]]:
            return [
                list(processor_tokenizer(text, truncation=False, padding=False)["input_ids"])
                for text in dataset["text"]
                if isinstance(text, str) and text.strip()
            ]

        train_blocks = _pack_lm_blocks(_doc_tokens(train_text), max_seq_length, eos_for_packing)
        if not train_blocks:
            raise ValueError("No text to continue pretraining on after packing.")
        packed_train = _PackedDataset.from_list(train_blocks)
        if eval_text is not None:
            eval_blocks = _pack_lm_blocks(_doc_tokens(eval_text), max_seq_length, eos_for_packing)
            packed_eval = _PackedDataset.from_list(eval_blocks) if eval_blocks else None
        runtime_environment["packing"] = {
            "block_size": max_seq_length,
            "train_rows": len(train_text),
            "train_blocks": len(train_blocks),
            "train_tokens": sum(len(b["input_ids"]) for b in train_blocks),
        }

    # Configs written before ``auto_epochs`` existed carry an explicit
    # ``num_epochs`` — honour it so reruns stay reproducible.
    auto_epochs = _coerce_bool(config.get("auto_epochs"), "num_epochs" not in config)
    if train_text is not None and auto_epochs:
        from app.services.training_epoch_policy import resolve_auto_epochs

        epoch_plan = resolve_auto_epochs(
            train_rows=len(packed_train) if packed_train is not None else len(train_text),
            batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
        )
        num_epochs = float(epoch_plan["num_epochs"])
        grad_accum = int(epoch_plan["gradient_accumulation_steps"])
        runtime_environment["auto_epochs"] = epoch_plan
        warnings.append(f"Auto epochs: {epoch_plan['reason']}")
    # Long rows: the logits alone are batch × tokens × vocab (4 × 2048 ×
    # 152k ≈ 5 GB in fp32, several copies through the loss) — an unset batch
    # size becomes micro-batches of 1 with the same effective batch.
    # Passage-prompt rows carry ~5 retrieved passages; tables tokenise badly
    # and a row past max_seq_length loses its answer (26 of 323 rows on
    # 2026-10-19). Fit the window to the longest row, bounded.
    seq_fit = _fit_passage_seq_length(config, train_text, processor_tokenizer, max_seq_length) if packed_train is None else None
    if seq_fit is not None:
        runtime_environment["max_seq_length_fit"] = seq_fit
        if seq_fit["to"] != max_seq_length:
            max_seq_length = int(seq_fit["to"])
            config["max_seq_length"] = max_seq_length
            warnings.append(f"max_seq_length: {seq_fit['reason']}")
    longest_row_tokens = (
        _longest_row_tokens(train_text, processor_tokenizer, max_seq_length)
        if train_text is not None and packed_train is None else None
    )
    micro_plan = _resolve_micro_batch(
        config, batch_size=batch_size, gradient_accumulation_steps=grad_accum, sequence_tokens=longest_row_tokens,
    )
    if micro_plan is not None:
        batch_size = micro_plan["batch_size"]
        grad_accum = micro_plan["gradient_accumulation_steps"]
        runtime_environment["micro_batch"] = micro_plan
        warnings.append(f"Micro-batch: {micro_plan['reason']}")
    use_bf16 = bool(use_cuda and want_bf16 and torch.cuda.is_bf16_supported())
    use_fp16 = bool(use_cuda and not use_bf16 and want_fp16)
    # Weights that TRAIN keep fp32 master copies (the Trainer's bf16 / fp16
    # flag still autocasts the compute): a full fine-tune, or a freshly
    # initialised classification head (trained even under LoRA). Loaded in
    # bf16, updates at a fine-tuning learning rate round away — a DeBERTa
    # sentiment classifier stayed at chance (loss 0.69 → 0.65, val accuracy
    # 0.59). Only LoRA on a frozen base loads in half precision.
    fp32_master = needs_fp32_master_weights(
        use_cuda=use_cuda, half_precision=use_bf16 or use_fp16, use_lora=use_lora, task_type=normalized_task_type,
    )
    if fp32_master:
        model_kwargs["dtype"] = torch.float32
        runtime_environment["master_dtype"] = "float32"
        runtime_environment["master_dtype_reason"] = (
            "full fine-tune" if not use_lora else "classification head trains in full"
        ) + f" — {'bf16' if use_bf16 else 'fp16'} mixed precision"
    elif use_bf16:
        model_kwargs["dtype"] = torch.bfloat16
    elif use_fp16:
        model_kwargs["dtype"] = torch.float16
    elif not use_cuda:
        # transformers >= 5 loads a checkpoint in its SAVED dtype by default,
        # and most small instruct models ship as bfloat16. On a CPU without
        # native bf16 (AVX2-only x86) that is software-emulated: a training
        # step took ~230 s instead of ~5 s on CI. CPU runs train in fp32.
        model_kwargs["dtype"] = torch.float32
        runtime_environment["cpu_dtype"] = "float32"

    if want_flash_attention and use_cuda:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model_loader = AutoModelForCausalLM
    if normalized_task_type == "seq2seq":
        model_loader = AutoModelForSeq2SeqLM
    elif normalized_task_type == "classification":
        model_loader = AutoModelForSequenceClassification
    if use_multimodal_collator and multimodal_require_media:
        mixed_rows = int(train_modality_counts.get("multimodal") or 0)
        vision_rows = int(train_modality_counts.get("vision_language") or 0)
        audio_rows = int(train_modality_counts.get("audio_text") or 0)
        if mixed_rows > 0:
            raise ValueError(
                (
                    "multimodal_require_media=true does not currently support rows containing both "
                    "image and audio references in one example."
                )
            )
        if vision_rows > 0 and audio_rows > 0:
            raise ValueError(
                (
                    "multimodal_require_media=true does not support datasets containing both "
                    "vision_language and audio_text rows in one run."
                )
            )
    if use_multimodal_collator and normalized_task_type == "seq2seq":
        vision_rows = int(train_modality_counts.get("vision_language") or 0)
        audio_rows = int(train_modality_counts.get("audio_text") or 0)
        mixed_rows = int(train_modality_counts.get("multimodal") or 0)
        if mixed_rows > 0 or (vision_rows > 0 and audio_rows > 0):
            if multimodal_require_media:
                raise ValueError(
                    (
                        "multimodal_require_media=true does not support mixed modality seq2seq "
                        "datasets in the current beta runtime."
                    )
                )
            warnings.append(
                "Mixed modality dataset detected for seq2seq beta runtime; using AutoModelForSeq2SeqLM fallback."
            )
        elif vision_rows > 0:
            vision_loader = getattr(hf_transformers, "AutoModelForVision2Seq", None)
            if vision_loader is not None:
                model_loader = vision_loader
                runtime_environment["multimodal_model_loader"] = "AutoModelForVision2Seq"
        elif audio_rows > 0:
            audio_loader = getattr(hf_transformers, "AutoModelForSpeechSeq2Seq", None)
            if audio_loader is not None:
                model_loader = audio_loader
                runtime_environment["multimodal_model_loader"] = "AutoModelForSpeechSeq2Seq"
    if "multimodal_model_loader" not in runtime_environment:
        runtime_environment["multimodal_model_loader"] = getattr(model_loader, "__name__", str(model_loader))

    def _load_model_with_dtype_fallback(
        load_kwargs: dict[str, Any],
        *,
        model_name: str | None = None,
    ):
        resolved_model_name = str(model_name or args.base_model)
        try:
            loaded = model_loader.from_pretrained(resolved_model_name, **load_kwargs)
            return loaded, load_kwargs
        except TypeError as type_error:
            if "dtype" in load_kwargs and "unexpected keyword argument 'dtype'" in str(type_error):
                fallback_kwargs = dict(load_kwargs)
                fallback_kwargs["torch_dtype"] = fallback_kwargs.pop("dtype")
                warnings.append("transformers runtime rejected 'dtype'; falling back to legacy 'torch_dtype'.")
                loaded = model_loader.from_pretrained(resolved_model_name, **fallback_kwargs)
                return loaded, fallback_kwargs
            raise

    try:
        model, model_kwargs = _load_model_with_dtype_fallback(model_kwargs)
    except Exception as e:
        if model_kwargs.get("attn_implementation") == "flash_attention_2":
            warnings.append(f"flash_attention_2 unavailable; falling back. Details: {e}")
            model_kwargs.pop("attn_implementation", None)
            model, model_kwargs = _load_model_with_dtype_fallback(model_kwargs)
        else:
            raise

    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    input_embeddings = model.get_input_embeddings()
    if input_embeddings is not None and len(tokenizer) > input_embeddings.num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    if gradient_checkpointing_requested == "auto":
        from app.services.gradient_checkpointing_policy import resolve_gradient_checkpointing

        checkpoint_plan = resolve_gradient_checkpointing(
            gradient_checkpointing_requested,
            model_params=sum(p.numel() for p in model.parameters()),
            sequence_tokens=longest_row_tokens,
        )
        gradient_checkpointing = bool(checkpoint_plan["enabled"])
        runtime_environment["gradient_checkpointing"] = checkpoint_plan
        warnings.append(f"Gradient checkpointing: {checkpoint_plan['reason']}")
    else:
        runtime_environment["gradient_checkpointing"] = {
            "enabled": bool(gradient_checkpointing), "requested": gradient_checkpointing_requested,
            "auto": False, "reason": "explicit setting",
        }
    # What the model is actually running with — the config's wishes
    # (flash_attention, paged_adamw_8bit, bf16) silently fall back.
    runtime_environment["model_dtype"] = str(getattr(model, "dtype", "unknown"))
    runtime_environment["attn_implementation"] = str(
        getattr(getattr(model, "config", None), "_attn_implementation", None) or "default"
    )
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    if use_lora:
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as e:
            raise RuntimeError(
                "LoRA training requested but peft is not installed. Install peft or set use_lora=false."
            ) from e

        if target_modules == "auto":
            from app.services.lora_target_policy import resolve_lora_target_modules

            lora_target_plan = resolve_lora_target_modules(
                target_modules,
                model_params=sum(p.numel() for p in model.parameters()),
                task_type=normalized_task_type,
                linear_module_names=[
                    name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
                ],
            )
            target_modules = lora_target_plan["target_modules"]
            runtime_environment["lora_target_modules"] = lora_target_plan
            warnings.append(f"LoRA target modules: {lora_target_plan['reason']}")
        if target_modules == "all-linear":
            pass  # PEFT resolves every linear layer (continued-pretraining default)
        elif not isinstance(target_modules, list) or not target_modules:
            raise ValueError("target_modules must be a non-empty list (or \"all-linear\") when use_lora=true")
        peft_task_key = {
            "causal_lm": "CAUSAL_LM",
            "seq2seq": "SEQ_2_SEQ_LM",
            "classification": "SEQ_CLS",
        }.get(normalized_task_type, "CAUSAL_LM")
        peft_task_type = getattr(TaskType, peft_task_key, TaskType.CAUSAL_LM)
        if not hasattr(TaskType, peft_task_key):
            warnings.append(
                f"peft TaskType.{peft_task_key} unavailable, falling back to TaskType.CAUSAL_LM."
            )
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=peft_task_type,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
            ),
        )

    teacher_model = None
    if distillation_enabled:
        teacher_model_kwargs = dict(model_kwargs)
        if distillation_hidden_state_weight > 0:
            teacher_model_kwargs["output_hidden_states"] = True
        try:
            teacher_model, teacher_model_kwargs = _load_model_with_dtype_fallback(
                teacher_model_kwargs,
                model_name=distillation_teacher_model,
            )
        except Exception as teacher_error:
            if teacher_model_kwargs.get("attn_implementation") == "flash_attention_2":
                warnings.append(
                    (
                        "Teacher model does not support flash_attention_2; falling back. "
                        f"Details: {teacher_error}"
                    )
                )
                teacher_model_kwargs.pop("attn_implementation", None)
                teacher_model, teacher_model_kwargs = _load_model_with_dtype_fallback(
                    teacher_model_kwargs,
                    model_name=distillation_teacher_model,
                )
            else:
                raise
        if teacher_model.config.pad_token_id is None:
            teacher_model.config.pad_token_id = tokenizer.pad_token_id
        teacher_embeddings = teacher_model.get_input_embeddings()
        if teacher_embeddings is not None and len(tokenizer) > teacher_embeddings.num_embeddings:
            warnings.append(
                (
                    "Student tokenizer vocab exceeds teacher vocab size; "
                    "distillation may fail on out-of-range token ids."
                )
            )
        teacher_model.eval()
        for parameter in teacher_model.parameters():
            parameter.requires_grad_(False)

    has_eval_records = (
        (eval_preference is not None and len(eval_preference) > 0)
        if training_mode in {"dpo", "orpo"}
        else (eval_text is not None and len(eval_text) > 0)
    )

    if optimizer == "paged_adamw_8bit":
        try:
            import bitsandbytes  # noqa: F401
            runtime_environment["bitsandbytes"] = True
        except ImportError:
            runtime_environment["bitsandbytes"] = False
            warnings.append("bitsandbytes not installed; using adamw_torch instead of paged_adamw_8bit.")
            optimizer = "adamw_torch"
    runtime_environment["optimizer_effective"] = optimizer

    args_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": num_epochs,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "lr_scheduler_type": lr_scheduler,
        "logging_steps": max(1, min(save_steps, 20)),
        "save_strategy": "steps",
        "save_steps": max(1, save_steps),
        "save_total_limit": 3,
        "optim": optimizer,
        "gradient_checkpointing": gradient_checkpointing,
        "report_to": [],
        "seed": seed,
        "data_seed": seed,
        "dataloader_num_workers": 0,
        "remove_unused_columns": bool(
            resolved_backend == "hf_trainer"
            and not use_multimodal_collator
            and not distillation_offline
        ),
        "fp16": use_fp16,
        "bf16": use_bf16,
    }
    if has_eval_records:
        args_kwargs["evaluation_strategy"] = "steps"
        args_kwargs["eval_steps"] = max(1, eval_steps)
        args_kwargs["load_best_model_at_end"] = True
        if normalized_task_type == "classification":
            args_kwargs["metric_for_best_model"] = "eval_accuracy"
            args_kwargs["greater_is_better"] = True
        else:
            args_kwargs["metric_for_best_model"] = "eval_loss"
            args_kwargs["greater_is_better"] = False
        args_kwargs["per_device_eval_batch_size"] = batch_size
    else:
        args_kwargs["evaluation_strategy"] = "no"
    # Phase 7l: an explicit optimizer-step cap (``max_steps``, e.g. the quick CPU preset's 60) decides the
    # run's length over the epochs; unset / <= 0 leaves the epochs in charge, as before.
    step_cap = resolve_max_steps(config)
    if step_cap is not None:
        args_kwargs["max_steps"] = step_cap
        runtime_environment["max_steps"] = step_cap

    safe_args_kwargs, dropped_arg_keys = _coerce_training_arguments_kwargs(args_kwargs, TrainingArguments)
    if dropped_arg_keys:
        warnings.append(
            "Ignoring unsupported TrainingArguments keys "
            f"for transformers {hf_transformers.__version__}: {', '.join(dropped_arg_keys)}."
        )
    training_args = TrainingArguments(**safe_args_kwargs)

    class StreamingMetricCallback(TrainerCallback):
        """Emit parseable metrics/events to stdout for worker-side streaming."""

        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001, ANN201
            if not isinstance(logs, dict):
                return
            train_loss = _safe_float(logs.get("loss"))
            eval_loss = _safe_float(logs.get("eval_loss"))
            learning_rate = _safe_float(logs.get("learning_rate"))
            epoch = _safe_float(logs.get("epoch"))
            if epoch is None:
                epoch = _safe_float(getattr(state, "epoch", None))
            step = getattr(state, "global_step", None)
            if not isinstance(step, int):
                step = logs.get("step") if isinstance(logs.get("step"), int) else None

            if (
                train_loss is None
                and eval_loss is None
                and learning_rate is None
                and epoch is None
            ):
                return

            metric: dict[str, Any] = {}
            if step is not None:
                metric["step"] = int(step)
            if epoch is not None:
                metric["epoch"] = round(epoch, 4)
            if train_loss is not None:
                metric["train_loss"] = train_loss
            if eval_loss is not None:
                metric["eval_loss"] = eval_loss
            if learning_rate is not None:
                metric["learning_rate"] = learning_rate
            if metric:
                print(f"{TRAINING_METRIC_PREFIX}{json.dumps(metric, ensure_ascii=False)}", flush=True)

        def on_train_begin(self, args, state, control, **kwargs):  # noqa: ANN001, ANN201
            # ``eval_steps_auto`` (the user set neither eval_steps nor save_steps): check about 10 times over
            # the run the trainer actually plans, not every stored 100 steps (2 checks on a 216-step run).
            # HF reads the cadence from ``state`` (``compute_steps`` ran before this callback).
            if auto_eval_cadence_on and has_eval_records:
                cadence = auto_eval_cadence(
                    total_steps=getattr(state, "max_steps", 0) or 0,
                    eval_steps=getattr(state, "eval_steps", None) or eval_steps,
                    save_steps=getattr(state, "save_steps", None) or save_steps,
                )
                if cadence is not None and hasattr(state, "eval_steps") and hasattr(state, "save_steps"):
                    state.eval_steps = cadence["eval_steps"]
                    state.save_steps = cadence["save_steps"]
                    runtime_environment["eval_cadence"] = {**cadence, "source": "eval_steps_auto"}
                    print(
                        f"Auto eval cadence: validation + checkpoint every {cadence['eval_steps']} steps "
                        f"(about {AUTO_EVAL_CHECKS} checks over {cadence['total_steps']} steps).",
                        flush=True,
                    )
            # The plan the trainer actually runs: ``auto_epochs`` (and a step cap) can differ from the
            # form's ``num_epochs``, so the Train page's "epoch N / total" reads its total from here.
            plan = _epoch_plan_event(args, state)
            if plan:
                _emit_runtime_event("epoch_plan", plan)

        def on_epoch_end(self, args, state, control, **kwargs):  # noqa: ANN001, ANN201
            epoch = _safe_float(getattr(state, "epoch", None))
            if epoch is None:
                return
            _emit_runtime_event("epoch_end", {"epoch": max(1, int(round(epoch)))})

    class ObservabilityCallback(TrainerCallback):
        """Emit structured observability events for gradient/attention diagnostics."""

        def __init__(
            self,
            *,
            enabled: bool,
            log_steps: int,
            max_layers: int,
            probe_attention: bool,
            probe_top_k: int,
            probe_prompt: str,
        ) -> None:
            self.enabled = bool(enabled)
            self.log_steps = max(1, int(log_steps))
            self.max_layers = max(1, int(max_layers))
            self.probe_attention = bool(probe_attention)
            self.probe_top_k = max(1, int(probe_top_k))
            self.probe_prompt = str(probe_prompt or "").strip() or "Summarize domain policy facts accurately."
            self._last_emitted_step = -1
            self._last_attention_error: str | None = None

        def _layer_bucket(self, name: str) -> str:
            token = str(name or "")
            markers = ["layers.", "layer.", "h.", "block.", "encoder.layer.", "decoder.layer."]
            for marker in markers:
                idx = token.find(marker)
                if idx < 0:
                    continue
                suffix = token[idx:]
                parts = suffix.split(".")
                if len(parts) >= 2 and parts[1].isdigit():
                    return f"{parts[0]}.{parts[1]}"
                return parts[0]
            parts = token.split(".")
            if len(parts) >= 2:
                return f"{parts[0]}.{parts[1]}"
            return token or "model"

        def _collect_layer_gradients(self, model_ref) -> list[dict[str, Any]]:  # noqa: ANN001
            buckets: dict[str, dict[str, float]] = {}
            for name, parameter in model_ref.named_parameters():
                grad = getattr(parameter, "grad", None)
                if grad is None:
                    continue
                try:
                    grad_norm = float(grad.detach().float().norm().item())
                    weight_norm = float(parameter.detach().float().norm().item())
                except Exception:
                    continue
                layer = self._layer_bucket(name)
                bucket = buckets.get(layer)
                if bucket is None:
                    bucket = {
                        "grad_norm_sum": 0.0,
                        "weight_norm_sum": 0.0,
                        "update_ratio_sum": 0.0,
                        "count": 0.0,
                    }
                    buckets[layer] = bucket
                update_ratio = grad_norm / max(weight_norm, 1e-8)
                bucket["grad_norm_sum"] += grad_norm
                bucket["weight_norm_sum"] += weight_norm
                bucket["update_ratio_sum"] += update_ratio
                bucket["count"] += 1.0

            rows: list[dict[str, Any]] = []
            for layer, aggregate in buckets.items():
                count = max(1.0, float(aggregate.get("count", 1.0)))
                rows.append(
                    {
                        "layer": layer,
                        "grad_norm": float(aggregate.get("grad_norm_sum", 0.0)) / count,
                        "weight_norm": float(aggregate.get("weight_norm_sum", 0.0)) / count,
                        "update_ratio": float(aggregate.get("update_ratio_sum", 0.0)) / count,
                    }
                )
            rows.sort(key=lambda item: float(item.get("grad_norm", 0.0)), reverse=True)
            return rows[: self.max_layers]

        def _collect_attention_focus(self, model_ref) -> list[dict[str, Any]]:  # noqa: ANN001
            if not self.probe_attention:
                return []
            prompt = self.probe_prompt
            if not prompt:
                return []
            try:
                encoded = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=min(256, max_seq_length),
                )
                model_device = next(model_ref.parameters()).device
                encoded = {key: value.to(model_device) for key, value in encoded.items()}
                model_ref.eval()
                with torch.no_grad():
                    outputs = model_ref(**encoded, output_attentions=True)
                attentions = getattr(outputs, "attentions", None)
                if not isinstance(attentions, tuple) and not isinstance(attentions, list):
                    return []
                if len(attentions) == 0:
                    return []
                last = attentions[-1]
                if last is None or getattr(last, "ndim", 0) < 4:
                    return []
                scores = last[0].float().mean(dim=0)  # [seq, seq]
                if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
                    return []
                focus_weights = scores[-1]
                top_k = min(int(self.probe_top_k), int(focus_weights.shape[0]))
                if top_k <= 0:
                    return []
                values, indices = torch.topk(focus_weights, k=top_k)
                input_ids = encoded.get("input_ids")
                if input_ids is None:
                    return []
                ids_row = input_ids[0]
                rows: list[dict[str, Any]] = []
                for idx, val in zip(indices.tolist(), values.tolist()):
                    token_text = ""
                    if isinstance(idx, int) and 0 <= idx < int(ids_row.shape[0]):
                        token_id = int(ids_row[idx].item())
                        token_text = tokenizer.decode([token_id], skip_special_tokens=False).strip()
                    rows.append(
                        {
                            "token": token_text or f"token_{idx}",
                            "weight": float(val),
                            "source": "probe_prompt",
                        }
                    )
                self._last_attention_error = None
                return rows
            except Exception as attention_error:  # noqa: BLE001
                self._last_attention_error = str(attention_error)
                return []

        def on_log(self, args, state, control, logs=None, model=None, **kwargs):  # noqa: ANN001, ANN201
            _ = args, control, kwargs
            if not self.enabled:
                return
            if model is None:
                return
            step = getattr(state, "global_step", None)
            if not isinstance(step, int):
                if isinstance(logs, dict) and isinstance(logs.get("step"), int):
                    step = int(logs["step"])
            if not isinstance(step, int) or step <= 0:
                return
            if step == self._last_emitted_step:
                return
            if step % self.log_steps != 0:
                return
            layer_gradients = self._collect_layer_gradients(model)
            if not layer_gradients:
                return
            attention_focus = self._collect_attention_focus(model)
            max_grad = max(float(item.get("grad_norm", 0.0)) for item in layer_gradients)
            notes = []
            if self._last_attention_error:
                notes.append(f"attention_probe_error: {self._last_attention_error}")
            _emit_runtime_event(
                "observability",
                {
                    "step": step,
                    "epoch": _safe_float(getattr(state, "epoch", None)),
                    "split": "train",
                    "layer_gradients": layer_gradients,
                    "attention_focus": attention_focus,
                    "gradient_anomaly": bool(max_grad >= 5.0),
                    "hallucination_signal": any(
                        "<unk>" in str(item.get("token", "")).lower() for item in attention_focus
                    ),
                    "notes": "; ".join(notes) if notes else "",
                },
            )
            self._last_emitted_step = step

    alignment_native_objective = False
    if training_mode in {"dpo", "orpo"}:
        try:
            import trl
        except ImportError as e:
            raise RuntimeError(
                (
                    f"training_mode={training_mode} requires TRL pairwise trainers. "
                    "Install trl in the training runtime environment."
                )
            ) from e

        trainer_name = "DPOTrainer" if training_mode == "dpo" else "ORPOTrainer"
        config_name = "DPOConfig" if training_mode == "dpo" else "ORPOConfig"
        pairwise_trainer_cls, pairwise_config_cls = _resolve_pairwise_trainer(trl, training_mode)
        if pairwise_trainer_cls is None:
            raise RuntimeError(
                f"Installed trl does not provide {trainer_name}; upgrade trl to use {training_mode}."
            )

        runtime_environment["trl_version"] = str(getattr(trl, "__version__", "unknown"))
        runtime_environment["alignment_trainer"] = trainer_name

        alignment_beta = _coerce_float(config.get("alignment_beta"), 0.1, minimum=1e-6)
        alignment_max_length = _coerce_int(config.get("alignment_max_length"), max_seq_length, minimum=128)
        alignment_max_prompt_length = _coerce_int(
            config.get("alignment_max_prompt_length"),
            max(64, min(max_seq_length, max_seq_length // 2)),
            minimum=32,
        )
        if alignment_max_prompt_length >= alignment_max_length:
            alignment_max_prompt_length = max(32, alignment_max_length - 16)

        pairwise_args = training_args
        if pairwise_config_cls is not None:
            pairwise_args_kwargs = dict(safe_args_kwargs)
            pairwise_args_kwargs["beta"] = alignment_beta
            pairwise_args_kwargs["max_length"] = alignment_max_length
            pairwise_args_kwargs["max_prompt_length"] = alignment_max_prompt_length
            safe_pairwise_args_kwargs, dropped_pairwise_arg_keys = _coerce_constructor_kwargs(
                pairwise_args_kwargs,
                pairwise_config_cls,
                alias_pairs=[
                    ("evaluation_strategy", "eval_strategy"),
                    ("eval_strategy", "evaluation_strategy"),
                ],
            )
            if dropped_pairwise_arg_keys:
                warnings.append(
                    (
                        f"Ignoring unsupported {config_name} keys for trl "
                        f"{runtime_environment['trl_version']}: {', '.join(dropped_pairwise_arg_keys)}."
                    )
                )
            pairwise_args = pairwise_config_cls(**safe_pairwise_args_kwargs)
        else:
            warnings.append(
                f"trl does not expose {config_name}; falling back to TrainingArguments for {trainer_name}."
            )

        pairwise_kwargs: dict[str, Any] = {
            "model": model,
            "args": pairwise_args,
            "train_dataset": train_preference,
            "eval_dataset": eval_preference if has_eval_records else None,
            "tokenizer": tokenizer,
            "max_length": alignment_max_length,
            "max_prompt_length": alignment_max_prompt_length,
        }
        if pairwise_config_cls is None:
            pairwise_kwargs["beta"] = alignment_beta
        if training_mode == "dpo":
            ref_model, _ = _load_model_with_dtype_fallback(dict(model_kwargs))
            if getattr(ref_model, "config", None) is not None and ref_model.config.pad_token_id is None:
                ref_model.config.pad_token_id = tokenizer.pad_token_id
            ref_model.eval()
            for param in ref_model.parameters():
                param.requires_grad_(False)
            pairwise_kwargs["ref_model"] = ref_model

        safe_pairwise_kwargs, dropped_pairwise_keys = _coerce_trainer_kwargs(
            pairwise_kwargs,
            pairwise_trainer_cls,
        )
        if dropped_pairwise_keys:
            warnings.append(
                "Ignoring unsupported pairwise trainer keys "
                f"for {trainer_name}: {', '.join(dropped_pairwise_keys)}."
            )

        trainer = pairwise_trainer_cls(**safe_pairwise_kwargs)
        alignment_native_objective = True
    elif resolved_backend == "trl_sft":
        from trl import SFTTrainer

        sft_kwargs: dict[str, Any] = {
            "model": model,
            "args": training_args,
            "train_dataset": train_text,
            "eval_dataset": eval_text if has_eval_records else None,
            "dataset_text_field": "text",
            "packing": sequence_packing,
            "max_seq_length": max_seq_length,
        }
        if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters:
            sft_kwargs["processing_class"] = tokenizer
        else:
            sft_kwargs["tokenizer"] = tokenizer
        safe_sft_kwargs, dropped_sft_keys = _coerce_trainer_kwargs(sft_kwargs, SFTTrainer)
        if dropped_sft_keys:
            warnings.append(
                "Ignoring unsupported SFTTrainer keys "
                f"for trl backend: {', '.join(dropped_sft_keys)}."
            )
        trainer = SFTTrainer(**safe_sft_kwargs)
    else:
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": training_args,
            "tokenizer": tokenizer,
        }
        trainer_cls: type = Trainer

        if distillation_enabled:
            if teacher_model is None:
                raise RuntimeError("Distillation is enabled but teacher model failed to load.")

            class DistillationTrainer(Trainer):
                def __init__(
                    self,
                    *args,
                    teacher_model_ref,
                    distill_alpha: float,
                    distill_temperature: float,
                    hidden_state_weight: float,
                    hidden_state_loss_type: str,
                    **kwargs,
                ):
                    super().__init__(*args, **kwargs)
                    self.teacher_model = teacher_model_ref
                    self.teacher_model.eval()
                    for parameter in self.teacher_model.parameters():
                        parameter.requires_grad_(False)
                    self.distill_alpha = max(0.0, min(float(distill_alpha), 1.0))
                    self.distill_temperature = max(0.1, float(distill_temperature))
                    self.hidden_state_weight = max(0.0, float(hidden_state_weight))
                    self.hidden_state_loss_type = hidden_state_loss_type
                    self._last_distill_log_step = -1

                def _ensure_teacher_device(self, target_device):  # noqa: ANN001
                    teacher_device = next(self.teacher_model.parameters()).device
                    if teacher_device != target_device:
                        self.teacher_model.to(target_device)

                def compute_loss(
                    self,
                    model,  # noqa: ANN001
                    inputs,  # noqa: ANN001
                    return_outputs: bool = False,
                    num_items_in_batch=None,  # noqa: ANN001
                ):
                    import torch.nn.functional as F

                    outputs = model(**inputs)
                    student_loss = outputs.get("loss")
                    if student_loss is None:
                        if return_outputs:
                            return outputs.loss, outputs
                        return outputs.loss

                    teacher_inputs = {}
                    for key in ("input_ids", "attention_mask", "position_ids"):
                        value = inputs.get(key)
                        if value is not None:
                            teacher_inputs[key] = value

                    self._ensure_teacher_device(outputs.logits.device)
                    with torch.no_grad():
                        teacher_outputs = self.teacher_model(
                            **teacher_inputs,
                            output_hidden_states=self.hidden_state_weight > 0.0,
                        )

                    student_logits = outputs.logits.float()
                    teacher_logits = teacher_outputs.logits.float()
                    seq_len = min(int(student_logits.shape[1]), int(teacher_logits.shape[1]))
                    vocab_size = min(int(student_logits.shape[-1]), int(teacher_logits.shape[-1]))
                    student_logits = student_logits[:, :seq_len, :vocab_size]
                    teacher_logits = teacher_logits[:, :seq_len, :vocab_size]

                    labels = inputs.get("labels")
                    if labels is not None and hasattr(labels, "shape") and len(labels.shape) == 2:
                        mask = (labels[:, :seq_len] != -100).unsqueeze(-1)
                        mask_f = mask.to(student_logits.dtype)
                        valid_count = float(mask_f.sum().item())
                        if valid_count > 0:
                            student_logits = student_logits * mask_f
                            teacher_logits = teacher_logits * mask_f

                    log_probs = F.log_softmax(
                        student_logits / self.distill_temperature,
                        dim=-1,
                    )
                    probs = F.softmax(
                        teacher_logits / self.distill_temperature,
                        dim=-1,
                    )
                    kd_loss = (
                        F.kl_div(log_probs, probs, reduction="batchmean")
                        * (self.distill_temperature ** 2)
                    )

                    total_loss = (
                        (self.distill_alpha * student_loss)
                        + ((1.0 - self.distill_alpha) * kd_loss)
                    )
                    hidden_loss_value = None
                    if self.hidden_state_weight > 0.0:
                        student_states = getattr(outputs, "hidden_states", None)
                        teacher_states = getattr(teacher_outputs, "hidden_states", None)
                        if student_states and teacher_states:
                            student_last = student_states[-1].float()
                            teacher_last = teacher_states[-1].float()
                            hs_seq = min(int(student_last.shape[1]), int(teacher_last.shape[1]))
                            hs_dim = min(int(student_last.shape[2]), int(teacher_last.shape[2]))
                            student_last = student_last[:, :hs_seq, :hs_dim]
                            teacher_last = teacher_last[:, :hs_seq, :hs_dim]
                            if self.hidden_state_loss_type == "cosine":
                                s_flat = student_last.reshape(-1, hs_dim)
                                t_flat = teacher_last.reshape(-1, hs_dim)
                                hidden_loss = 1.0 - F.cosine_similarity(s_flat, t_flat, dim=-1).mean()
                            else:
                                hidden_loss = F.mse_loss(student_last, teacher_last)
                            hidden_loss_value = hidden_loss
                            total_loss = total_loss + (self.hidden_state_weight * hidden_loss)

                    step = int(getattr(self.state, "global_step", 0) or 0)
                    if step != self._last_distill_log_step and step % 10 == 0:
                        metrics = {
                            "distill_total_loss": float(total_loss.detach().cpu()),
                            "distill_kd_loss": float(kd_loss.detach().cpu()),
                            "distill_ce_loss": float(student_loss.detach().cpu()),
                            "distill_alpha": self.distill_alpha,
                            "distill_temperature": self.distill_temperature,
                        }
                        if hidden_loss_value is not None:
                            metrics["distill_hidden_loss"] = float(hidden_loss_value.detach().cpu())
                        self.log(metrics)
                        self._last_distill_log_step = step

                    if return_outputs:
                        outputs.loss = total_loss
                        return total_loss, outputs
                    return total_loss

            trainer_cls = DistillationTrainer
            trainer_kwargs["teacher_model_ref"] = teacher_model
            trainer_kwargs["distill_alpha"] = distillation_alpha
            trainer_kwargs["distill_temperature"] = distillation_temperature
            trainer_kwargs["hidden_state_weight"] = distillation_hidden_state_weight
            trainer_kwargs["hidden_state_loss_type"] = distillation_hidden_state_loss

        elif distillation_offline:
            from app.services.distillation.kd_trainer import make_offline_kd_trainer

            trainer_cls = make_offline_kd_trainer(Trainer)
            trainer_kwargs["kd_alpha"] = distillation_alpha
            trainer_kwargs["kd_temperature"] = distillation_temperature

        if use_multimodal_collator and normalized_task_type in {"causal_lm", "seq2seq"}:
            media_roots = [
                train_file.parent,
                train_file.parent.parent,
                Path(args.data_dir).expanduser().resolve(),
            ]
            collator_stats: dict[str, int] = {
                "total_batches": 0,
                "text_only_batches": 0,
                "vision_batches": 0,
                "audio_batches": 0,
                "mixed_batches": 0,
                "media_fallback_batches": 0,
            }
            model_forward_params = set(inspect.signature(model.forward).parameters)
            accepts_pixel_values = "pixel_values" in model_forward_params
            accepts_input_features = "input_features" in model_forward_params
            accepts_input_values = "input_values" in model_forward_params
            runtime_environment["multimodal_model_forward_keys"] = sorted(
                [
                    key
                    for key in ("pixel_values", "input_features", "input_values")
                    if key in model_forward_params
                ]
            )
            if multimodal_require_media:
                vision_rows = int(train_modality_counts.get("vision_language") or 0)
                audio_rows = int(train_modality_counts.get("audio_text") or 0)
                if vision_rows > 0 and not accepts_pixel_values:
                    raise ValueError(
                        (
                            "multimodal_require_media=true requires model.forward to accept "
                            "'pixel_values' for vision_language rows."
                        )
                    )
                if audio_rows > 0 and not (accepts_input_features or accepts_input_values):
                    raise ValueError(
                        (
                            "multimodal_require_media=true requires model.forward to accept "
                            "'input_features' or 'input_values' for audio_text rows."
                        )
                    )

            class AdapterAwareMultimodalCollator:
                def __init__(self) -> None:
                    self._warned_image_error = False
                    self._warned_audio_error = False
                    self._warned_mixed_batch = False

                def _warn_or_fail(self, message: str, *, warned_attr: str | None = None) -> None:
                    if multimodal_require_media:
                        raise ValueError(message)
                    if warned_attr:
                        if bool(getattr(self, warned_attr, False)):
                            return
                        setattr(self, warned_attr, True)
                    warnings.append(message)

                def _encode_text_batch(
                    self,
                    texts: list[str],
                    targets: list[str],
                ) -> dict[str, Any]:
                    if normalized_task_type == "seq2seq":
                        try:
                            return processor_tokenizer(
                                texts,
                                text_target=targets,
                                truncation=True,
                                max_length=max_seq_length,
                                max_target_length=max_seq_length,
                                padding=True,
                                return_tensors="pt",
                            )
                        except TypeError:
                            model_inputs = processor_tokenizer(
                                texts,
                                truncation=True,
                                max_length=max_seq_length,
                                padding=True,
                                return_tensors="pt",
                            )
                            if hasattr(processor_tokenizer, "as_target_tokenizer"):
                                with processor_tokenizer.as_target_tokenizer():
                                    labels = processor_tokenizer(
                                        targets,
                                        truncation=True,
                                        max_length=max_seq_length,
                                        padding=True,
                                        return_tensors="pt",
                                    )
                            else:
                                labels = processor_tokenizer(
                                    targets,
                                    truncation=True,
                                    max_length=max_seq_length,
                                    padding=True,
                                    return_tensors="pt",
                                )
                            model_inputs["labels"] = labels["input_ids"]
                            return model_inputs

                    encoded = processor_tokenizer(
                        texts,
                        truncation=True,
                        max_length=max_seq_length,
                        padding=True,
                        return_tensors="pt",
                    )
                    labels = encoded["input_ids"].clone()
                    pad_id = getattr(processor_tokenizer, "pad_token_id", None)
                    if isinstance(pad_id, int):
                        labels[labels == pad_id] = -100
                    encoded["labels"] = labels
                    return encoded

                def _load_images(self, rows: list[dict[str, Any]]) -> list[Any] | None:
                    if processor is None:
                        if multimodal_require_media:
                            raise ValueError(
                                "multimodal_require_media=true requires AutoProcessor for vision batches."
                            )
                        return None
                    if not accepts_pixel_values:
                        if multimodal_require_media:
                            raise ValueError(
                                "multimodal_require_media=true requires model.forward to accept 'pixel_values' for vision batches."
                            )
                        return None
                    if not multimodal_media_loading:
                        if multimodal_require_media:
                            raise ValueError(
                                "multimodal_require_media=true requires multimodal_media_loading=true for vision batches."
                            )
                        return None
                    images: list[Any] = []
                    for row in rows:
                        token = str(row.get("image_path") or "").strip()
                        media_path = _resolve_media_path(token, search_roots=media_roots)
                        if media_path is None:
                            if multimodal_require_media:
                                raise ValueError(
                                    (
                                        "multimodal_require_media=true but image asset is unresolved: "
                                        f"'{token or '<empty>'}'."
                                    )
                                )
                            return None
                        try:
                            from PIL import Image
                        except Exception:
                            self._warn_or_fail(
                                "Pillow missing; vision media loading disabled for multimodal batches.",
                                warned_attr="_warned_image_error",
                            )
                            return None
                        try:
                            with Image.open(str(media_path)) as img:
                                images.append(img.convert("RGB"))
                        except Exception as image_error:  # noqa: BLE001
                            self._warn_or_fail(
                                (
                                    "Image media loading failed; using text-only fallback. "
                                    f"Details: {image_error}"
                                ),
                                warned_attr="_warned_image_error",
                            )
                            return None
                    return images if images else None

                def _load_audios(self, rows: list[dict[str, Any]]) -> tuple[list[Any], int] | tuple[None, None]:
                    if processor is None:
                        if multimodal_require_media:
                            raise ValueError(
                                "multimodal_require_media=true requires AutoProcessor for audio batches."
                            )
                        return None, None
                    if not multimodal_media_loading:
                        if multimodal_require_media:
                            raise ValueError(
                                "multimodal_require_media=true requires multimodal_media_loading=true for audio batches."
                            )
                        return None, None
                    if not accepts_input_features and not accepts_input_values:
                        if multimodal_require_media:
                            raise ValueError(
                                (
                                    "multimodal_require_media=true requires model.forward to accept "
                                    "'input_features' or 'input_values' for audio batches."
                                )
                            )
                        return None, None
                    audios: list[Any] = []
                    sample_rate: int | None = None
                    for row in rows:
                        token = str(row.get("audio_path") or "").strip()
                        media_path = _resolve_media_path(token, search_roots=media_roots)
                        if media_path is None:
                            if multimodal_require_media:
                                raise ValueError(
                                    (
                                        "multimodal_require_media=true but audio asset is unresolved: "
                                        f"'{token or '<empty>'}'."
                                    )
                                )
                            return None, None
                        waveform = None
                        current_sr = None
                        try:
                            import soundfile as sf

                            waveform, current_sr = sf.read(str(media_path), dtype="float32")
                            if getattr(waveform, "ndim", 1) > 1:
                                waveform = waveform.mean(axis=1)
                        except Exception:
                            try:
                                import torchaudio

                                tensor, current_sr = torchaudio.load(str(media_path))
                                if int(getattr(tensor, "ndim", 1)) > 1:
                                    tensor = tensor.mean(dim=0)
                                waveform = tensor.detach().cpu().numpy()
                            except Exception as audio_error:  # noqa: BLE001
                                self._warn_or_fail(
                                    (
                                        "Audio media loading failed; using text-only fallback. "
                                        f"Details: {audio_error}"
                                    ),
                                    warned_attr="_warned_audio_error",
                                )
                                return None, None
                        if waveform is None or current_sr is None:
                            if multimodal_require_media:
                                raise ValueError(
                                    "multimodal_require_media=true but audio decoder returned empty waveform/sample rate."
                                )
                            return None, None
                        sr_int = int(current_sr)
                        if sample_rate is None:
                            sample_rate = sr_int
                        if sr_int != sample_rate:
                            self._warn_or_fail(
                                "Audio samples use mixed sampling rates; using text-only fallback for multimodal batches.",
                                warned_attr="_warned_audio_error",
                            )
                            return None, None
                        audios.append(waveform)
                    return (audios, int(sample_rate)) if audios and sample_rate is not None else (None, None)

                def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
                    rows = [dict(item) for item in list(features or [])]
                    collator_stats["total_batches"] += 1
                    texts: list[str] = []
                    targets: list[str] = []
                    has_image = False
                    has_audio = False
                    for row in rows:
                        text = str(row.get("text") or row.get("source_text") or "").strip()
                        target = str(row.get("target_text") or "").strip()
                        texts.append(text)
                        targets.append(target)
                        has_image = has_image or bool(str(row.get("image_path") or "").strip())
                        has_audio = has_audio or bool(str(row.get("audio_path") or "").strip())

                    if has_image and has_audio:
                        collator_stats["mixed_batches"] += 1
                        self._warn_or_fail(
                            "Mixed image+audio batch detected; using text-marker fallback for this batch.",
                            warned_attr="_warned_mixed_batch",
                        )
                    elif has_image:
                        collator_stats["vision_batches"] += 1
                    elif has_audio:
                        collator_stats["audio_batches"] += 1
                    else:
                        collator_stats["text_only_batches"] += 1

                    batch = self._encode_text_batch(texts, targets)
                    if processor is None:
                        if multimodal_require_media and (has_image or has_audio):
                            raise ValueError(
                                (
                                    "multimodal_require_media=true but processor is unavailable for "
                                    "media rows in current batch."
                                )
                            )
                        return batch

                    if has_image and not has_audio:
                        loaded_images = self._load_images(rows)
                        if loaded_images:
                            try:
                                media_batch = processor(images=loaded_images, return_tensors="pt")
                            except Exception as media_error:  # noqa: BLE001
                                if multimodal_require_media:
                                    raise ValueError(
                                        (
                                            "multimodal_require_media=true failed while building image processor "
                                            f"batch. Details: {media_error}"
                                        )
                                    ) from media_error
                                collator_stats["media_fallback_batches"] += 1
                                return batch
                            pixel_values = media_batch.get("pixel_values")
                            if pixel_values is not None and accepts_pixel_values:
                                batch["pixel_values"] = pixel_values
                            else:
                                if multimodal_require_media:
                                    raise ValueError(
                                        (
                                            "multimodal_require_media=true requires processor output "
                                            "to include pixel_values for image rows."
                                        )
                                    )
                                collator_stats["media_fallback_batches"] += 1
                        else:
                            if multimodal_require_media:
                                raise ValueError(
                                    "multimodal_require_media=true could not load images for current batch."
                                )
                            collator_stats["media_fallback_batches"] += 1
                    elif has_audio and not has_image:
                        loaded_audios, sampling_rate = self._load_audios(rows)
                        if loaded_audios and sampling_rate:
                            media_batch = None
                            for audio_key in ("audios", "audio", "raw_speech", "speech"):
                                try:
                                    media_batch = processor(
                                        **{audio_key: loaded_audios},
                                        sampling_rate=int(sampling_rate),
                                        return_tensors="pt",
                                        padding=True,
                                    )
                                    break
                                except TypeError:
                                    media_batch = None
                                    continue
                            if isinstance(media_batch, dict):
                                if accepts_input_features and media_batch.get("input_features") is not None:
                                    batch["input_features"] = media_batch["input_features"]
                                elif accepts_input_values and media_batch.get("input_values") is not None:
                                    batch["input_values"] = media_batch["input_values"]
                                else:
                                    if multimodal_require_media:
                                        raise ValueError(
                                            (
                                                "multimodal_require_media=true requires processor output "
                                                "to include input_features/input_values for audio rows."
                                            )
                                        )
                                    collator_stats["media_fallback_batches"] += 1
                            else:
                                if multimodal_require_media:
                                    raise ValueError(
                                        (
                                            "multimodal_require_media=true failed to build audio processor batch "
                                            "for current rows."
                                        )
                                    )
                                collator_stats["media_fallback_batches"] += 1
                        else:
                            if multimodal_require_media:
                                raise ValueError(
                                    "multimodal_require_media=true could not load audios for current batch."
                                )
                            collator_stats["media_fallback_batches"] += 1
                    return batch

            trainer_kwargs["train_dataset"] = train_text
            trainer_kwargs["eval_dataset"] = eval_text if has_eval_records else None
            trainer_kwargs["data_collator"] = AdapterAwareMultimodalCollator()
            runtime_environment["multimodal_collator_strategy"] = "adapter_aware_dynamic"
            runtime_environment["multimodal_collator_stats"] = collator_stats
            runtime_environment["multimodal_accepts_pixel_values"] = bool(accepts_pixel_values)
            runtime_environment["multimodal_accepts_input_features"] = bool(accepts_input_features)
            runtime_environment["multimodal_accepts_input_values"] = bool(accepts_input_values)
            _emit_runtime_event(
                "multimodal_runtime",
                {
                    "enabled": True,
                    "train_modality_counts": train_modality_counts,
                    "eval_modality_counts": eval_modality_counts,
                    "processor_loaded": bool(processor is not None),
                    "media_loading": bool(multimodal_media_loading),
                    "require_media": bool(multimodal_require_media),
                    "model_loader": runtime_environment.get("multimodal_model_loader"),
                },
            )
        elif normalized_task_type == "seq2seq":
            def tokenize_rows(rows: dict[str, list[str]]) -> dict[str, Any]:
                sources = [str(x) for x in rows["source_text"]]
                targets = [str(x) for x in rows["target_text"]]
                try:
                    return processor_tokenizer(
                        sources,
                        text_target=targets,
                        truncation=True,
                        max_length=max_seq_length,
                        max_target_length=max_seq_length,
                        padding=False,
                    )
                except TypeError:
                    model_inputs = processor_tokenizer(
                        sources,
                        truncation=True,
                        max_length=max_seq_length,
                        padding=False,
                    )
                    if hasattr(processor_tokenizer, "as_target_tokenizer"):
                        with processor_tokenizer.as_target_tokenizer():
                            labels = processor_tokenizer(
                                targets,
                                truncation=True,
                                max_length=max_seq_length,
                                padding=False,
                            )
                    else:
                        labels = processor_tokenizer(
                            targets,
                            truncation=True,
                            max_length=max_seq_length,
                            padding=False,
                        )
                    model_inputs["labels"] = labels["input_ids"]
                    return model_inputs

            tokenized_train = train_text.map(tokenize_rows, batched=True, remove_columns=train_text.column_names)
            tokenized_eval = (
                eval_text.map(tokenize_rows, batched=True, remove_columns=eval_text.column_names)
                if eval_text is not None
                else None
            )
            trainer_kwargs["train_dataset"] = tokenized_train
            trainer_kwargs["eval_dataset"] = tokenized_eval if has_eval_records else None
            trainer_kwargs["data_collator"] = DataCollatorForSeq2Seq(tokenizer=processor_tokenizer, model=model)
        elif normalized_task_type == "classification":
            def tokenize_rows(rows: dict[str, list[str]]) -> dict[str, Any]:
                sources = [str(x) for x in rows["source_text"]]
                labels: list[int] = []
                for raw in rows["target_text"]:
                    key = str(raw or "").strip()
                    if key not in label_to_id:
                        raise ValueError(f"Unknown classification label encountered: '{key}'")
                    labels.append(label_to_id[key])
                tokenized = processor_tokenizer(
                    sources,
                    truncation=True,
                    max_length=max_seq_length,
                    padding=False,
                )
                tokenized["labels"] = labels
                return tokenized

            tokenized_train = train_text.map(tokenize_rows, batched=True, remove_columns=train_text.column_names)
            tokenized_eval = (
                eval_text.map(tokenize_rows, batched=True, remove_columns=eval_text.column_names)
                if eval_text is not None
                else None
            )

            trainer_kwargs["train_dataset"] = tokenized_train
            trainer_kwargs["eval_dataset"] = tokenized_eval if has_eval_records else None
            trainer_kwargs["data_collator"] = DataCollatorWithPadding(tokenizer=processor_tokenizer)

            # Imbalanced classes: weight the loss so the rare classes aren't
            # ignored (a 90/10 split otherwise trains "always predict the
            # majority"). "auto" only kicks in at >= 3x imbalance.
            class_weighting = str(config.get("class_weighting", "auto")).strip().lower()
            weights = (
                _class_weights(list(tokenized_train["labels"]), len(label_space))
                if class_weighting == "auto"
                else None
            )
            runtime_environment["class_weights"] = (
                dict(zip(label_space, [round(w, 4) for w in weights])) if weights else None
            )
            if weights and not (distillation_enabled or distillation_offline):
                weight_tensor = torch.tensor(weights, dtype=torch.float32)

                class WeightedLossTrainer(Trainer):
                    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):  # noqa: ANN001
                        labels = inputs.pop("labels")
                        outputs = model(**inputs)
                        loss = torch.nn.functional.cross_entropy(
                            outputs.logits.float(),
                            labels,
                            weight=weight_tensor.to(outputs.logits.device),
                        )
                        return (loss, outputs) if return_outputs else loss

                trainer_cls = WeightedLossTrainer

            if has_eval_records:
                import numpy as np

                def compute_metrics(eval_pred):  # noqa: ANN001
                    logits, labels = eval_pred
                    if isinstance(logits, tuple):
                        logits = logits[0]
                    preds = np.argmax(logits, axis=-1)
                    labels_arr = np.asarray(labels)
                    preds_arr = np.asarray(preds)
                    if labels_arr.size == 0:
                        return {"accuracy": 0.0, "macro_f1": 0.0}
                    accuracy = float((preds_arr == labels_arr).mean())

                    f1_scores: list[float] = []
                    for label_id in np.unique(labels_arr):
                        tp = float(np.sum((preds_arr == label_id) & (labels_arr == label_id)))
                        fp = float(np.sum((preds_arr == label_id) & (labels_arr != label_id)))
                        fn = float(np.sum((preds_arr != label_id) & (labels_arr == label_id)))
                        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
                        f1_scores.append(f1)
                    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
                    return {"accuracy": accuracy, "macro_f1": macro_f1}

                trainer_kwargs["compute_metrics"] = compute_metrics
        elif distillation_offline:
            # Offline KD trains on the captured (prompt + teacher_completion)
            # pairs with per-token teacher distributions attached. The dataset
            # comes from the capture artifact, not the project's train split.
            from datasets import Dataset as _HFDataset

            from app.services.distillation.kd_capture import (
                build_offline_kd_records,
                load_teacher_capture,
            )
            from app.services.distillation.kd_trainer import OfflineKDCollator

            def _kd_encode(text: str) -> list[int]:
                return list(
                    processor_tokenizer(text, add_special_tokens=False)["input_ids"]
                )

            _kd_unk_id = getattr(processor_tokenizer, "unk_token_id", None)

            def _kd_token_to_id(token: str):
                tid = processor_tokenizer.convert_tokens_to_ids(token)
                if tid is None:
                    return None
                if _kd_unk_id is not None and int(tid) == int(_kd_unk_id):
                    return None
                return int(tid)

            kd_capture_rows = load_teacher_capture(distillation_capture_path)

            # Chat-template sub-gap fix for KD (Arc 1, item 1):
            # when the project's eval handler doesn't wrap its own
            # prompt (QA / language_modeling / chat_sft / etc.),
            # held-out eval applies the model's chat template at
            # inference. Pre-this-fix the student trained on raw
            # ``prompt + completion`` tokens — train/eval format
            # divergence. Resolve the project's handler here and,
            # for the non-wrapping family, pass a transform that
            # apply_chat_template's the prompt before tokenization.
            # For the wraps_own_prompt family the capture-time
            # β-fix (commit 3672f05) already wrote the wrapped
            # string into ``wrapped_prompt`` on each row, and
            # build_offline_kd_records skips the transform for
            # those rows — no double-wrap.
            _kd_prompt_transform = None
            try:
                from app.services.eval_task_handler_service import (
                    handler_wraps_own_prompt,
                    read_prepared_manifest,
                    read_task_profile_from_manifest,
                    resolve_task_handler,
                )
                _kd_task_profile = read_task_profile_from_manifest(
                    int(args.project)
                )
                _kd_handler = resolve_task_handler(_kd_task_profile)
                _kd_wraps = handler_wraps_own_prompt(
                    _kd_handler, read_prepared_manifest(int(args.project))
                )
                _has_chat_template = hasattr(
                    processor_tokenizer, "apply_chat_template"
                ) and bool(getattr(processor_tokenizer, "chat_template", None))
                if not _kd_wraps and _has_chat_template:
                    def _kd_apply_chat_template(text: str) -> str:
                        return processor_tokenizer.apply_chat_template(
                            [{"role": "user", "content": text}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    _kd_prompt_transform = _kd_apply_chat_template
                    runtime_environment[
                        "offline_kd_prompt_transform"
                    ] = "chat_template"
                else:
                    runtime_environment[
                        "offline_kd_prompt_transform"
                    ] = (
                        "skipped_wraps_own_prompt"
                        if _kd_wraps
                        else "skipped_no_chat_template"
                    )
            except Exception as resolve_err:  # noqa: BLE001
                runtime_environment["offline_kd_prompt_transform"] = (
                    f"unresolved: {resolve_err.__class__.__name__}"
                )

            kd_records, kd_stats = build_offline_kd_records(
                kd_capture_rows,
                _kd_encode,
                _kd_token_to_id,
                top_k=distillation_offline_top_k,
                max_seq_length=max_seq_length,
                prompt_transform=_kd_prompt_transform,
            )
            if not kd_records:
                raise ValueError(
                    "Offline KD: no usable training records built from the capture "
                    f"artifact at {distillation_capture_path} (stats={kd_stats})."
                )
            warnings.append(f"Offline KD record stats: {kd_stats}")
            runtime_environment["offline_kd_record_stats"] = kd_stats
            trainer_kwargs["train_dataset"] = _HFDataset.from_list(kd_records)
            trainer_kwargs["eval_dataset"] = None
            trainer_kwargs["data_collator"] = OfflineKDCollator(
                pad_token_id=int(getattr(processor_tokenizer, "pad_token_id", 0) or 0),
                top_k=distillation_offline_top_k,
            )

        elif packed_train is not None:
            runtime_environment["loss_masking"] = "packed_lm"
            trainer_kwargs["train_dataset"] = packed_train
            trainer_kwargs["eval_dataset"] = packed_eval if has_eval_records else None
            trainer_kwargs["data_collator"] = CausalLMCompletionCollator(
                pad_token_id=int(
                    getattr(processor_tokenizer, "pad_token_id", None)
                    or getattr(processor_tokenizer, "eos_token_id", None)
                    or 0
                ),
                torch_module=torch,
            )

        else:
            # Loss on the completion only (prompt tokens → -100) with an
            # explicit EOS so the model learns to stop. The stock
            # ``DataCollatorForLanguageModeling`` did neither: it trained
            # on the prompt too, and because ``pad_token == eos_token`` on
            # most small models it masked every EOS label as padding.
            # Multi-turn chat rows (``chat_messages``) mask everything but
            # the assistant turns; their per-row stats ride in a column
            # (cache-safe, unlike a closure counter) and are summed into
            # ``multi_turn`` below.
            use_chat_template = _coerce_bool(config.get("use_tokenizer_chat_template"), True)

            def tokenize_rows(rows: dict[str, list[str]]) -> dict[str, Any]:
                encoded: dict[str, list[Any]] = {
                    "input_ids": [],
                    "attention_mask": [],
                    "labels": [],
                }
                chats = rows.get(CHAT_MESSAGES_COLUMN)
                if chats is not None:
                    encoded[MULTI_TURN_STATS_COLUMN] = []
                targets = rows.get("target_text") or [""] * len(rows["text"])
                for index, (text, target) in enumerate(zip(rows["text"], targets)):
                    example, info = _encode_text_row(
                        processor_tokenizer,
                        text,
                        target,
                        chats[index] if chats is not None else None,
                        max_seq_length,
                        use_template=use_chat_template,
                    )
                    for key in ("input_ids", "attention_mask", "labels"):
                        encoded[key].append(example[key])
                    if chats is not None:
                        encoded[MULTI_TURN_STATS_COLUMN].append(json.dumps(info) if info else "")
                return encoded

            def _has_trainable_labels(row: dict[str, Any]) -> bool:
                return any(label != -100 for label in row["labels"])

            tokenized_train = train_text.map(
                tokenize_rows, batched=True, remove_columns=train_text.column_names
            )
            if MULTI_TURN_STATS_COLUMN in tokenized_train.column_names:
                row_stats = list(tokenized_train[MULTI_TURN_STATS_COLUMN])
                multi_turn_report = _summarize_multi_turn(
                    [json.loads(item) for item in row_stats if item]
                )
                single_turn_rows = sum(1 for item in row_stats if not item)
                tokenized_train = tokenized_train.remove_columns([MULTI_TURN_STATS_COLUMN])
                if multi_turn_report is not None:
                    runtime_environment["multi_turn"] = multi_turn_report
                    if multi_turn_report["dropped_rows"]:
                        warnings.append(
                            f"Multi-turn: dropped {multi_turn_report['dropped_rows']} row(s) whose final "
                            f"exchange alone exceeds max_seq_length={max_seq_length}."
                        )
                    if multi_turn_report["mask_fallback_rows"]:
                        warnings.append(
                            f"Multi-turn: {multi_turn_report['mask_fallback_rows']} row(s) masked to the final "
                            "assistant turn only (the chat template's per-turn prefixes didn't line up)."
                        )
            kept_train = tokenized_train.filter(_has_trainable_labels)
            # Multi-turn rows dropped for length already have their own warning above.
            dropped_rows = len(tokenized_train) - len(kept_train) - (
                multi_turn_report["dropped_rows"] if multi_turn_report is not None else 0
            )
            if dropped_rows > 0:
                warnings.append(
                    f"Dropped {dropped_rows} training row(s) whose answer was cut off "
                    f"by max_seq_length={max_seq_length}."
                )
            if len(kept_train) == 0:
                raise ValueError(
                    "Every training row's answer was truncated away by "
                    f"max_seq_length={max_seq_length}; raise max_seq_length."
                )
            tokenized_train = kept_train
            tokenized_eval = None
            if eval_text is not None:
                tokenized_eval = eval_text.map(
                    tokenize_rows, batched=True, remove_columns=eval_text.column_names
                )
                if MULTI_TURN_STATS_COLUMN in tokenized_eval.column_names:
                    tokenized_eval = tokenized_eval.remove_columns([MULTI_TURN_STATS_COLUMN])
                tokenized_eval = tokenized_eval.filter(_has_trainable_labels)
                if len(tokenized_eval) == 0:
                    tokenized_eval = None
            if multi_turn_report is not None and multi_turn_report["rows"] > 0:
                runtime_environment["loss_masking"] = (
                    "mixed:completion_only+assistant_only" if single_turn_rows else "assistant_only"
                )
            else:
                runtime_environment["loss_masking"] = "completion_only"
            trainer_kwargs["train_dataset"] = tokenized_train
            trainer_kwargs["eval_dataset"] = (
                tokenized_eval if has_eval_records and tokenized_eval is not None else None
            )
            trainer_kwargs["data_collator"] = CausalLMCompletionCollator(
                pad_token_id=int(
                    getattr(processor_tokenizer, "pad_token_id", None)
                    or getattr(processor_tokenizer, "eos_token_id", None)
                    or 0
                ),
                torch_module=torch,
            )

        if distillation_enabled or distillation_offline:
            trainer = trainer_cls(**trainer_kwargs)
        else:
            safe_trainer_kwargs, dropped_trainer_keys = _coerce_trainer_kwargs(trainer_kwargs, trainer_cls)
            if dropped_trainer_keys:
                warnings.append(
                    "Ignoring unsupported Trainer keys "
                    f"for transformers {hf_transformers.__version__}: {', '.join(dropped_trainer_keys)}."
                )
            trainer = trainer_cls(**safe_trainer_kwargs)

    trainer.add_callback(StreamingMetricCallback())
    trainer.add_callback(
        ObservabilityCallback(
            enabled=observability_enabled,
            log_steps=observability_log_steps,
            max_layers=observability_max_layers,
            probe_attention=observability_probe_attention,
            probe_top_k=observability_probe_top_k,
            probe_prompt=observability_probe_prompt,
        )
    )

    # ── Curriculum learning (Phase 6b) ──────────────────────────────
    # training_service.start_training sets curriculum_disable_shuffle
    # when it overrides train_file with an easy-first ordered shard
    # (built by curriculum_service.build_curriculum_shards). HF
    # Trainer's default ``_get_train_sampler`` returns a RandomSampler
    # which would destroy the ordering, so we monkey-patch it on this
    # one trainer instance to return a SequentialSampler instead. No
    # change for runs without the flag.
    if config.get("curriculum_disable_shuffle"):
        try:
            from torch.utils.data import SequentialSampler

            def _curriculum_sequential_sampler(self, dataset=None):
                # Transformers 4.x called this as ``self._get_train_sampler()``
                # (no positional args after ``self``); 5.x added an optional
                # ``dataset`` positional so a caller can pass an externally
                # constructed dataset. Accept both so this monkey-patch
                # works across the trainer versions BrewSLM supports.
                target = dataset if dataset is not None else self.train_dataset
                return SequentialSampler(target)

            trainer._get_train_sampler = (
                _curriculum_sequential_sampler.__get__(trainer, type(trainer))
            )
            _emit_runtime_event(
                "curriculum_sampler_swapped",
                {"sampler": "SequentialSampler"},
            )
        except Exception as e:  # noqa: BLE001
            # Sampler swap is best-effort — if it fails for some
            # transformers version we don't know about, training
            # still proceeds (just with the shard's rows shuffled,
            # losing the curriculum signal but not breaking the run).
            warnings.append(
                f"Curriculum sampler swap failed ({e!r}); shard rows "
                f"will be shuffled by the trainer's default sampler."
            )

    # Story 1.7: don't default to "auto" anymore. If the user / API
    # doesn't pass an explicit resume_from_checkpoint, we won't pick
    # up a stale checkpoint from output_dir on our own. The compat
    # gate inside _resolve_resume_checkpoint catches the remaining
    # case where an explicit resume target is incompatible with the
    # current LoRA / base-model config.
    resume_checkpoint = _resolve_resume_checkpoint(
        output_dir=output_dir,
        resume_value=config.get("resume_from_checkpoint"),
        warnings=warnings,
        current_config=config,
        current_base_model=args.base_model,
    )
    if resume_checkpoint is not None:
        _emit_runtime_event(
            "resume_from_checkpoint",
            {"path": str(resume_checkpoint)},
        )
        train_result = trainer.train(resume_from_checkpoint=str(resume_checkpoint))
    else:
        train_result = trainer.train()
    eval_metrics: dict[str, Any] = {}
    if has_eval_records:
        try:
            eval_metrics = trainer.evaluate()
        except Exception as eval_error:
            warnings.append(f"Evaluation step failed: {eval_error}")

    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    log_history = [row for row in trainer.state.log_history if isinstance(row, dict)]
    metrics_path = output_dir / "metrics.jsonl"
    with open(metrics_path, "w", encoding="utf-8") as f:
        for row in log_history:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    checkpoints = _build_checkpoint_index(output_dir, log_history)
    final_train_loss = _last_metric_value(log_history, "loss")
    final_eval_loss = _last_metric_value(log_history, "eval_loss")
    final_eval_accuracy = _last_metric_value(log_history, "eval_accuracy")
    if final_eval_accuracy is None and isinstance(eval_metrics.get("eval_accuracy"), (int, float)):
        final_eval_accuracy = float(eval_metrics["eval_accuracy"])
    final_eval_macro_f1 = _last_metric_value(log_history, "eval_macro_f1")
    if final_eval_macro_f1 is None and isinstance(eval_metrics.get("eval_macro_f1"), (int, float)):
        final_eval_macro_f1 = float(eval_metrics["eval_macro_f1"])

    best_eval_loss = None
    if checkpoints:
        eval_losses = [ck["eval_loss"] for ck in checkpoints if isinstance(ck.get("eval_loss"), (int, float))]
        if eval_losses:
            best_eval_loss = float(min(eval_losses))

    task_metrics: dict[str, Any] = {}
    if normalized_task_type == "classification":
        task_metrics = {
            "final_eval_accuracy": final_eval_accuracy,
            "final_eval_macro_f1": final_eval_macro_f1,
            "label_space": label_space,
        }
    train_record_count = (
        len(train_preference)
        if training_mode in {"dpo", "orpo"}
        else len(train_text)
    )
    eval_record_count = (
        len(eval_preference)
        if training_mode in {"dpo", "orpo"} and eval_preference is not None
        else (len(eval_text) if eval_text is not None else 0)
    )
    training_mode_effective = (
        training_mode if alignment_native_objective else ("sft" if training_mode in {"dpo", "orpo"} else training_mode)
    )

    report = {
        "project_id": args.project,
        "experiment_id": args.experiment,
        "backend": resolved_backend,
        "training_mode_requested": training_mode,
        "training_mode_effective": training_mode_effective,
        "alignment_native_objective": alignment_native_objective,
        "distillation": {
            "enabled": bool(distillation_enabled),
            "teacher_model": distillation_teacher_model if distillation_enabled else None,
            "alpha": distillation_alpha if distillation_enabled else None,
            "temperature": distillation_temperature if distillation_enabled else None,
            "hidden_state_weight": (
                distillation_hidden_state_weight if distillation_enabled else None
            ),
            "hidden_state_loss": (
                distillation_hidden_state_loss if distillation_enabled else None
            ),
        },
        "task_type": normalized_task_type,
        "adapter_contract": data_contract,
        "base_model": args.base_model,
        "started_at": started_at,
        "finished_at": utcnow(),
        "config_path": str(config_path),
        "effective_config": dict(config),
        "train_file": str(train_file),
        "val_file": str(val_file) if val_file is not None else None,
        "model_dir": str(model_dir),
        "metrics_path": str(metrics_path),
        # A step cap ends the run inside an epoch: report the epochs it actually trained.
        "epochs": (
            round(float(getattr(trainer.state, "epoch", 0.0) or 0.0), 4)
            if resolve_max_steps(config) is not None and getattr(trainer.state, "epoch", None)
            else num_epochs
        ),
        "max_steps": resolve_max_steps(config),
        "total_steps": int(getattr(trainer.state, "global_step", 0) or 0),
        "train_records": train_record_count,
        "eval_records": eval_record_count,
        "final_train_loss": final_train_loss,
        "final_eval_loss": final_eval_loss or eval_metrics.get("eval_loss"),
        "final_eval_accuracy": final_eval_accuracy,
        "final_eval_macro_f1": final_eval_macro_f1,
        "best_eval_loss": best_eval_loss,
        "task_metrics": task_metrics,
        "checkpoints": checkpoints,
        "train_runtime_seconds": train_result.metrics.get("train_runtime"),
        "attempt_index": attempt_index + 1,
        "attempts_total": total_attempts,
        "retry_history": list(retry_history),
        "resume_from_checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else None,
        "runtime_environment": runtime_environment,
        # What the trainer ran with (batch / accumulation / grad checkpointing), for "Why this plan".
        "trainer_plan": _trainer_settings(getattr(trainer, "args", None)),
        "multi_turn": multi_turn_report,
        "reproducibility": reproducibility_block(
            seed=seed, determinism=determinism, train_file=train_file, val_file=val_file, model_dir=model_dir,
        ),
        "warnings": warnings,
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    started_at = utcnow()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "model"
    config_path = Path(args.config).expanduser().resolve() if args.config else output_dir / "training_config.json"
    train_file, val_file = _resolve_dataset_paths(args)

    base_config = _load_json(config_path)
    auto_oom_retry = bool(base_config.get("auto_oom_retry", True))
    max_oom_retries = _coerce_int(base_config.get("max_oom_retries"), 2, minimum=0)
    seq_shrink = _coerce_float(base_config.get("oom_retry_seq_shrink"), 0.75, minimum=0.1)
    seq_shrink = min(seq_shrink, 0.95)

    _emit_runtime_event(
        "runtime_preflight",
        {
            "training_mode": str(base_config.get("training_mode", "sft")),
            "task_type": str(base_config.get("task_type", "causal_lm")),
            "trainer_backend": str(base_config.get("trainer_backend", "auto")),
            "auto_oom_retry": auto_oom_retry,
            "max_oom_retries": max_oom_retries,
        },
    )

    attempt_config = dict(base_config)
    retry_history: list[dict[str, Any]] = []
    total_attempts = max_oom_retries + 1
    last_error: Exception | None = None

    for attempt_index in range(total_attempts):
        _emit_runtime_event(
            "attempt_start",
            {
                "attempt": attempt_index + 1,
                "total_attempts": total_attempts,
                # Same defaults as _run_training_attempt (the event used to say 1 / 128 for unset fields).
                "batch_size": _coerce_int(attempt_config.get("batch_size"), 4, minimum=1),
                "max_seq_length": _coerce_int(attempt_config.get("max_seq_length"), 2048, minimum=128),
                "trainer_backend": str(attempt_config.get("trainer_backend", "auto")),
            },
        )
        try:
            return _run_training_attempt(
                args,
                config=attempt_config,
                output_dir=output_dir,
                model_dir=model_dir,
                config_path=config_path,
                train_file=train_file,
                val_file=val_file,
                started_at=started_at,
                attempt_index=attempt_index,
                total_attempts=total_attempts,
                retry_history=retry_history,
            )
        except Exception as exc:  # noqa: PERF203
            last_error = exc
            if _is_determinism_error(exc) and _coerce_bool(attempt_config.get("deterministic"), True):
                # Some op on this path has no deterministic kernel: train
                # anyway, unpinned, and say so in the report.
                retry_item = {
                    "attempt": attempt_index + 1,
                    "reason": f"deterministic kernels unavailable: {exc}",
                    "changes": [{"field": "deterministic", "from": True, "to": False}],
                    "timestamp": utcnow(),
                }
                retry_history.append(retry_item)
                _emit_runtime_event("determinism_fallback", retry_item)
                attempt_config = {**attempt_config, "deterministic": False}
                try:
                    return _run_training_attempt(
                        args,
                        config=attempt_config,
                        output_dir=output_dir,
                        model_dir=model_dir,
                        config_path=config_path,
                        train_file=train_file,
                        val_file=val_file,
                        started_at=started_at,
                        attempt_index=attempt_index,
                        total_attempts=total_attempts,
                        retry_history=retry_history,
                    )
                except Exception as retry_exc:  # noqa: BLE001
                    raise retry_exc from exc
            if not auto_oom_retry or attempt_index >= total_attempts - 1 or not _is_cuda_oom_error(exc):
                raise

            next_config, changes = _next_oom_retry_config(
                attempt_config,
                seq_shrink=seq_shrink,
            )
            if not changes:
                raise

            retry_item = {
                "attempt": attempt_index + 1,
                "reason": str(exc),
                "changes": changes,
                "timestamp": utcnow(),
            }
            retry_history.append(retry_item)
            _emit_runtime_event("oom_retry", retry_item)
            attempt_config = next_config

    if last_error is not None:
        raise last_error
    raise RuntimeError("Training failed before first attempt.")


def main() -> int:
    args = parse_args()
    configure_cuda_allocator(os.environ)  # before torch touches CUDA
    try:
        report = run_training(args)
        print(json.dumps({"status": "completed", "report": report}))
        return 0
    except Exception as e:
        traceback.print_exc()
        print(json.dumps({"status": "failed", "error": str(e)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
