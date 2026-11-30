"""Pydantic schemas for training configuration and experiment APIs."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

from app.models.experiment import ExperimentStatus, TrainingMode


# The most teacher probabilities per position teacher capture stores
# (POST .../distillation/capture ``top_k``); offline KD reads at most this many.
MAX_CAPTURE_TOP_K = 20


class TrainingConfig(BaseModel):
    """Training hyperparameters and configuration."""
    base_model: str = Field(..., description="HuggingFace model ID or local path")
    training_mode: TrainingMode = TrainingMode.SFT
    chat_template: str = Field(
        "llama3",
        description=(
            "Fallback prompt preset (llama3, chatml, zephyr, phi3) used only "
            "when use_tokenizer_chat_template is False."
        ),
    )
    use_tokenizer_chat_template: bool = Field(
        True,
        description=(
            "Train QA-family rows (qa / chat_sft / instruction_sft) in the "
            "exact prompt shape held-out eval and serving use: the base "
            "model's own ``tokenizer.apply_chat_template`` (raw prompt when "
            "the tokenizer has none). ``chat_template`` is only used when "
            "this is False. No effect on wraps_own_prompt rows "
            "(Classification / Structured / RAG / Seq2Seq / Vision / Audio), "
            "which carry their handler's prompt already."
        ),
    )
    task_type: str = Field(
        "causal_lm",
        description="Task adapter type (causal_lm, seq2seq, classification, token_classification)",
    )
    trainer_backend: str = Field(
        "auto",
        description="Trainer backend (auto, hf_trainer, trl_sft)",
    )
    training_runtime_id: str = Field(
        "auto",
        description="Training runtime plugin id (auto resolves server default).",
    )
    recommended_starting_checkpoint: str = Field(
        "",
        max_length=255,
        description=(
            "Registry name of a pre-fine-tuned warm-start checkpoint to resolve as the "
            "effective starting weights. Falls back to base_model when absent/unavailable."
        ),
    )

    # Hyperparameters
    batch_size: int = Field(4, ge=1, le=256)
    gradient_accumulation_steps: int = Field(4, ge=1)
    learning_rate: float = Field(2e-4, gt=0)
    optimizer: str = Field("paged_adamw_8bit", description="Optimizer type")
    lr_scheduler: str = Field("cosine", description="Learning rate scheduler")
    num_epochs: int = Field(3, ge=1, le=100)
    ocr_noise_augment_rate: float = Field(
        0.0,
        ge=0.0,
        le=0.3,
        description=(
            "Token classification only: add noisy copies of the training rows "
            "with OCR-style look-alike character swaps (O→0, l→1, S→5…) at up "
            "to this share of the swappable characters. Length-preserving, so "
            "every span keeps its offsets. 0 = off. Validation / test rows are "
            "never noised."
        ),
    )
    ocr_noise_augment_copies: int = Field(
        1, ge=1, le=5, description="Noisy copies per training row when ocr_noise_augment_rate > 0.",
    )
    class_weighting: Literal["auto", "none"] = Field(
        "auto",
        description=(
            "Classification head only: weight the loss by inverse class "
            "frequency when the largest class is >= 3x the smallest "
            "(\"auto\"), or never (\"none\")."
        ),
    )
    auto_epochs: bool = Field(
        True,
        description=(
            "Scale epochs (and, for small datasets, gradient accumulation — "
            "it shrinks before epochs are added) to the training-row count "
            "via ``training_epoch_policy``; "
            "``num_epochs`` is ignored while on. Set False to use "
            "``num_epochs`` exactly."
        ),
    )
    max_seq_length: int = Field(2048, ge=128, le=32768)
    # Train with retrieved passages (passage_prompts_service): each Q&A row's
    # prompt becomes the served retrieval prompt — the project's retrieval
    # over its document passages as the system message — so the model learns
    # to read the passages it is served. The lift check then scores it with
    # those passages against the base model + the same passages.
    passage_prompts: bool = False
    passage_prompts_withheld_fraction: float = Field(
        0.2, ge=0.0, le=0.5,
        description=(
            "With passage_prompts: share of rows whose answer passage is removed "
            "and whose target becomes \"the passages don't say\" (RAFT-style)."
        ),
    )
    passage_prompts_targets: Literal["reference", "teacher"] = Field(
        "reference",
        description=(
            "With passage_prompts: \"reference\" trains on the pairs' own answers (RAFT-style); "
            "\"teacher\" on cached teacher answers to exactly the served passages "
            "(teacher_passage_answers_service, written by the documents → Q&A flow)."
        ),
    )
    warmup_ratio: float = Field(0.03, ge=0, le=1)
    weight_decay: float = Field(0.01, ge=0)
    sequence_packing: bool = Field(True, description="Pack multiple sequences up to max_seq_length")
    
    # LoRA
    use_lora: bool = True
    lora_r: int = Field(16, ge=1, le=256)
    lora_alpha: int = Field(32, ge=1)
    lora_dropout: float = Field(0.05, ge=0, le=1)
    # "auto" (default): every linear layer for small causal-LM models, the
    # classic q_proj/v_proj otherwise — resolved by ``lora_target_policy``
    # in train.py from the loaded model's size. Or a list of module names,
    # or "all-linear" (every linear layer — the continued-pretraining default).
    target_modules: list[str] | Literal["all-linear", "auto"] = "auto"
    
    # Compute / System
    fp16: bool = False
    bf16: bool = True
    # "auto" (default): off for models up to 2B parameters (recompute buys no
    # memory there and costs ~1.6x per step), on for larger ones — resolved by
    # ``gradient_checkpointing_policy`` in train.py from the loaded model.
    gradient_checkpointing: bool | Literal["auto"] = "auto"
    flash_attention: bool = True

    # Runtime planner / retry
    auto_oom_retry: bool = Field(
        True,
        description="Auto-retry CUDA OOM with smaller memory profile.",
    )
    max_oom_retries: int = Field(2, ge=0, le=5)
    oom_retry_seq_shrink: float = Field(
        0.75,
        gt=0.1,
        lt=1.0,
        description="Per-retry max_seq_length shrink factor.",
    )
    multimodal_require_media: bool = Field(
        False,
        description=(
            "Strict multimodal loading mode: require resolved local media assets and disable text-only "
            "fallback markers for sampled vision/audio rows."
        ),
    )

    # Alignment (DPO/ORPO)
    alignment_auto_filter: bool = Field(
        False,
        description="Auto-run judge quality filter and train on kept preference rows.",
    )
    alignment_quality_threshold: float = Field(
        3.0,
        ge=1.0,
        le=5.0,
        description="Judge score threshold for keeping preference pairs.",
    )
    alignment_beta: float = Field(
        0.1,
        gt=0.0,
        le=5.0,
        description="Pairwise objective beta for DPO/ORPO TRL trainers.",
    )
    alignment_max_prompt_length: int = Field(
        1024,
        ge=32,
        le=32768,
        description="Prompt token cap for DPO/ORPO processing.",
    )
    alignment_max_length: int = Field(
        2048,
        ge=64,
        le=32768,
        description="Total token cap for DPO/ORPO prompt+response processing.",
    )
    alignment_min_keep_ratio: float = Field(
        0.4,
        ge=0.05,
        le=1.0,
        description="Minimum keep ratio required when applying alignment filter.",
    )
    alignment_dataset_path: str = Field(
        "",
        max_length=4096,
        description="Optional project-relative path to a preference JSONL file for DPO/ORPO.",
    )

    # Distillation
    distillation_enabled: bool = Field(
        False,
        description="Enable teacher-student distillation objective during SFT training.",
    )
    distillation_teacher_model: str = Field(
        "",
        max_length=255,
        description="Teacher model id/path used for distillation guidance.",
    )
    distillation_alpha: float = Field(
        0.6,
        ge=0.0,
        le=1.0,
        description="Weight for supervised CE loss when distillation is enabled (KD weight = 1-alpha).",
    )
    distillation_temperature: float = Field(
        2.0,
        gt=0.1,
        le=20.0,
        description="Softmax temperature for teacher-student logit distillation.",
    )
    distillation_hidden_state_weight: float = Field(
        0.0,
        ge=0.0,
        le=10.0,
        description="Optional hidden-state alignment weight (0 disables hidden-state guidance).",
    )
    distillation_hidden_state_loss: str = Field(
        "mse",
        pattern="^(mse|cosine)$",
        description="Hidden-state loss type when distillation_hidden_state_weight > 0 (mse|cosine).",
    )
    # Offline KD (training_mode="distillation"): the teacher's distribution
    # comes from a capture artifact, not a live teacher. Defaults match the
    # ones scripts/train.py applies when the keys are absent.
    distillation_offline: bool = Field(
        False,
        description=(
            "Offline knowledge distillation against the teacher-capture artifact "
            "(same as training_mode='distillation')."
        ),
    )
    distillation_capture_path: str = Field(
        "",
        max_length=4096,
        description=(
            "Teacher-capture JSONL for offline KD, inside the project's own data directory "
            "(data/projects/<id>/; a relative path is resolved against it). Empty = "
            "data/projects/<id>/distillation/teacher_capture.jsonl. Stored resolved."
        ),
    )
    distillation_offline_top_k: int = Field(
        8,
        ge=1,
        le=MAX_CAPTURE_TOP_K,
        description=(
            "Teacher top-k token probabilities per position read from the capture (at most what "
            "capture can store; positions with fewer are padded)."
        ),
    )
    
    # Checkpointing
    save_steps: int = Field(100, ge=1)
    external_timeout_seconds: int | None = Field(
        None,
        ge=60,
        le=7 * 24 * 3600,
        description=(
            "Training time limit for this run, in seconds (real runs only). Unset uses the "
            "server's EXTERNAL_COMMAND_TIMEOUT_SECONDS (default 6 hours)."
        ),
    )
    eval_steps: int = Field(100, ge=1)
    eval_steps_auto: bool | None = Field(
        None,
        description=(
            "Scale the eval + save cadence to about 10 checks over the steps the trainer plans (only ever "
            "below the stored eval_steps / save_steps). Set by run create when the request names neither "
            "eval_steps nor save_steps; an explicit eval_steps / save_steps is kept as given. Unset: the "
            "stored cadence, as before."
        ),
    )
    early_stopping_patience: int = Field(3, ge=1)
    # Phase 7l (all opt-in; unset = today's behaviour, and an unset key is left out of the stored config).
    max_steps: int | None = Field(
        None,
        ge=1,
        le=1_000_000,
        description=(
            "Stop after this many optimizer steps (TrainingArguments.max_steps), whatever the epochs say. "
            "Unset: the epochs decide (auto epochs or num_epochs)."
        ),
    )
    run_preset: Literal["quick_cpu"] | None = Field(
        None,
        description=(
            "The preset that made this run. quick_cpu: the Train page's 'Quick real run (CPU)' "
            "(max_steps 60, LoRA, local runtime, lift-check token budget sized from the test answers)."
        ),
    )
    auto_lift_max_new_tokens: int | Literal["auto"] | None = Field(
        None,
        description=(
            "Max new tokens per row for this run's automatic lift check (both the base and the fine-tuned "
            "eval). 'auto' = sized from the longest answer in the prepared test split (64 to 256). Unset: "
            "the project's runtime_config auto_lift_max_new_tokens, else AUTO_LIFT_EVAL_MAX_NEW_TOKENS."
        ),
    )

    seed: int = 42
    # Deterministic GPU kernels (train.py ``enable_deterministic_training``):
    # same config + same rows → byte-identical weights. Off trades that for
    # speed (the default attention backward sums with atomics).
    deterministic: bool = True

    # Multi-seed variance reporting (Quality-Lift phase 1).
    # ``num_seeds=1`` (default) preserves single-seed behavior — no fan-out, no
    # aggregate row. When ``num_seeds>1`` or ``seeds`` is set explicitly,
    # ``training_service.start_training`` creates N child Experiments sharing a
    # ``seed_group_id`` and rolls their EvalResults into a single aggregate row
    # carrying ``{mean, std, min, max, n}`` per metric so gates can be judged
    # honestly (lower-bound = mean−std, per the no-vanity-metrics rule).
    seeds: list[int] | None = Field(
        None,
        description=(
            "Explicit seed list. When set, runs len(seeds) independent "
            "trainings with these exact values. Wins over num_seeds."
        ),
    )
    num_seeds: int = Field(
        1,
        ge=1,
        le=8,
        description=(
            "Number of independent training runs for variance reporting. "
            "Ignored when seeds is set explicitly. When >1, seeds are derived "
            "deterministically from the base seed: [seed, seed+1, seed+2, ...]."
        ),
    )
    parallel_seeds: bool = Field(
        False,
        description=(
            "Run multi-seed children in parallel (concurrent GPU contention) "
            "vs. sequentially. Default False — on single-GPU boxes parallel "
            "buys nothing and can OOM. Flip on only for multi-GPU runtimes."
        ),
    )

    @model_validator(mode="after")
    def _offline_kd_contract(self) -> "TrainingConfig":
        offline = self.distillation_offline or self.training_mode == TrainingMode.DISTILLATION
        if offline and self.distillation_enabled:
            # train.py refuses this pair at launch; say so before a run exists.
            raise ValueError(
                "training_mode=distillation / distillation_offline (offline KD) can't be combined "
                "with distillation_enabled (live-teacher KD). Pick one."
            )
        # distillation_capture_path is checked (and resolved) against the
        # project's own directory in training_service.create_experiment.
        return self

    @field_validator("auto_lift_max_new_tokens")
    @classmethod
    def _lift_token_budget_range(cls, value: Any) -> Any:
        if isinstance(value, int) and not isinstance(value, bool) and not 1 <= value <= 4096:
            raise ValueError("auto_lift_max_new_tokens must be between 1 and 4096, or 'auto'")
        return value

    @model_serializer(mode="wrap")
    def _drop_unset_opt_in_keys(self, handler: Any) -> Any:
        # The phase 7l keys (and ``eval_steps_auto``) are stored only when set: a config without them is
        # byte-for-byte what it was.
        data = handler(self)
        if isinstance(data, dict):
            for key in ("max_steps", "run_preset", "auto_lift_max_new_tokens", "eval_steps_auto"):
                if data.get(key) is None:
                    data.pop(key, None)
        return data

    @model_validator(mode="before")
    @classmethod
    def _explicit_epochs_disable_auto(cls, data: Any) -> Any:
        # A caller that names ``num_epochs`` (CLI ``--num-epochs``, API
        # config, UI field the user touched) means that exact count.
        if isinstance(data, dict) and "num_epochs" in data and "auto_epochs" not in data:
            data = {**data, "auto_epochs": False}
        return data


class ExperimentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: str = ""
    config: TrainingConfig


class ExperimentResponse(BaseModel):
    id: int
    project_id: int
    name: str
    description: str | None
    status: ExperimentStatus
    training_mode: TrainingMode
    base_model: str
    config: dict | None
    final_train_loss: float | None
    final_eval_loss: float | None
    total_epochs: int | None
    total_steps: int | None
    output_dir: str | None
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime
    domain_pack_applied: str | None = None
    domain_pack_source: str | None = None
    domain_profile_applied: str | None = None
    domain_profile_source: str | None = None
    profile_training_defaults: dict[str, Any] | None = None
    resolved_training_config: dict[str, Any] | None = None
    profile_defaults_applied: list[str] = Field(default_factory=list)

    model_config = {"from_attributes": True}


class TrainingMetricsSnapshot(BaseModel):
    """Real-time training metrics pushed via WebSocket."""
    experiment_id: int
    epoch: float
    step: int
    train_loss: float
    eval_loss: float | None = None
    learning_rate: float | None = None
