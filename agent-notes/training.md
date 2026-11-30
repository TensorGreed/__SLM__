# Training: runtime, defaults, CPT, plan refinement, config gaps, distillation

Detail notes split out of CLAUDE.md. Read when working on this area.

- **Training** — `training_service.start_training` dispatches to
  simulate / external subprocess runtime. Watcher Job mirrors progress
  into the bell. Trainability forecast precedes the launch.
  **`TrainingPanel.tsx` layout (Wave 3b split, 6.4k → 2.5k lines)** — the
  panel is the orchestrator (loading, payload, websocket run stream, launch).
  Config field state lives in `useTrainingConfigForm` (the panel destructures
  it; config sections take `form={configForm}`); shapes in
  `trainingPanelTypes.ts`, pure helpers/builders in `trainingPanelUtils.ts`.
  UI simplification phase 4 (`agent-notes/workspace-ui.md`): More options = Common (`group: 'common'`) +
  `AdvancedSection` `train-advanced`; Train on the newest never-started run whose prefilled body is unchanged opens
  its confirmation instead of a second run (phase 7k: otherwise Train opens the confirmation for the form's body,
  `pendingFormLaunch`, and the run is created only on **Launch** (`launchFromForm` → create → start); Cancel creates
  nothing); the scoring settings (tool-call scoring, plan rubric, remediation
  checks, SQL execution, auto-lift) moved to Results › Verdict › How it's scored (old `?open=` links redirect).
  Create bodies are pinned by `TrainingPanel.payload.test.tsx` (snapshot written before the move).
  **Unsaved edits survive leaving Train (phase 7b, gap N5; review S1)**: once a change event fires inside the form
  (`training-form-draft-scope`, `display: contents`, `onChangeCapture`), sessionStorage
  `brewslm.trainDraft.<projectId>` keeps `{v: 2, baseline, draft}`: the form as it was filled (after the prefill AND
  the saved-overrides fetch settled, `overridesSettledFor`) and as the user left it, each a snapshot of
  `buildTrainingConfigPayload({ allFields: true })` (base model included) + `useProfileDefaults` + `touchedConfig` +
  run name. No changed field = removed. On the next visit, once prefill + overrides have landed, only the fields the
  user changed (`changedDraftKeys(baseline, draft)`) are applied on top of the fresh form; a changed field whose
  fresh value differs from the draft's baseline (a newer run, a gap-panel override, another base model) keeps the
  fresh saved value. The notice `train-form-draft-restored` names both ("Kept your unsaved edits from earlier in
  this session: epochs, run name." / `train-form-draft-not-kept` "Not kept, because the saved setting changed
  since: …") with **Discard them** (re-applies the fresh state) when anything was kept. A gap-panel apply on the
  same page (`TRAINING_OVERRIDES_APPLIED_EVENT`) moves the baseline for its keys, so it never counts as an edit. A
  created run clears the draft and the post-create form becomes the new baseline. Automatic fills never start a
  draft. The create body is unchanged (no `allFields`); test `TrainingPanel.draft.test.tsx` (incl. a late
  override, a newer run that moved the edited field, and a newer run under an edit of another field);
  `src/test/setup.ts` clears the drafts between tests.
  **New run never adopts an old output dir (T1, 2026-11-20)** — `create_experiment` moves a non-empty
  pre-existing `experiments/<id>` aside to `<id>.stale.<UTC stamp>[-n]` (`_archive_preexisting_experiment_dir`;
  nothing deleted; recorded as `config._output_dir_archived` and in `training_config.json`). Before, a fresh DB
  over an old DATA_DIR reused ids, so the status reconcile read the old `training_report.json` and marked the new
  run COMPLETED at once with the old losses, and the watcher lift-checked the old weights. Start / restart keep
  their own dir; an empty dir is reused. A failed move-aside (OSError) returns 500 with the structured envelope
  `error_code: OUTPUT_DIR_MOVE_FAILED` (nothing deleted); the optimizer candidate scan skips `*.stale.*` / `*.bak.*`. Test: `tests/test_experiment_output_dir_reuse.py`.
  **Id reuse guard (T3, 2026-11-21)** — `services/id_reuse_guard.py`, the same move-aside for every other
  id-keyed path. SQLAlchemy `after_insert` hooks (registered in `models/project.py` / `experiment.py` /
  `export.py`, so every creator is covered): a new Project moves `projects/<pid>/` + `exports/<pid>/` aside, a
  new Experiment moves `compressed/exp-<id>/` + `auto_rag/passage_reader/<id>.json` aside (recorded by
  `create_experiment` as `config._stale_artifacts_archived`), a new Export moves `exports/<pid>/<id>/` aside --
  all to `<name>.stale.<stamp>[-n]`; a failed move fails the create with `STALE_DIR_MOVE_FAILED`. Deletes move
  aside to `<name>.deleted.<stamp>` (never raise), only after the delete commits: `DELETE /api/projects/{id}`
  moves `projects/<pid>/` + `exports/<pid>/`; `DELETE …/training/experiments/{id}` moves the run's side
  artifacts (response key `side_artifacts_archived`; the service `delete_experiment` itself never moves them, and
  the output dir is still purged as before). `run_events` is an append-only audit log and is NOT purged: the
  readers (`list_run_events`, `list_run_events_for_run`, `build_timeline`) drop `exp-<id>` events older than
  the current run `<id>`'s `created_at` (`run_event_service.drop_events_predating_reused_runs`); a deleted run's
  events stay readable while no run holds its id. A rolled-back create keeps the folder its hook moved
  (renamed, never erased). Before, deleting the newest project and
  creating one handed the new project the old prepared split + manifest (SQLite reuses the highest id). Test:
  `tests/test_id_reuse_guard.py`.
  Sections: `TrainingModelEssentialsSection` / `TrainingMultiSeedSection` /
  `TrainingAdvancedPeftSection` (config columns), `TrainingValidationSection`
  (preflight), `CloudBurstPlanningSection` (owns its state; `key={projectId}`),
  `TrainingRunView` (one run), `TrainingRunsList`. A run that isn't running loads its
  metric history from `GET /training/runs/{id}/checkpoints` (the websocket
  only opens while running; a finished run's dashboard used to show empty
  tiles). Add new config fields to the
  hook, not as panel `useState`.
  **LoRA targets default to `"auto"`** (`services/lora_target_policy.py`,
  resolved in `train.py` from the loaded model's real parameter count):
  `all-linear` for causal-LM models ≤ 2B params (q/v alone under-fit
  SmolLM2-135M and Qwen2.5-1.5B), classic `q_proj`/`v_proj` otherwise; an
  explicit list or `"all-linear"` is never overridden. `target_modules` can be
  a string — don't `.join()` it blindly in the UI.
  **`gradient_checkpointing` defaults to `"auto"`**
  (`services/gradient_checkpointing_policy.py`): off ≤ 2B params (30 s → 19 s
  per default run on the GB10, same loss), on above — and on whatever the size
  when the longest tokenized training row (capped by max_seq_length) is >
  `AUTO_CHECKPOINT_MAX_SEQ_TOKENS` 1024 (`train._longest_row_tokens`; report
  `runtime_environment.gradient_checkpointing.sequence_tokens`); explicit bool honoured.
  Passage-prompt runs with no `use_lora` default to LoRA (`train._resolve_use_lora`,
  report `runtime_environment.use_lora`) — a 1.5B full fine-tune on ~1k-token passage
  prompts sat near 90 GB. Rows > `train.LONG_ROW_TOKENS` 1024 with no `batch_size` set train in
  micro-batches of 1 with the same effective batch (`_resolve_micro_batch`, after auto-epochs;
  report `runtime_environment.micro_batch`) — batch 4 × 2048 × 152k-vocab logits held a LoRA +
  checkpointing run at 55 GB. NB a run's training_config.json holds only the fields set, so an
  unset `use_lora` is a FULL fine-tune in train.py (the schema's True default isn't applied).
  The report's `runtime_environment` now also records `model_dtype`,
  `attn_implementation` (flash_attention_2 → `sdpa` fallback) and
  `optimizer_effective` (`paged_adamw_8bit` → `adamw_torch` without
  bitsandbytes) — the config's wishes silently fall back, the report is the
  truth.
  **CUDA context before the model load** — `train.py` creates the CUDA context
  (`_init_cuda_context_early`) right after `use_cuda` is resolved, before
  `from_pretrained`. On unified-memory GPUs a ~57 GB CPU load plus the weight
  files' page cache (not reclaimed by the driver) left too little free memory,
  and the context later failed with `CUDA error: out of memory` at
  `set_device`, before step 1. No-op without CUDA; a failure is a warning.
  Recorded as `runtime_environment.cuda_context_before_load`. Tests:
  `tests/test_train_cuda_context_early.py`.
  **Cancel stops the process (external runtime)** —
  `services/training_process_service.py`: the worker starts `train.py` in its
  own session and writes `training_process.json` {pid, pgid, /proc start
  time, command} in the run's output dir (removed on exit). `cancel_training`
  writes `cancel_requested.json`, revokes the Celery task (`terminate=False` —
  terminate is a no-op under `--pool=threads`), verifies the pid (start time +
  cmdline; a reused pid is never signalled), SIGTERMs the process group,
  SIGKILLs after `TRAINING_CANCEL_GRACE_SECONDS` (10), then commits CANCELLED
  at once. `cancel_status`: process_terminated / process_killed /
  process_not_found / process_mismatch / process_kill_failed / revoked. The
  worker skips spawning when the marker exists and kills its own child when
  it appears; `_monitor_external_training` keeps CANCELLED even on exit 0.
  `start_training` stores `copy.deepcopy(runtime_config)` — the same dict
  before and after `start_runtime` made SQLAlchemy skip the UPDATE, so
  `task_id` was never persisted. Verified live 2026-10-14 (run #68: cancel →
  process_terminated, train.py gone, GPU freed, stays CANCELLED). Tests:
  `tests/test_training_cancel_external.py`.
  **Resume from a checkpoint (real runs)** — `checkpoint_service.resume_from_checkpoint` forks a
  PENDING run; for a checkpoint dir on disk it sets `resume_from_checkpoint` = the dir's absolute path,
  which is the only resume key `train.py` reads (`_resolve_resume_checkpoint` → `trainer.train(resume_from_checkpoint=…)`).
  `_resume_from` steers only `_simulate_training_loop`. A real run (`_runtime.backend == "external"`)
  whose checkpoint is gone or not `resumable` (`training_service.checkpoint_dir_details`: needs
  `trainer_state.json` + weights; `has_optimizer_state` = optimizer.pt + scheduler.pt) → 409
  `checkpoint_not_resumable`. `_monitor_external_training` registers `checkpoint-<step>` dirs as
  Checkpoint rows (`_register_checkpoint_dirs`, losses / best flag from trainer_state) whenever there is
  no training report — killed / timed-out / crashed runs used to get no rows, so they could not be resumed.
  NB `start_training` writes `training_config.json` only when it is missing, so editing an existing
  experiment's config does not reach `train.py`; fork instead. Tests: `tests/test_checkpoint_resume_real.py`.
  **Why a real run failed** — `training_failure_service.describe_training_failure` builds
  `_runtime.failure` (`code` timeout|signal|exit|error, `message`, `last_step`, `total_steps` from
  SLM_METRIC steps / tqdm `n/N` / newest checkpoint's `trainer_state.max_steps`, `last_checkpoint_step`,
  `resumable_checkpoint_step`, `error_line` = last error-like line, metric/event/progress lines skipped).
  `_monitor_external_training(stop_reason="timeout", timeout_seconds=…)` (passed by `worker.run_training_job`)
  saves it on FAILED only (cancel → none; COMPLETED pops it) and emits a `training_<code>` RunEvent. All four
  codes (`training_timeout|signal|exit|error`) are in `models/reason_codes.py` — `emit_event` rejects an
  unregistered code and the emit is best effort, so a new failure `code` must be registered there too
  (`FailureCodesAreInTheTaxonomyTests` guards it). The
  Celery error, the worker's live `failed` status and the `training_start` Job error reuse `message`.
  UI: `RunFailureBanner` (TrainingRunView) with "Continue from step N" → resume-from. Tests:
  `tests/test_training_failure_reason.py`, `RunFailureBanner.test.tsx`.
  **Training time limit** — `training_time_limit_service`: `resolve_training_timeout(config)` = the run's
  `external_timeout_seconds` (60 s … 7 d, schema + preflight error) else `EXTERNAL_COMMAND_TIMEOUT_SECONDS`;
  `_start_builtin_external_celery` sends it as task kwargs `timeout_seconds` / `timeout_source` (tasks
  without them use the setting). Preflight warns (external_celery only) when the limit >
  `CELERY_VISIBILITY_TIMEOUT_SECONDS`. Worker: `TimeLimitProjector` (speed from the first seen step,
  progress from SLM_METRIC steps + tqdm n/N, checked every 30 s) → one warning: log line, WS
  `time_limit_warning`, `_runtime.time_limit_warning`, RunEvent `training_time_limit_projected`.
  Re-delivery guard: `tps.redelivery_skip_reason` — same task id in `training_task_done.json`
  (written in the worker's finally) or a live recorded process (`identify_process == match`) → task
  returns `{"status": "skipped"}` without spawning; a gone process still re-runs (crash recovery). NOT
  status-based: `start_training` only flushes RUNNING before dispatch, so the worker can see the old status.
  Tests: `tests/test_training_time_limit.py`, `timeLimit.test.ts`.
  `scripts/train.py` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  (`configure_cuda_allocator`, setdefault at the top of `main()`, report
  `runtime_environment.cuda_alloc_conf`): micro-batch-1 rows of many lengths made
  the default allocator reserve 33 GB for a < 20 GB working set (run #154).
  It loads train and validation JSONL in SEPARATE `load_dataset`
  calls (`_load_jsonl_splits`): one call over both files casts them to one Arrow
  schema and dies on different columns (an eval-only answer-key val file next to
  synthetic train rows killed run #154 on 2026-10-19; `tests/test_train_split_loading.py`).
  It runs as a standalone script (`python scripts/train.py`
  from the Celery worker), so it adds `backend/` to `sys.path` itself — its
  lazy `from app...` imports otherwise fail with "No module named 'app'"
  (`tests/test_train_script_standalone.py`). Real training needs the worker:
  `celery -A app.worker.celery_app worker --pool=threads --concurrency=2`.
  **Core-loop defaults in `scripts/train.py` (2026-09-28 audit fix)**:
  prompt→answer pairs beat a display `text` field (`_extract_prompt_completion`);
  QA-family rows are re-rendered with the tokenizer's chat template
  (`use_tokenizer_chat_template` default **True**, `_rewrap_prompt_completion_row`,
  matches `evaluation_service._apply_chat_template_if_present`); causal-LM
  loss is completion-only with an explicit, never-masked EOS
  (`_encode_causal_lm_example` + `CausalLMCompletionCollator` — don't go back
  to `DataCollatorForLanguageModeling`, it masks EOS when pad==eos);
  `auto_epochs` (default on, `services/training_epoch_policy.py`) sizes
  epochs to row count (target ~200 optimizer steps; small data drops gradient
  accumulation to 1 *before* adding epochs; ceilings 4 / 8 / 3 epochs for
  <100 / <1000 / larger — 108 rows → 8 epochs, 216 steps) — an explicit `num_epochs` disables it (schema
  validator). Regression net: `tests/test_training_correctness.py`
  (real SmolLM2 fine-tune must beat base on a held-out split; skips
  without torch / cached model).
  **Multi-turn chat rows: assistant-only loss (G8, 2026-10-27)** — a row whose
  `messages`/`conversations` (normalised like the chat adapter:
  `train._normalize_chat_messages` mirrors `data_adapter_service._messages_from_record`,
  a test pins both) has a system message, > 1 assistant turn or > 2 messages
  (`_multi_turn_messages`; trailing non-assistant turns trimmed) leaves
  `_adapt_record_to_text` with its messages as JSON in `chat_messages` (causal_lm only;
  every row of a split that has a messages column gets the column, "" when single-turn).
  Before, these trained as "role: content" plain text with loss on every token.
  `_encode_multi_turn_example` renders `apply_chat_template(messages)` and finds each
  assistant span by **prefix rendering** (start = len(render(messages[:i],
  add_generation_prompt=True)), end = len(render(messages[:i+1]))), so text the template
  emits after the content (Qwen/ChatML `<|im_end|>\n`, `<|eot_id|>`, `</s>`) is inside the
  span and trained; with a template no extra EOS is appended. Templates that append the EOS token only after the LAST message
  (Phi-3 style) are handled by an exact-suffix rule: when the prefix check fails, `through` ends with `eos_token` and
  `full.startswith(through[:-len(eos)])`, the span ends before that EOS and every assistant turn stays trained (no fallback; a
  template that rewrites earlier turns still falls back). Known final-turn-only families (counted in `mask_fallback_rows`): Qwen3
  think-block templates (earlier assistant turns are re-rendered without their `<think>` block) and gpt-oss channel templates. Tokens (fast-tokenizer offsets; slow →
  segment-by-segment) overlapping a span keep their label, all else -100 (system / user /
  tool / headers). A prefix that doesn't line up (template raises, rewrites history, a
  generation prompt unlike the rendered header) → mask only the final assistant turn
  (rfind) and count `mask_fallback_rows`. No template, or `use_tokenizer_chat_template:
  false` → "role: content\n" lines, span = assistant content + newline, and the FINAL assistant turn gets a trained EOS (as a
  single-turn row does; there is no template end-of-turn). Over
  max_seq_length → drop the oldest whole exchanges (user turn → next user turn), system
  kept, final exchange kept; still too long → row dropped. Exactly one user→assistant
  exchange with no system stays on the prompt→completion path, byte-identical (golden
  fixture `tests/fixtures/train_single_turn_golden.json`). Report: `loss_masking`
  `assistant_only` / `mixed:completion_only+assistant_only`, and `multi_turn` {rows,
  assistant_token_share, assistant_turns, truncated_rows, dropped_turns (messages),
  dropped_rows, mask_fallback_rows} at `training_report.multi_turn` +
  `runtime_environment.multi_turn`; `_monitor_external_training` copies it to
  **`experiment.config._runtime.multi_turn`** (what the UI reads). Simulate runs write the
  same key from `prepared/train.jsonl` with chars/4 ≈ tokens and `approximate: true`
  (`training_service._simulate_multi_turn_block`). Packed CPT, seq2seq, classification and
  multimodal paths don't use it, and neither does the `trl_sft` backend: it trains multi-turn rows on EVERY token (not changed).
  Dropped multi-turn rows get one warning (the generic "answer was cut off" warning counts only the other drops). The simulate
  block is computed for SFT `training_mode` only. Pairs files from an eval (`source`, `source_split`, `messages` columns) feed the
  DPO/ORPO loader through `_adapt_record_to_preference` (only prompt / chosen / rejected are read; the loader strips the prompt). ORPO: `_resolve_pairwise_trainer` falls back to
  `trl.experimental.orpo` (trl ≥ 1.0 dropped the top-level `ORPOTrainer`, so ORPO mode
  raised). DPO/ORPO preflight (2026-11-02) checks the config's `alignment_dataset_path` (project-relative, resolved like
  `start_training` does; missing / outside-project paths are errors) instead of `prepared/train.jsonl`, so a pairs file
  next to SFT splits no longer fails "Preference pair coverage 0%"; `capability_summary.dataset.alignment_dataset_path`
  labels the file checked (`tests/test_phase24_alignment_scaffold.py`). Tests: `tests/test_multi_turn_masking.py` (tiny in-process tokenizer
  `tests/_tiny_chat_tokenizer.py`; real SmolLM2 run skips without GPU/BREWSLM_REAL_TRAINING).
  **Same config → same weights** (2026-10-18): `train.py`
  `enable_deterministic_training` (config `deterministic`, schema default
  **True**) = strict `torch.use_deterministic_algorithms(True)` +
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` + cuDNN deterministic, before the first
  GPU matmul (also covers the token-classification dispatch). Why: the SDPA
  attention backward (mem-efficient + flash) sums with atomics by default —
  `set_seed` alone left the support-faq demo run at F1 0.2405 on most fresh
  stacks and 0.2216 once (never reproduced in isolation: 11 runs, GPU
  contention, CPU, OOM-retry configs and eval variants all ruled out).
  ~1.5× step time on SmolLM2 (10 s → 15 s); `deterministic: false` opts out.
  An op with no deterministic kernel → one unpinned retry (`retry_history`
  reason "deterministic kernels unavailable"), never a failure. Every
  `training_report.json` has `reproducibility` {seed, deterministic,
  cublas_workspace_config, train/val_file_sha256, `weights_sha256`} — compare
  that first when two runs' scores differ. Tests
  `tests/test_training_reproducibility.py` (the real two-run test trains
  SmolLM2 twice and asserts equal hashes; GPU or BREWSLM_REAL_TRAINING).
- **Continued pretraining (Wave 2c-1)** — documents-only projects (preset
  task_profile `language_modeling`) resolve to `domain_pretrain` unless the
  caller picked a mode (`continued_pretraining_policy.resolve_training_mode`;
  a profile's generic "sft" default doesn't count), with `CPT_DEFAULTS`
  (all-linear LoRA r64/α128, lr 1e-4, warmup .05, packing) only for unset
  fields — wired in `POST /training/experiments` + quickstart. `train.py`
  packs docs into `max_seq_length` blocks (`_pack_lm_blocks`, loss on all
  tokens) before auto-epochs sizing. Eval: `eval_type="perplexity"` (and any
  plain-text-only test split) → `_compute_perplexity` (perplexity / mean_nll /
  bits_per_byte); lift treats `_LOWER_IS_BETTER` metrics as improved when they
  drop. Real test: SmolLM2 CPT drops held-out ppl ~2.4 → ~1.2.
- **Pipeline plan refinement (Phase 1, deterministic)** —
  `pipeline_refinement_service.refine_pipeline_plan` is the post-data plan-fit
  lens: does the project's current plan (recipe / task shape / base model /
  target) suit the *measured* data? `build_cloud_safe_profile` assembles a
  **privacy-safe aggregate profile** (counts, distribution *shape*, severities,
  user-chosen config) — the **only** structure a future cloud-LLM strategy pass
  (Phase 2) may send off-box; it **never** carries ingested rows, gold answers,
  or even label names (whitelist of scalars; never a signal's nested
  `context.examples`). `assess_plan_health` rolls up deterministic plan↔data
  signals to a verdict (ready / attention / mismatch). `GET
  /projects/{id}/refine-plan` → `PlanRefinementCard` on
  `/project/{id}/training-config` (above `TrainingConfigGapsPanel`).
  **Phase 2 (cloud strategy pass)** — `run_cloud_strategy_pass` sends *only*
  the `cloud_safe_profile` to a configured model and gets back a strategy
  (`plan_delta` + `directional_config` + `data_gaps` + rationale). `validate_strategy`
  (pure) is the trust gate: it clamps `plan_delta` to the known recipe/task/size
  menus, keeps only `directional_config` kinds that map to real
  `apply_patch_kind`s (numbers stay deterministic), and **drops any data-gap the
  deterministic profile doesn't independently evidence** (`_data_gap_supported`) —
  the LLM can explain a gap, never invent one. Best-effort with deterministic
  fallback + provider resolution `_resolve_strategy_config` (PLAN_REFINE_* env →
  project secret → ANTHROPIC/OPENAI env), supporting anthropic/openai/**deepseek**/
  **qwen** (the last two via `cloud_llm_service`'s OpenAI-compatible path + base
  URL). Injectable `strategy_fn` (like probe_runner's judge_fn) → tests never hit
  the network. Cached by data-profile hash in `runtime_config["plan_refinement"]`.
  Billable call is `POST /projects/{id}/refine-plan/cloud` (the GET stays free +
  surfaces a cached result). `PlanRefinementCard` shows a "Get AI strategy" CTA
  when a provider's configured + renders the validated recommendation.
  **Phase 3 (accept/apply)** — `apply_strategy_refinement` applies *selected*
  items of the **cached, validated** refinement (client picks which, never
  injects new ones): `plan_delta` → `apply_pipeline_recipe_blueprint` /
  `save_project_dataset_adapter_preference` / `base_model_name` /
  `runtime_config["rag_first"]`; `directional_config` → the gap engine's
  `apply_patch`, which **only lands when the scanner currently flags that gap**
  (a second deterministic guardrail). `training_mode` / `max_seq_length_raise` /
  `stratify_split` surface as `manual`. All reversible; applied items stamped on
  `runtime_config["plan_refinement"]["applied"]` + surfaced on the GET.
  `POST /projects/{id}/refine-plan/apply` (body picks `plan_delta_fields` /
  `directional_kinds`, omit to accept all); card has an "Accept & apply" button
  → "Applied: …" state. See the privacy-invariant, validation-gate, and apply
  tests in `tests/test_pipeline_refinement.py`.
- **Training Config Gaps** — `training_config_gap_service.scan_training_config_gaps`
  is the training-side parallel to `data_health_service`: given
  (project, recipe, labelled-row count, effective `TrainingConfig`) it
  emits severity-scored signals for base-model sizing, eval cadence,
  epochs-vs-rows memorisation risk, warmup-vs-LR loss-spike risk,
  **max_seq_length truncation rate (chars/4 approximation), and
  tokenizer OOV % (byte-fallback aware via defensive
  `AutoTokenizer.from_pretrained`)**.
  `TrainingConfigGapsPanel` renders the report on `/project/{id}/training-config`;
  Coach training stage adds a single roll-up nudge
  (`training:config-gaps-rollup`) deep-linking to the panel.
  **Phase 2 (one-click remediation):** signals with a safe patch carry
  an `apply_patch_kind` field (`eval_steps_recommend`,
  `num_epochs_recommend`, `warmup_ratio_recommend`). The Apply button
  on each row opens `TrainingConfigPatchPreviewModal` →
  `POST /training-config-gaps/patch/{preview|apply}` writes a partial
  dict to `project.runtime_config["training_config_overrides"]`. The
  gap scanner overlays that block onto `TrainingConfig()` defaults so a
  re-scan after Apply flips the signal to ok. `TrainingPanel` reads
  overrides on mount via `GET /training-config-gaps/overrides` and via
  the `brewslm:training-overrides-applied` DOM event for same-page
  sync — `applySuggestedConfig` pipes the dict into the form so the
  visible config matches what the trainer will use. See `ROADMAP.md`
  Epic E0.
- **Distillation (offline KD)** — `services/distillation/`: slice 1
  captures a teacher's top-k logprobs (`teacher_capture.py`, `POST
  .../distillation/capture` → bg task) to
  `data/projects/<id>/distillation/teacher_capture.jsonl`; slice 2 trains
  `training_mode="distillation"` via the pure `kd_loss.py`
  (`α·CE+(1−α)·T²·KL`) + `kd_trainer.py` offline trainer (wired in
  `scripts/train.py`, recipes `recipe.kd.*`); slice 3 reports
  `quality_retained=student/teacher` (`student_teacher_comparison_service.py`,
  `StudentTeacherComparisonPanel`). Same-tokenizer assumption. See
  `slm-docs/docs/workflows/distillation.md`. **API contract** (2026-11-12):
  `TrainingMode.DISTILLATION` ("distillation"; Postgres enum value added by
  `20261112_0052`, SQLite needs nothing) and `TrainingConfig.distillation_offline`
  / `distillation_capture_path` / `distillation_offline_top_k` (defaults False /
  "" / 8 = train.py's defaults for absent keys) — `POST /experiments` used to 422
  the `recipe.kd.*` patches and drop the offline keys. Passed through as-is (no
  mode↔flag normalisation; train.py and `_is_distillation_run` OR them). A
  model validator 422s offline KD + `distillation_enabled` (train.py refuses
  the pair at launch). `training_service.create_experiment` resolves
  `distillation_capture_path` (`resolve_offline_kd_capture_path`: relative →
  project dir, symlinks / `..` followed) and requires it inside
  `DATA_DIR/projects/<id>/` — no other project's capture — then stores the
  resolved path (`CapturePathError` → 422). `distillation_offline_top_k` ≤
  `MAX_CAPTURE_TOP_K` (20, the capture API's own bound). The SFT data gate
  (`TARGET_REQUIRED_MODES`) doesn't run for this mode. Tests:
  `tests/test_offline_kd_experiment_api.py`.

## Code-findings: chat template, not a handler wrap (G4)

- code-findings rows train AND evaluate through the tokenizer chat template (Coder-Instruct base). The prompt
  (`code_findings_prompt.build_code_findings_prompt`) deliberately starts with none of
  `train._WRAPS_OWN_PROMPT_PREFIXES`, so `_rewrap_prompt_completion_row` re-wraps the adapter's
  `source_text`/`target_text`; held-out eval applies the same template (`_apply_chat_template_if_present`).
  Keep it that way: a new prefix would make the trainer pass the row through un-templated.
- `StructuredExtractionHandler.wraps_own_prompt(ctx)` is mode-aware: False for `finding_set`, True for
  field_match / span_set. Call sites use `eval_task_handler_service.handler_wraps_own_prompt(handler,
  manifest)` (evaluation, teacher capture, train.py KD). The prompt is returned stripped because the
  trainer strips `source_text` and eval does not; train and eval prompts are byte-identical (tested).
- The prompt lists `output_schema.prompt_labels` (taxonomy ids, <= 80) - the adapter gets the same list as
  `adapter_config["finding_labels"]`, injected in `dataset_service.combine_datasets`. Without a taxonomy
  neither side lists labels. Offline distillation capture still sends the raw code row (not this prompt):
  not supported for code-findings yet.
- Training preflight treats `path` as a media reference only with a media extension (source-file paths on
  findings rows were read as missing images).

## Row system message in training (hardening Phase 2, 2026-11-19)

- A row's `row_context.system` reaches `train.py` as `system_prompt` (data prep, `row_context_service`). Chat-wrapped
  rows render it as the system turn (existing `_rewrap_prompt_completion_row` path). New: a wraps-own-prompt row
  (classification, extraction, ...) with `row_context.system` (carried as the `row_context_system` column, added only
  when the split has a `row_context` column) gets `_render_system_plain(system, source_text)` (copy of
  `row_context_service.render_system_plain`, pinned by `test_row_context_service.py`), matching held-out eval. A
  legacy `system_prompt` alone on such a row passes through unrendered, exactly as before (golden case
  `classification_legacy_system`, byte-identical to df7ffea).
- Prepared rows carry `row_context` as a JSON string (Arrow-safe; `agent-notes/data.md`); `_row_context_system`
  parses it (an object is still accepted).
- A row's `row_context.output_schema` (Phase 4) is rendered by data prep, not `train.py`: extraction rows get it in
  the adapter-wrapped `source_text` (passed through as a wraps-own-prompt row), qa-handler rows in `question` /
  `source_text` (block + blank line + bare question). `train.py` needs no change; parity is pinned by
  `test_row_context_output_schema.py`.
- `datasets>=4.8` is pinned in `backend/requirements-base.txt` (every other requirements file, the Dockerfiles and CI include it): on 4.7.0 a JSONL whose first row has a key a later row lacks raises `KeyError`, which hits splits where only some rows carry `row_context`.
- Multi-turn chat rows (`_multi_turn_messages`): `row_context.system` becomes the leading system turn
  (`_with_leading_system`, replacing one the messages already have; copy of `rcs.with_leading_system`). Whether a row
  takes the chat path is decided on its own messages, so a single user->assistant exchange stays on the
  prompt/completion path. Rows without `row_context` are unchanged (`test_row_context_golden.py`). The
  `use_tokenizer_chat_template=false` preset path does not render a prompt/completion system message (as before for
  passage prompts).

## Simulated-run UI fixes (2026-11-23)

- Simulate runtime writes every streamed point to `<output_dir>/simulated_metrics_history.json` (every 10 steps + at the end); `GET .../runs/{id}/checkpoints` returns it as `metrics_history` and a finished run's chart prefers it over the sparse checkpoint rows (real runs: `metrics.jsonl` since phase 7i, below).
- The `training_start` watcher takes `max(latest checkpoint step, last history step)`, so the bell tracks the Train page for simulate runs (real runs: `live_progress.json`, app-fix slice 2 below).
- Preflight skips the bitsandbytes optimizer note when the runtime is `builtin.simulate` (on other runtimes it is a quiet `notes` line since app-fix slice 3); the launch confirm shows "Simulated: no GPU used" instead of GPU-hours / USD / CO2.
- On running -> completed: `CheckpointsPanel` re-fetches (Run status), and Runner output drops stale tqdm lines and ends with "Run completed." (`finalizeRunnerLogs`).

## Real-run epoch total + final loss curve (phase 7i, 2026-11-23)

- **Epoch total**: `auto_epochs` can make the trainer run a different number of epochs than the form's
  `config.num_epochs` (Support FAQ demo, 108 rows: 8 epochs / 216 steps on a form that said 3, shown as "2.96 / 3" …
  "8.00 / 3"). The epoch counter itself was right; the total was the stale form value. `scripts/train.py`'s
  `StreamingMetricCallback.on_train_begin` emits `SLM_EVENT {"event": "epoch_plan", "num_epochs", "total_steps"}`
  (`_epoch_plan_event`: `args.num_train_epochs`, or the trainer's own count under a `max_steps` cap). The worker
  (`worker.py`) relays it as `{"type": "epoch_plan", "payload"}` (the WS route forwards it), logs "[event] training
  plan: …", and saves `Experiment.total_epochs` / `total_steps` from its wait loop
  (`training_epoch_plan_service.record_epoch_plan`, best effort). The Train page's total is
  `trainingPanelUtils.runTotalEpochs(run)`: `total_epochs` first (live plan, then the end-of-run report), the form
  value only before the trainer reports. **One rounding rule** (fix pass): the total is the plan rounded UP to a
  whole epoch everywhere — `epoch_total` for the live plan and the end-of-run report (`training_service` used to
  floor `report["epochs"]`), `Math.ceil` in `runTotalEpochs` and the websocket handler — so a step-capped 2.5-epoch
  plan reads "2.50 / 3" live and after a reload. Results › Compare's "Epochs / Batch" row reads the same total
  (`total_epochs` from `/training/compare`, config `num_epochs` for older runs; it showed the form's 3 for a run
  that trained 8). Tests: `test_epoch_plan_recording.py` (seeded run + `record_epoch_plan`; the worker task relays
  and saves a fake trainer's `epoch_plan` line), `ExperimentCompare.test.tsx`.
- **Prefill precedence (phase 7k, 8b)**: the prefill from the latest run waits for the saved-overrides fetch
  (`overridesSettledFor === projectId`) and applies `{...latest.config, ...savedOverrides}` in one fill, so a saved
  `lora_r` override wins however the two requests race (it used to lose when the overrides answered first). The base
  model comes from the latest run unless the overrides name one. `applySuggestedConfig` sets only the keys a fill
  names. Test: `TrainingPanel.draft.test.tsx` ("8b").
- **Finished-run wording (phase 7k)**: `TrainingRunView.runEpochState` says "All N epochs completed" only when a
  completed run reached its total, else "Finished / Failed / Cancelled after 2.50 epochs"; the loss tiles read the
  last logged loss (`lastLoss`), falling back to `final_train_loss` / `final_eval_loss`.
- **Seed-group watcher (phase 7k)**: the `training_start` watcher of a seed-group leader (it never trains itself)
  reads its seed runs (`_seed_group_watch_rows` / `_seed_group_progress`): "seed 2 of 3 · step 40/216"; its result
  adds `seed_runs` + `n_seeds` with `total_steps: null`; title "Train · seed group #N (3 seeds) · <base>". The bell
  reads "3 seeds · 216 steps each" and never prints "0 steps". Test: `test_seed_group_watcher.py`.
- **Auto epochs survives the prefill (fix pass, bug predates 7i)**: Train → Results → Train prefills the form from the
  latest run's stored config (`applySuggestedConfig`), which turns the profile-defaults switch off — so every field
  was sent, incl. `num_epochs: 3, auto_epochs: false` + the stored gradient accumulation (a 108-row run trained 21
  steps instead of the planned 216, and the "Auto: scaled to your dataset size" hint vanished, with no edit). Now a
  fill reads auto epochs the way `train.py` does (`auto_epochs` when named, else on unless the config names
  `num_epochs`; a fill naming neither — a gap-panel override — leaves it as it was, tracked synchronously in
  `useTrainingConfigForm.autoEpochsOnRef`) and, while on, sets `keepAutoEpochs` and does not mark `num_epochs` /
  `gradient_accumulation_steps` touched; `buildTrainingConfigPayload` then sends neither (the all-fields draft
  snapshot records `auto_epochs` instead, and the draft diff ignores that key). An epochs edit is explicit for good
  (`keepAutoEpochs` off), and turning the defaults switch by hand still means "send what the form shows". The
  waiting-run reuse check counts every field the form can show (`allFields` keys), since the body now leaves those
  three out. Test: `TrainingPanel.autoEpochs.test.tsx`.
- **Final loss curve**: `GET .../runs/{id}/checkpoints` `metrics_history` now comes from
  `training_service.read_run_metrics_history`: a simulate run's streamed file, else the trainer's
  `<output_dir>/metrics.jsonl` (HF `log_history`, written by `train.py` and `train_token_classification.py`). `loss`
  rows → train-loss points, `eval_loss` rows → eval points, the end-of-run summary row (`train_runtime` + run-average
  `train_loss`) skipped as it is live (the worker's `_parse_training_metric_line` skips it too, SLM_METRIC or brace
  line, so it never reaches the websocket as a metric), NaN / inf dropped, > 2000 rows thinned evenly (eval points and the last
  train point kept). A finished real run's chart no longer collapses to its checkpoint rows. Tests:
  `test_run_epoch_plan_and_history.py`, `TrainingPanel.finishedRun.test.tsx`, `trainingPanelUtils.test.ts`.
- **Counter jump at completion**: the live log parser (`trainingPanelUtils.parseMetricFromLogLine`, legacy brace-line
  path) read train.py's final `{"status": "completed", "report": {…}}` line as a metric (its first checkpoint's
  `"epoch": 3`, `"step": 100`), so the counter jumped back to "3.00 / 8 · Epoch 4 running" for a poll as the run
  finished, and the end-of-run summary row added the run-average `train_loss` as a point. Brace lines that are JSON
  with nested values, and rows with `train_runtime`, are not metrics. Verified on a real run (scratch stack,
  2026-11-23): "0.74 / 8" … "8.00 / 8", no jump; final curve 10 train + 3 eval points (all logged).

## Local runtime + "Quick real run (CPU)" (phase 7l, 2026-11-24)

Goal: a user with no GPU gets a real before/after verdict in the first session, with no Redis / Celery. Opt-in only:
defaults unchanged (`TRAINING_BACKEND=external`), GPU servers never see the card, simulate stays ("look around only").

- **Runtime `builtin.local_process`** (`training_runtime_service._start_builtin_local_process`, alias
  `TRAINING_BACKEND=local`, or per run `training_runtime_id: builtin.local_process`): renders the same
  `train.py` command as the external runtime (`_render_training_command`) and runs it in the backend process
  (`training_local_runtime.launch_local_training` → asyncio task, strong refs in `_LOCAL_RUNS`). The subprocess
  wait loop is shared with the Celery worker: `training_command_runner.run_training_command` (moved out of
  `worker.py`; the worker passes a Redis-publish callback, the local runtime passes `training_service.broadcast_event`
  straight to the run's websockets; the WS route skips the Redis `log_stream_loop` for local runs). The runner
  waits for the start request to save `_runtime.runtime_kind == "local_process"` (30 s handshake) before reading
  state. Process group / cancel marker / `training_process_service` are the same as the worker path; cancel skips
  the Celery revoke. **One local run at a time per backend process** (`ensure_local_capacity` → 409 "already
  running"); the slot is reserved synchronously right after the check (`_RESERVED`, part of
  `active_local_run_ids`) and `start_training` (a thin wrapper over `_start_training`) gives it back on every exit
  (`release_local_reservation`; a launched run is tracked by its runner task). A **seed group** on the local runtime
  is refused up front (400: "trains one run at a time") — its children could never all start. The runner's start
  handshake waits for status RUNNING **and** `_runtime.local_task_id == ` its task id (a re-start of a failed run
  already carries `runtime_kind`); on its 30 s timeout it returns without spawning. If the local runner leaves
  mid-run (exception / task cancelled), `run_training_command(stop_process_on_error=True)` stops `train.py` before
  clearing its record (the worker keeps the old behaviour: a live process outlives a worker restart by design).
  `broadcast_event` iterates a copy and removes dead sockets only when still registered. Startup sweep `sweep_orphaned_local_runs` (in `main.py` lifespan) terminates a recorded process group
  and marks a still-RUNNING local run FAILED (`_runtime.orphaned_local_run`): a server restart or `--reload` stops
  local runs.
- **`max_steps`** (TrainingConfig, opt-in, ge 1; `train.resolve_max_steps`): caps the HF trainer; the report's
  `epochs` is the trainer's actual `state.epoch` and it records `max_steps`. The token-classification script
  ignores it. A step-capped run never gets the auto eval cadence (`eval_steps_auto`, S7-e): it keeps the stored
  `eval_steps` / `save_steps`.
- **Preset** (`run_preset: "quick_cpu"`; the frontend's `QUICK_CPU_PRESET` in `components/training/quickCpuRun.ts`,
  laid over the form's own body, minus `parallel_seeds`): `training_mode: sft, max_steps: 60, use_lora: true,
  optimizer: adamw_torch, num_seeds: 1, seeds: null, training_runtime_id: builtin.local_process,
  auto_lift_max_new_tokens: "auto"`. The three new schema keys are
  dropped from dumps when unset (`model_serializer(mode="wrap")`), so every other stored config is byte-identical.
  Preflight (`quick_cpu_run_service.quick_cpu_guard`) blocks a quick run on a base model over 0.5B params and warns
  when the size is unknown.
- **Plan endpoint** `GET /projects/{pid}/training/quick-cpu-run?base_model=` (`quick_cpu_plan`): torch / CUDA
  probe (the preflight one), params (local config, then the name), test rows, scored rows, the auto token budget,
  an estimate range (`estimate_minutes`, constants calibrated from the measured run below — a heuristic), and
  `local_run_in_progress`. **Train** shows `QuickCpuRunCard` above the form only when `cuda_available` is false; it
  explains what blocks it (no torch, no base model, model too big, a local run in progress, no test split). Start →
  the launch confirm (`PreRunConfirmModal` `cpuNote`, no GPU cost estimate) → create + start one run; the form is
  untouched and the prefill ignores preset runs. Overview's next step adds "No GPU here? Try a quick real run on
  CPU" at the Train stage on a server without CUDA.
- **Lift token budget** (`post_training_eval_service.lift_max_new_tokens`): `auto_lift_max_new_tokens` on the run
  config, else `runtime_config.auto_lift_max_new_tokens` on the project, else `AUTO_LIFT_EVAL_MAX_NEW_TOKENS`.
  `"auto"` = the test split's longest answer (`row_answer_text`, a port of the frontend's `rowAnswerText`) / 4
  chars per token × 1.25, floor 64, cap 256. The source is recorded (`run` / `run_auto` / `project` /
  `project_auto` / `setting`) with `max_new_tokens` on the lift result. Only when a run / project set the budget
  (source not `setting`) is the cached base-model result reused just when its recorded budget matches (a result
  without a record stands only for the setting default); a run without the keys reuses exactly as before 7l — so
  it can reuse a base result a quick run scored with its own (smaller) budget.
- **Wording**: the watcher and lift results carry `run_preset` + `max_steps` (`quick_run_fields`); the bell
  prefixes "Quick run (60 steps on CPU)"; the Verdict card's built-in line adds "Quick run: 60 steps on CPU, scored
  on N test rows (max M new tokens). A real before/after on a small set: it shows direction; the line below says
  what N rows can detect." and always shows the evidence sizing line. No extra gating: "beyond noise / holds" comes
  only from the paired evidence.
- **Measured** (support-faq demo, SmolLM2-135M-Instruct, 21 test rows, 8 threads at nice 19, no GPU, fresh
  DATA_DIR, no judge model, base model already in the HF cache, ARM workstation): **project → verdict
  3.1 min** (185 s) — training 90 s (trainer 82 s for 60 steps), lift check 93 s, 80 new tokens auto budget;
  f1 0.100 → 0.130, "within noise" on 21 rows (as expected: direction, not proof). A first run with a local judge
  model auto-picked took 4.5 min. The estimate constants are fitted to this run; a first download of the base
  model adds its own time.
- Tests: `test_local_process_runtime.py` (fake trainer: completion + WS relay + lift budget, cancel, 409, startup
  sweep, size guard, plan endpoint, helpers), `test_post_training_lift_eval.py` (auto budget + cache),
  `QuickCpuRunCard.test.tsx`, `TrainingPanel.quickCpu.test.tsx` (payload snapshot = exactly the preset keys),
  `quickCpuRun.test.ts` (bell), `VerdictCard.test.tsx` (phase 7l block), `ProjectOverviewPage.test.tsx`; real:
  `LocalRuntimeQuickRunTests` in `test_real_training_path.py` (agent-notes/testing.md).

## App fixes slice 2: the Train page shows what the trainer did (2026-11-30)

- **Why this plan reads the trainer (I)**: `train.py`'s `epoch_plan` event also carries `batch_size`,
  `gradient_accumulation_steps` and `gradient_checkpointing` from the trainer's own `TrainingArguments`
  (`_trainer_settings`; auto epochs forces accumulation to 1, `gradient_checkpointing: "auto"` resolves at load),
  and the end-of-run report writes the same block as `trainer_plan`. `record_epoch_plan` saves it as
  `config._runtime.trainer_plan`; `_monitor_external_training` copies the report's block there too
  (`training_epoch_plan_service.trainer_settings_from`). `WhyThisPlanPanel`'s Memory budget prefers it ("as trained"),
  else the form values ("from the form"); grad checkpointing reads "auto" until the trainer reports (it showed "on"
  for the string "auto"). The Runner output's plan line adds "batch 4 x 1 accumulation, grad checkpointing off".
- **Bell on real runs (D)**: the command runner (worker and local runtime) writes the last streamed `SLM_METRIC`
  step / train loss / epoch + the plan's total to `<output_dir>/live_progress.json` from its 2 s wait loop
  (`training_service.write_live_progress`, atomic; cleared before a (re)start in the same dir). The
  `training_start` watcher reads it (`read_live_progress`) after the checkpoint rows and the simulate history:
  a newer step moves the bell ("step 40/216 · loss=1.5000") and its loss replaces the checkpoint's; its total fills
  in before the plan is saved. It never moves the step back. The runner's own tracked step
  (`training_command_runner.track_live_metric`) restarts on an `attempt_start` / `oom_retry` /
  `determinism_fallback` event or a sharp drop (below half and >= 5 steps lower): an in-process retry starts at 0
  (review round). Tests: `test_watcher_live_progress.py`,
  `test_local_process_runtime.py` (the runner leaves the file).
- **Cost estimate follows the runtime (A + B)**: `estimate_training_cost` resolves the run's runtime
  (`resolve_training_runtime_id`, so `auto` follows `TRAINING_BACKEND`) and returns `runtime_id` + `simulated`.
  `builtin.simulate` → `simulated: true`, zero hours / USD / CO2, `pricing.source: simulated`; the launch confirm and
  Why this plan show "Simulated: no GPU used" instead of numbers (the confirm already did for a named simulate
  runtime, not for `auto` on a simulate server). `builtin.external_celery` / `builtin.local_process` run on this
  server: `usd 0`, `pricing.source: local_hardware`, shown as "$0 · local hardware" / "Runs on this server: no
  hourly charge" (time + CO2 estimate kept). Any other runtime prices by target profile as before (the catalog rate
  for server targets). Tests: `test_cost_estimate_runtime.py`; `test_phase69_cost_estimator.py` patches
  `_resolve_runtime_id` to `None` to keep covering target-profile pricing; `PreRunConfirmModal.test.tsx`,
  `WhyThisPlanPanel.test.tsx`.
- **Simulated run length (H)**: a simulate start counts the run the real trainer would plan for the prepared train
  rows (`training_service.simulated_run_plan`: auto epochs read the way `train.py` reads them, batch, accumulation,
  a `max_steps` cap; total via the scanner's `_approx_total_steps`) and saves it as `total_epochs` / `total_steps`;
  the loop gets it as `config._simulated_plan` (runtime context only, not stored) and plays that many steps (108
  rows: 8 epochs / 216 steps, was 3 x 100 = 300). No train file → the old 100 steps per epoch. Real runs unchanged.
- **Cancel keeps the streamed curve (S7-d)**: the history fetch after a run stops replaced the live points with an
  empty list when nothing was saved yet (a real run cancelled before its first checkpoint; `metrics.jsonl` lands at
  the end), so the counter fell back to "— / 8". `trainingPanelUtils.metricsAfterHistoryFetch` keeps this run's
  streamed points when the fetch is empty.
- **Eval cadence nobody chose (S7-e)**: run create (`api/training.py` `_mark_eval_cadence_auto`) stores
  `eval_steps_auto: true` when the body names neither `eval_steps` nor `save_steps` and no profile default set them
  (an `eval_steps_auto` the body names wins; `false` is dropped; the key is left out of dumps when unset, so older
  and explicit configs are unchanged). `train.py`'s `on_train_begin` then sets `state.eval_steps = state.save_steps
  = max(25, ceil(planned steps / 10))` (`training_epoch_policy.auto_eval_cadence`: only ever below the stored
  values, never below `AUTO_EVAL_MIN_STEPS` = 25, and a run of at most 50 planned steps keeps the stored values;
  both together so `load_best_model_at_end` still finds every best checkpoint; recorded as
  `runtime_environment.eval_cadence` and a log line). A 216-step run checks every 25 steps (8 points, was 2). A
  step-capped run (`max_steps`, incl. the `quick_cpu` preset) is never marked auto at create (a named
  `eval_steps_auto` is dropped too) and `train.py` ignores the flag on such a config, so a 60-step quick run keeps
  its stored cadence instead of validating + checkpointing every 6 steps (review round). The
  config-gap scanner reads the same cadence when the overrides name no `eval_steps` (`_effective_eval_steps`), so it
  no longer warns about a cadence the trainer will fix; tests that exercise the eval-cadence patch seed an explicit
  `eval_steps: 100` override. The Train form leaves both fields out after a prefill from an auto-cadence run
  (`keepAutoEvalCadenceRef`; a saved override or an edit of either field is sent as given) and shows "Auto: about
  10 checks over the run (..., never more often than every 25 steps)" under Eval Steps. `train_token_classification.py` ignores the flag. Tests:
  `test_simulated_run_plan_and_eval_cadence.py`, `test_training_config_gap_service.py`,
  `TrainingPanel.evalCadence.test.tsx`.

## App fixes slice 3: simulated-run polish and no absolute paths (2026-11-30)

- **Preflight `notes` (C)**: `run_training_preflight` returns a `notes` list next to errors / warnings / hints: quiet
  info lines for a fallback that applies by itself. `paged_adamw_8bit` (the kept default) without bitsandbytes is a
  note ("the trainer uses adamw_torch instead (no action needed)"), no longer a warning on every run;
  `TrainingValidationSection` shows them under "Notes". Not on `builtin.simulate`.
- **Simulate has no precision warnings (G)**: no "bf16 requested ..." / "flash_attention requested ..." warnings on
  `builtin.simulate` (it never loads a model). Real runtimes unchanged.
- **No absolute paths in preflight (K)**: a missing split reads "No prepared training data yet
  (prepared/train.jsonl). Run the split in Data → Split before starting training." (still blocking on a real
  runtime, a warning on simulate); the val warning is "No validation split (prepared/val.jsonl)" and only shows once
  a train split exists. `dataset_contract_service` / `alignment_service` messages name `prepared/train.jsonl` (or
  the pairs file's name) too. `capability_summary.dataset` keeps the absolute paths (data, not shown).
- **Checkpoint paths (J)**: `serialize_checkpoint` adds `display_path` (`checkpoint_display_path`: relative to
  `DATA_DIR/projects/<id>/`, e.g. `experiments/34/checkpoints/step-100.json`; outside `DATA_DIR` the last two
  parts); `path` stays absolute for API / CLI callers (deliberately kept — the UI never shows it). `CheckpointsPanel`
  shows `display_path`
  (`checkpointShownPath`; an older backend without it: last two parts of `path`).
- **Run names in local time (S7-i)**: the form's blank-name default and the quick CPU run use
  `runNameStamp()` (`run-YYYY-MM-DD-HHMM`, browser local time; was UTC). Retrain from feedback
  (`POST .../alignment/retrain-from-feedback`) names its run with `_retrain_from_feedback_run_name()` in the server's
  local time; it used `datetime` / `timezone` without importing them, so every call 500'd (NameError).
  Slice 4C: it then called `create_experiment(..., experiment_data=...)` (no such keyword: TypeError, 500) and
  wrote its audit record to `experiment.metadata_`, a column Experiment does not have (silently lost). It now passes
  name / base model / config / mode positionally (ValueError -> 400) and stores the audit record in
  `config["_audit"]` (`source`, `playground_rows`, `rows_after_filter`, `quality_threshold`, `recipe_id`,
  `composition_report` with paths relative to the project folder via `portable_paths`; no migration). The stored
  config is the validated `ExperimentCreate.config.model_dump(mode="json")` (+ `train_file`, not a TrainingConfig
  field), not the raw recipe dict. Underscore config keys survive config rewrites and are ignored by comparison.
- **Manifest prompt format (S11-e)**: `serialize_training_manifest` adds `chat_template: {used, preset, source}`
  (`training_manifest_service.effective_chat_template`): `used` is "tokenizer" when the trainer wrapped rows with the
  tokenizer's own template (causal-LM + `use_tokenizer_chat_template` not off), "raw_prompt" when the run recorded the
  tokenizer had none, else the preset; a finished run's `training_report.json` (`chat_template_rewrap`) wins
  (`source: training_report`) over the config (`source: config`). `resolved_config.chat_template` keeps the preset
  (a rerun reads it).
- **Doctor and `CUDA_VISIBLE_DEVICES` (S0-2)**: `readiness_service` queries `nvidia-smi` for index + uuid and
  lists only the GPUs `CUDA_VISIBLE_DEVICES` leaves visible (index or `GPU-` uuid prefix); set but empty / `-1`
  → WARN "hides every GPU nvidia-smi sees; training in this process runs on CPU" (also a plain index nvidia-smi
  doesn't list). Ids this check can't match — MIG ids, PCI bus ids, a `GPU-` uuid no line starts with — stay `pass`
  with `level: "info"` and say "visible devices not resolvable" (CUDA may still use them; review round).
- **CPU-only install (S0-1)**: README, `backend/requirements.txt`, slm-docs quickstart + install say Linux PyPI
  `torch` is the CUDA build and give `pip install torch --index-url https://download.pytorch.org/whl/cpu` first.
- Tests: `test_preflight_quiet_notes.py`, `test_checkpoint_display_path.py`, `test_readiness_cuda_visible.py`,
  `test_retrain_from_feedback_name.py`, `test_manifest_chat_template.py`, `test_phase65_training_manifest.py` (key
  set), `test_sprint1.py` (nvidia-smi output shape); `TrainingValidationSection.test.tsx`,
  `CheckpointsPanel.test.tsx`, `trainingPanelUtils.test.ts`.
