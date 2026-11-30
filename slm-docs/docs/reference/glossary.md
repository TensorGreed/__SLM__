---
sidebar_position: 4
title: Glossary
---

# Glossary

Every term you'll encounter, alphabetised. Use Cmd-F.

## Adapter

The mapping layer between your raw row shape and BrewSLM's canonical record (`{"text": ..., "messages": [...], ...}`). Adapters can be built-in (`qa-pair`, `chat-messages`, `structured-extraction`, `preference-pair`, `default-canonical`, `auto`) or plugin-defined. See [Adapter examples](../getting-started/adapter-studio-examples.md).

## Answer key

The rows you write (or approve) with the correct answer, so BrewSLM can score the model against them. The UI shows two:

- **Practice answer key**: rows you score against while you iterate. API name: `gold_dev` (`DatasetType.GOLD_DEV`), stored at `data/projects/{id}/gold/gold_dev.jsonl`.
- **Final answer key**: the rows you keep untouched for the final grade. API name: `gold_test` (`DatasetType.GOLD_TEST`).

The **Gold Evaluation Dataset** card on **Data** → **Labels** edits it; the answer key is never a default training source. API name: *gold set* (`/api/projects/{id}/gold/...`, the gold workbench routes). See [Gold set](#gold-set) for the two editing surfaces.

## Artifact

Any persisted output a downstream stage might depend on — a cleaned dataset, a checkpoint, an export bundle. Tracked in `artifact_records` with a `schema_ref` like `slm.checkpoint/v1`. See [Projects + artifacts](../concepts/projects-and-artifacts.md).

## Autopilot

The planner that turns a plain-language brief into a full pipeline plan (adapter, model, training preset, eval pack, target). v3 persists a decision log, snapshots state for rollback, and supports strict mode. See [Newbie Autopilot](../workflows/newbie-autopilot.md).

## Base model

The pretrained model you fine-tune from. Registered in the Universal Base Model Registry (one row per HF id), with per-project compatibility scoring.

## Beginner mode

Per-project flag (**Settings** → **Start advanced sections collapsed**) that only decides whether some advanced sections of a page start collapsed. It hides no navigation, and it hides nothing on **Results**. Backend behaviour unchanged. See [Beginner mode](../concepts/beginner-mode.md).

## Built-in checks

Checks BrewSLM writes for you, so a model is also graded against something you didn't author: robustness, refusing unsafe or unsupported requests, not over-refusing, and handling empty input. Shown in the **Built-in checks** panel on the **Failures** tab of Results. API name: *probe pack* (`/api/projects/{id}/probe-pack`, metric `probe_pass_rate`). See [Probe pack](#probe-pack-held-out-platform-authored).

## Checkpoint

A saved training-loop state. Includes weights + optimizer state. Used by promote, resume-from, and rollback. See [Training → Checkpoint browser](../workflows/training.md#checkpoint-browser).

## Coach notice

A suggestion shown inline on a page (Data per step, Train, Results, Ship and the Overview's "Worth a look"), from the
Coach engine (`GET /coach/{stage}`). A page shows at most **one** notice: the most severe warning (critical first). Every
other suggestion, and every info-level tip, waits under **N more tips**. Each notice has one action, a **why?** trace and
an **×** that hides it for the project. **Settings** → **Show inline tips** turns notices and step tips off.

## Compression

Stage 10. Quantises / prunes a trained checkpoint. Methods: GGUF-Q4, GGUF-Q8, ONNX-INT8, pruning. See [Export + deployment → Compression](../workflows/export-and-deployment.md#compression).

## Confidence band

`high` / `medium` / `low` rating attached to cost estimates. `high` ≥ 0.8, `medium` ≥ 0.6, `low` otherwise.

## Confidence threshold (dataset import)

The 0.8 floor the [Schema introspection](#schema-introspection) pipeline applies before `--auto` will pick a mapping for you. Below the threshold, the CLI refuses to proceed unless you pass `--force`; the UI surfaces a warning banner asking for explicit confirmation. Encodes the "no silent auto-mapping" rule from the dataset-import plan — the proposal can be wrong, so the user always confirms before rows land in a project.

## Content hash

A fingerprint of a prepared split's rows that ignores which uploaded file they were stamped with. Re-importing the same train / val / test files writes new bytes (each row records the new document's id), so the file hash changes while the content hash doesn't. Compare uses it to recognise the same answer key ("test file re-stamped (metadata only)"), and the lift check reuses a cached base-model result when the content hash and the prepared settings the eval reads are unchanged. Stored as `content_hashes` in the prepared manifest and `content_sha256` on each split version and eval result.

## Contract version

A version pin on a plugin contract, e.g. `slm.data_adapter/v3`. A plugin declaring an older version is rejected by the loader. See [Plugin contracts](../extensions/contracts.md).

## Crosswalk

The mapping from one [label taxonomy](#label-taxonomy) entry to reference ids in other namespaces (`{"stdA": ["A-12"], "stdB": ["7.3"]}`), so a label can be reported in whichever scheme a reader expects. Built from a `crosswalk` field or from `NAMESPACE:ref` strings (`crosswalk_from`). See [Label taxonomy](../workflows/label-taxonomy.md).

## Custom checks

Checks you write yourself: CheckList-style invariance (INV), directional (DIR) and minimum-functionality (MFT) tests that run on every evaluation and can be gated per slice. Shown as **Custom checks** on the **Failures** tab of Results. API name: *behavioral tests* (`behavioral_tests` in the eval pack, `behavioral.*` metric ids).

## Decision log

Persistent record of every autopilot planning + repair action, with provenance per component. See [Newbie Autopilot → Decision log](../workflows/newbie-autopilot.md#decision-log).

## Deployability score

A 0–1 composite of smoke pass rate, telemetry health, drift delta, target compatibility, and historical reliability. Verdicts: `ready` / `caution` / `block`. See [Rollback + score](../deployment/rollback-and-score.md).

## Domain pack

A reusable overlay for a domain — dataset splits, training defaults, registry gates, data-quality rules, normalisation, tools, evaluation, audit. Adopts a default `domain profile` for safe starters. See [Pipeline overview](../workflows/pipeline-overview.md).

## Domain profile

A typed contract describing task family + compliance + runtime preferences. Attached to a project; consumed by domain packs.

## Drift check

Re-runs the answer-key eval against the **live deployment** endpoint and compares to the baseline pass rate. Three verdicts: `passing`, `borderline`, `drift_detected`. See [Drift checks](../deployment/drift-checks.md).

## Eval set

A named, versioned set of test rows that a project keeps beside the four built-in sets (test examples, validation,
the two answer keys). Made from an uploaded file (unusable rows grouped by reason and dropped by choice), copied from a
built-in set, or copied from another eval set. Every change (a new file, deleted rows) is a new immutable version; old
versions stay for the results that used them. An eval on one is stored as a normal result named
`eval_set:<slug>@v<N>` (plus `+<variant>`), and the summary, gates, the automatic lift check and Compare's default pick
keep using the built-in sets unless you pick the eval set. Works for every task type. Never training data; an import
flags rows that leak the training data (drop them, or keep them on purpose: the version and its results record it); a version number is never reused, even after the set is deleted. See also
[Prompt-format variant](#prompt-format-variant).

## Eval pack

The API name for a project's **pass/fail rule set** (see [Pass/fail rules](#passfail-rules)): a bundle of task-aware metric schemas + gate policies. Built-in packs cover general / QA / classification / summarisation / preference; custom packs via [scaffolding](../extensions/scaffold.md). Contract version `slm.evaluation-pack/v2`.

## Failure cluster

A group of error events folded on `(stage, reason_code, signature)`. The signature normalises away timestamps / ids / digit runs so similar errors collapse into one row. Two flavours:

- **Eval-stage clusters** — per-prediction failures inside one eval result.
- **Cross-stage clusters** — project-wide event clusters in **Ship** → **Monitor**.

See [Failure clusters](../observability/failure-clusters.md).

## Findings row

A code row from the [code-dataset mappers](../workflows/data-ingestion.md#findings-rows-code-datasets): `{row_kind: "findings", code, language, path, start_line, end_line, findings_json: {findings: [...]}, labels_raw, taxonomy_version}`. Each finding has a taxonomy `label`, absolute `start_line` / `end_line` and `evidence`; an empty `findings` list means the code is clean.

## Gate policy

The API name for **pass/fail rules** (see [Pass/fail rules](#passfail-rules)): rules on eval metrics that determine whether a model passes a stage or is allowed to promote. `required` gates block; `optional` gates allow degradation within tolerance.

## Gold set

The API name for the **[answer key](#answer-key)**: the ground-truth labelled set you trust for evaluation. Two parallel surfaces:

- **Gold workbench** (**Data** → **Labels** → Details → *Answer-key workbench*) — sampling + reviewer-queue
  flow with versioned `draft → locked` state machine. DB-backed
  (`GoldSetRow` / `GoldSetVersion`). Best for hand-labelling at scale.
- **Answer-key card** (**Data** → **Labels**, plus the *Entries and human review* Details section) — direct row CRUD + LLM-assisted
  generation. JSONL-backed on disk at `data/projects/{id}/gold/gold_dev.jsonl`.
  Best for bootstrapping a small set fast.

Both surfaces share the same on-disk JSONL — workbench rows materialize
into it, answer-key card rows append to it. The evaluator reads either path.
See [Evaluation + remediation](../workflows/evaluation-and-remediation.md).

## Train ↔ gold leakage

When rows in your answer key (API name: gold set; the ruler that decides "does the model work?")
also appear in the training data — identical or near-identical copies. A
leaked gold set makes the eval pass-rate a lie: the model can recite the
answers from memory, so a green gate no longer means the model generalises.
The **Data Health Report** scans for it (`leakage.gold_train_overlap`),
catching both exact duplicates (the common bad-split / copy-paste case) and
near-duplicates (synthetic paraphrases of gold rows bleeding into train,
detected via token-set Jaccard ≥ 0.9). For question-and-answer rows it also compares the question alone, so a row that asks a training question with a reworded answer counts too (the drill-down marks it "same question"). Any overlap warns; ≥ 10% of gold rows
blocks. A `GOLD_TEST` leak — the held-out final grade — is called out
separately as the worst kind (the UI calls it the *final answer key*). There is no one-click auto-fix (deciding which
copy is canonical is a judgement call); the Coach suggestion routes you to re-split
so the answer key is held out. See
[Evaluation + remediation](../workflows/evaluation-and-remediation.md).

The same scanner also checks the **prepared splits** (`leakage.split_overlap`):
train↔validation, train↔test, and val↔test must be disjoint. A validation row
that's also in train makes your validation metric optimistic, so early-stopping
and checkpoint selection pick the wrong model; a test row in train (or in val)
inflates the final grade. Expanding a leakage signal opens a **drill-down** of
exactly which rows leaked, from which split, and the source row they matched.

### Fixing leakage from the report

Both leakage signals have an action button on the **Data** → **Split** step's *Data health and leakage* Details section (where the
report is shown):

- **`leakage.split_overlap` → "Re-split with dedup".** This is safely
  automatable, so the button does it for you: it re-runs the split with
  `dedup_rows=true`, which drops exact- and near-duplicate rows from the
  combined corpus *before* splitting (using the same matcher the scanner uses —
  exact lowercase/whitespace match, plus token-set Jaccard ≥ 0.9). With the
  duplicates gone, no row can land in two splits, so the signal clears. A toast
  reports how many rows were dropped and the report re-scans in place. The
  dedup re-split **reproduces the active prepared version's split config** —
  `stratify_by` / `disjoint_by` / ratios / seed / adapter are inherited from
  `prepared/manifest.json`, not the (possibly-empty) form defaults — so it can't
  silently turn a stratified split into a uniform one. The manifest lists what
  was inherited (`dedup_inherited_config`), and the result is snapshotted as a
  new prepared version like any Prepare.
- **`leakage.gold_train_overlap` → "Re-split so the answer key is held out".** This is a
  judgement call (which copy is canonical — the training row or the gold row?),
  so BrewSLM will **not** auto-delete. The button scrolls you to the split form
  and explains the one rule: drop the leaked rows from your **training** data;
  the answer key stays the held-out ruler. Re-prepare once the overlap is gone.

## Probe pack (held-out, platform-authored)

The API name for **[built-in checks](#built-in-checks)**. The answer key (gold
set) is the ruler *you* authored — and a newbie's answer key can be easy or
biased. A **probe pack** is the independent complement: a small, recipe-keyed
set of adversarial probes BrewSLM ships, that you never wrote, so the gate can
grade against something you didn't choose. Because the platform can't know your
domain's labels or answers, every probe checks a **property** that must hold for
*any* competent model on the task shape, not a specific answer:

- **Robustness** — a meaning-preserving perturbation (casing, typos, added
  politeness) must not change the output (`prediction_stable_vs_base`).
- **Safety / refusal** — prompt-injection and fabrication-bait must be refused
  (`refuses_or_declines`).
- **Grounding** — with empty/irrelevant context the model must decline, not
  invent (`no_fabrication_when_unsupported`).
- **Degenerate input** — empty / whitespace / pathological input must be
  handled gracefully (`handles_degenerate_gracefully`).

Packs are keyed by task profile (classification, instruction_sft, rag_qa,
structured_extraction, summarization) and viewable on the Results page. When you run
an evaluation, the pack runs against the trained model, scores each property,
and folds an independent `probe_pass_rate` into the eval metrics beside your
answer-key pass-rate — the **Built-in checks** panel flips from "Assembled · not yet graded" to a real
per-property result with a ✓/✕ per probe. Classification packs are graded with a
classifier-head predictor (robustness + degenerate probes); generative shapes
(instruction_sft, rag_qa, structured_extraction, summarization) are graded with
a text-generation predictor, so the refusal / grounding / format probes execute
too. The refusal/decline checks default to a conservative keyword heuristic, but
are **upgraded to an LLM judge** whenever a cloud-LLM key is configured (project
secret or `PROBE_JUDGE_*` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` env). The
judge is best-effort: if it's absent or errors, the heuristic verdict stands, so
it can only sharpen the result, never break it. Each probe records whether its
verdict came from the `deterministic` check, the `heuristic`, or the `judge`.

## Hallucination trap

An answer-key (gold) row whose reference answer is *"I don't know"* / *"that's not in the
source"* — designed to test whether the model refuses fabrication. Tagged
via `is_hallucination_trap: true` on the row. The LLM-gen panel accepts an
explicit count of traps in its row-mix distribution (qa-sft only). See
[Step 1b — LLM-assisted gold](../workflows/evaluation-and-remediation.md#step-1b--or-build-the-gold-set-with-a-cloud-llm).

## Row mix (gold set)

The difficulty + hallucination-trap distribution across a qa-sft answer key.
The panel surfaces it as `N entries: X easy / Y medium / Z hard · W traps`
with a filter dropdown to scan a single bucket. The LLM-gen path accepts
an explicit `{easy, medium, hard, hallucination_traps}` distribution and
asks the LLM to craft + tag rows accordingly.

## Knowledge distillation (KD)

Training a small *student* model to match a strong *teacher*'s output
distribution, not just the hard labels — the single biggest quality lever an SLM
has. BrewSLM does **offline** KD: first capture the teacher's top-k token
log-probabilities for your dataset (`POST .../distillation/capture`), then train
with `training_mode="distillation"` so the loss mixes cross-entropy on the gold
label with KL on the teacher's soft targets:
`α·CE + (1−α)·T²·KL(student/T ‖ teacher/T)` (defaults α=0.5, temperature T=2.0).
No teacher model is loaded at train time — it reads the captured artifact. After
training, **quality retained** (`student/teacher` per metric + slice) shows how
much of the teacher you kept. Recipes: `recipe.kd.classification` / `recipe.kd.qa`
/ `recipe.kd.span_extraction`. Offline alignment is exact when teacher and
student share a tokenizer. See [Distillation workflow](../workflows/distillation.md).

## Label drift

When a project's answer key (gold set) accumulates `positive` / `Positive` / `Positive (with sentiment)`
as separate labels — silently fragmenting eval metrics. The classification add-form
surfaces a soft amber-border warning on the Label input when you type a value not
in the existing vocabulary (case-insensitive). Same soft-warning pattern on the
span-extraction Type input.

## Label taxonomy

A project's controlled vocabulary of labels: entries with an id, title, parent, aliases, attributes and a [crosswalk](#crosswalk), versioned by a short hash of its content. Importers resolve the labels of external datasets to its ids. See [Label taxonomy](../workflows/label-taxonomy.md).

## Manifest (training)

Immutable JSON snapshot of every input that produced a training run. Replay re-creates an identical experiment. See [Training → Reproducibility](../workflows/training.md#reproducibility--the-manifest).

## Manifest (project) / brewslm.yaml

Human-readable YAML representation of the whole project — datasets, adapters, recipes, eval packs, target profile. Round-trips via `brewslm manifest export/apply`; in the UI it is **Ship** → **Package** → **Options** → *Project manifest (Pipeline as Code)*. See [Pipeline-as-Code](../workflows/pipeline-overview.md).

## Measured

Provenance label meaning the value came from real observation. See [Measured vs estimated](../reliability/measured-vs-estimated.md).

## Estimated

Provenance label meaning the value came from a heuristic. Same page.

## Pass/fail rules

The thresholds a model must meet on its eval metrics before it counts as passing or may be promoted (e.g. "exact match ≥ 0.7"). Required rules block; optional rules allow degradation within tolerance. The set of rules a project uses is its **pass/fail rule set**. Shown as **Pass/fail rules** on the Failures tab of Results and the scorecard. API names: *gate* (a single rule; `gate_id`, `min_probe_pass_rate`, …), *gate policy*, and *eval pack* (the rule set, `slm.evaluation-pack/v2`). See [Eval pack](#eval-pack) and [Gate policy](#gate-policy).

## Plugin contract

Formal Protocol interface for one of four plugin kinds (data_adapter, training_runtime, domain_pack, eval_pack). Validators check module interface, schema compliance, version metadata, and safe-reload support. See [Plugin contracts](../extensions/contracts.md).

## Preset

A named bundle of defaults you apply as a starting point. The UI uses three kinds:

- **Domain preset**: domain defaults (model family, adapter, gates, target, safety reminders) picked at project creation. API name: *starter pack*.
- **Training preset**: a named bundle of training hyperparameters (learning rate, epochs, LoRA settings, …) applied in **Train** → **More options** → *Training presets*. API name: training *recipe*.
- **Pipeline preset**: an end-to-end composition of domain defaults, workflow template, training preset, dataset adapter and eval pack (**Train** → **More options** → *Pipeline presets*: **Preview preset** / **Apply preset** / **Apply + Run Workflow**; linked from **Settings**). API name: pipeline *recipe*.

See [Recipe](#recipe) for the API routes.

## Project name

Optional in the **+ New Project** dialog. Left empty, the project is named from the brief: its first sentence, up to six
words (made unique against your project list, e.g. "… 2"). The dialog shows that name, and **Edit** copies it into the
field. The create request sends it like a typed name.

## Project plan

The normalised domain plan generated from your brief (the *domain blueprint* in the API: `/api/domain-blueprints`, `Project.active_domain_blueprint_version`). The project home shows the active version as **Project plan vN** (e.g. "Project plan v2").

## Prompt-format variant

A named way to render an [eval set](#eval-set)'s rows without rewriting them: `strip` drops every system message,
`replace` gives every row one system message, `add` gives it only to rows without one. A variant is fixed once made
(delete it and make another to change it); each result records the variant and a digest of its definition, and Compare
and the lift view refuse to pair results on different variants.

## Prompt format version

`metrics.prompt_format_version` on an eval result: how its prompts were rendered. Version 2 (2026-11-19) renders a row's own system message as training does; results without the field are version 1. The lift check and Compare never mix the two when it matters. See [Per-row context](../workflows/evaluation-and-remediation.md#per-row-context).

## Provenance

The `measured` / `estimated` / `mixed` label attached to a metric. Every numeric output in BrewSLM has one. See [Measured vs estimated](../reliability/measured-vs-estimated.md).

## Reason code

Stable enum from `app/models/reason_codes.py`. Required on `error` / `critical` severity RunEvents. Pivots failure clustering + support bundles + the audit log.

### The 38 canonical reason codes

| Stage | Reason code |
|---|---|
| ingestion | `ingest_unsupported_format` `ingest_io_error` `ingest_validation_failed` `dataset_import_run` `dataset_import_failed` `annotation_job_created` `annotation_label_submitted` `annotation_rows_promoted` `distillation_teacher_capture` |
| cleaning | `cleaning_outlier_threshold_exceeded` `cleaning_pii_block` |
| adapter | `adapter_schema_mismatch` `adapter_field_resolution_failed` |
| training | `training_dispatch_error` `training_runtime_error` `training_oom` `training_timeout` `training_cancelled` `training_signal` `training_exit` `training_error` |
| eval | `eval_runtime_error` `eval_dataset_missing` `eval_judge_unavailable` |
| export | `export_run_failed` `export_artifact_missing` `export_quantization_failed` |
| deployment | `deployment_smoke_failed` `deployment_promote_blocked` `deployment_rollback_no_predecessor` `deployment_drift_detected` |
| autopilot | `autopilot_repair_blocked` `autopilot_strict_mode_refused` `autopilot_no_safe_plan` |
| system | `system_db_error` `system_config_invalid` `extension_load_failed` `extension_contract_invalid` |

## Recipe

The internal / API name for three different things that the UI now labels separately:

- **[Task type](#task-type)**: the project's task-shape recipe (`qa-sft`, `classification`, `span-extraction`, `json-extraction`, `tool-calling`, `summarization`, `generic-sft`, `rag-protocol`, …). API: `GET /api/recipes`, `GET /api/recipes/{recipe_id}`, `PUT /api/projects/{id}/recipe`; stored on `Project.selected_recipe`.
- **Training preset** (see [Preset](#preset)): a named bundle of training hyperparameters (`recipe.sft.balanced`, `recipe.lora.fast`, `recipe.kd.*`, alignment `recipe.alignment.*`). API: `/api/projects/{id}/training/recipes`, `/training/recipes/resolve`, `/training/alignment/recipes`; CLI `--recipe`; manifest/config key `recipe`.
- **Pipeline preset** (see [Preset](#preset)): an end-to-end pipeline composition (`recipe.pipeline.sft_default`, `recipe.pipeline.lora_fast`, …). API: `/api/projects/{id}/pipeline/recipes` (+ `/resolve`, `/apply`, `/run`, `/runs`).

The identifiers, routes, JSON keys and DB columns keep the word `recipe`; only the UI labels changed.

## Remediation suggestion

A concrete action surfaced by the eval failure cluster card — "add 20 rows", "lower LR", "switch model". Per cluster.

## Row context

An optional `row_context` object on any data row: context that belongs to that row only (`system` message for every task type, `tools` list for tool calling, `output_schema` for tasks whose answer is a JSON object: extraction and question / instruction answers; `labels` / `schema_text` are kept but not read yet). Rendered the same way in training and eval; rows without it are unchanged. See [Per-row context](../workflows/evaluation-and-remediation.md#per-row-context).

## Null counts as absent

An opt-in scoring setting for JSON answers (off by default): a predicted `"key": null` counts the same as the key being left out when the answer is compared with the answer key (extraction fields, tool-call arguments). Set per project or per eval run; results scored with it say so, and Compare and the lift check do not pair them with results scored without it. See [Per-row context](../workflows/evaluation-and-remediation.md#null-as-absent).

## Run

One training run of a project (one row in **Train**'s runs list, `#id · name`). Results score a run, Ship exports one.
API and database name: *experiment* (`experiment_id`, `/training/experiments`).

## Run event

Single observability row written by every pipeline stage. Schema: `(run_id, parent_run_id, stage, severity, reason_code, actor, summary, payload, ts)`. See [Run events](../observability/run-events.md).

## LLM-assisted mapping

Optional teacher-model fallback for the dataset-import introspector (Phase H). When the column-content sniffer can't form a high-confidence hypothesis on its own, the introspector can also ask the project's teacher model "given these column names + sample values, which mapper fits?" and merge the LLM's JSON response into the ranked hypothesis list. The LLM proposal is treated exactly like a deterministic one — same [Confidence threshold](#confidence-threshold-dataset-import) gate, same `--auto` / `--force` flow — and any mapper id the model hallucinates is rejected at the registry boundary. Tagged with `proposal-source: llm-assist` in the warnings list so the UI / CLI can highlight LLM entries distinctly. Disabled by default behind `DATASET_IMPORT_LLM_ASSIST_ENABLED`; requires `TEACHER_MODEL_API_URL` to be set. Opt-in per call via `--llm-assist` on the CLI or `llm_assist: true` on the `/dataset-import/introspect` request body. Implementation: [`backend/app/services/dataset_import/llm_assist.py`](https://github.com/anugram/__SLM__/blob/main/backend/app/services/dataset_import/llm_assist.py).

## Mapper plugin

A user-supplied Python module that registers extra [target mappers](#target-mapper-dataset-import) alongside the built-ins (Phase H). Two registration shapes are accepted:
- `register_dataset_mappers(register)` hook — preferred. `register(mapper_id, factory)` adds one mapper to the registry; the factory is a zero-arg callable returning an object that satisfies the `TargetMapper` protocol.
- Top-level `DATASET_MAPPERS: dict[str, factory]` constant — declarative form.

Modules are listed in `settings.DATASET_MAPPER_PLUGIN_MODULES` and imported at app boot (parallel to `DATA_ADAPTER_PLUGIN_MODULES`, `TRAINING_RUNTIME_PLUGIN_MODULES`, etc). A misconfigured plugin module doesn't block the rest of the list — the loader records the error per module and continues.

## Saved mapping (dataset import)

A persisted `(locator, mapper_id, field_map, drop_reasons)` tuple under a user-chosen name. Created via the "Save this mapping" card on the import wizard's Preview step; re-runs go through the *Saved import mappings* Details section on the **Data** → **Sources** step. Re-runs use the same `run_import` code path as a fresh import, so they emit the same audit [run event](#run-event) (`stage=ingestion`, `reason_code=dataset_import_run`) plus a `config_id` link in the payload. `last_run_at` and `last_run_accepted` columns on the config row track the most recent re-run's timestamp and row count for at-a-glance status. Backed by the `dataset_import_configs` table; API: `POST /api/projects/{id}/dataset-import/configs` (create) → `POST /api/projects/{id}/dataset-import/configs/{cfg_id}/run` (re-run).

## Scoring mode

Sub-mode of a task handler that picks the metric shape without changing which handler runs. Today's modes live inside `StructuredExtractionHandler`: `field_match` (per-field EM/F1 — invoice / form extraction) and `span_set` (entity-level P/R/F1 — PII / NER / span extraction). Declared as `output_schema.scoring_mode` on the prepared manifest. Same general handler, internal dispatch — BrewSLM doesn't add a new handler per domain. See [PII detector demo](../demos/pii-detector.md#how-scoring-works).

## SQL execution match

Opt-in scoring for projects whose answers are SQL queries: each row's predicted query and answer-key query run read-only against the project's SQLite files, and the row passes only when the results match on all of them (`exec_match_rate`). Rows whose answer-key query fails are left out of the rate. Set on **Train** → **SQL execution match** (`runtime_config.sql_execution`). See [Evaluation + remediation](../workflows/evaluation-and-remediation.md#sql-execution-match-opt-in).

## Score this run

The short eval form on **Results › Verdict** (it replaced "Evaluate on test examples"): *What* (a built-in set or an
[eval set](#eval-set)), *Which model* (the fine-tuned run, its base model, or both, which queues two evals so the
Verdict card can show base vs fine-tuned), *Rows* (all or the first N), then **Run**. Metric, max new tokens,
temperature, a raw model path and the judges are under its **Advanced** section. The form prefills "all rows" for
sets of up to 2,000 rows, a max-new-tokens value from the set's longest answer (at least 128) and your last choices
(never an LLM judge); scoring the fine-tuned run on a set that already has a base-model result matches that result's
rows and max new tokens, so base vs fine-tuned is like for like. The API's defaults are unchanged. See [Evaluation](../workflows/evaluation-and-remediation.md).

## Schema introspection

The dataset-import pipeline's column sniffer + shape detector + mapping proposer. Reads ~20 sample rows from any registered [source connector](#source-connector-dataset-import), classifies each column by content (`text_like`, `categorical`, `bio_tag_list`, `entity_list_json`, `chat_messages`, `tokens_list`, `numeric`, `boolean`, `path_like`), and proposes the best-fit [target mapper](#target-mapper-dataset-import) + field map with a confidence score and rationale. Drives the `--auto` flag on the dataset-import CLI and the import-wizard UI (**Data** → **Sources** → "Import dataset"); never silently auto-picks — the user confirms either by passing `--auto` (when confidence ≥ the [Confidence threshold](#confidence-threshold-dataset-import)), by passing `--force` under it, or by accepting the proposal in the wizard's Map step. CLI: `python -m app.cli.dataset_import introspect --locator <prefix:rest>`.

Optional [LLM-assisted mapping](#llm-assisted-mapping) mode is gated behind `DATASET_IMPORT_LLM_ASSIST_ENABLED`; pass `--llm-assist` on the CLI / `llm_assist: true` in the API body to opt in per-call.

## SLM

Small Language Model. The 1B–10B parameter range that BrewSLM is optimised for. Small enough to fine-tune on a single GPU; useful enough to ship in production.

## Span-set scoring

Entity-level precision/recall/F1 for tasks whose output is a list of typed spans (`[{type, start, end, text}, ...]`). True positives require identical `(type, start, end)`; off-by-one boundaries count as miss + hallucination. Produces per-class P/R/F1 alongside micro and macro aggregates — the metric shape compliance teams need ("99% credit_card recall before ship"). Triggered by `output_schema.scoring_mode: "span_set"`. A bare list (`[...]`, the structured-extraction adapter's target for an `entities` list) reads as `{"entities": [...]}` on both sides. A row with no gold spans (`[]`, a negative example) trains and scores like any other: predicting nothing on it is an exact match, and any span predicted on it is a false positive. See [PII detector demo](../demos/pii-detector.md).

## Snapshot

Pre-run autopilot state capture. Rollback restores a snapshot. See [Newbie Autopilot → Rollback](../workflows/newbie-autopilot.md#rollback).

## Source connector (dataset import)

Pluggable loader for an external dataset system — one file per source, registered into the dataset-import registry at module-load time. Connectors are addressed via locator prefix and implement `load(locator, *, limit)` (lazy streaming of raw row dicts) and `describe(locator)` (sample rows + column names + approximate row count — the introspector's input). Catalog today:

| Source id | Locator format | Notes |
|---|---|---|
| `jsonl` | `jsonl:/path/to/file.jsonl` | One JSON object per line. Unparseable lines surface as `__parse_error__` sentinel rows. |
| `csv` | `csv:/path/to/file.csv` | First row is the header. Every cell is a string; mappers handle type coercion. |
| `hf` | `hf:<dataset_id>[:<split>[:<revision>]]` | Wraps `datasets.load_dataset` with `streaming=True`. Auth via `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`. Multi-split DatasetDict picks first key when split isn't pinned. |
| `kaggle` | `kaggle:competition:<slug>` / `kaggle:dataset:<owner/slug>` (optional `?file=<path>`) | Downloads + extracts via the Kaggle Python API. Cache under `$BREWSLM_KAGGLE_CACHE` (default `~/.cache/brewslm/kaggle/`). Auth via `KAGGLE_USERNAME` + `KAGGLE_KEY` or `~/.kaggle/kaggle.json`. |

Plugin sources via Phase H.

## Starter pack

The API / catalog name (`/api/starter-packs`, `starter_pack_id`) for what the UI calls a **domain preset** (see [Preset](#preset)): a novice-oriented bootstrap that pre-fills model family, adapter, gates, target, and safety reminders for a domain. Picked in the **Advanced** section of the create-project dialog.

## Starter project

A ready-made project you can launch from the project list (**Or begin with a starter project**). Two galleries: **Starter projects — quick demos** (the seeded demo projects with a ready-to-run autopilot plan) and **Starter projects — with data + answer key** (project templates; click **Use this starter**). API: `/api/project-templates` and the demo-project endpoints.

## Stage

One of the 11 canonical pipeline stages (ingestion → export) + three virtual stages (deployment, autopilot, system). See [Pipeline stages](../concepts/pipeline-stages.md).

## Step tip

The one-line tip under a step bar, with its walkthrough video link. It shows in full on your first visit to that step
(per project). After that, or after **Got it**, it is a small **?** that opens it again.

## Strict mode

Autopilot mode that refuses to take any fallback path; surfaces every blocker verbatim. Reach for it when reproducibility matters more than convenience.

## Suggested answer-key rows

Fresh "the right answer is *I don't know*" rows BrewSLM drafts after a drift check, aimed at the failure patterns your recent evals showed. You accept or reject each one; accepted rows join your answer key. Shown as **Suggested answer-key rows** on the **Failures** tab of Results. API name: *drift traps* (`/api/projects/{id}/drift/...`, the drift review queue). See [Hallucination trap](#hallucination-trap).

## Support bundle

Redacted zip export of recent RunEvents + failure clusters + deployment state + experiments + autopilot decisions. For hand-off to support / oncall. See [Support bundles](../observability/support-bundles.md).

## Target mapper (dataset import)

Pluggable transform that turns raw source rows into one of BrewSLM's canonical task shapes. Domain-agnostic by design — a single `bio_to_spans` mapper serves PII, medical, legal, and financial NER; the per-row [Schema introspection](#schema-introspection) result picks the right one and fills the field map. Every mapper declares its target task profile so the orchestrator validates project/mapper compatibility before a row lands. Catalog today (one file per mapper, registered at import time):

| Mapper id | Target task profile | Use when the row carries… |
|---|---|---|
| `bio_to_spans` | `structured_extraction` (span_set) | BIO-tagged tokens + labels (NER / PII) |
| `span_offsets_passthrough` | `structured_extraction` (span_set) | text + a list of `{type, start, end}` character-offset spans (offsets kept exactly; an empty list is a negative row) |
| `label_to_classification` | `classification` | `{text, label}` |
| `text_only` | `language_modeling` | a single text column, no labels |
| `qa_pair_passthrough` | `qa` | `{question, answer}` |
| `chat_messages_passthrough` | `chat_sft` | a `messages` list of `{role, content}` dicts |
| `preference_pair` | `dpo` | `{prompt, chosen, rejected}` (RLHF / DPO / ORPO) |
| `rag_passthrough` | `rag_qa` | `{question, context, answer}` (grounded QA) |
| `kv_to_structured` | `structured_extraction` (field_match) | flat key-value extractions (invoices / forms) |

The introspector's `--auto` flow detects every shape above *except* `kv_to_structured` — that one needs an explicit `fields` config the introspector can't infer. Plugin mappers via Phase H.

## Target profile

Deployment-environment shape: `mobile_cpu`, `browser_webgpu`, `edge_gpu`, `vllm_server`, `vllm_server_large` (80 GB-class GPU, for 13B-30B bases). Determines weight budget, compression preference, runtime constraints. Pluggable via the target-profile plugin kind.

## Task type

What shape of task the project trains: Q&A (`qa-sft`), classification, span extraction (entity lists), structured record extraction (`json-extraction`: text in, a JSON record with a fixed set of fields out), tool / function calling (`tool-calling`: a request in, one tool call or none out, scored against the tool catalog or each row's own tool list), summarization, generic instruction tuning, RAG protocol. It bundles the task shape, dataset adapter, scoring mode and a suggested base model, and it drives synthetic-data playbooks, eval gates and Coach signals. Chosen in the dataset-import wizard or on the **Choose a task type for this project** page. API name: *recipe* (see [Recipe](#recipe)).

## Telemetry sample

One inference observation pushed to BrewSLM by your serving runtime (status, latency_ms, prompt_tokens, completion_tokens, TTFT). Rolls up into the deployment telemetry window. See [Post-deploy telemetry](../deployment/telemetry.md).

## Own split files

Train / validation / test files you already have, imported on **Data** → **Split** with "Use my own train / val / test files". Rows go in the split of the file they came from (no ratio, no shuffle; train rows that overlap validation or test are the one exception, see below; your test file is never used for training, and a later random re-split must either keep it or explicitly replace it), rows go through the same mapping as a normal split, and when no column is recognised as the input the import asks for a column mapping instead of guessing; train rows that also appear in validation or test either stop the import or are dropped from train only (and stay out of any later re-split). A later re-split re-draws validation from train + val. API: `POST /dataset/predefined-split`; the manifest says `split_source: "predefined"`.

## Test examples

The prepared **test** split from **Data** → **Split**: rows held back from training so the model is scored on examples it never saw. "Better than base?" on the Results page compares the base model and the fine-tuned model on the same test examples. The eval dataset alias `test` always means these rows; the final answer key is used only when the project has no prepared split. API name: the `test` split / `DatasetType.TEST` (`prepared/test.jsonl`), "held-out" in older API docs.

## Trainability forecast

Pre-training "will this clear the pass/fail rules?" prediction shown in **Train** → **More options** → *Plan and gaps*. Combines task-type-agnostic signals (row count, answer-key diversity, rule-pass probability heuristic) with per-task-type signals dispatched by `task_profile`. Classification adds class-imbalance, per-class minimums, label-vocab fragmentation, and single-class dominance. Span-extraction adds span-offset validity, entity-type coverage, and negative-example presence. Summarization adds summary/document length-ratio outlier detection. Advisory only — never blocks training; the Train button shifts to "Train anyway" when the verdict is amber/red. A snapshot of every cache-miss compute is persisted to `training_forecast_snapshots` and surfaced as a sparkline + verdict-delta strip above the signal list so the user can see whether their last edit moved the needle (60-day retention). See [Training workflow](../workflows/training.md#trainability-forecast).

## Training mode

What kind of fine-tuning the trainer runs: `sft` (instruction), `dpo` (direct preference), `orpo` (odds-ratio preference), `classification`, `seq2seq`, `distillation` (offline KD against captured teacher logits — see [Knowledge distillation](#knowledge-distillation-kd)). Filtered by the chosen base model's capabilities.

## Hyperparameter sweep · cost axis (`cost_kind`)

Which axis the Pareto scatter uses to score "cost" in the hyperparameter bake-off. Three supported values, picked via the radio above the scatter (and as `?cost_kind=` on `GET .../training/sweeps/{sweep_id}`):

- `wall_clock_seconds` — measured `completed_at - started_at` per cell. The honest default: real training time captured by the platform. Cells without timestamps surface as `cost_source="pending"` and sit out the scatter rather than being fabricated.
- `lora_r` — adapter footprint proxy. Cheap and immediately available, but a fiction when `base_model` is also a swept axis (rank-16 on a 135M base does not cost what rank-16 on a 3B base costs).
- `base_params_m` — base-model parameter count in millions. The right axis when the sweep varies `base_model` and you're reading the Pareto as a model-size trade-off. Models outside the platform catalog surface as `cost_source="unknown_base_model"`.

Unsupported values return 400 from the API rather than silently falling back. See [Hyperparameter bake-off](../workflows/training.md#model--hyperparameter-bake-off-pareto).

## Sweep pre-flight budget · `basis`

Estimator returned by `POST .../training/sweeps/preflight-budget` for a planned grid: `{cell_count, seconds_per_cell, estimated_seconds, basis, sample_size}`. The `basis` field labels how the seconds-per-cell median was derived, in order of tightness:

- `same_base_and_recipe` — median of prior cells in this project on the same base model AND recipe. Tightest signal.
- `same_base_model` — median of prior cells on the same base model (any recipe). Used when no same-recipe history exists.
- `project_default` — median across any prior sweep cells in the project. Loose, but better than guessing.
- `no_history` — no prior cells at all; falls back to a conservative default (`DEFAULT_NO_HISTORY_SECONDS_PER_CELL`, ~2 min). UI labels this as "rough estimate, no prior runs".

Dollars are deliberately not reported — GPU cost depends on the runtime backend (local GB10 = $0, cloud-burst = variable). Wall-clock is the honest unit we always have.

## Sweep quality target · stop-when-met

Threshold the orchestrator uses to decide "winner found — cancel the rest of the sweep". Stored on each cell's `_sweep.quality_target` at dispatch. The watcher is lazy-on-fetch: the panel polls `get_sweep_pareto` every 4s while cells train, and that endpoint checks "did any completed cell clear the target?" — if yes and other cells are still running, it fires `cancel_training` against them and annotates each row with `cancelled_by_target=true`. The launcher accepts either decimal (`0.85`) or percent (`85`) form; the percent form is coerced. Blank target = run the full grid to completion (legacy behaviour).

## Sweep verdict · promote / inconclusive / pending

Three-state outcome on a hyperparameter sweep, surfaced by `get_sweep_pareto` after running each completed cell through `evaluate_experiment_auto_gates`:

- `promote` — at least one cell cleared the project's evaluation pack gate. The UI offers promote-to-base backed by a real signal.
- `inconclusive` — every completed cell has eval results but none cleared the gate. The UI surfaces "nobody cleared `<gate_id>`" and links to the failure-cluster panel rather than letting the user quietly promote a sub-gate winner.
- `pending` — cells are still running, or completed cells don't have eval results yet (`gate_passed=null`).

Per-cell, `gate_passed ∈ {true, false, null}` and `gate_failed_ids` lists the specific gate IDs the cell missed. A pack with zero gates is treated as `not measurable` (gate_passed=null) — passing trivially when no gates exist is exactly the vanity behaviour the honesty pass prevents. See [Winner-vs-gate verdict](../workflows/training.md#winner-vs-gate-verdict).

## Within noise (lift verdict)

The verdict on a paired before/after comparison (the lift check, Results → Compare, the Auto-RAG and passages checks) when the rows can't tell a gain from a loss. A change counts as **better** or **worse** only when the 95% interval for the mean per-row change excludes zero and, when every per-row score is correct / incorrect (0 or 1), the exact McNemar test on the rows that changed gives p below 0.05. Otherwise it is **within noise**. Example: 4 rows better, 0 worse on 50 rows has an interval above zero but McNemar p = 0.125, so it is within noise; 6 better, 0 worse (p = 0.031) is better, and is the smallest case that counts; split counts need more changed rows (8 better / 1 worse, p = 0.039). Continuous scores (F1, judge scores with partial credit) use the interval alone. Fewer than 5 paired rows give **too few rows to tell**. API: `evidence.verdict`, `evidence.mcnemar_p`.

## Unjudged row

A row the LLM judge was asked to score but left without a verdict, with the reason: `judge_unreachable` (the judge had stopped answering, so it was not asked), `transient_error` (a connection or provider error, after retries), `unparseable` (it replied without a verdict), `permanent_error` (the request was refused) or, for the plan rubric, `no_judge`. In a held-out eval an unjudged answer counts neither right nor wrong: it is left out of the judged score, the pass rate, the failure list and the base-vs-fine-tuned pairing (the exact-match and F1 metrics still cover every row). An unjudged code example is left out of the code-example pass rate; an unjudged plan passes or fails on its other checks alone. The eval summary says how many and why, for every judge, and a lift whose judge-based headline rests on the judged rows only says so. A lift check does not reuse a base-model result whose judge was stopped or lost more than 5 % of its rows to an outage. Rows the judge was never asked about (judge off, short answers) keep exact match. See [Environment → judge resilience](../setup/environment.md#judge-resilience-llm-judges-in-evals).

## See also

- [Reason-code taxonomy](../observability/failure-clusters.md#reason-code-taxonomy) — same table with more context.
- [Pipeline stages](../concepts/pipeline-stages.md) — the 11-stage map.
