# Export + Hugging Face Hub publish

Detail notes split out of CLAUDE.md. Read when working on this area.

- **Export (Wave 1b)** — GGUF/ONNX/TensorRT export packages only
  `compressed/exp-<run>/` (compression_service files outputs there when the
  source path is under `experiments/<run>/` OR `compressed/exp-<run>/` — the
  merge-lora → quantize chain; until 2026-10-18 quantizing the merged model
  wrote the GGUF to the project-wide `compressed/` root and every GGUF export
  of a merged run failed with "No Q4_K_M GGUF artifact"); no raw-weights fallback under a
  compressed label. HF/Docker export of a LoRA run merges the adapter
  (`adapter_merge_service.merge_adapter`: fp32 merge, saved in the base
  checkpoint's dtype read from `AutoConfig` — `from_pretrained(dtype=fp32)`
  overwrites `config.dtype`). `scripts/quantize.py` auto-detects an
  adapter-only `--model`.
- **Never a reused id's file (T3, 2026-11-21)** — SQLite reuses the highest id, so after deleting the newest run
  the next run got the same `compressed/exp-<id>/` and a GGUF export shipped the deleted run's
  `quantized_*.gguf`. Now (`services/id_reuse_guard.py`): `delete_experiment` moves `compressed/exp-<id>/` to
  `exp-<id>.deleted.<stamp>`, a new Experiment row moves a leftover one to `exp-<id>.stale.<stamp>` (and a new
  Export row a leftover `exports/<pid>/<id>/`), and every GGUF / ONNX / TensorRT export first calls
  `archive_compression_files_predating_run`: any file in `compressed/exp-<id>/` last written before the run's
  `created_at` is moved (relative path kept) into `exp-<id>.stale.<stamp>/` and listed in
  `manifest.stale_artifacts_moved`; the export then converts the run itself or explains the Compression step.
  A FAILED export keeps `stale_artifacts_moved` in its manifest and its error ends "… file(s) from an earlier run
  with this id … were moved to exp-N.stale.<stamp>/"; a failed move is the plain `STALE_DIR_MOVE_FAILED` message
  (`id_reuse_guard.move_failed_message`), never `500: {...}`. The check runs under `run_conversion_lock` (only
  when `compressed/exp-<id>/` exists; no folder is created) and never moves `.convert.lock` (every converter
  flocks that one inode). Known false positive of the mtime rule: a file placed with its original mtime kept
  (`cp -p`, `rsync -a`, `wget` with Last-Modified, a hand-dropped pre-converted GGUF) looks older than the run
  and is moved aside too -- never erased; the export re-converts (or explains Compression); move it back with
  `touch` if it really is this run's. Moved folders never parse as run ids; every project-wide scan skips
  `.stale.` / `.deleted.` / `.bak.` folders through `id_reuse_guard.is_archived_name` / `in_archived_folder`
  (optimizer candidates incl. `experiments/`, workflow-graph `report.compression` / `model.compressed`, the
  pipeline COMPRESSION gate). Test: `tests/test_id_reuse_guard.py`.
- **Export converts the run itself (2026-11-19, P5 gap 10)** — a GGUF / ONNX export with no matching file in
  `compressed/exp-<run>/` calls `_auto_convert_for_export` -> `compression_service.convert_run_for_export`: the
  `QUANTIZE_EXTERNAL_CMD` command run in-process (no Celery, like the HF merge), same output folder +
  `quantize_report.json`, model path `<output_dir>/model` (quantize.py merges an adapter-only run). Labels map
  explicitly in `quantization_plan` (GGUF `4-bit` / `q4` / `int4` / `Q4_K_M` -> 4 = `Q4_K_M`, per
  `GGUF_TYPE_BY_BITS`; none -> 16 = F16; ONNX none / `8-bit` / `int8` -> int8). Any other label (`Q4_0`, `Q4_K_S`,
  `7-bit`) raises `QuantizationLabelError` and the export fails with the supported list -- never converted to a
  nearby type. Only when `can_convert_inline()` (external backend + command); stub / TensorRT keep the "Open
  Compression" error, a failed conversion adds "Converting it here failed: ..." to it. Atomic + locked: the
  command writes into `compressed/exp-<run>/.convert-<id>/`, files move into place with `os.replace` (sidecars
  first, the model file last) only on exit 0, and the temp folder is removed on failure / timeout / cancel;
  `_collect_compressed_files` skips `.convert-*` folders, `*.partial` / `*.tmp`, the lock file and `*.ok`
  markers, and any `quantized_<bits>bit.<fmt>` without `is_complete_conversion` (its `<file>.ok` marker records
  the file's size; legacy files: `quantize_report.json` exit 0 for that path, written after it). The queued
  Compression -> Quantize job is atomic too: `quantize_model` renders the command into a temp folder and passes
  `finalize` to the Celery `run_quantization_job`, which runs it under `conversion_file_lock` (flock on
  `<folder>/.convert.lock`) and publishes with `finish_conversion` (os.replace, then the marker). Exports take the
  same lock (`run_conversion_lock`: async, non-blocking flock tries, nothing kept in memory), so the API's inline
  conversion and the worker never race; the second export re-checks inside the lock and reuses only the file at
  its own bit width (`quantized_<bits>bit.<fmt>`, F16 included; `auto_conversion.reused`). `manifest.auto_conversion` {bits, label, output_format, duration_seconds, reused} +
  a `Converted:` release-notes line; ExportPanel's status line says so. `manifest.quantization_label` /
  the `Quantization:` line name the packaged file's type (`packaged_quantization_label`: `Q4_K_M`, `int8
  (dynamic)` for ONNX even with no label). quantize.py's LoRA merge loads with an explicit dtype (bf16 on a
  bf16-capable GPU, else fp32).
- **Shipped decoding = evaluated decoding (2026-10-26)** — HF/Docker exports
  rewrite `model/generation_config.json` with
  `decoding_settings.neutral_generation_config`: sets `do_sample` false,
  `num_beams` 1, `repetition_penalty` 1.0, `no_repeat_ngram_size` 0,
  `temperature` 1.0; removes top-k / top-p / min-p / top-h / typical / epsilon
  / eta (writing `top_k: 0` under greedy fails transformers' strict
  `save_pretrained` validation); keeps every other key (token ids, forced /
  suppressed tokens, Whisper language maps, length limits). What it changed is
  in `manifest.decoding` and a `Decoding:` line in RELEASE_NOTES.md; the source
  run's file is untouched. ONNX/TensorRT are not rewritten. GGUF (2026-11-19, P5 gap 11):
  `write_gguf_decoding` writes `Modelfile` (Ollama: `FROM "./model/<gguf>"` (JSON-quoted) + `PARAMETER` lines)
  next to `model/`. The params come from `gguf_decoding_params`: the run's newest built-in eval's recorded
  decoding (`metrics.inference.decoding`; do_sample false -> temperature 0, `repetition_penalty` ->
  `repeat_penalty`, top_k / top_p / min_p when sampling, `details.inference.max_new_tokens` -> `num_predict`)
  over `decoding_settings.GGUF_EXPORT_PARAMS` (temperature 0 + `LLAMA_CPP_NEUTRAL`) for anything unrecorded.
  `manifest.decoding` = {modelfile, written, source: "eval #<id>" | "default", replaced: {}}; the GGUF `serve.py`
  uses the same values (path via `json.dumps`, `max_tokens` default = `num_predict` else 256). The packaged
  GGUF is `pick_gguf` (the `quantized_<bits>bit.gguf` the export's label asks for, else the newest). The
  `exporter.gguf` deployment report's launch example names that file (`_packaged_launch_example`, Modelfile
  first). Predefined-split manifests now carry `provenance` (rows per imported file), so export provenance
  lists real train / val / test counts.
  The reader card snippet passes `repetition_penalty=1.0`.
  Chat template (2026-11-19, P5b gap 6): `gguf_chat_template.modelfile_template(gguf_template_dirs(exp),
  use_tokenizer_chat_template=)` reads `chat_template.jinja` / `tokenizer_config.json` `chat_template` from the run's
  `output_dir/model` then `output_dir`; a TEMPLATE only when `training_chat_wrap(exp)` (the run's
  `training_report.json` `runtime_environment.chat_template_rewrap`) is "tokenizer_chat_template" (raw_prompt /
  preset:<name> / unrecorded -> note); a `"""` in the text -> note (a Modelfile value cannot carry it); converts only ChatML / Llama 3 (no "Cutting Knowledge" preamble) /
  Gemma (no system folding) after a sandboxed Jinja render check (a request's own system message must render as a
  system turn); the ChatML default system = the rendered system turn of a chat without one (`SYSTEM`). The Go
  templates render `.System` once and skip system turns in `.Messages`. Otherwise `{written: false, reason, note}`
  -> a `# No TEMPLATE written: ...` Modelfile comment + "Chat template:" release-notes line. `write_gguf_decoding(...,
  template=, num_ctx=)`; `num_ctx` = `gguf_num_ctx(max_seq_length, num_predict)`: max_seq_length + num_predict (else 256), rounded up to
  256, at least 2048; only when `config.max_seq_length` is set; `manifest.decoding.template`. serve.py
  params unchanged. Tests: `test_export_scoping_and_merge.py` (`GgufChatTemplateTests` + the Modelfile test).
- **Passage-reader model card** (`services/reader_model_package_service.py`; span taggers keep
  `span_model_package_service`). HF/Docker export of a run with `config.passage_prompts` writes
  `model/README.md` from evidence the RUN owns: `auto_rag/passage_reader/<run>.json` (the four arms,
  the paired evidence, the retrieval judge's found / missed split), `passage_prompts/report.json`
  (trained retrieval, targets, counts), the run's `adapter_config.json` + `training_report.json`, and
  question-generator / source-document tallies from `passage_prompts/train.jsonl` only while its
  sha256 matches `reproducibility.train_file_sha256`. Never the project-wide
  `comparison*_documents.json` (overwritten by any later comparison, on any split). The claim
  follows `evidence.verdict` (CI), not the raw delta; no lift check → the card says so; a trained ≠
  evaluated retrieval and `comparable: false` are called out. The prompt example renders
  `auto_rag_service._DOCUMENT_PREAMBLE_TEMPLATE`, so it can't drift from serving. Manifest key
  `reader_package` {model_card, evaluated, split, judge, verdict} + a RELEASE_NOTES line. Teacher
  targets: the report's `filter` {judge, keep, judged} + `revise` {critic, judge, rounds, kept} and the
  train counts `revised_kept` / `filtered_revised` / `filtered_revised_abstained` give the Filter and
  Critique-and-revise lines, plus a Limitations line when the filter judge IS the eval judge. A run
  trained before the report recorded them (e.g. #162) falls back to `teacher_provenance` over the cache,
  only while its train file's sha256 matches the report AND every trained answer matches its cache
  record (no dropped-answer breakdown then — that needs the training-time counts). **Across seeds**:
  export passes `seed_siblings(db, project, run)` — COMPLETED passage runs in the project with the
  same base model, the same `train_file_sha256` + `val_file_sha256` in their training reports and the
  same config bar `seed` / `training_runtime_id` / `seed_selection` / `_`-keys (a formal seed group
  or hand clones like p38's #160–162). Table: seed, run, test score, paired diff vs bar (CI),
  validation loss, this run bold; only siblings whose lift check matches this run's split, judge,
  rows, retrieval and bar score (the rest are named with the reason); the across-seed line is
  `paired_comparison_stats.seed_spread_evidence` on those scores (p38: +0.091, CI +0.028 to
  +0.155). The table never says how the shipped seed was picked — only `seed_selection` does. The card's caution line is
  generic; a Hub card still needs the user's education-only warning + blog links added by hand.
  UI: each row of ExportPanel's Hub-publish card shows `modelCardLine(manifest)`
  (`components/export/exportModelCard.ts`): span card + its evaluations, reader card + split · judge ·
  verdict, or a warning that a card-less export publishes a blank Hub page
  (`data-testid="export-publish-card-line-<id>"`).
- **Publish to the Hugging Face Hub** (`services/hub_publish_service.py`, `POST
  /projects/{id}/export/{export_id}/publish-hub` {repo_id, private, token?, license,
  commit_message}): a COMPLETED huggingface-format export's `model/` becomes the
  repo root (`upload_folder`), `manifest.json` + `RELEASE_NOTES.md` go under
  `brewslm/`; `card_with_hub_metadata` (pure) adds `license` / `language` to the
  card's front matter only when absent; token = request > `HF_TOKEN` > the
  `huggingface-cli login` cache, never stored; the record lands on the export
  manifest as `hub_publish` (disk + DB; the list route returns it). `api=` is
  injectable (tests use a fake HfApi, never the network — `tests/test_hub_publish.py`).
  **No local paths travel** (`services/portable_paths.py`, pure: `portable_text` / `portable_paths`
  — run-dir paths → relative, `.` for the dir itself, home → `~`): `run_export` stores the manifest
  through it with `run_dir` = the run folder's NAME (relative to `export.output_path`); the deploy
  re-validation and `last_deploy_execution` too; the publish uploads `brewslm/*` as scrubbed bytes
  (older exports hold absolute paths — the 2026-10-17 tagger manifest named the home dir, fixed on
  the Hub 2026-10-20). `_resolve_export_run_dir_from_export` (serve_service delegates) reads both
  spellings — never `Path(manifest["run_dir"])` directly. API responses (serve / deploy plans) keep
  absolute paths: they are for the local user.
  UI: the expanded Export-History row of a HF export (`ExportPanel`,
  `data-testid="export-hub-publish-<id>"`). Project 31's tagger: repo
  `TensorGreed/brewslm-sensitive-data-tagger` (see the workflow doc for which export).
- **Data provenance in the manifest** (phase G2): every format's `manifest.json` gains `provenance`
  = `{counts_from, sources[{id, kind, title, locator, ref, licence, licence_verified, usage,
  retrieved_at, train, val, test, excluded}], licences{<licence or "unknown">: train+val rows},
  warnings[{source_id,title,flag,licence,message}]}` (`provenance_service.export_provenance`).
  `counts_from` = `training_manifest` (the run's captured `data_provenance`, what it trained on) else
  `current_prepared_manifest` (experiments record no prepared version) else null. Warnings
  (`unknown` / `non_commercial` licences of sources that fed the run) never block an export.
  `RELEASE_NOTES.md` gets a "Data sources & licences" section (`release_notes_section`).
- **Serving gateway + MCP server (G11)**: `/v1` (`api/gateway.py` `v1_router`, mounted OUTSIDE the `/api` auth
  deps; `GatewayError` handler gives the OpenAI envelope `{error:{message,type,code}}`). Auth is always on
  (`gateway_api_keys`: sha256 hash, `bsk_` + 12-char prefix, `project_ids`, per-minute limit via an in-memory
  sliding window; Bearer or `X-API-Key`, never `?token=`). Keys: `/api/gateway/keys` (EDITOR on every listed
  project when auth is on). Model ids (`services/gateway_service.py`): computed slug (no column; oldest project
  keeps it, a later collision gets `-<id>`), `p<id>`, `<slug>` = `runtime_config.gateway.default_run_id` else
  latest servable run (`servable_run_service`, shared with the playground), `<slug>:run-N`, `<slug>:base`.
  Runtime: `runtime_config["gateway"]` `{upstream: in_process|openai_compatible, base_url, upstream_kind:
  vllm|ollama|openai, upstream_model_map, default_run_id, tools}`; in-process uses `local_chat_service.
  generate_reply` (temperature 0), upstream names default to the canonical `<slug>:run-N` / `<slug>:base`.
  Retrieval = ONE `auto_rag_service.retrieve_document_passages` call (to_thread; `AutoRagUnavailable` -> `applied:false, reason:no_index`) + `document_preamble` as ONE system message
  (client system appended), default ON for passage-trained runs, never a 500 without an index; `citations[n]`
  match the `[n]` numbering, `source_url` joined from `RawDocument`. Guided JSON from `runtime_config.
  guided_json.schema`: `response_format` json_schema (strict) for EVERY upstream kind (Ollama `/v1` ignores `format`, new vLLM dropped
  `guided_json`) and the reply is validated -> `{mode:enforced, via:response_format, valid, errors}`; client's own
  wins (`mode:client`); in-process `validated_only`; 502 never echoes the upstream body. `upstream_kind` is a hint only.
  Project delete -> `gateway_service.purge_project` (ids removed from keys, emptied keys revoked, logs deleted);
  keys list/revoke: creator, admin or owner of every scoped project; Bearer + differing `X-API-Key` = 401. `/v1`
  errors (404/405/422/500) use the OpenAI envelope (`main.py` handlers branch on `/v1`). MCP HTTP: Origin/Host/
  Content-Type checks, `--allow-remote` for non-loopback. Telemetry: `gateway_request_logs` via `served_model_telemetry_service.
  record_gateway_request` (timing/status/tokens only, NEVER prompt/reply text). In-platform callers use `run_internal` / `internal_key` (key id 0, never rate-limited, `execute_chat(record_telemetry=False)` so no log row; pipeline eval). Named tools
  (`gateway_tools_service`): safe `{field}` substitution, `@recipe` = `build_code_findings_prompt` (labels from
  the prepared manifest, else the taxonomy), name clash -> `<name>__<slug>` (lookup by exact exposed name, never suffix parsing; reserved: list_models/run_model/retrieve). Multi-LoRA:
  `serve_service.build_multi_lora_serve_plan` (shared base, rank rounding) + `/serve/multi-lora-*`.
  `app/mcp_server.py` is stdlib + httpx only and must import nothing from `app.models/database/services`
  (asserted in `tests/test_mcp_server.py`). Docs: `slm-docs/docs/deployment/gateway-and-mcp.md`.
- **Short Ship form (UI simplification phase 5, 2026-11-21)** — `ExportPanel` Package card: **Run**
  (`export-run-select`; preselected with `runSelection.defaultRunId` unless that run is a baseline / failed;
  options `#id · name` + ` · baseline` / ` · <status>`; baseline and failed runs only after `export-show-all-runs`,
  a picked one stays listed), **Format** (`export-format-select`: GGUF / HuggingFace; ONNX / TensorRT-LLM / Docker
  from Advanced › Other formats, shown in the main select as "<name> (Advanced)" while picked), **Quantization**
  (`export-quantization-select`; HuggingFace prefills `none`, any other format the default `4-bit`, until the user
  picks one — decision 3, UI-only). `AdvancedSection` `ship-export-advanced` (pageKey `ship`; `?open=` from
  `ProjectShipPage`, palette command) holds Other formats, Deployment Targets, the smoke toggle, Deploy / SDK Plan
  Target, Optimize for Target / Run Benchmark Matrix and their results. All state stays in the panel, so the
  catalog's recommended targets and `run_smoke_tests: true` are sent while it is closed. Bodies pinned by
  `ExportPanel.payload.test.tsx` (written and green on the pre-change form); `ExportPanel.stages.test.tsx` covers
  preselection, labels, the HF prefill and the Advanced formats.
- **Weightless runs are not exportable (2026-11-23)** — a simulated run / one with no saved weights (the eval summary's
  `_INTRINSIC_SKIP_REASONS`) gets a 400 `RUN_HAS_NO_WEIGHTS` from `POST /export/create`; `ExportPanel` disables Run Export
  with a visible reason (reads `cannotBeEvaluated(fetchEvalSummary(run))`, no second rule) and the Ship Coach says
  `export:weightless-run` instead of "Verdict scores it". Tests: `test_export_weightless_run.py`, `ExportPanel.weightless.test.tsx`.
  A baseline run (`config.is_baseline`, a base-model eval that trains nothing) is refused the same way when its output
  dir holds no weights (`metadata.reason = "baseline_experiment"`; 7h follow-up, gap G2). Before, Ship hid it behind
  "Show all runs" but the API created the export and it failed only at `/run` ("No model artifacts found").
- **Exports serve like the scored model (slice 4A, 2026-11-30)** — `serve.py` for HF / Docker / ONNX / GGUF shares
  `_SERVE_PROMPT_FORMAT` (`format_prompt`: `chat_messages` -> `tokenizer.apply_chat_template(add_generation_prompt=True)`
  when the tokenizer has a template, else `plain_prompt` = eval's fallbacks: `system\n\nprompt` /
  `role: content` lines + `assistant: `); GGUF uses `llm.create_chat_completion` when the file's metadata has
  `tokenizer.chat_template`, else the raw completion. The default (`APPLY_CHAT_TEMPLATE`, env `CHAT_TEMPLATE=off`
  overrides, request `raw: true`) comes from `export_service.serve_chat_template_default` = eval's rule
  (`build_eval_context` + `handler_wraps_own_prompt`: a handler that builds its own prompt -> off; unreadable -> on).
  HF / ONNX default temperature 0 (greedy; HF was 0.7). Every script binds `HOST` (default 127.0.0.1) / `PORT`
  (8080); every generated Dockerfile has `ENV HOST=0.0.0.0`. `manifest.serving` + a `Serving:` release-notes line
  (`serving_release_note`). Tests: `tests/test_export_serves_like_scored.py` (scripts exec'd with fake tokenizer /
  llama objects; nothing loads a model).
- **Opt-in Ollama smoke test (slice 4A)** — `services/ollama_smoke_service.py` (`run_ollama_smoke_test`, httpx
  async, injectable `transport`): `GET /api/version` -> blob `HEAD`/`POST /api/blobs/sha256:<d>` -> `POST /api/create`
  {model, files, template, system, parameters from `parse_modelfile(Modelfile)`} -> `POST /api/generate` (num_predict
  capped at 128) -> `DELETE /api/delete` (always once `/api/create` was ATTEMPTED -- `create_attempted` is set before
  the POST, since a timed-out create may still have made the model; a 404 on delete counts as removed; a failed
  delete's message names the model + host and `ollama rm <name>`). Host = `configured_ollama_host()` (env
  `OLLAMA_HOST`, the synth backend's default, scheme added); the saved / shown host is `display_host` (no
  `user:pass@`). It LOADS A MODEL INTO THAT OLLAMA -- the same one synthetic data and the LLM judge use (memory /
  queueing shared while it runs). Never raises for Ollama trouble: `{ok, stage, message, ...}`; `progress(fraction,
  message)` hears each stage. `export_service.check_export_smoke_testable` (GGUF + COMPLETED only, else
  `SmokeTestUnsupported` -> 400; unknown -> 404) + `run_export_smoke_test` store the result as `manifest.smoke_test`.
  Route `POST /export/{id}/smoke-test`: inline 200 by default; `?async_job=true` -> 202 + an `export_smoke_test` Job
  (checks first, so a bad request is a 4xx and no Job; the runner commits the manifest, then raises with the
  message when `ok` is false -- a failed test is a FAILED Job, never a silent "Done"). The bell deep-links it to Ship
  > Package and summarises "export #N answered · <total> s · <host>" (+ "temporary model ... not removed"); the 202
  wakes the bell's poll (`jobWake`). UI: `components/export/ExportSmokeTest.tsx` uses the async path, polls `GET
  /jobs/{id}` (2 s) and then reads the recorded result from `GET /export/list` (pass or fail), in a completed GGUF
  Releases row (`export-smoke-test-<id>`, progress `export-smoke-progress-<id>`, result `export-smoke-result-<id>`).
- **One chat-template decision per GGUF package (slice 4 review)** — `export_service.gguf_package_template(serve_chat,
  experiment)`: `serve_chat_template_default` (eval's rule) decides once; serve.py's `CHAT_TEMPLATE` default, the
  Modelfile TEMPLATE and so the smoke test follow it. On -> `gguf_chat_template.modelfile_template` (the run's template,
  or a note: Ollama uses the GGUF's own, as serve.py does). Off (task builds its own prompt) -> a pass-through
  `TEMPLATE """{{ if .System }}{{ .System }}\n\n{{ end }}{{ .Prompt }}"""` (family `raw`), i.e. serve.py's
  `plain_prompt`, never the GGUF's chat template. The "Serving" release-notes line names serve.py and the Modelfile
  together; the "Chat template" line says "none -- passes the prompt through" for `raw`. serve.py (all formats)
  answers 422 with neither `prompt` nor `messages` (`require_input`) and returns `prompt_format_note` (why it fell
  back to raw: no tokenizer / GGUF template, render failed, request raw, `CHAT_TEMPLATE` off; None when off is the
  package's own default). `serve_service._build_builtin_template` (builtin.fastapi) passes the plan's `HOST` /
  `PORT` in the command and `launch_spec.env`. Tests: `test_export_scoping_and_merge.py`
  (`test_serve_py_modelfile_and_notes_agree_on_the_chat_template`), `test_export_serves_like_scored.py`. The suite's
  `ollama --version` check is labelled as a CLI check only; vLLM / TGI "smoke" checks are likewise install checks
  (unchanged). Tests mock Ollama (`httpx.MockTransport`) -- never a real :11434.
- **Export list carries the manifest (slice 4A)** — `GET /export/list` now returns `manifest`, `export_format` and
  `experiment_id`: the Releases manifest viewer, `modelCardLine` and the Publish row read them (before, the list had
  no manifest, so the card line always said "No model card" and the viewer "No manifest generated yet").
- **Generic model card (slice 4A, S10-e)** — `services/model_card_service.py`: HF / Docker exports with no span or
  reader card write `model/README.md` (`build_generic_model_card`, pure) from `eval_summary_service.build_eval_summary`
  (`evaluation_from_summary`: headline + paired `evidence` CI / verdict, copied not derived; only when the summary is
  for this run). Education-only / no-expert-advice warning before `## Model`, brewslm.com links, prompt format
  follows `serving.chat_template`, `pipeline_tag` text-classification only when the saved config's architecture is
  `*ForSequenceClassification`. `manifest.model_card` {kind: generic, evaluated, split, metric, verdict, rows,
  eval_result_id}; `exportModelCard.ts` names it. "N paired rows" only when the count is the paired evidence's `n`
  (`rows_paired`); a fallback to `evaluated_samples` reads "N rows evaluated".
- **Release-notes licences + rows (slice 4A, X)** — `provenance_service.export_provenance`: licence = source's, else
  its documents' `license_info` (`licence_source: documents`), else the counts manifest's recorded `licence`
  (`recorded`); counts entries whose source id no longer exists are listed (`current: false`). Documents of which
  some carry no licence give "<licence>; unknown" (`_licence_from_documents`), and `licence_flags` flags a "; "-joined
  licence with an unknown part, so the unknown-licence warning is not suppressed. New keys
  `per_source_counts`, `unattributed`, `split_totals` (+ `split_totals_from`; from the counts + unattributed, else
  the prepared manifest's `splits`). `release_notes_section`: "licence not recorded" (was "unknown"), "rows not
  recorded per source" instead of 0/0/0, "Rows in the splits" + "Rows not traced to a source" lines.
