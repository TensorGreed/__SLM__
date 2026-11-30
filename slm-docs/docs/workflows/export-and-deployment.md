---
sidebar_position: 6
title: Export + deployment
---

# Export + deployment

Stages 10 (compression) and 11 (export) of the [pipeline](pipeline-overview.md). On the **Ship** page they are one flow with four stages in a step bar: **Package** (compress, export, the Releases list), **Publish** (the Hugging Face Hub), **Deploy** and **Monitor** (`/project/<id>/ship?stage=package|publish|deploy|monitor`). This page covers the artifact production side; once you have an export, the [Deployment](../deployment/plan.md) section handles plan → smoke → promote → telemetry.

## Compression

Optional. Quantises / prunes the trained checkpoint to fit a target's weight budget.

| Method | What it does | Use it for |
|---|---|---|
| GGUF-Q4 | 4-bit weights via `llama.cpp` quantiser. | Browser, mobile, edge GPU. |
| GGUF-Q8 | 8-bit weights, half memory of FP16. | Edge GPU, low-RAM server. |
| ONNX-INT8 | INT8 quantisation via ONNX Runtime. | Mobile, edge, browser. |
| Pruning | Structured pruning (experimental). | Specialised research / latency. |

### UI

**Ship** → **Package** → **Options** → **Compress first** (the old Compression tab; `/pipeline/compression` now redirects there). Pick the **Training run** (only completed runs are listed); the model path fills in automatically. Then choose the format and bit width. The job is queued, and its status shows on the timeline.

- **LoRA runs just work.** A LoRA run saves only an adapter. Compression detects that and merges it into its base model (the one recorded in `adapter_config.json`) before converting.
- **Outputs are filed per run.** Anything converted from a run's weights lands in `data/projects/<id>/compressed/exp-<run>/`, and so does anything converted from that run's own outputs: merge the adapter first (`compressed/exp-<run>/merged/`), quantize the merged model, and the GGUF still lands under the run. Export reads that folder, which is why picking the run matters.

### CLI

```sh
brewslm compress --project 1 --experiment 42 \
  --method gguf_q4 --output-name "q4-v1"
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/compression/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "experiment_id": 42,
    "method": "gguf_q4",
    "output_name": "q4-v1"
  }'
```

### Reason codes you might hit

| Code | Means |
|---|---|
| `export_quantization_failed` | Quantiser exited non-zero. Logs in the job result; common cause is unsupported activation type. |
| `export_artifact_missing` | Source checkpoint isn't where compression expects it (e.g. promoted to a non-existent step). |

## Export

Builds the **deployable artifact bundle** for a target. The export job wraps weights + tokenizer + manifest into the layout the target runtime expects.

**What gets packaged:**

- **HuggingFace / Docker:** the run's model. If the run is a **LoRA adapter**, it is merged into its base model first (merged in fp32, then saved in the base checkpoint's dtype). The bundle is a standalone model that vLLM, TGI and `serve.py` can load without the base. The manifest records this as `model_artifacts.source = "merged_lora"`, and `merged_from_adapter` names the base model.
- **GGUF / ONNX / TensorRT:** only the converted file from **this run's** `compressed/exp-<run>/` folder. If this run has no GGUF / ONNX file at the export's bit width yet, the export converts it first (the same command and folder as *Compress first*; GGUF at the chosen bits: 2 `Q2_K`, 3 `Q3_K_M`, 4 `Q4_K_M`, 5 `Q5_K_M`, 6 `Q6_K`, 8 `Q8_0`, no quantization = F16; ONNX int8) and says so in the status line, `manifest.auto_conversion` and `RELEASE_NOTES.md`. A label BrewSLM does not convert to (for example `Q4_0`) fails with the list above instead of producing another type. The conversion (here, and the queued **Compress first** job) writes to a temporary folder and moves the file into place with a success marker only when it succeeded, so a failed, timed-out or killed conversion leaves nothing an export would package; two conversions of the same run never run at once, and a second export reuses the file only at its own bit width. When that conversion fails, or cannot run here (TensorRT, or no external compression backend), export fails with a message telling you to compress the run first. It never packages the raw weights under a GGUF/ONNX label, and never another run's file.
- **Decoding as evaluated:** HuggingFace / Docker bundles get a greedy `generation_config.json`; a GGUF bundle gets an Ollama `Modelfile` (`FROM "./model/<file>.gguf"` + `PARAMETER` lines; `ollama create <name> -f Modelfile`), and its `serve.py` defaults to the packaged file and to the same settings. The settings are the run's evaluated decoding (its newest eval's recorded decoding and max new tokens as `num_predict`); without a recorded one they are greedy: `temperature 0`, `repeat_penalty 1.0`, `top_k 0`, `top_p 1.0`, `min_p 0.0`. `manifest.decoding` records what was written and where it came from. The packaged GGUF is the one at the export's bit width, and the deployment report's launch example names it.
  The `Modelfile` also carries the chat template the run was trained with, when its training report says the rows
  were wrapped with the tokenizer's chat template: that template, converted
  to an Ollama `TEMPLATE` for ChatML (Qwen, SmolLM and others; with the template's built-in default system message as
  `SYSTEM`), Llama 3 (without date / tool preambles) and Gemma turn formats, plus the matching `stop` token, and
  `num_ctx` = the run's `max_seq_length` plus the generation budget (`num_predict`, else 256), at least 2048, when
  the run recorded a `max_seq_length`. Any other template, a run trained with its own prompt
  format, or no saved template: no `TEMPLATE` line, and a comment in the `Modelfile` and a "Chat template" line in
  the release notes say Ollama will use the template in the GGUF metadata or its default for the base family.
  `manifest.decoding.template` records which (`written`, `family`, `source` or `reason`).
- **Prompts formatted as evaluated:** every generated `serve.py` (Hugging Face, Docker, ONNX, GGUF) formats a
  request the way held-out evaluation did: the turns go through the model's chat template
  (`apply_chat_template(..., add_generation_prompt=True)`; for GGUF the template stored in the GGUF file, via
  llama.cpp's chat completion) unless the task builds its own complete prompt (for example label
  classification), in which case prompts are sent as written. A request takes `prompt`, an optional `system`
  message, or a whole `messages` dialogue; `"raw": true` (or `CHAT_TEMPLATE=off` for the server) sends the prompt
  exactly as written. The response says which was used (`prompt_format`). Decoding defaults to greedy, as
  evaluated. `manifest.serving` records the default and why, and a "Serving" line in `RELEASE_NOTES.md` says how
  to run it.
- **Where serve.py listens:** `HOST` (default `127.0.0.1`, this machine only) and `PORT` (default `8080`). The
  generated `Dockerfile` sets `ENV HOST=0.0.0.0`, so `docker run -p 8080:8080 ...` keeps working.
- **Model card for any task:** a Hugging Face / Docker export that is not a span tagger or a passage reader gets a
  generic `model/README.md`: front matter (base model, `pipeline_tag`, tags), an education-only / no-expert-advice
  warning at the top, the base model and task, the held-out comparison with the base model when one is recorded
  (split, paired rows, metric, both scores, the change and its 95% interval, the verdict), the prompt format and
  decoding, limitations, and a link back to BrewSLM. Without a recorded comparison the card says so and makes no
  score claim. `manifest.model_card` = `{kind: "generic", evaluated, split, metric, verdict, rows,
  eval_result_id}`; the Publish row names it.
- **Licences and rows in the release notes:** each source's licence is its own, else the licence its documents
  carry ("from its documents"), else the one recorded when the splits were prepared; "not recorded" only when none
  of those has one. A source the prepared splits name that was since re-imported under a new id is still listed
  ("no longer in the project") with its rows. A "Rows in the splits" line gives train / val / test totals; when
  the prepared splits recorded no per-source counts, each source says "rows not recorded per source" instead of
  0 / 0 / 0, and rows not traced to any source get their own line.

### Target → output bundle layout

| Target | Bundle contents |
|---|---|
| `vllm_server` | `huggingface/` directory (config.json, tokenizer.json, safetensors). |
| `mobile_cpu` | `coreml/` or `onnx_int8/` plus a tiny inference shim. |
| `browser_webgpu` | `gguf_q4/` + `transformers-js` config. |
| `edge_gpu` | `onnx/` + tokenizer + a deployment README. |

### UI

**Ship** → **Package** → **New export** (`/pipeline/export` now redirects to Package). The form asks three things:

- **Run** — preselected: the run the Results pages open on (the newest completed run that is not a baseline or one seed of a multi-seed group), labelled `#id · name`. Baseline and failed runs are listed only after **Show all runs**.
- **Format** — **GGUF (Ollama, CPU)** (the default) or **HuggingFace**. ONNX, TensorRT-LLM and Docker are under **Advanced** → *Other formats*.
- **Quantization** — `4-bit` by default; picking **HuggingFace** fills in **None** (a merged full-precision model). A quantization you pick yourself is kept when you change the format.

Click **Run Export**. Artifact lands under `DATA_DIR/exports/project-{id}/export-{id}/`.

**Advanced** (collapsed; `?open=ship-export-advanced`, ⌘K "Export: advanced") holds the rest, and what it holds is sent even while it is closed:

- **Deployment Targets** — the targets compatible with the format; the recommended ones are selected (**Use Recommended** resets them).
- **Run local smoke tests for selected runner targets** — on by default. These check that the runtime is
  installed (vLLM importable, the TGI launcher or Docker present, `ollama --version`); they do not load the model.

**Smoke test (GGUF, opt-in):** expand a completed GGUF export in the Releases list and click **Run smoke test**
(optionally type a prompt). It runs as a background job (the bell shows its progress and outcome). BrewSLM loads
the package into the Ollama it is configured with (`OLLAMA_HOST`, default `http://localhost:11434` -- the same
Ollama synthetic data and the judge use, so the model sits in its memory while the test runs) as a temporary model built from the export's `Modelfile` (the GGUF is uploaded
as a blob, skipped when Ollama already has it), asks the one prompt, checks the answer is not empty, and removes
the temporary model. The row shows pass / fail, the prompt, an answer excerpt and the timings (load, answer,
total); the latest result is kept on the export's manifest as `smoke_test`. Nothing runs on its own. When no
Ollama answers at that host the result says so ("No Ollama reachable at ..."). The temporary model is removed
even when loading it failed; if removing it fails, the message names it (`ollama rm <name>`). The saved host
never carries a `user:pass@` part. API: `POST /api/projects/{id}/export/{export_id}/smoke-test` with
`{"prompt": null}` → `{ok, stage, host, model, prompt, answer_excerpt, timings, deleted, message}` inline, or
`?async_job=true` → 202 + an `export_smoke_test` Job (failed when the test fails; the result is on the manifest
either way); 400 for a non-GGUF or unfinished export.

A GGUF package decides its chat template once: `serve.py`'s default (`CHAT_TEMPLATE`), the `Modelfile` TEMPLATE and
so the smoke test agree. When held-out evaluation used the chat template, the Modelfile carries the run's template
(or a note, and Ollama uses the GGUF's own); when the task builds its own prompt, the Modelfile's TEMPLATE passes
the prompt through as written, like `serve.py`. The release notes' "Serving" line names both.
- **Deploy / SDK Plan Target** — the target the **Deploy / SDK Plan** buttons in the exports list plan for.
- **Optimize for Target** and **Run Benchmark Matrix**, with their results (see *Optimize* below).

### CLI

```sh
# Server export
brewslm export --project 1 --experiment 42 \
  --target vllm_server --format huggingface

# Mobile export
brewslm export --project 1 --experiment 42 \
  --target mobile_cpu --format onnx_int8

# With smoke checks
brewslm export --project 1 --experiment 42 \
  --target vllm_server --format huggingface --smoke-test
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/export \
  -H "Content-Type: application/json" \
  -d '{
    "experiment_id": 42,
    "target_profile": "vllm_server",
    "format": "huggingface",
    "smoke_test": true
  }'
```

Returns:

```json
{
  "export_id": 19,
  "status": "running",
  "artifact_key": "export.vllm_server.42",
  "output_dir": "/data/exports/project-1/export-19/",
  "smoke_test_planned": true
}
```

Once done, the artifact contains:

```
exports/project-1/export-19/
├── huggingface/                     # the actual artifact
│   ├── config.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── model.safetensors
├── manifest.json                    # source experiment + every transform applied
├── smoke_results.json               # if --smoke-test
└── README.md                        # deployment instructions for this target
```

The manifest holds no machine-specific path: `run_dir` is the run folder's name (`run-<timestamp>`, relative to the export folder), paths inside the run are relative to it, and anything else under your home directory is written as `~/…`. Exports made before this change still hold absolute paths; BrewSLM reads both.

### Shipping one seed of a multi-seed run

A multi-seed run (*Seeds* in the training config, or **Check across 3 seeds** on the Results summary) trains the same recipe N times. The lift check reports the group; to ship you need one model. When the latest run is a multi-seed group, **Ship** → **Package** opens with a **Pick the seed to ship** card (the seed table also appears on the Results summary card of a multi-seed run). The table lists every seed: its run id, its **validation** metric, and its test score when the lift check has one. The seed to ship is picked by the validation metric only:

| Task type | Picked by |
|---|---|
| Token classification | highest validation span F1 |
| Classification | highest validation macro-F1 (accuracy when macro-F1 wasn't recorded) |
| Anything else | lowest validation loss |

Ties go to the lower run id. A seed without the metric in its training report is listed but never picked. Test examples, the answer key and external benchmarks are never used to pick: they are what the shipped model is reported on, and choosing on them would make those numbers optimistic. The test column is shown for comparison only.

**Ship this seed** runs the normal export of the picked seed (Hugging Face format) and records the choice on the group's leader run. The export says how the seed was chosen, for example "Picked seed 43 (run #102) of 3 by validation span F1 (higher is better; values: seed 42 0.81, seed 43 0.84, seed 44 0.82)". That sentence appears in `manifest.json` (`seed_selection`, with every seed's value), in `RELEASE_NOTES.md`, and, for a span tagger, as a **Seed selection** line in the model card. A later export of the same seed carries it too.

API: `GET /api/projects/{id}/seed-groups/{leader_id}/pick` (add `?metric=span_f1_tuned|span_f1|macro_f1|accuracy|eval_loss` to override the default; for a span tagger the default is the validation span F1 **with each seed's tuned thresholds** — `thresholds.json` → `tuned.micro_f1_after`, the decoding the model is served with — when every seed was tuned on the validation split, else the trainer's argmax validation F1) and `POST /api/projects/{id}/seed-groups/{leader_id}/ship` with `{"export_format": "huggingface", "metric": null, "run_smoke_tests": true, "evaluate_if_missing": true}`. The response includes the export's id, status and output path.

**A span seed with no evaluation is evaluated first.** A span tagger's model card states its evaluation and human-review evidence from the picked run's own evaluations, and a seed child has none until it is lift-checked (the watcher checks the group's leader, not each child). Ship runs the span lift check on the picked seed when it has no evaluation on record — the test examples and, if there is one, the answer key — before exporting, and the response carries it as `evaluated_before_ship` (`null` when the seed already had one). Send `"evaluate_if_missing": false` to refuse instead: the API answers 409 naming the run and the lift-check call to make, and records nothing.

### Publishing to the Hugging Face Hub

A completed Hugging Face-format export can be pushed to the Hub as a model repo. Open **Ship** → **Publish**: there is one row per completed Hugging Face export. Fill in the repo as `owner/model-name` (tick *private* to keep it unlisted), then **Publish to Hugging Face**. What goes up:

- the export's `model/` folder as the repo root: weights, tokenizer, `README.md` (the model card the export wrote: a span-tagger, passage-reader or generic card, with `license: mit` and `language: en` added to its front matter when the card has neither), and for a span tagger `thresholds.json` + `label_space.json`;
- `brewslm/manifest.json` and `brewslm/RELEASE_NOTES.md`, so the run id, seed selection and every transform travel with the model. Both are uploaded with local paths made relative, so an older export's absolute paths (which name your home directory) never reach the Hub.

The server's token is used (`HF_TOKEN`, or the `huggingface-cli login` cache); the request may carry one instead, and it is never stored. The publication is recorded on the export's manifest as `hub_publish` (repo id, URL, commit, time) and the row shows the repo link and commit afterwards; publishing again to the same repo makes a new commit.

API: `POST /api/projects/{id}/export/{export_id}/publish-hub` with `{"repo_id": "owner/name", "private": false, "token": null, "license": "mit", "commit_message": null}` → the `hub_publish` record. 400 for a bad repo id, a missing token, or an export that is not a completed Hugging Face export; 502 when the Hub refuses the upload.

### Reason codes you might hit

| Code | Means |
|---|---|
| `export_run_failed` | Generic export failure — read the timeline. |
| `export_artifact_missing` | Source checkpoint / tokenizer missing. |
| "No GGUF artifact for run #N" | This run has no converted file and the export could not convert it (the message says why). Open **Ship** → **Package** → **Options** → **Compress first**, pick run #N, convert it, then export again. |
| "…is a LoRA adapter and merging it into … failed" | The base model couldn't be loaded (offline without a cache, or torch/peft missing in the backend). |
| `export_quantization_failed` | Mid-export quantisation step failed (when target requires INT8/Q4). |

## Optimization recommendations

Before exporting, the Optimize panel (Ship → Package → **Advanced** → **Optimize for Target**) ranks candidate target configurations by latency / memory / quality tradeoff. The result is labelled with **provenance**:

| Provenance | Means |
|---|---|
| `measured` | Real benchmark ran on the target. Highest trust. |
| `estimated` | Heuristic estimate from model + target metadata. |
| `mixed` | Some metrics measured, some estimated. |

Always read provenance before committing — see [Measured vs estimated](../reliability/measured-vs-estimated.md).

## Pre-deploy checklist

Before moving on to [plan + smoke + promote](../deployment/plan.md):

- [ ] Export `status=succeeded`.
- [ ] `smoke_results.json` shows pass rate ≥ your eval pack's gate threshold.
- [ ] `manifest.json` lists every transform applied (no surprise quantisation steps).
- [ ] README in the bundle has instructions that match your serving env.
- [ ] [Deployability score](../deployment/rollback-and-score.md) returns `ready` (or `caution` with a justification).

Don't skip the checklist even when in a hurry — every box maps to a class of post-deploy incident.

## Mobile + browser bundles

The export job for `mobile_cpu` / `browser_webgpu` produces a **runnable reference bundle** (CoreML for iOS, ONNX for Android, transformers.js for browser) with:

- Deterministic directory structure.
- README with smoke-test instructions.
- One-line "load + infer once" entrypoint.

Useful for handing the artifact to a mobile or web team without 12 follow-up questions about file layout.

## Final advice

**Deploy the smallest model that meets your quality bar.** Smaller is cheaper, faster to iterate, easier to host. If a 1B model passes your eval gates, ship that — even if a 7B model passes them with more headroom. Headroom you don't need is overhead.

## Next

- [Deployment → Plan](../deployment/plan.md) — what to do with the export.
- [Deployment → Smoke + promote](../deployment/smoke-and-promote.md) — the safety loop.
- [Measured vs estimated](../reliability/measured-vs-estimated.md) — provenance on optimisation metrics.
