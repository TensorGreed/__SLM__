---
sidebar_position: 4
title: Training
---

# Training

Stage 8 of the [pipeline](pipeline-overview.md). BrewSLM treats training as a **first-class resumable + reproducible primitive**: every launch snapshots an immutable manifest, every checkpoint is browsable + promotable, every run is rerun-able from a single id.

## Three ways to start a run

| Want | Surface |
|---|---|
| Fill in the form and train (base model, task, seeds) | UI → **Train** → **Train** button, then **Launch** |
| Pick a training preset, see resolved defaults, tweak a config knob | UI → **Train** → **More options** → *Training presets* / *Model and hyperparameters* |
| Reproduce a known-good run | UI / CLI → `train rerun --experiment N` |
| Brief in plain English, accept the plan | UI / CLI → Autopilot → [Newbie autopilot](newbie-autopilot.md) |

## Start a fresh run

### UI

**Train** (`/project/<id>/train`) is a single form page with no steps. The form is prefilled from the latest run's config, or from the project's base model when there is no run yet.

**Page one** asks only:

1. **Base model** — a text field plus **Browse**, which opens the *Base model registry* section.
2. **Task** — read-only, prefilled from the project's task type, with **Change**.
3. **Seeds** — *One run* or *Three seeds — pick the best by validation*.
4. **Run name** — optional; blank names the run after the date (e.g. `run-2026-10-17-1830`).
5. **Readiness line** — the capability preflight, run on load and whenever the base model changes. It reads "Ready to train.", "Ready to train, 2 warnings." or "N blocking issues." with the issues listed and a **Fix** button that opens the *Checks* section; **Check again** re-runs it.
6. **Train** (labelled "Train 3 seeds" for three seeds) opens the launch confirmation: the resolved config and the estimate (gpu_hours, USD, CO2, provenance, confidence band; pulled from real history when available, estimated otherwise — see [Measured vs estimated](../reliability/measured-vs-estimated.md)). **Launch** creates the run and starts it; **Cancel** creates nothing. A seed group's bell entry follows its seed runs ("seed 2 of 3 · step 40/216") and ends with "3 seeds · 216 steps each". A run that was created but never started (for example from the API) waits in the Runs list; while the form still shows exactly that run's settings, the form says so and **Train** opens that run's launch confirmation instead of creating a second run. Change any setting (or type a run name) to create a new run instead. **Start** on the run's row works as before.

**More options** (collapsed by default) holds everything else, each as a collapsible section that loads only when opened. **Common** lists the first three; the rest sit under **Advanced** in the same panel (⌘K: "Train: more options, advanced"). Values you set in a section are kept, and sent, when it is closed again:

| Section | What is in it |
|---|---|
| *Model and hyperparameters* (Common) | Epochs, batch size, learning rate, optimizer, OCR-noise copies (token classification), the model recommender and benchmark sweep |
| *LoRA and advanced training* (Common) | PEFT, precision, OOM retry, curriculum, alignment, observability |
| *Seeds* (Common) | Base seed, explicit list, parallel dispatch |
| *Checks* | Data readiness, effective config (the resolved defaults with provenance: `recipe` / `domain_pack` / `model_metadata` / `default`), preflight + plan |
| *Cloud burst* | Cloud burst planning |
| *Training presets* | Preset config patch (the API and CLI call these *recipes*: `safe-balanced-sft`, `lora-fast`, `classification`, `seq2seq`, …), hardware auto-tuner, runtime defaults |
| *Plan and gaps* | Plan refinement, config gaps, trainability forecast, archetype comparison, alignment scaffold |
| *Base model registry* | Browse and validate base models |
| *Task type* | Change the project's task type |
| *Pipeline presets* | End-to-end pipeline presets |
| *Adapter Studio* | Dataset adapters |
| *Tokenization* | Token-length distributions and tokenization |

A section opens from the URL: `/train?open=<id>` with ids `model`, `lora`, `seeds`, `checks`, `cloud`, `presets`, `plan`, `models`, `task`, `pipeline-presets`, `adapters`, `tokenization` (an Advanced one opens Advanced too; `train-advanced` opens just the disclosure). The scoring settings that used to be Train sections (*Tool-call scoring*, *Plan schema and rubric*, *Remediation checks*, *SQL execution match*, *Automatic base-vs-fine-tuned check*) live on **Results › Verdict › How it's scored › Change how it's scored**, next to the scores they change; the old `/train?open=tool-scoring|structured-plan|remediation|sql-execution|auto-lift` links land there. The retired `/training-config`, `/models`, `/recipe-picker`, `/recipes`, `/adapter-studio` and `/pipeline/tokenization` URLs redirect into the matching section.

The **training mode** (`sft` / `dpo` / `orpo` / `classification` / `seq2seq` / `distillation`, filtered to what the preset + model support) is set in the config sections; `distillation` trains against captured teacher logits — see [Distillation](distillation.md).

The **Runs** list (live loss, kill switch, compare, dashboard) sits below the form on the same page.

### CLI

```sh
# Use a named recipe
brewslm train start --project 1 \
  --recipe safe-balanced-sft \
  --base-model 12

# Or pass an explicit config
brewslm train start --project 1 \
  --base-model 12 \
  --training-mode sft \
  --learning-rate 2e-4 \
  --num-epochs 3 \
  --batch-size 8

# Autopilot path
brewslm train start --project 1 --autopilot --one-click \
  --intent "Support FAQ, deploy on vLLM."
```

### API

```sh
# Preflight
curl -X POST http://localhost:8000/api/projects/1/training/preflight \
  -H "Content-Type: application/json" \
  -d '{
    "base_model_id": 12,
    "recipe": "safe-balanced-sft",
    "training_mode": "sft"
  }'

# Start
curl -X POST http://localhost:8000/api/projects/1/experiments \
  -H "Content-Type: application/json" \
  -d '{
    "base_model_id": 12,
    "recipe": "safe-balanced-sft",
    "training_mode": "sft",
    "config": {"learning_rate": 2e-4, "num_epochs": 3}
  }'
```

## What the trainer gets right by default

Every supervised (prompt → answer) run applies four defaults. They matter more
than any hyperparameter:

| Default | What it means | Opt out |
|---|---|---|
| **Eval-matched prompt format** | Rows are rendered with the base model's own chat template (`tokenizer.apply_chat_template`), the same prompt shape evaluation on test examples and serving use. Base models without a template train on the raw prompt. | `"use_tokenizer_chat_template": false` falls back to the `chat_template` preset (`llama3` / `chatml` / `zephyr` / `phi3`). |
| **Answer-only loss** | Prompt tokens are masked (label `-100`), so the model learns to *answer*, not to echo questions. Plain-text rows (no answer field) still train on every token. | — |
| **Learns to stop** | Every row ends in a real end-of-sequence token that is never masked as padding, so answers don't ramble. Rows whose answer is cut off by `max_seq_length` are dropped, with a warning. | — |
| **Epochs scale with your data** | `auto_epochs` aims for about 200 optimizer steps. Small datasets first drop gradient accumulation (down to 1) so each pass makes more updates, and only then add epochs. Epochs are capped by dataset size: 4 below 100 rows, 8 below 1,000, 3 otherwise. Example: 108 rows at batch size 4 trains for 8 epochs (216 steps); before, it stopped at 45 steps and barely moved. The chosen plan is recorded in the run's `training_report.json` under `runtime_environment.auto_epochs`. | Pass `num_epochs` explicitly (UI field, `--num-epochs`, or API config). An explicit count is used exactly. |
| **LoRA layers fit the model size** | `target_modules: "auto"` adapts **every linear layer** (attention + MLP) for causal-LM models up to 2B parameters, and the classic `q_proj, v_proj` for larger models and other task types. Query/value alone gives a small model too little capacity: on the Support FAQ sample, held-out F1 went from 0.15 to 0.20 (SmolLM2-135M) and from 0.26 to 0.31 (Qwen2.5-1.5B) with all linear layers, for about 1.6× the training time and a 5–8× larger adapter. The choice is recorded under `runtime_environment.lora_target_modules`. | Set **Target Modules** (UI) or `target_modules` (API) to a list such as `["q_proj", "v_proj"]`, or to `"all-linear"`. An explicit value is used exactly. |
| **Activation checkpointing only when it buys memory** | `gradient_checkpointing: "auto"` recomputes activations in the backward pass only for models above 2B parameters. For smaller models it is off: on the GB10 the default Support FAQ run took 30 s with it and 19 s without, with identical loss. The training report records what the run actually used, alongside `model_dtype`, `attn_implementation` and `optimizer_effective` (for example `paged_adamw_8bit` falls back to `adamw_torch` when bitsandbytes is not installed, and FlashAttention 2 falls back to SDPA when `flash_attn` is not installed). | Set **Gradient checkpointing** (UI) or `gradient_checkpointing: true/false` (API). An explicit value is used exactly. |

Rows are paired from `source_text`/`target_text` first. After that come
`question`/`prompt`/`instruction` (with Alpaca-style `input` as context)
against `answer`/`completion`/`output`/`response`. A display-only `text`
field never overrides a real prompt/answer pair.

## Only have documents? Continued pretraining

If your data is plain documents with no question or answer columns (PDF, Word or HTML, for example), confirm the task type as **Plain text (learn the domain's language)**. Training then runs as **continued pretraining** (`training_mode: domain_pretrain`) unless you pick a mode yourself (**Train** → **More options** → **Advanced** → **Training mode**).

- **Packing.** Every document is joined, with an end-of-text token between documents, and cut into full `max_seq_length` blocks. The model learns to predict every token. Nothing is padded away, and long documents aren't truncated.
- **Defaults for this mode.** LoRA on **all linear layers** (`target_modules: "all-linear"`), `lora_r` 64 / `lora_alpha` 128, learning rate 1e-4, warmup 0.05, and packing on. They apply only to settings you didn't choose.
- **How it's measured.** **Perplexity** (plus mean NLL and bits per byte, which compares fairly across tokenizers) on the test examples (the prepared test split), for both the base model and your run. The automatic lift check reports it as `perplexity: 2.39 → 1.24 (better than base)`, and lower is better. Any test split that has only plain text is scored this way too, instead of failing.

Continued pretraining teaches the model your domain's language. To make it *answer questions* from your documents, turn on document grounding in the playground on **Results** → **Try it** (see [Chat with a run](#after-training-did-it-help-and-chat-with-it)).

## Only have documents, but want a Q&A assistant?

Continued pretraining teaches the model your documents' language; it does not make it *answer questions*, and there is nothing to score it against. For that you need question→answer pairs to train on and an answer key to measure with. The **Turn your documents into a Q&A assistant** card on the **Train** page (the Coach suggests it on a documents-only project) does the whole chain as one background job:

1. **Generates question→answer pairs** from your cleaned document passages with the synthetic-data model (a local Ollama model, a configured teacher endpoint, or a cloud model): three pairs per passage by default, each answerable from that passage alone, for up to 60 passages. They land in the **Data** → **Generate** step's review queue as accepted rows (source `documents_qa_flow`), so you can still reject or purge any.
2. **Keeps an answer key**: for every passage, one *different* question the training pairs don't ask, saved to the practice answer key (source `documents_qa_flow`).
3. **Sets the task type** to Q&A (your chosen base model is kept).
4. **Splits** the pairs into train / validation / test examples (document passages are not training rows and drop out).
5. **Trains** with your current defaults and lets the automatic lift check score the run against the base model. The Results page then answers "better than the base model, and by how much?", with the usual row-count and "within noise" notes.

**The answer key must be quotable.** The evaluation question each passage yields becomes an answer-key row that a reader *with the passage in front of it* is scored against — so it is held to a stricter standard than the training pairs. The prompt asks for a question that stands on its own (never "this subsection" or "the passage"), an answer that is the passage's own complete statement of the fact (not a selection from a list, not a summary, nothing the passage doesn't say), and never a question built on a chunk's cut-off first or last fragment. Behind the prompt a deterministic gate drops what slips through: a question that points at the passage ("the passage mentions…", "mentioned above", "this subsection") or an answer whose content words are mostly absent from the passage (`EVAL_ANSWER_SUPPORT_MIN` 0.7). Dropped keys are counted by reason on the flow's result (`eval_rejected`), shown on the card and said in a warning; the passage still contributes its training pairs. Why: on the legal case the retrieval judge put 10 of 17 wrong answers down to the reader although the passage held the answer — and reading those ten, four were the key's fault (a reference that misread its passage, a question only answerable with the passage's own framing, a reference that picked two items from a list of four), two were built on a cut-off sentence at a chunk boundary, and four were genuine misreads. A key a reader can't quote measures the key, not the model.

**No question points at the passage — training pairs included.** A user asks "Who can claim the additional child tax credit?", never "…according to the passage?", so the prompt holds every question, not only the evaluation one, to standing on its own, and the flow repairs what slips through before any row is kept. A pure attribution ("…, according to the passage?", "According to this text, …") is cut by code: the question means the same without it. Any other reference to the passage ("What does the passage define as identity theft?", "Which states are listed in the text?") goes back to the generation model in one rewrite call per passage (name the thing it asks about, same meaning, same answer; checkpointed like generation, so a killed flow doesn't pay for them twice). A rewrite that still points at the passage, or comes back with the wrong number of questions, doesn't count: the training pair is dropped (`pairs_rejected`, with a warning) and the evaluation question falls to the gate above. The result's `questions_repaired` {`stripped`, `rewritten`} counts both, and the card says "N questions rewritten to stop pointing at the passage". Why: gpt-oss:120b wrote 280 of 3,190 training questions and 292 of 1,064 evaluation questions that pointed at the passage on IRS Pub 17 (148 of the 280 were a trailing "according to the passage") — a fine-tune learns that phrasing from them, and the dropped keys cost a quarter of the answer key.

**Token classification (spans with exact offsets).** For span-extraction rows (`{text, entities: [{type, start, end, text}]}`) the **Train** page's *Task type* section (**More options** → *Task type*) offers **Token classification**: an encoder base model (`microsoft/deberta-v3-base`, `bert-base-cased`) with a token-classification head trained on BIO labels derived from the character spans, so offsets at inference come from the tokenizer's offset mapping — exact by construction — rather than from a language model writing JSON. The run saves a plain Hugging Face model (`model/` + tokenizer + `label_space.json`), reports per-epoch span precision / recall / F1 (strict type + start + end — the `span_set` scorer's match) with a per-type breakdown in `training_report.json`, and the held-out evaluation tags the test rows with the head (no generation) so the span_set report reads as usual. **Evaluate this run** (and the automatic check after training) scores such a run on its own — no base-model lift, since its base is an untrained head — on the test examples and, when the project has one, on the answer key written by a second model; the Eval card leads with the answer key. Epochs auto-size to the row count unless set. Rows whose entity text doesn't match `text[start:end]`, or that overlap, are dropped from training, never learned wrong. A text longer than `max_seq_length` tokens is trained, validated, predicted and evaluated in **overlapping windows** (`window_stride`, default a quarter of the window; a token's label comes from the window where it is most central), and the report's `windowing` block says how many rows needed more than one; the saved tokenizer's `model_max_length` is the window, so `pipeline(..., stride=128)` windows the exported model the same way. **OCR-noise copies** (`ocr_noise_augment_rate` up to 0.3, `ocr_noise_augment_copies` 1–5; **More options** → *Model and hyperparameters*) adds length-preserving look-alike-character copies of the training rows (offsets unchanged; validation / test untouched; counted by auto-epochs) — for documents that come from scans; the report's `augmentation` block says how many rows were added. The end-to-end walkthrough is [Sensitive-data tagging from zero](sensitive-data-tagging.md).

**Refine passes label the whole vocabulary.** A span-synthesis request has two lists: `entity_types`, the project's vocabulary (every entity of these types in a snippet is labelled, by the teacher and by the regex pass), and `focus_types`, what each snippet must contain — a refine pass for weak types sets the focus, never shrinks the vocabulary (shrinking it taught a model that the phones and emails in refine rows were nothing). Rows already generated under a shrunken list are repaired by **Regex pass over saved rows** (`POST /synthetic/spans/regex-augment`): deterministic, idempotent, adds the well-defined types (email / phone / card / IP / …) where they're missing and reports what it added.

**How much it generates — sized to the decision.** The gate and the sweep compare retrievals (and later the fine-tune) by a paired per-row judge score on the test examples, and on 19 rows nothing short of a huge gap clears noise. So the flow sizes generation to the decision it has to make: enough test examples that a **0.15 judge-score gap** clears the 95% interval — about 45 paired rows (judge scores are 0 / 0.5 / 1, so per-row differences spread with SD ≈ 0.5; measured 0.48 on the legal case). At the split's 10% test share that is ~450 pairs → **150 passages** (three pairs each). When the documents can't supply that many passages the flow keeps every passage and raises the test share, up to 30%; if that still falls short the card says so and suggests adding documents. The card's plan states the sizing ("sized so a 0.15 judge-score gap clears noise: 45 test examples from 150 passages"). A re-train on the same pairs keeps the active split's ratios so both lift checks score the same rows. Pass `max_passages` explicitly to override. The passages used are **spread evenly over the whole corpus** (in document order), not the first N — on a long guide the first 150 of 1,100 passages would cover only its opening chapters, and so would the answer key. Constants: `DECISION_GAP`, `DIFF_SD`, `TEST_RATIO`, `MAX_TEST_RATIO` in `documents_qa_flow_service`.

**Before it trains — the pre-training gate.** After the split, the flow scores the untouched base model with and without your document passages on the test examples, judged — as a **retrieval sweep** (BM25 top-3 / top-5, each with and without the cross-encoder reranker), so the gate judges the best retrieval the project can serve; the winner becomes the project's retrieval setting (and a RAG sibling inherits it). The verdict has three tiers, read on the judge's facts only, never on F1:

| tier | rule | what happens |
|---|---|---|
| **retrieval ready** | gain over no retrieval beyond row noise, judge score ≥ 0.65, at least half the answers fully correct, at most a quarter wrong | the flow **stops before training** — "Retrieval already answers…" — with **Reroute to RAG** and **Train anyway** (trains the same pairs on the same split without re-running the gate) |
| **retrieval promising** | gain beyond noise, judge score ≥ 0.4, but misses the "ready" bar | training goes ahead with a note; the lift check then judges the fine-tune against this retrieval on the same rows |
| **retrieval weak** | otherwise | training goes ahead |

If the check ran without a judge model it cannot call the gate (`not judged`), and if it failed, training goes ahead and the card says which. The **Train** page's notices carry the same verdict until a run exists — "Retrieval already answers 12 of 19 — reroute to RAG before training?" (warning) or "Retrieval already gets 8 of 19 right — train, then compare" (info) — and the Results page's summary card shows the base + passages numbers with a note that nothing has been trained yet. API: `passages_check` (default on) and `train_if_retrieval_ready` on `POST /projects/{id}/flows/documents-to-qa`.

*Why those numbers.* Calibrated on two cases with `gemma4:12b` judging, 19–21 test examples each:

| case | base + best retrieval | fine-tune (judged lift) | gate |
|---|---|---|---|
| legal statutes, plain top-3 | 8 / 5 / 6, score 0.55 | 1 / 0 / 18, 0.05 | promising → train and compare |
| legal statutes, same rows, top-3 + reranker (the sweep's pick there) | 12 / 4 / 3, score 0.74 | same | **ready → stop** |
| legal statutes, a second project with a different split, sweep | top-3 won at 0.55 (reranker 0.53, top-5 0.39) | run trained | promising → train and compare |
| support-faq sample (Q&A pairs, top-5 + reranker) | 0 / 9 / 12, score 0.21 | 0 / 2 / 19, 0.05 | weak → train |

"8 of 19 right with 6 wrong" does not stop training: a system wrong a third of the time is not an assistant yet, so the wrong-share cap keeps it in *promising* and the fine-tune gets its judged comparison. On one split the reranker lifted the same passages to 12 right and 3 wrong, which is where stopping is the honest call — every fine-tune measured on this kind of data scored 0–1 correct. On a second split of the same statutes the reranker did *not* win (0.53 vs 0.55, noise on 19 rows), the gate stayed at *promising*, and training went ahead: the sweep picks by mean judge score and a difference that small is not a finding — which is exactly why *promising* trains and compares instead of stopping. Support-faq shows the gate staying out of the way when retrieval is weak (and the judged lift then says the 135M fine-tune is no better). Two cases are a calibration, not a law; the thresholds are constants in `passage_rag_verdict_service`.

Tick **Stop after generating so I can review the rows before training** to do steps 1–4 only. Once pairs exist, the card offers **Train again on the current base model** — the same pairs, answer key and split trained again without new generation (API `reuse_existing: true`), so a lift on another base model is measured on the same data; **Run again (write new pairs)** generates afresh. Fewer than 40 usable pairs stops the flow before training (the rows are kept). The eval questions are different questions about the *same* passages as the training pairs, since the point is a model that knows your documents; the train↔answer-key leakage check still guards against copies.

**Train the model to answer from your passages.** A plain fine-tune learns question → answer from memory; on a few hundred generated pairs that mostly teaches the answer *style* and confident wrong facts, and it never sees the passages serving puts in front of it. Tick **Train the model to answer from your passages** (on the plan, or next to **Train again on the current base model**) and every training pair's prompt becomes exactly what serving sends: the passages your retrieval setting (Train → retrieval, `runtime_config.auto_rag_retrieval` — top-k, reranker, pool, passage size) finds for the question, as the system message with the "answer only from these passages, cite [n], say you don't know otherwise" instruction, then the question. The mix follows RAFT (Zhang et al., 2024):

- for most rows the passage holding the answer is among the retrieved ones, and the target answer ends with its citation, `[n]`; when retrieval missed it, it is put back in place of the lowest-ranked hit (the run's `passage_prompts` report counts how often — `gold_inserted_share`);
- for a fraction of the rows (default 20 %, `passages_withheld_fraction` 0–0.5) every passage holding the answer is removed and the target becomes *"The passages don't say, so I don't know."* — the abstention the instruction asks for.

Passage prompts are long (~1k tokens), so such a run trains a LoRA adapter unless you chose a full fine-tune, and activation checkpointing switches on — and an unset batch size becomes micro-batches of one with the same effective batch — automatically for any run whose rows exceed 1,024 tokens (the training report's `runtime_environment` records both choices and why).

"Holds the answer" is the answer-key gate's own test (≥ 70 % of the answer's content words appear in the passage). Only the run's train and validation files are rewritten (under the run's output dir, `passage_prompts/`); the prepared split and its test examples are untouched. Retrieval reads the document passages only — never the Q&A pairs, the answer key or the validation / test rows.

Such a run is **scored with the passages**: its automatic check ("Does it read your passages better?") runs the judged base + passages comparison on the test examples (reused when it was measured for the same base model with the same retrieval) and the same comparison on the fine-tuned run, pairs the two row by row, and the Results card reads *fine-tuned + passages vs base + the same passages* — with both arms' correct / partial / wrong, the retrieval judge's split (passage missed vs found but misread) and the fine-tune's score without passages. The passages-vs-fine-tune verdict (and so the Coach's reroute nudge and the playground's corpus) compares those two arms. API: `train_with_passages` / `passages_withheld_fraction` on `POST /projects/{id}/flows/documents-to-qa`; on any run, the `TrainingConfig` fields `passage_prompts` / `passage_prompts_withheld_fraction`.

**Targets from a teacher reading the same passages.** The pairs' own answers were written by the generator from *one* source passage, and what retrieval shows for the question isn't always that passage — so a passage-prompt run can learn to answer past its passages, and withheld-passage rows can teach it to abstain while the answer is in plain view (a 1.5B run on 2026-10-19 said "don't know" on 35 % of validation rows whose answer passage was retrieved). Tick **Use a teacher model's answers to the same passages as the targets** (API `answers_from_teacher: true`, `teacher_backend` = a cloud pin with the project's saved key or a local backend name such as `ollama:qwen3:32b`; unset = the generation model). After the pre-training gate has settled the retrieval, every **train and validation** question is retrieved with the project's served retrieval, rendered with the exact system message serving sends, and the teacher answers from it (plus a one-line "answer in one to three sentences" note only the teacher sees). Its answer becomes the target and the training row's prompt is that same system message + question — training equals serving. When the teacher says the passages don't cover the question that answer is kept as a natural abstention; no rows are withheld (`passages_withheld_fraction` 0). With **teacher_filter** (default on) the local answer judge grades each non-abstaining *training* answer against the pair's original reference and drops the ones it calls wrong (validation answers are never filtered; a cloud judge never runs the filter). `teacher_filter_keep` says what survives: `"not_wrong"` (default) keeps answers judged partial, `"correct"` keeps only the ones judged correct — the verdicts are cached, so switching the rule on a re-run costs no judge call; `teacher.counts.<split>.filter_by_verdict` counts the judged answers per verdict and `teacher.filter.keep` records the rule. **Revise what the checker rejects** (card checkbox *Revise answers the checker rejects (one round of feedback)*; API `teacher_revise_rounds` 0–2, default 0 = off, `teacher_critic_backend`): every training answer the filter would drop under the keep rule gets a critique — by default the filter judge's own verdict reason, at no extra call; or a **critic model** (`teacher_critic_backend`: a cloud pin with the project's saved key or a local backend name, the card's *Critic model* picker) that reads the question, the reference, the teacher's answer and the retrieved passages and replies `{"verdict", "feedback"}` (a reply that isn't JSON falls back to the judge's reason) — then the teacher writes a corrected answer from the *same* system message as its original (one to three sentences, `[n]` citations), and the **same filter judge grades the revision**; it is the final authority: a revision it keeps becomes the training target, one it still drops goes to the next round or is dropped as before. Abstentions are never revised, and revising needs the filter (`400 REVISE_NEEDS_FILTER` without `teacher_filter`). Each revised answer records `revisions: [{round, answer, feedback, critic, verdict, …}]`, `revised: true` and the original as `original_answer`; every round is appended to `answers.jsonl` as it lands, so a re-run with the same critic and judge makes no new call, and raising the rounds or changing the critic re-runs only what is missing. The result's `teacher.revise` names the rounds and the critic, `teacher.counts.train.revise` = `{attempted, fixed, still_dropped, abstained, calls}` (the card: "N teacher answers revised, M fixed"; `abstained` = still-dropped answers whose revision says the passages don't hold the answer — they stay dropped and never train). The filter counts (`filter_judged`, `filter_dropped`, `filter_by_verdict`) describe each answer's *final* verdict, after revising, so `filter_dropped` = `still_dropped`; `teacher.counts.<split>.abstained` stays the teacher's own first-pass abstentions; the critic's calls are in the flow's `usage`. Revisions go as direct calls even with **Batch** on. *Caveat:* if the critic is the same model that grades your test examples, revising toward its approval can teach that judge's taste rather than correctness — prefer a critic that is not the evaluation judge, and say on the model card that the training answers were revised under critique. Answers are cached in `teacher_answers/answers.jsonl` keyed by question + retrieval, with the teacher's id on every row (`teacher`, also on the run's `passage_prompts` report and each training row's `passage_prompt.teacher`) and the generator's id on every generated pair (`generated_by`) — the model card's provenance. A re-train reuses the cache at no cost; a retrieval change asks again. The test examples are never sent to the teacher. The result says how many answers were usable, abstained and dropped (`teacher.counts`), and what they cost (`usage`). **Batch (half price, slower)** (`use_batch`, Anthropic only — `400 BATCH_NEEDS_ANTHROPIC` otherwise) sends the question generation and the teacher calls as Message Batches. The run config gets `passage_prompts_targets: "teacher"`. A local teacher works the same way (`teacher_backend: "ollama:gpt-oss:120b"`): reasoning models that can't switch reasoning off (gpt-oss) are asked for `think: "low"` and their reasoning never reaches the answer; full-width citations (`【1】`, and the line-range form `【1†L1-L4】`) and markdown bold are normalised to the serving `[1]` format — also when training rows are built from cached answers, so answers cached before a normaliser change train clean without asking the teacher again. Before it starts training the flow unloads every model Ollama holds (`keep_alive: 0`) when it used a local generation, teacher or judge model, so a 65 GB model doesn't sit on the training run's memory. `concurrency` (1–8, card "Calls at once") sends that many direct generation / teacher calls at a time — useful with a local Ollama started with `OLLAMA_NUM_PARALLEL` ≥ that number (each slot adds KV-cache memory) or a cloud API without batches. **A killed run resumes.** Each passage's generation reply is appended to `flows/generation_checkpoint.jsonl` as it arrives (removed once the pairs are saved), every teacher answer is appended to `teacher_answers/answers.jsonl` as it arrives, and the filter judge's verdicts are saved every 25 rows — so after a crash, a power cut or a backend restart (the Job shows `lost_during_restart`), posting the same flow request again asks only for what is missing. A saved reply is reused only for the same generation model and the same prompt. Passage-prompt runs also fit `max_seq_length` to their longest row (rounded up to 64, at most 4096; `passage_prompts_fit_max_seq_length: false` keeps the configured one) — at 2048 the Pub 17 tables cut 26 of 323 rows' answers off; the training report's `runtime_environment.max_seq_length_fit` records it and any rows still over the cap.

**Pre-registering a bigger test set.** `decision_gap` (default 0.15) sizes the test examples: `ceil((2·0.5/gap)²)` paired rows — 45 at 0.15, 157 at 0.08. With **Keep the current test examples and grow them** (`keep_test: true`) the active `prepared/test.jsonl` rows stay byte-identical and first, and the flow's answer-key questions (the quotable-gated ones) are added — spread evenly over the documents, passages that already back a test row used last — until the target; the **validation set is eval-only too** — answer-key questions sized to the same target, preferring passages no test row uses, kept verbatim on later runs — so every generated pair trains; every training row whose *question* matches a test question exactly or near-identically (token-set Jaccard ≥ 0.9, the leakage matcher) to a test or validation question is dropped, counted in `split.keep_test.question_leakage`. The result carries `split.test_sha256` / `split.val_sha256` so you can write the test set down before you train. Training on passages that also back test questions is allowed — they are in the serving index — so such a model answers *from this document collection*, not general reading. **The retrieval is chosen on validation.** `sweep_split` (default `val`): the pre-training sweep picks on the validation rows, then the chosen retrieval is scored once on the test examples — the gate (and the bar a passage-trained run is compared against) is that single test score, and `passages_gate.sweep` keeps the validation side. `sweep_split: "test"` is the older behaviour.


**Trying another base model: duplicate the project.** The base + passages bar and every lift check are measured on the project's base model; switching the base model in place would leave earlier runs compared against a different model's bar (the verdict now refuses that — reason `different_base_model` — and the comparison GET flags `base_model_mismatch`). **Settings → Duplicate this project** (optionally with another base model; `POST /projects/{id}/duplicate` `{name?, base_model_name?}`) copies the documents, rows, answer key and prepared split — the test examples byte-identical — and the retrieval setting, but no runs, evaluations or comparisons.

**Which model writes the pairs.** The card's *Generation model* picker defaults to the first reachable local model (Ollama, then a configured teacher endpoint). Pick a cloud provider and model instead to have it written by a cloud model with the API key saved on the project (Data → Generate → *Save key to this project*, or Project Settings → Secrets) — the same `cloud:<provider>:<model>` pin and key the Synthetic tab's span tools use; a provider without a saved key is listed as "no key saved" and its models stay disabled. The plan's "written by …" line and the eligibility follow the pick: with a cloud model no local model is needed. The cloud calls are metered like every other (the Job result's `usage` / `cost_usd`, the project's LLM spend card and monthly budget).

API: `GET /api/projects/{id}/flows/documents-to-qa/preview?backend=` (eligibility, passages, backend, the plan; `backend` = the picked model) and `POST /api/projects/{id}/flows/documents-to-qa` (`max_passages` ≤ 2000, `pairs_per_passage`, `backend`, `train`, `decision_gap`, `keep_test`, `sweep_split`, `answers_from_teacher`, `teacher_backend`, `teacher_filter`, `teacher_filter_keep`, `teacher_revise_rounds`, `teacher_critic_backend`, `use_batch`) → a `documents_qa_flow` Job; the preview takes `decision_gap` too. `backend` is a local backend name or `cloud:<provider>:<model>` (providers `anthropic` / `openai` / `deepseek`); a malformed pin is `400 BAD_BACKEND_PIN`, a provider with no saved key `402 CLOUD_KEY_MISSING`.

Honest limits: the pairs are only as good as the generation model, and a very small student (135M) learns the answer *style* long before the facts — expect modest lifts, and compare against the base model with retrieval (Auto-RAG comparison, base model) before deciding fine-tuning is the right tool.

## Imbalanced classes

For classification with a classifier head, when the largest class has at least 3× the rows of the smallest, the loss is **weighted by inverse class frequency** (weights average to 1 and are capped at 10×). Rare classes then count as much as common ones, instead of the model learning "always predict the majority". The chosen weights are recorded in `training_report.json` under `runtime_environment.class_weights`. Set `class_weighting: "none"` to turn this off.

## After training: did it help, and chat with it

- **Lift check (automatic).** When a real run finishes, a follow-up job evaluates the base model and your run on the same test examples. The bell then shows the headline change, e.g. `exact_match: 0.10 → 0.80 (better than base)`. Details: [Automatic "did fine-tuning help?" check](./evaluation-and-remediation.md#automatic-did-fine-tuning-help-check).
- **Answer from your documents.** After cleaning, your document passages (PDF, Word, HTML, text; not row files) are indexed for retrieval under `auto_rag/documents/`. The index is rebuilt automatically when cleaning runs again. In the Playground, **Answer from your documents** is on by default once passages exist.
  - **What happens per message.** The top passages go into the prompt, with an instruction to answer only from them, cite them as `[n]`, and say "I don't know" otherwise.
  - **Where sources show up.** Each reply's **Sources** chip lists the passages that were retrieved (`manual.pdf · passage 3`).
  - **Which models.** It works with the base model and with trained runs.
  - **Q&A projects.** Projects with a Q&A recipe keep retrieving from their Q&A pairs. The pairs indexed are the rows the model trains on: the train split once the data is split, and cleaned + accepted synthetic rows before that. Answer-key rows and the validation / test examples are never indexed, so retrieval can't hand the model an answer it is being scored on. (Before, the index held the answer key; an index built that way is rebuilt on the next retrieval.) The curriculum preview ranks the same training rows. To measure whether retrieval helps, `python scripts/auto_rag_ab.py --project <id>` scores the latest fine-tuned run with and without retrieval on the validation split; add `--base-only` to score the untouched base model instead (written to `auto_rag/comparison_base.json`). A model fine-tuned on plain question → answer pairs has never seen retrieved context, so the base-model comparison is the fairer read on retrieval itself. In the UI, the **Auto-RAG comparison** panel on **Results** → **Compare** shows both side by side: **Fine-tuned · run #N** and **Base model · \<name\>**, each with F1 without retrieval, with retrieval, and the lift, plus the run and model each number was measured on. When F1 without retrieval is below 0.1 the lift is shown as the absolute change in F1 ("+0.671 F1") rather than a percentage: a percentage of almost nothing reads like "+1198.9%". A line above them names the highest of the four numbers. Either side can be run or re-run from its card (`POST /api/projects/{id}/auto-rag/comparison/run`, with `?model=base` for the base model; `?experiment_id=N` scores that completed run instead of the latest — the CLI's `--experiment-id N` — and the bell names it, "run #N · … · 157 val rows"), and the per-row list switches between the two models. While a comparison is running, its card shows the progress and both Run buttons are disabled (one comparison per project at a time); when it finishes the numbers update in place, no page reload needed. If you have trained a newer run since the fine-tuned comparison was measured, the card says so ("These numbers are for run #25. Your latest run is #26 — re-run to measure it."). Under each card's numbers, a line says how solid the lift is: how many rows retrieval helped, hurt, or left unchanged, and the 95% range for the average per-row change in F1. If that range includes zero the card is labelled **Within noise** and the lift is not coloured green or red; with fewer than 5 scored rows it says **Too few rows to tell**. A gain or drop beyond row-to-row noise on a fine-tuned run still carries a reminder that it is one training run: on the Support FAQ sample, the same comparison across three training seeds gave +22%, +4% and −3%.
  - **Retrieving your documents, judged on facts.** The comparison above retrieves Q&A pairs. For a documents-only project the playground retrieves the *document passages* instead, so a third card, **Base model + document passages**, scores the base model with and without passage retrieval (the cite-or-say-you-don't-know preamble the playground uses; `--corpus documents` on the CLI, `?model=base&corpus=documents` on the run endpoint, written to `auto_rag/comparison_base_documents.json`). Every comparison is also scored by the answer judge when one applies (long answers, a judge model reachable — see *Long answers* under the lift check): each card shows **Judge: answer correct** for both arms with correct / partial / wrong counts and the row evidence on the judge scores, and each per-row card shows the judge's verdict and reason beside the F1 plus the passages retrieved. On long answers read the judge line, not the F1 line. When that judged passages comparison beats the fine-tuned run's judged lift — same judge, retrieval gain beyond row noise, passages score above the run's — the Coach's Eval stage says so (**Retrieval over your documents beats the fine-tune**) with a one-click **Reroute to RAG** that clones the project into a RAG-first sibling, and the playground's *Answer from your documents* retrieves the document passages instead of the Q&A pairs from then on (the sibling is created with `auto_rag_corpus: documents`). The two were measured on different rows (validation vs test examples), which the nudge says; a latest run that was lift-checked before a judge existed is named as "not judged yet" and the newest judged run is compared instead. `runtime_config.auto_rag_corpus` (`qa` / `documents` / `auto`) pins the playground's corpus explicitly, and a chat request can pass `auto_rag_corpus`; the response's `auto_rag.corpus_reason` says which rule applied. The document-passages comparison scores the **test examples** by default (`--split test` / `?split=test`; the Q&A-pair comparison keeps the validation split), so the passages-vs-fine-tune verdict pairs the same rows as the lift check and the nudge says "Both were measured on the same test examples". A RAG sibling created from that verdict gets its own check automatically when the clone finishes — the base model with and without passage retrieval on the test examples, judged (an `auto_rag_comparison` job, the counterpart of a trained run's lift check) — and its Results page summary card reads from it: "Base model + your document passages vs the base model alone", the judge score without → with retrieval, retrieval helped / hurt row counts, and the answers retrieval still got wrong with the judge's reason. **Re-run passages check** on that card re-scores it. That automatic check is a **retrieval sweep**: it scores the with-retrieval arm under BM25 top-3, top-5, and each again with a cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2` reading question + passage pairs and re-ordering BM25's candidates — the fix for "right words, neighbouring section"), judges each, and keeps the one the judge scores highest **only if it beats the retrieval the project currently serves beyond row noise** — the paired per-row check used everywhere else (rows better / worse, 95% interval on the mean change); otherwise the current setting stays (the first sweep's incumbent is plain top-3). The winner becomes the project's retrieval setting (`runtime_config.auto_rag_retrieval = {k, reranker}`), which the playground and every later comparison then use. The summary card says what is served and why — "Retrieval served: top-3 (BM25 only) — kept top-3: no arm beat it beyond row noise", or "switched to top-3 + reranker …: beats top-3 beyond row noise (14 rows better, 1 worse)" — and lists every arm with its score and its evidence against the current one; all arms are in `auto_rag/retrieval_sweep.json`. The Auto-RAG panel's (**Results** → **Compare**) *Base model + document passages* card shows the same sweep table — each arm's judge score (correct / partial / wrong), F1, and its evidence against the retrieval currently served — with a **Pin** button per arm and the serving line ("Serving: top-3 (BM25 only) (chosen by the sweep)"). A pinned retrieval (`PUT /projects/{id}/auto-rag/retrieval` `{k, reranker}`) is what the playground and every comparison use, and the sweep reports but never overrides it; **Unpin** (`DELETE …/auto-rag/retrieval`) drops back to the default until the next sweep. In the playground every grounded reply carries a **retrieval** chip — `retrieval: top-3 + reranker ms-marco-MiniLM-L-6-v2 · pinned` (or *chosen by the sweep*, *default*, *this reply only*) — so you always know which retrieval answered. Tick **Compare retrievals (reranker on vs off) before pinning** and each reply is followed by the same question asked again with the other retrieval (a chat request's `auto_rag_reranker`: `none` / `default` / a model id, this call only, not saved to the session): two answers side by side, each with its passages and latency and a **Pin this retrieval** button — compare on your own questions before you commit the project to one. The *against* picker chooses the alternative: the same top-k with the reranker flipped (default), or any sweep config (top-3 / top-5, with or without the reranker). **Each pin made from a comparison is recorded** — the question, both candidates (retrieval, answer excerpt, latency, passages) and which one won — to `auto_rag/pin_decisions.jsonl` (`POST`/`GET /projects/{id}/auto-rag/retrieval/decisions`). The sweep reads the tally as a **tie-break**: when an arm is within row noise of the current retrieval on the judge but users chose it head-to-head at least twice with a higher share, the sweep switches to it and says so ("within noise on the judge, but users chose it 2 of 3 times head-to-head"); the judge still decides anything beyond noise, and clicks never promote an arm the judge found worse. The Auto-RAG sweep table shows each arm's "users chose N of M". Under the table, **Show the N pin decisions** ("…that broke this tie" when the sweep switched on users' choices) opens the audit log: each recorded comparison with its time, question, both answers (retrieval, excerpt, latency, passages) and the one that won, newest first — so a reviewer can see exactly which questions and answers a tie-break rests on. On 19 rows a few hundredths of judge score is not a finding, which is why the sweep no longer switches on the mean alone: on the legal case's second split the reranker scored 0.53 against top-3's 0.55 and top-3 stayed. **A reroute from the gate gets its check too.** When the pre-training gate finds retrieval ready (or promising) there is no fine-tune to beat yet, but the verdict is the same in kind — the base model answering from the passages already works — so such a project resolves its playground corpus to the passages (`corpus_reason: pretraining_gate`), and a sibling rerouted from it is stamped `auto_rag_corpus: documents` and starts its own judged passages check (the staged sweep) as soon as the clone finishes, exactly like a sibling rerouted after training. It used to skip that check as "not a passages project" because the source had never trained.

**Retrieval or reading?** A wrong answer with passages in context has two possible causes, and they need different fixes. So the same judge is asked a second question per row — *do the retrieved passages contain the reference's facts, and which one?* — and every row of a documents comparison carries **found** (with the passage number) or **missed**. The card then says, under the judge line: "Retrieval found the answer in 29 of 46 rows. Of the 17 wrong answers, retrieval missed it in 9 and found it in 8 — the model misread those", followed by which is the bigger lever; each failure is labelled *retrieval found it (passage 2) — the model misread it* or *retrieval missed it*, with the judge's reason; the Auto-RAG per-row cards carry the same line, and the sweep table has a **passage found** column — the found rate is retrieval recall on its own, independent of the reader, so arms can be compared on it when the judge scores tie. Retrieval verdicts are cached like answer verdicts (keyed by the passages, so a re-run with the same retrieval costs nothing), rows with no passages are *missed* without a call, and a judge that can't be reached leaves the split off. Also fixed here: a comparison run without a sweep now scores **the retrieval the project serves** (it used to score plain top-3 whatever had been chosen or pinned); pass `--k` / `--reranker` / `--pool` / `--chunk-size` to score something else.

**The sweep is staged.** Stage 1 is the grid above (top-3 / top-5, each BM25 only, with the built-in reranker, and with the **stronger reranker** `BAAI/bge-reranker-v2-m3` — `strong` in a retrieval setting or `--reranker strong`; 568M parameters, so a few seconds per question on CPU; the retrieval the project serves is added first when it isn't one of them). Stage 2 takes the best so far and — when it reranks — varies the reranker's **candidate pool** (how many BM25 hits the cross-encoder reads: the default rule is 4 × k within 10–40; the sweep tries 20 and 50, skipping the one the best already uses). Stage 3, for document passages, retrieves with the best so far from the documents **re-cut at a different passage size** — 600 / 900 / 1200 characters, skipping the one within 15% of the cleaning's own — built on demand from the cleaning's per-document text into `auto_rag/documents/chunk-<n>/` (the cleaning's own passages are untouched; the variant is rebuilt when the document is cleaned again). Coordinate descent: each stage keeps the noise-checked best, and one final pick over every arm decides against the project's current retrieval, so a later stage can never "win" on a within-noise mean. A retrieval setting is therefore `{k, reranker, pool, chunk_size}` (pool and chunk size null = the defaults), labelled `top-5 + reranker ms-marco-MiniLM-L-6-v2 · pool 50 · 600-char passages`; the sweep table marks stage-2 / stage-3 arms ("pool stage", "passage-size stage"), Pin pins all four fields, the playground chip names them, and a comparison against a sweep config keeps the reply's passage size. CLI: `--pool N`, `--chunk-size N`; chat request: `auto_rag_pool`, `auto_rag_chunk_size`. On the CLI: `--k N`, `--reranker default|<model id>`, `--sweep-retrieval`; on the run endpoint: `?sweep_retrieval=true`. A chat request's `auto_rag_k` now overrides only the count — the project's reranker still applies. A RAG-first project's playground serves its base model in-process (the "experiment" provider with no run picked) plus retrieval, so no model server is needed to try it. The whole legal case, end to end with the numbers, is written up in [Legal assistant from documents](../demos/legal-documents-rag.md).
  - **Honest caveat.** Very small models (such as 135M) use the passages to get facts right, but they often skip the `[n]` citations and may still guess when the passages don't cover the question. The Sources list always reflects what was actually retrieved.
  - **API.** `GET /api/projects/{id}/auto-rag/documents` returns the index status and builds or refreshes the index. Send `auto_rag: true` on playground chat.
- **Chat with the run.** Open **Results** → **Try it**. It starts on your latest completed run, with provider **Trained run (this project)**, and loads the checkpoint in-process: no export and no server. The first message takes a few seconds while the model loads. Use `?run=<id>` or the picker to choose another run. The **Base vs fine-tuned** panel (Verdict > Details) also links to the playground for the run it compares.

## Warm-start checkpoints

A training preset (API: recipe) can recommend a **pre-fine-tuned warm-start checkpoint** — a base model already task-pretuned on open corpora, so your rows only teach the *delta* (~3–5× fewer rows for the same quality). Recipes carry the recommendation as `recommended_starting_checkpoint`; the task-shaped offline-KD recipes already point at the planned task bases:

| Training preset | Recommended checkpoint |
| --- | --- |
| `recipe.kd.classification` | `classifier-base-135m` |
| `recipe.kd.qa` | `qa-base-135m` |
| `recipe.kd.span_extraction` | `ner-base-135m` |

Checkpoints live in a local registry at `backend/data/pretrained_checkpoints/<name>/manifest.json` (only the small manifests are tracked; the ~200 MB weights are produced on first use). At launch, training resolves the recommended checkpoint to its local weights **only when** the checkpoint is registered, architecture-compatible with the chosen base model, and its weights exist on disk — otherwise it **falls back to the base model** and records the reason (`checkpoint_planned`, `checkpoint_base_model_mismatch`, `checkpoint_artifact_missing`, …) under `_runtime.warm_start` on the experiment.

**Where you see it.** The resolution is surfaced as a **Starting weights** line so you always know which weights a run used:

- *Before launch* — applying a training preset (or running preflight) shows a Starting-weights chip on the Train form, and a **Starting Weights** row in the *Checks* section's effective config. The `/recipes/resolve`, `/experiments/effective-config`, and `/experiments/preflight` responses all carry a `warm_start` preview block.
- *After launch* — the **Why this plan** panel's Strategy section shows it for the active run, and the captured **run manifest** records it under `warm_start` (lifted out of the transient `_runtime` block because *which weights a run used* is reproducibility-relevant provenance).

> **Status:** the registry, recipe field, resolution, and UI/manifest surfacing are wired and tested. The warm-start **trainer** (`backend/scripts/train_warmstart_checkpoint.py`) resolves a license-audited corpus for the checkpoint's `task_shape` (Dolly-15k, CC BY-SA 3.0, sliced by category), enforces a permissive-license gate, full-fine-tunes the base, runs an identity-swap fairness spot-check, and flips the manifest to `status: "available"` with training + fairness provenance. Run it with `python scripts/train_warmstart_checkpoint.py --checkpoint qa-base-135m` (add `--smoke` for a tiny synthetic-corpus dry run). **`qa-base-135m`, `classifier-base-135m`, and `ner-base-135m` are trained and available** (weights are gitignored; regenerate locally with the script); `sql-base-135m` stays `planned` until a text-to-SQL corpus is wired. Scaling the corpus beyond the Dolly slices and publishing under `TensorGreed/` is follow-up work.

## Model + hyperparameter bake-off (Pareto)

Two complementary sweeps help you pick a config, both surfaced in **Train** → **More options** → *Model and hyperparameters* as a quality-vs-cost **Pareto** scatter (frontier points highlighted + connected, dominated configs dimmed):

- **Model bake-off** — a fast *heuristic* sweep across candidate base models (`…/training/model-selection/benchmark-sweep`), comparing estimated quality vs latency/VRAM/size. The `ParetoComparisonPanel` lets you toggle the cost axis and **promote the winner** to the project's base model in one click.
- **Hyperparameter grid bake-off** — a real sweep where **each grid cell is a normal `Experiment`**. Give it a set of LoRA ranks and learning rates (e.g. ranks `8, 16`, LRs `2e-4, 3e-4`); the platform materializes one experiment per cell under a shared `sweep_id`, trains each through the normal path (so all preflight / eval / gate machinery applies), and the `HyperparameterSweepPanel` plots **quality vs the chosen cost axis** as cells finish. Quality is the cell's eval pass-rate when available, else derived from eval/train loss. The **cost axis is user-pickable** (radio above the scatter):

    - `wall_clock_seconds` (default, the honest one) — measured `completed_at - started_at` for the cell. Cells that haven't finished yet (or completed without timestamps) sit out the scatter and surface as `cost pending` in the row list rather than being fabricated onto the plot.
    - `lora_r` — adapter footprint proxy. Cheap to compute and stable across in-progress sweeps, but a fiction when `base_model` is one of the swept axes (rank-16 on a 135M base and rank-16 on a 3B base look the same here when they aren't).
    - `base_params_m` — base-model parameter count in millions. The right axis when the sweep varies `base_model` and you're reading the Pareto as "which model size is worth the quality gain". Falls back to `cost pending` (`cost_source="unknown_base_model"`) for models not in the catalog.

    Switching the picker re-fetches and re-annotates the frontier against the new axis. API: `POST .../training/sweeps` (start), `GET .../training/sweeps/{sweep_id}?cost_kind=…` (Pareto, defaults to `wall_clock_seconds`; an unsupported value returns 400), `GET .../training/sweeps` (list). Grid is capped at 16 cells.

### Pre-flight budget + stop-when-met

Before launch, the panel renders a wall-clock estimate of the planned sweep so you know what you're committing to:

> Estimated runtime: **8m** for 4 cells — based on same base model (6 prior cells) · ~2m per cell

The estimate comes from `POST .../training/sweeps/preflight-budget` (returns `{cell_count, seconds_per_cell, estimated_seconds, basis, sample_size}`). The basis fallback chain — `same_base_and_recipe` → `same_base_model` → `project_default` → `no_history` — is surfaced verbatim in the chip so you can tell a measured estimate from a default. We deliberately don't report dollars: GPU cost depends on the runtime backend (local GB10 = $0, cloud-burst = variable), and a fake $ chip would lie. Wall-clock is the honest currency we always have.

The launcher also takes a **quality target** (eval pass-rate threshold, e.g. `0.85` or `85` — both forms accepted, 85 is coerced to 0.85). When set, the next `get-Pareto` observation that sees a completed cell clearing the target triggers cancellation of any cells still running:

> Target 85% · winner: **r8-lr2e-4** · cancelled 3 remaining cells

The watcher is **lazy-on-fetch**: there's no background worker; the frontend polls `get-Pareto` every 4s while cells are training, and that endpoint does the check + fires `cancel_training` on the running cells. Cancelled cells get a `cancelled_by_target=true` annotation on their row and a "cancelled · target hit" badge in the UI. Cancellation is best-effort; a cell that finishes between our status read and the cancel call just shows up as completed on the next poll, which is fine — no wasted refund logic. Leave the field blank to run the full grid to completion (legacy behaviour).

### Winner-vs-gate verdict

The sweep's `best_label` is whoever has the highest `quality_score`, even if that "best" never cleared the project's pass/fail rules (evaluation gate). The honest layer on top runs each completed cell through `evaluate_experiment_auto_gates` and surfaces a three-state verdict:

- `promote` — at least one completed cell passed the project's pass/fail rules (evaluation pack gate). The UI renders a green banner naming the pack (`evalpack.demo`, etc.) and the winner row gets a `gate ✓` badge (banner: "Winner passed the pass/fail rules"). This is the only state where a promote-to-base action is honest.
- `inconclusive` — every completed cell has eval results but none cleared the gate. The UI renders an amber banner with the gate name + a one-line handoff: *"Open the Failure clusters panel to see why each cell missed."* Each cell row gets a `gate ✗ · <gate_id>` badge so the user can see which gate failed without opening the cell.
- `pending` — cells are still running, or completed cells don't have eval results yet (`gate_passed=null`). No promote/inconclusive claim made; the banner reads "Pass/fail verdict pending" without a failure-cluster handoff.

A pack with zero gates would trivially return `passed=True` for every cell — that's exactly the vanity case the honesty pass is preventing. The annotator detects `gate_count == 0` and treats the cell as "not measurable" (`gate_passed=null`) rather than letting "no gates configured" masquerade as "winner found".

#### Notice on `inconclusive`

The inconclusive verdict also surfaces as a suggestion notice on the **Train** page (`coach_service._inconclusive_sweep_nudge`), so a user doesn't have to keep the sweep panel mounted to learn that nobody cleared the gate. The card carries:

- Severity `warning`.
- Title: *"Sweep inconclusive — N/M cells, none cleared gate"*.
- Body that names the top-3 failed gates with cell counts (e.g. *"Gate(s) missed: acc_gte_0.8 (4 cells), f1_gte_0.7 (1 cell)"*) so the user can tell whether one gate dominates or the failure spreads across many.
- A `navigate` action pointing at the `failure-clusters-panel` target — the front-end routes that to `/project/{id}/ship?stage=monitor#failure-clusters` (the old `/observability` URL redirects there) (the `id="failure-clusters"` anchor on the FailureClusterList section is the one this deep-link targets).

The card stays silent on `promote` (the sweep panel already celebrates the winner) and on `pending` (premature). The dedicated `_inconclusive_sweep_nudge` helper reads the first row from the `sweeps` table ordered by `created_at desc` — a single index lookup rather than the legacy scan-every-experiment-then-decode-config breadcrumb pattern.

### Sweep history sidebar + first-class `sweeps` table

Sweeps used to live only as a JSON breadcrumb (`config._sweep.sweep_id`) on each cell `Experiment`. Every reader (`get_sweep_pareto`, `list_project_sweeps`, the coach nudge, the pre-flight budget query) had to scan all experiments for a project and filter by that breadcrumb — a JSON-decode-and-string-match join that scaled with the project's history, not with sweep count.

Migration `20260530_0043_sweeps_first_class` introduces a real `sweeps` table (with `project_id`, `sweep_id` token, `base_model`, `recipe_id`, `axes`, `quality_target`, `requested_cells`, `created_at`) and an `experiments.sweep_id` FK column. Existing legacy data is backfilled in the same migration: each unique `config._sweep.sweep_id` token becomes a `Sweep` row, each cell's FK is set. SQLite quirk: the FK is declared at the ORM level only, no `ADD CONSTRAINT` in the migration.

UI: a **history sidebar** above the launcher lists the most-recent 5 sweeps for the project with cell count, age (`2h ago` / `1d ago`), and the quality target if one was set. Clicking an entry switches the Pareto panel to that sweep's data (deep-link via `setSweepId` + the existing 4s poll). The first-class table makes the sidebar cheap — a single indexed query on `sweeps.project_id` instead of a project-wide experiment scan.

Legacy fallback: `get_sweep_pareto` and `list_project_sweeps` still honour the old `config._sweep.sweep_id` breadcrumb when no matching `Sweep` row exists. This keeps the existing test suite (27 tests that seed cells without a Sweep row) green and protects the in-flight window between deploying the new code and running the alembic backfill.

## Trainability forecast

The **trainability forecast** runs *before* preflight, in the *Plan and gaps* section (**Train** → **More options**). It looks at the project's task type + answer key + base model and predicts whether the upcoming run is likely to clear the default pass/fail rules (Auto-Gates). Advisory only — it never blocks the run; if the verdict is amber/red the Train button just relabels to "Train anyway".

### Task-type-agnostic signals (always run)

| Signal | Fires when |
|---|---|
| `row_count_below_minimum` | Labeled-corpus size is below the task type's `min_rows_recommended` (block) or below 1.5× (warn). |
| `goldset_diversity_low` | Mean pairwise token-Jaccard over gold rows is above 0.40 — rows look too similar to each other. |
| `gate_pass_probability` | The overall heuristic; combines row count, base-model capacity, task-type difficulty, diversity, and (for classification) class entropy. |

### Per-task-type signals

Dispatched by the task type's `task_profile`. A non-classification project never sees the classification signals and vice versa — the forecast was previously qa-sft-flavored and now adapts per task type.

| Task type | Signal | Fires when |
|---|---|---|
| `classification` | `class_imbalance` | Shannon entropy of the label distribution is low (warn at `<1.0`, block at `<0.5`). |
| `classification` | `per_class_minimum_unmet` | Any class has fewer than 5 examples (warn) or fewer than 2 (block). The corpus-wide minimum doesn't catch per-class starvation. |
| `classification` | `label_vocab_fragmented` | Two or more labels collapse to the same canonical (lowercased + stripped) form — `"positive"` vs `"Positive"`. Same drift class the answer-key add form already warns about. |
| `classification` | `single_class_dominance` | Any one class is more than 80% of the answer key. The model defaults to that class regardless of other signals. |
| `span-extraction` | `format_inconsistency` | Some gold rows have missing/invalid span structures (non-dict, non-int offsets, `start > end`). |
| `span-extraction` | `entity_type_coverage_thin` | Fewer than 3 distinct entity types across the answer key (warn). Single-type tasks block. |
| `span-extraction` | `span_offset_invalid` | `text[start:end]` doesn't match `span.text` on some rows — silent offset rot that tanks exact-match scoring. Block when more than 10% of rows are bad. |
| `span-extraction` | `negative_examples_missing` | No rows have an empty entities list. Without negatives the model learns "always extract something" and over-fires. |
| `summarization` | `summary_doc_ratio_outliers` | Rows where the summary is more than 70% of the document length — usually a mislabeled paraphrase or the wrong column loaded into the summary slot. |

Suggested actions on every signal map to one of `synth_augment` / `synth_balance` / `synth_diversify` / `fix_gold_rows`, surfaced as a one-click button next to the signal row. Each actionable signal also carries a `cost_estimate: {time_minutes, llm_cost_usd | null, confidence}` payload — the panel renders it as a chip ("~25 min · $0.01" or "~6 min · no $" for manual fixes) and, when ≥2 signals carry actions, surfaces a "Cheapest fix first" hint ranking by wall-clock then LLM cost. The estimator is heuristic ("rough" confidence); it'll move to "calibrated" once enough T5 telemetry lands to retune the per-row constants.

### Snapshot history + sparkline

Every cache-miss compute writes one row to `training_forecast_snapshots`. The *Plan and gaps* section reads `GET /api/projects/{id}/training/forecast/history?limit=10` and renders a sparkline above the signal list — `confidence_pct` on the y-axis (fixed [0, 100] so the shape is comparable across sessions) with a coloured dot per snapshot (green = `likely_pass`, amber = `borderline`, red = `likely_fail`). Hover a dot to see its verdict + signal severities at the time of compute.

### Calibration (admin)

`GET /api/admin/forecast/calibration?recipe=<id>` exposes forecast-vs-reality calibration: every experiment is paired with the user's most-recent forecast snapshot at creation time, and resolved against the actual gate-pass verdict when `evaluate_experiment_auto_gates` runs. The response buckets resolved observations into 10%-confidence bands so per-recipe calibration drift (e.g. predicted 70-80% but actually passing 40% of the time) is visible without leaving the JSON. Used for retuning the heuristic coefficients in `trainability_forecast_service.estimate_gate_pass_prob`. No UI in v1 — admin-only endpoint.

Next to the sparkline a three-chip strip shows the last three verdict deltas (`▼ -24%`, `· 0%`, `▲ +12%`). The user can pin down whether an answer-key edit or synth run actually moved the needle without re-reading the signal list.

Cache hits do not add to history — only true recomputes do, so the sparkline reflects iteration, not idle polling. Snapshots older than 60 days are pruned on insert.

### API

```sh
curl http://localhost:8000/api/projects/1/training/forecast
# Cached by default on `Project.training_forecast_cache`. Recipe + dataset + base-model changes invalidate.
curl http://localhost:8000/api/projects/1/training/forecast?refresh=true

# Recent snapshots (newest-first). ``limit`` is clamped to [1, 100].
curl http://localhost:8000/api/projects/1/training/forecast/history?limit=10
```

The forecast reads the project's `selected_recipe.recipe_id` and dispatches signals through a per-recipe builder — see [`backend/app/services/trainability_forecast_service.py`](https://github.com/anugram/__SLM__/blob/main/backend/app/services/trainability_forecast_service.py).

## Preflight blockers

The preflight endpoint catches the common "this won't work" cases **before** the runner starts burning compute.

| Reason code | Means |
|---|---|
| `training_dispatch_error` | The training runtime backend wasn't selectable (Celery down, external command missing). |
| `training_runtime_error` (preflight) | Tokenizer / chat template / adapter incompatible with the chosen model. |
| Capability check fail | Model doesn't support the requested training mode (e.g. `dpo` on a base model with no chat template). |
| VRAM over budget | Model + batch size + context exceeds estimated VRAM for the target. |

The Train form's readiness line lists each blocker (**Fix** opens the *Checks* section) with the actionable fix.

## Reproducibility — the manifest

Every successful training launch writes an **immutable** training manifest to `manifests/exp-<id>.json`:

```json
{
  "experiment_id": 42,
  "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
  "training_mode": "sft",
  "recipe": "safe-balanced-sft",
  "config": {"learning_rate": 2e-4, "num_epochs": 3, "batch_size": 8},
  "dataset_version_id": 17,
  "tokenized_dir": "DATA_DIR/projects/1/prepared/tokenized_v3",
  "adapter": {"id": "qa-pair", "version": 2},
  "domain_pack": {"pack_id": "support-pack-v1", "version": 1},
  "target_profile": "vllm_server",
  "seed": 42,
  "git_sha": "f3dccd8…",
  "captured_at": "2026-05-12T10:23:00Z"
}
```

Once written it's append-only. Modifying it doesn't change the run; rerun reads from this file.

### Same config, same weights

A rerun with the same config on the same prepared rows saves **byte-identical
weights**. The seed alone doesn't guarantee that on a GPU: by default the
attention backward pass adds its gradients with atomic operations, so the
summation order (and the last bits of the weights) can change from run to run.
That can tip a greedy reply or a held-out F1 by a few hundredths. With
`deterministic: true` (the default), the trainer switches PyTorch to its
deterministic kernels (`torch.use_deterministic_algorithms(True)`, a fixed
cuBLAS workspace, cuDNN deterministic). On SmolLM2-135M this costs about a
third more step time; set `deterministic: false` to trade the guarantee for
speed. If an op on a run's path has no deterministic kernel, the run trains
unpinned instead of failing, and `retry_history` names the op.

Every `training_report.json` carries a `reproducibility` block, so two runs can
be compared without loading either model:

```json
"reproducibility": {
  "seed": 42,
  "deterministic": true,
  "cublas_workspace_config": ":4096:8",
  "train_file_sha256": "…",
  "val_file_sha256": "…",
  "weights_sha256": "…"
}
```

The rows and the config match but the score doesn't? Check `weights_sha256`
first. If the hashes are equal, the difference is in the evaluation, not the
training.

## Rerun an experiment

The single fastest path to a reproducible run.

### UI

**Train** → **Runs** (below the form) → click an experiment row → **Rerun**. The manifest is replayed verbatim into a new experiment id.

### CLI

```sh
brewslm train rerun --experiment 42
brewslm train rerun --experiment 42 --run-name "phase-a-rerun"
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/experiments/rerun \
  -H "Content-Type: application/json" \
  -d '{"experiment_id": 42, "run_name": "phase-a-rerun"}'
```

## Clone with overrides

When you want "the same run but with one knob changed":

### CLI

```sh
brewslm train clone --experiment 42 \
  --name "lr-3e-4" \
  --config-overrides '{"learning_rate": 3e-4}'
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/experiments/clone \
  -H "Content-Type: application/json" \
  -d '{
    "experiment_id": 42,
    "name": "lr-3e-4",
    "config_overrides": {"learning_rate": 3e-4}
  }'
```

The clone gets its own manifest. Both parent + clone manifests are queryable.

## Live monitoring

While a run is in flight:

- **UI** — the Runs list on the Train page shows live mode: loss curves, per-step metrics, GPU memory, telemetry, stop / pause / resume buttons.
- **CLI** — `brewslm logs tail --project 1 --run-id exp-42` streams events.
- **API** — `GET /api/run-events/run/exp-42`.

**Loss curve overlay (V2 ML-native viz).** Every active run renders a `LossCurvePanel` overlay above the warm-start chart: a solid blue train-loss line plus a dashed orange eval-loss line on shared axes, with the step that achieved the **best eval loss** marked by a green vertical line + dot. When eval starts climbing back from its minimum by more than `+0.05` (above the noise floor — anything smaller is step-to-step jitter that would cry wolf), the region from best-eval-step → end is shaded as the **overfitting region** and a one-line note quotes the divergence delta (`+0.18 from step 240`). The note also names the promote-the-winner pick — the step at the eval minimum, not the final checkpoint — so the user doesn't ship a sub-gate version of a run that already had its peak.

**Warm-start delta curve.** When a run [warm-started](#warm-start-checkpoints) from a checkpoint (`_warm_start.source=checkpoint`), the active-run view adds a **Δ-vs-baseline** chart: the live loss curve plus a second series of `loss(step) − the warm-start's initial loss on your data`, with a headline of how much your rows reduced loss below the pre-tuned base's starting point — so you can see your data's *marginal* contribution, not just the absolute loss the base already provided.

## Training time limit

A real (GPU) run stops when it reaches its time limit: the server's `EXTERNAL_COMMAND_TIMEOUT_SECONDS`
(default 6 hours), or the run's own `external_timeout_seconds` (60 seconds to 7 days), set as
**Time limit (hours)** under **Model and hyperparameters**. Blank keeps the server's limit. Checkpoints
saved before the limit are kept, and the run can be continued from the last one (see below).

- **Before the run starts**, preflight warns when the limit is longer than the task queue's visibility
  timeout (`CELERY_VISIBILITY_TIMEOUT_SECONDS`, default 12 hours). Past that the queue can deliver the
  same training task to the worker again. The worker ignores such a repeat while the run's training
  process is alive or after the run finished, so it never starts a second process; raising the
  visibility timeout above the limit avoids the repeat altogether.
- **During the run**, once real speed is known (10 minutes of steps, or 5% of the limit when shorter),
  the worker warns once if the run is on pace to need more time than its limit, for example
  "On pace to need about 20.5 h, past its 6 h limit: step 12 of 250 after 1.2 h (295.0 s per step)."
  The warning appears in the run's log and above its metrics, is saved as
  `config._runtime.time_limit_warning`, and adds a `training_time_limit_projected` timeline event. The
  run keeps going; stop it and continue from a checkpoint with a longer limit, or let it run to the limit.

## When a run fails

When a real (GPU) run stops without finishing, BrewSLM saves why in the run's `config._runtime.failure`,
and the run page shows it above the metrics, for example:

> Stopped at step 60 of 250: reached the 6-hour limit (EXTERNAL_COMMAND_TIMEOUT_SECONDS). Last checkpoint: step 50.

`code` is `timeout` (the run's [time limit](#training-time-limit); the message names the setting that applied),
`signal` (the process was stopped by a signal it did not get from BrewSLM; `SIGKILL` is often the system
running out of memory), `exit` (non-zero exit; the message quotes the last error line, never a metric or
progress line) or `error` (the run could not be monitored). The record also has `last_step`, `total_steps`,
`last_checkpoint_step` and `resumable_checkpoint_step`. The same sentence is the `training_start` job's error
in the notification bell and the Celery task's error, and the run timeline gets a `training_<code>` error
event (`GET /api/run-events/run/exp-42`).

When a resumable checkpoint exists, the banner's **Continue from step N** button creates a new run that
continues at that step (the same as [Resume from](#checkpoint-browser) in the checkpoint browser). The failed
run stays as the record; start the new run from the runs list. Runs that were cancelled get no failure record.

## Pause + resume + cancel

Long runs can be paused (writes a checkpoint, releases GPU) and resumed from the same step later.

### UI

Live training page → **Pause**. Later, **Resume** picks up at the next step.

### CLI

```sh
brewslm train pause --project 1 --experiment 42
brewslm train resume --project 1 --experiment 42
brewslm train cancel --project 1 --experiment 42 --reason "wrong recipe"
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/experiments/42/pause
curl -X POST http://localhost:8000/api/projects/1/experiments/42/resume
curl -X POST http://localhost:8000/api/projects/1/experiments/42/cancel \
  -d '{"reason": "wrong recipe"}'
```

**What cancel stops (external runtime).** The Celery worker runs
`scripts/train.py` in its own process group and records it in
`training_process.json` next to the run's outputs. Cancel writes
`cancel_requested.json`, revokes the Celery task (so a still-queued run never
starts), sends SIGTERM to the process group, and SIGKILL after
`TRAINING_CANCEL_GRACE_SECONDS` (default 10). The PID's start time and command
line are checked first, so a reused PID is never signalled. The worker also
watches the marker, which gives a second path to stop the process. The response's
`cancel_status` reports what happened: `process_terminated`, `process_killed`
(SIGKILL needed), `process_not_found` (it had already exited), `process_mismatch`
(the PID now belongs to another program, so nothing was signalled),
`process_kill_failed`, or `revoked` (no process yet). The run stays
`cancelled`, even if the process later exits 0. Simulate runs report
`cancel_requested_without_task_id` as before. Their loop stops on the
status.

## Checkpoint browser

Every N steps the runtime saves a checkpoint. The browser lets you promote a non-final one (useful when training overfit late) or resume from any past step.

### UI

**Ship** → **Package** → **Releases** → **Registered models** → click the experiment row → **Checkpoints** drawer. Each row has actions:

- **Promote** — mark this checkpoint as the run's `final` (replaces what eval will use).
- **Resume from** — create a new run that continues from this step. For a real (GPU) run, the new run gets
  the checkpoint's weights, optimizer, scheduler and random state and carries on at that step, not step 0;
  the panel says what it carried over, and you start the new run from the runs list. A run that stopped early
  (cancelled, timed out, crashed) still lists the checkpoints it saved, so you can resume it. If a checkpoint's
  training state or weights are missing on disk, the panel says so and no run is created
  (`409 checkpoint_not_resumable`), because the new run would start again from step 0.

### CLI

```sh
brewslm train checkpoints --project 1 --experiment 42
brewslm train checkpoints --project 1 --experiment 42 --promote-step 200
brewslm train checkpoints --project 1 --experiment 42 --resume-from-step 150
```

### API

```sh
curl "http://localhost:8000/api/projects/1/training/runs/42/checkpoints"
curl -X POST http://localhost:8000/api/projects/1/training/runs/42/checkpoints/200/promote
curl -X POST http://localhost:8000/api/projects/1/training/runs/42/resume-from/150   # new PENDING run
```

## Reason codes you might hit

| Code | Means |
|---|---|
| `training_dispatch_error` | Runtime backend couldn't launch (Celery down, external command missing). |
| `training_runtime_error` | Generic runtime failure inside the training loop. |
| `training_oom` | GPU out of memory. The CUDA OOM auto-retry planner may have already tried smaller batch sizes; see the decision log. |
| `training_timeout` | Wallclock budget exhausted. |
| `training_cancelled` | Operator action (UI / CLI / autopilot strict-mode refusal). |

For walk-throughs of each, see [Common blockers](../reliability/common-blockers.md).

## Next

- [Evaluation + remediation](evaluation-and-remediation.md) — what to do with the trained checkpoint.
- [Export + deployment](export-and-deployment.md) — shipping it.
- [Measured vs estimated](../reliability/measured-vs-estimated.md) — reading the cost estimate.

## Precision and LoRA targets for classifiers

- Weights that train in full — a full fine-tune (`use_lora: false`) or a
  freshly initialised classification head (trained in full even under LoRA)
  — load in fp32; the `bf16` / `fp16` setting then means mixed precision.
  Only LoRA on a frozen base loads the model in half precision. The training
  report records `runtime_environment.master_dtype` and why.
- `target_modules: "auto"` on a non-causal-LM run (classification, seq2seq)
  adapts the model's own attention query/value projections — `q_proj`/`v_proj`,
  DeBERTa's `query_proj`/`value_proj`, BERT's `query`/`value`, DistilBERT's
  `q_lin`/`v_lin`, T5's `q`/`v` — and every linear layer when it has none of
  those.
- A classifier on an encoder has no zero-shot base model to compare with, so
  its automatic check scores the run on its own (the Eval card says so).
