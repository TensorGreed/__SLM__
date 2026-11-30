---
sidebar_position: 2
title: Data ingestion + cleaning + prep
---

# Data ingestion + cleaning + prep

Stages 1, 2, 4, and 5 of the [pipeline](pipeline-overview.md) all live under the **Data** destination (Sources, Prepare, Labels, Generate, Split). Each step is a short form with a collapsed **Details** drawer underneath; Details sections load only when opened (`?open=<section-id>`). This page narrates the upstream flow from raw files to prepared, deduped, split records.

## Step 1 — Ingestion

:::important Two import paths — pick the right one
There are **two different things** on the **Data** → **Sources** step, and they land your rows in **different places**:

- **Upload / Add source** (this section) → your rows become **raw training data** (`RawDocument`, `dataset_type=RAW`). **This is the path for your own labelled dataset** (e.g. a `{text, label}` JSONL for a classifier). It feeds the later steps (**Prepare** / **Labels** / **Split** / **Train**).
- **Import dataset (auto-mapping)** wizard (covered [below](#generic-dataset-import-pipeline-sources--mappers)) → mapped rows go to the project's **synthetic** dataset (pending review). It's for **augmenting** an existing dataset with an external/HF source, **not** for your primary training data.

If you run your own data through the *Import dataset* wizard, it lands in *synthetic* (not RAW), no raw source exists, and the later steps have nothing to work on. Use **Upload** for your training data. (If the import wizard opens by itself, close it and use **Upload** if you're bringing your own labelled file.)
:::

### What it does

Pulls raw data into the project's `RawDocument` table and saves files under `DATA_DIR/projects/{id}/raw/`. It also supports Hugging Face datasets and URL pulls.

| You upload | Formats | What happens |
|---|---|---|
| **Row files** | CSV, TSV, Excel (`.xlsx`), JSON, JSONL, Parquet | The columns are kept. Cleaning writes one cleaned row per record: PII is redacted per field (after a preview you confirm; you can keep chosen PII types), and empty or exact-duplicate rows are dropped. Fields such as `question`/`answer` or `text`/`label` reach training intact. They are **not** flattened into text and chunked. |
| **Documents** | PDF, Word (`.docx`, including tables), HTML, TXT, Markdown, reStructuredText | Text is extracted, then cleaning splits it into passages. |
| **Source / config files** | `.py`, `.java`, `.cs`, `.go`, `.js`, `.ts`, `.c`, `.cpp`, `.sh`, `.sql`, `.tf`, `.yaml`, `.xml`, `.properties`, `.ini`, … | Text is kept exactly as written; cleaning splits it at function / class boundaries with line numbers, without redaction. |

Details that apply to both:

- **Any encoding works.** UTF-8, UTF-8 with BOM, Excel/Windows cp1252, Cyrillic and CJK code pages are all detected. CSV delimiters (`,` `;` tab `|`) are sniffed.
- **Failed documents are marked `error` and never used for training.** Examples are a scanned or image-only PDF (no OCR yet), a damaged file, or an empty page. The reason is shown next to the file.

### UI

**Data** → **Sources** → **Add source**. Pick the source type. For CSV/JSONL, drag the file; for HuggingFace, paste `org/dataset`; for URLs, enter a fetchable URL. The Dataset Structure Explorer profiles the file inline.

### CLI

```sh
# File upload
brewslm dataset upload --project 1 \
  --source-type csv --source-ref ./tickets.csv \
  --name tickets_v1

# HuggingFace pull
brewslm ingest --project 1 \
  --source-type huggingface \
  --source-ref "Anthropic/hh-rlhf" \
  --name hh_rlhf

# URL pull (queued; status via doctor)
brewslm ingest --project 1 \
  --source-type url \
  --source-ref "https://example.com/data.jsonl"
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/datasets/upload \
  -F file=@tickets.csv \
  -F source_type=csv \
  -F name=tickets_v1

curl -X POST http://localhost:8000/api/projects/1/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_type":"huggingface","source_ref":"Anthropic/hh-rlhf","name":"hh_rlhf"}'
```

### Documents from a website or git repository

Instead of uploading files you can pull documents straight from a site or a repository (**Data** → **Sources** → **Documents from website / repo**). Both run as background jobs (the top-bar bell shows progress) and create ordinary documents, so cleaning, the passage index and everything after treat them like uploads. Each document keeps where it came from.

- **Website.** Give one or more seed URLs. The crawler stays inside the allowed URL prefixes (by default the folder of each seed), reads `robots.txt`, waits between requests (1 second by default), follows only links and, optionally, a sitemap. Pages are cached by ETag / Last-Modified, so crawling again only downloads what changed. `robots.txt` follows the standard rules (the most specific matching rule wins, `*` and `$` work); if it cannot be read the site is skipped (`robots_unreachable`) rather than crawled blind, while a missing one (404) means everything is allowed. Menus, headers, footers, sidebars and breadcrumbs are removed; the page's `<main>` / `<article>` text is kept (a page where that would leave almost nothing keeps its text instead). Limits: up to 5000 pages, depth 0 to 10, delay 0 to 30 seconds; include / exclude regular expressions filter URLs.
- **Git repository.** Give a URL (`https://`, `ssh://` or `git@host:path`), an optional branch, tag or commit, and optional include / exclude globs. BrewSLM fetches that ref only (no history), records the exact commit and the repository's licence (detected from its `LICENSE` file, `NOASSERTION` when unclear), and imports Markdown / text / HTML as documents and source or config files as **code**. `node_modules`, `vendor`, `dist`, `build` (at any depth), minified files, lock files, binaries and files over 200 KB are skipped by default; your exclude globs are added to those defaults, and the **Skip vendored / build folders** option (`default_excludes`) turns the defaults off. URLs with embedded credentials are refused. Cancelling the job stops the crawl or clone promptly. Local paths are refused unless the server sets `DOCUMENT_SOURCES_ALLOW_LOCAL_GIT=true`.
- **Code is chunked by declaration, not by sentence.** Java and C# files give one passage per method, Python one per function / class / method, and so on for Go, Rust (`fn`, `impl`, `struct`, `enum`, `trait`, `mod`, `macro_rules!`; attributes and doc comments stay with their item), JavaScript / TypeScript, C / C++, shell, Terraform, YAML, JSON, XML, SQL, INI and properties files. Every passage knows its file and line range, so an answer can cite `src/Greeter.java:11-15 (Greeter.getUserName)`. Code is **not redacted** during cleaning (the secrets and personal data found are counted, not removed) because that would change the very values a code model learns from; treat the repository as sensitive accordingly. Search also matches identifiers by their words: a question about "user name" finds `getUserName`.
- **Rejected pages / files are listed by reason** (`robots_disallowed`, `not_html`, `too_large`, `http_error`, `excluded_by_pattern`, `duplicate_content`, `excluded_by_glob`, `binary`, `unsupported_type`, `empty_file` (an empty or whitespace-only source file, e.g. an empty `__init__.py`), `parse_error`, `robots_unreachable`, …) so you can retry or drop a whole group. Pages left out because the page limit was reached are only counted.

```sh
curl -X POST "http://localhost:8000/api/projects/1/document-sources/web-crawl" \
  -H "Content-Type: application/json" \
  -d '{"seed_urls":["https://docs.example.com/guide/"],"max_pages":100,"max_depth":2,"licence":"CC-BY-4.0"}'

curl -X POST "http://localhost:8000/api/projects/1/document-sources/git-repo" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://github.com/org/repo","ref":"v1.2","include_globs":["src/**","docs/**"]}'
```

Both return `202` with the job (`?async_job=false` runs inline and returns `201` with the summary). A run that imports nothing fails with the rejection counts in its message. The dataset-import wizard also accepts `web:<seed url>` and `git:<url>[@ref]` locators when you want rows for a mapper instead of documents.

### Licences and provenance

Every place data comes from (an upload, a website crawl, a git repository, a Hugging Face / Kaggle / URL import, a dataset-import run, your own train / val / test files, a demo, an external benchmark) is one **source** in the project's ledger (**Data** > **Sources** > **Provenance**, or `GET /api/projects/{id}/provenance/sources`). A source records where the data came from (URL, dataset id or repository, plus the pinned commit / revision / split), when it was fetched, and its **licence**:

- Uploads use the licence you type in the upload form (`license_info`); a website crawl uses the optional `licence` you give for the site; a git repository uses the licence BrewSLM detected (unknown when unclear); Hugging Face and Kaggle imports read the dataset's declared licence when it is published (a Hugging Face import served from the local cache, offline or with the hub unreachable, still reads it from the cached dataset info / card and is recorded as `cached`, not `live`; re-importing rows you already have says it reused them). Anything else is **unknown**, and unknown or non-commercial licences get a warning badge. Editing a licence marks it unverified; **Mark licence verified** records who checked it and when.
- Each source also has a **usage**: `any` (the default, rows train / validate / test as usual), `train`, `eval` (held out of training; its rows go to the **test** split, and any row of the same text - or, with deduplication on, a near-identical one - is removed from train and validation) or `rag` (retrieval only: the documents are cleaned and indexed for passages but their rows are never trained on, never used to seed synthetic data and never evaluated). Change it for several sources at once, then prepare again; the prepared manifest lists, per source, how many rows reached train, validation and test and how many were excluded. If your test split is pinned (**Keep the current test examples**), eval-only rows are not added to it and the manifest says so; a duplicated project keeps the marks. The usage of your own predefined train / val / test files is fixed.
- Training runs record the same counts, and every export's `manifest.json` carries a `provenance` block plus a "Data sources & licences" section in `RELEASE_NOTES.md`, with warnings for unknown and non-commercial licences. Warnings never block an export; deciding whether you may ship a model is up to you.

```sh
curl "http://localhost:8000/api/projects/1/provenance/sources"

curl -X PATCH "http://localhost:8000/api/projects/1/provenance/sources" \
  -H "Content-Type: application/json" \
  -d '{"source_ids":[3,4],"licence":"CC-BY-4.0","licence_verified":true,"usage":"eval"}'
```

### Reason codes you might hit

| Code | Means |
|---|---|
| `ingest_unsupported_format` | File extension isn't in the allowed list. Add it via the connector or convert first. |
| `ingest_io_error` | Couldn't read the file (disk full, network blip on URL pull). |
| `ingest_validation_failed` | Content didn't match schema (e.g., CSV has fewer columns than declared). |

### Generic dataset-import pipeline (sources × mappers)

The ingest helpers above know about *file formats*. For datasets that already carry task structure (BIO-tagged tokens, classification labels, preference pairs, chat threads, …) BrewSLM also ships a generic three-layer pipeline that introspects the shape and proposes a mapping straight into the project's synthetic dataset — no per-domain converter needed.

:::note Lands in *synthetic*, not RAW
This wizard writes accepted rows to the project's **synthetic** dataset (pending review) — it's for **augmenting** with an external/HF dataset, not for your primary training data. For your own labelled file, use **Upload / Add source** above. See the callout at the top of this page.
:::

#### Via the UI

**Data** → **Sources** → **Import dataset (auto-mapping)** opens a 3-step wizard:

1. **Source** — **upload a file from your computer** (CSV, TSV, `.xlsx`, JSON, JSONL or Parquet, in any encoding). It's staged under `projects/{id}/imports/` and read immediately. Alternatively, pick `file` / `jsonl` / `csv` / `hf` / `kaggle` and enter a locator (`file:` reads any row format already on the server). Source-specific helper text shows the format; gated-dataset auth gets a banner reminding you to set env vars or save secrets under Project → Secrets first.
2. **Map** — column signatures table (detected type + confidence per column), ranked-hypothesis dropdown pre-selected to the top proposal, free-form rationale, and a JSON field-map editor you can override before previewing. A red banner blocks low-confidence proposals until you tick "I've reviewed the proposal — proceed anyway."
3. **Preview & Confirm** — accepted / rejected counts, the accepted-row sample ("Sample transformed rows (5 of 97)") + rejected breakdown grouped by reason. The preview reads up to 20 × the sample size (at least 50) source rows: the counts cover the rows it read, and when it stopped at that limit the card says so and the button reads *Import 97+ row(s)* (the import itself reads every row). The API / CLI `--json` result carries `accepted_count` (every accepted row read), `accepted_sample_count`, `rows_scanned`, `scan_limit` and `scan_truncated`; the CLI summary prints `scanned=N source rows`. Tick reasons to bulk-drop them before commit (counts are preserved in the result for audit). Final *Import* button writes the rows to the project's synthetic dataset and surfaces the `written_path`.

A "Save this mapping" card on the Preview step persists the current locator + mapper + field_map + drop_reasons under a name you choose. Saved mappings appear in the **Saved import mappings** Details section of the **Data** → **Sources** step (`?open=mappings`); each row gets a **Re-run** button that re-imports against the (potentially refreshed) source without going back through the wizard, plus a **Delete** action. Re-runs bump `last_run_at` and `last_run_accepted` so the panel shows the latest yield at a glance.

Every dataset-import run — interactive or re-run from a saved mapping — emits a [run event](../reference/glossary.md#run-event) with `stage=ingestion` and `reason_code=dataset_import_run` (`dataset_import_failed` on errors), carrying the source, locator, mapper, accepted/rejected row counts, `written_path`, and `config_id` if it came from a saved mapping. **Ship** → **Monitor** surfaces these automatically — the audit log is just RunEvents you can already filter.

#### Extensibility (Phase H)

- **[Mapper plugins](../reference/glossary.md#mapper-plugin)** — drop a Python module under `DATASET_MAPPER_PLUGIN_MODULES` to register custom `TargetMapper` classes. Two registration shapes (`register_dataset_mappers(register)` hook or top-level `DATASET_MAPPERS` dict). Loaded at boot alongside the data-adapter / training-runtime plugins. A broken plugin module never blocks the rest of the list — failures surface in the loader's diagnostic dict.
- **[LLM-assisted mapping](../reference/glossary.md#llm-assisted-mapping)** — optional fallback when the deterministic column sniffer can't form a high-confidence hypothesis. Set `DATASET_IMPORT_LLM_ASSIST_ENABLED=true` plus a `TEACHER_MODEL_API_URL`, then pass `--llm-assist` on the CLI (or `llm_assist: true` on the `/introspect` API body). The teacher's proposal joins the ranked hypothesis list with a `proposal-source: llm-assist` warning tag; same confidence gate applies, hallucinated mapper ids are rejected at the registry boundary.

```sh
# Opt in per call — falls through silently when no teacher is configured.
python -m app.cli.dataset_import introspect \
  --locator jsonl:./unknown-shape.jsonl \
  --llm-assist
```

Source locators today:

- `jsonl:/path/to/file.jsonl`
- `csv:/path/to/file.csv`
- `hf:<dataset_id>[:<split>[:<revision>]]` — fetches directly from the HuggingFace Hub via the `datasets` library (set `HF_TOKEN` for gated datasets).
- `kaggle:competition:<slug>` / `kaggle:dataset:<owner/slug>` — downloads + extracts via the Kaggle API (set `KAGGLE_USERNAME` + `KAGGLE_KEY` or drop a `~/.kaggle/kaggle.json`). Append `?file=<path>` to disambiguate multi-file archives.

#### Via the CLI

```sh
# Sniff a JSONL file and print the proposed mapping (no writes).
python -m app.cli.dataset_import introspect \
  --locator jsonl:./train.json

# Same, but from HuggingFace — streams the first 20 rows for sniffing.
python -m app.cli.dataset_import introspect \
  --locator hf:imdb:train

# Or from Kaggle — downloads + extracts on first run, cached for re-runs.
python -m app.cli.dataset_import introspect \
  --locator 'kaggle:competition:pii-detection-removal-from-educational-data'

# Run with --auto: the introspector picks the mapper + field_map
# when confidence ≥ 0.8. Falls back to --force below the threshold.
python -m app.cli.dataset_import run \
  --locator hf:Anthropic/hh-rlhf:train \
  --project 1 --auto --limit 5000

# Override one field without losing the rest of the auto suggestion.
python -m app.cli.dataset_import run \
  --locator jsonl:./train.json --project 1 --auto \
  --map-json '{"entity_type_map": {"NAME_STUDENT": "person_name"}}'
```

The introspector auto-detects every mapper in the catalog except `kv_to_structured` (which needs an explicit `fields` config). For code datasets it recognises a `code` column (by name — `code`, `func`, `function`, `snippet`, `before`, `after`, … — or by multi-line values that read as source code: at least two kinds of code signal on 30% or more of the lines, so prose with a stray `;` or `{…}` does not count; `before` / `after` need those content signals too) and proposes `fix_pair` (before + after code + a label, ≈0.93), `code_label_to_findings` (code + a label column, ≈0.92) or `contrast_functions` (a code column that defines both `bad…` and `good…` functions, ≈0.9); a code column ranks the plain `label_to_classification` reading below them (it is still offered). The label column is never a language / path / project-like column, and a 0/1 `target` / `label` / `vulnerable` column becomes the `vulnerable` flag. Current built-ins:

- `bio_to_spans` — BIO-tagged tokens → entity spans (NER / PII), written as an `entities` list (`output_field: entities_json` keeps the old JSON-string field, which the structured-extraction adapter also reads).
- `span_offsets_passthrough` — text + an entity list with character offsets (`[{type, start, end, text}]`, or `label` / `value`) → span rows, offsets kept exactly. A row with an empty list is kept: text with nothing to tag. Rejections: `empty_text`, `missing_entities`, `bad_span`, `span_out_of_range`, `span_text_mismatch` (a span's `text` differs from `text[start:end]`), `text_edge_whitespace` (leading whitespace, or a span ending in trailing whitespace — training strips the text, which would move the spans). Offsets count Unicode code points (Python string indices); tools that count UTF-16 units misalign after emoji, which a span's `text` exposes as `span_text_mismatch`. Proposed by the introspector only when the sample shows character offsets into the text: at least 80% of sampled spans are integer offsets inside it and, where spans carry `text` / `value`, at least 80% of those match `text[start:end]`. If a few sampled spans don't fit (95% or more do), the proposal stays above the `--auto` gate and warns; the import rejects those rows, and you can bulk-drop them. Between 80% and 95% it drops below the gate and `--auto` stops and asks. Whenever this mapper is proposed, `text_only` ranks below it and warns that it would drop every label, so `--auto` never silently discards the spans. `--auto` prints the proposal's warnings, and the wizard lists them under the rationale. Spans without any text are proposed only as a `type`-keyed list under a span-like column name (`entities`, `spans`, `annotations`, …), below the `--auto` gate; `{label, start, end}` time segments or event lists are not proposed.
- `label_to_classification` — `{text, label}` for sentiment / intent.
- `text_only` — single text column for plain LM training.
- `qa_pair_passthrough` — `{question, answer}` for short-answer QA.
- `chat_messages_passthrough` — `messages` list for chat SFT.
- `preference_pair` — `{prompt, chosen, rejected}` for DPO / ORPO.
- `rag_passthrough` — `{question, context, answer}` for grounded QA.
- `kv_to_structured` — flat key-value extractions for invoices / forms (manual `--map-json '{"fields":[...]}'`).
- `code_label_to_findings` — labelled code → [findings rows](#findings-rows-code-datasets).
- `fix_pair` — before / after code pairs → findings, patch or preference rows.
- `contrast_functions` — source files with matching `bad…` / `good…` functions → findings rows.

### Findings rows (code datasets)

The three code mappers write one canonical row: a piece of code plus the labelled findings in it.

```json
{"row_kind": "findings", "code": "...", "language": "python", "path": "pkg/mod.py",
 "start_line": 40, "end_line": 52,
 "findings_json": {"findings": [
   {"label": "LEAK-1", "start_line": 44, "end_line": 46, "evidence": "log(key)", "attrs": {}}]},
 "labels_raw": ["leakage"], "taxonomy_version": "3fa9c1d20b7e"}
```

`start_line` is the file line of the first line of `code`; finding lines are absolute in that numbering. `findings: []` means the code is clean. `evidence` defaults to the finding's own lines (stripped, at most 400 characters).

**Label resolution.** If the project has a [label taxonomy](./label-taxonomy.md), each raw label is resolved to a taxonomy id (id, alias or title, ignoring case and punctuation); `field_map.label_prefix` (e.g. `"X-"`) is tried as a second chance. A label that still does not resolve rejects the row as `unknown_label` (with `allow_partial_labels: true` a multi-label row keeps the labels that resolved and warns about the rest); a label that matches several entries is rejected as `ambiguous_label`. Without a taxonomy the labels are kept as written and every accepted row carries the warning `no_taxonomy`. The preview and run results report which taxonomy was used (`taxonomy: {version, entry_count}`), and every row is stamped with `taxonomy_version`. Labels such as `none`, `clean`, `safe`, `benign`, `0`, `false`, `no` or an empty value mean "no finding" (override with `clean_labels`).

Options shared by all three: `languages` (only these languages, else `language_out_of_scope`), `max_code_chars` (default 20000, else `code_too_long`), `clean_labels`, `label_prefix`, `allow_partial_labels`. The language comes from a `language` column, else the file extension.

| Mapper | One input row | Key `field_map` entries |
|---|---|---|
| `code_label_to_findings` | a function / snippet + a label | `code`, `label` (string split on `label_separator`, JSON list or list), `vulnerable` (falsy = clean), `start_line`, `line` / `end_line` (int, `"12-15"` or a list: one span per label, or one label with several spans gives one finding per span; any other count is `line_count_mismatch`; `lines_relative`), `attr_columns`, `evidence`, `path`, `language`. No line column: the finding spans the whole code and the row warns `lines_unknown`. |
| `fix_pair` | code before + after a fix + a label | `before`, `after`, `label`, `emit` (`findings`, `patch`, `preference`), `finding_lines` (`hunk`, `span` or `whole`), `start_line`. |
| `contrast_functions` | one source file (works on `git:` rows) | `code`, `path`, `label` or `label_from_path` (regex, first capture group), `bad_pattern` (default `(?i)^bad`), `good_pattern` (default `(?i)^good`), `anonymize_symbols` (default on), `blank_comments` (`none` / `matching` / `all`, default `matching`), `comment_pattern`. |

`fix_pair` with `emit: ["findings"]` (default) writes a positive row (code before, one finding per label per changed region — `finding_lines: "hunk"`, the default, with regions at most 2 lines apart merged; `"span"` is one finding from the first to the last changed line, `"whole"` the whole code; a pure insertion anchors on the line before it) and a negative row (code after, no findings). `patch` writes `{row_kind: "patch", code, fixed_code, labels, patch: <unified diff>}`; `preference` writes `{row_kind: "preference", prompt, chosen, rejected, reference, labels}`. Row keys end in `-pos`, `-neg`, `-patch`, `-pref`. A pair that is identical apart from trailing whitespace per line (indentation counts) is rejected as `identical_pair`.

`contrast_functions` splits each file into functions with the code chunker, turns each function matching `bad_pattern` into a findings row (one finding per label spanning the whole function) and each matching `good_pattern` into a clean row; other functions are ignored (counted in a row warning). A file with neither is rejected as `no_variants`. An invalid regex rejects every row as `parse_error`.

:::caution Label leakage in suites that name the answer
A code suite often spells the answer in the code: the defective function is called `badSink`, its twin `goodG2B`, and a comment says "FLAW". A model trained on that learns the names, not the defect. `contrast_functions` therefore rewrites, by default, every identifier matching `bad_pattern` / `good_pattern` (the function's own name and the callees it mentions) to `fn_<n>`, consistently within a row, and blanks comments that match `comment_pattern` (words such as flaw, fix, bad, good, vulnerable, insecure) in place — line numbers never move, and evidence comes from the rewritten code. `blank_comments: "all"` blanks every comment; `anonymize_symbols: false` / `blank_comments: "none"` switch it off. `code_label_to_findings` and `fix_pair` accept the same options, off by default (their code columns may carry markers too; patterns default to the same `bad` / `good`). The emitted `path` is copied as-is, so a path that spells the answer leaks too.
:::

All three mappers turn an unexpected failure on one row (not just a bad value) into a `parse_error` rejection with the exception, so one odd row never stops an import; NaN cells count as blank, and `row_key` is always set and unique (`<source>-<id>`, else `<source>-<row index>`, repeats get `#2`, `#3`). Only `\r\n` is normalised to `\n`: a lone `\r` stays in the code and is not a line break.

Rejection reasons for the code mappers: `parse_error`, `empty_code`, `missing_label`, `unknown_label`, `ambiguous_label`, `line_out_of_range`, `line_count_mismatch`, `code_too_long`, `language_out_of_scope`, `identical_pair`, `no_variants` — each can be bulk-dropped in the wizard like any other reason.

:::caution One row kind per training set
Rows of different `row_kind` (`findings`, `patch`, `preference`) do not belong in one training set. Import patch and preference rows into their own project.
:::

See [Schema introspection](../reference/glossary.md#schema-introspection), [Target mapper](../reference/glossary.md#target-mapper-dataset-import), and the [PII demo `--auto` walkthrough](../demos/pii-detector.md#skip-the-converter-with---auto).

## What kind of task is this? (confirm once)

BrewSLM needs to know what your data is *for*: question answering, classification, summarization and so on. That choice decides how rows are formatted for training and how the model is scored.

**One detector makes the guess.** It combines three signals:

1. **Column evidence.** Examples: `question` + `answer`; `text` + a label column; `article` + `summary`/`abstract`/`highlights`; `question` + `context` + `answer`; `prompt` + `chosen` + `rejected`; chat `messages`.
2. **A fit check.** What share of rows the matching data adapter can actually use.
3. **Your stated goal, if you gave one.** This is only a small nudge. It never overrides what the data clearly is.

**Where you see it:**

- In the **Import dataset** wizard, right after upload or introspection.
- On **Data** → **Labels** (the *Task shape* card), for data that came in through document upload and cleaning.

The card reads, for example, "Looks like **Question answering** (92% confident)", followed by the reasons. **Yes, it's …** confirms it, and **Something else…** lets you pick from the full list. When the guess is uncertain (below 80%, or two shapes are close) the card says so, rather than guessing silently.

**What confirming does:**

- Saves the shape where dataset prep, training and evaluation read it (the project's dataset adapter preference).
- Snapshots the matching task type (API: recipe).
- Keeps any base model you already chose.
- Choosing a task type by hand also updates that preference. Before, a task type chosen in the wizard never reached training.

**API:**

- `GET /api/projects/{id}/task-shape?intent=…` returns the detection for the project's current data, what's confirmed, and the catalog of shapes.
- `POST /api/projects/{id}/task-shape/confirm` with `{"task_profile": "qa"}` confirms a shape. Aliases such as `dpo` → `preference` and `summary` → `summarization` are accepted.
- `/dataset-import/introspect` includes the same detection as `task_shape`.

## Step 2 — Clean

### What it does

Normalises text, deduplicates rows, runs a PII scan, applies your domain pack's data-quality overlay. Emits a new `DatasetVersion` rather than mutating the ingested rows.

**No documents yet?** The **Data** → **Sources** step's first card, *Write sample documents*, has a generation model (your local Ollama model first, or a cloud model picked under *Generation model* — `backend: "cloud:<provider>:<model>"`, using the API key saved on the project; `402 CLOUD_KEY_MISSING` without one) write realistic, invented documents in the genres you name, containing what you say they must contain (one per line for genres; count and length are yours). The model is also told to vary surface forms — numbers with spaces, dashes or none, identifiers in each locale's own format, a person's name inside a greeting or signature as well as in the body — so the passages don't all look alike. They are ingested as one text file (`seed-documents-<time>.txt`, source `seed_documents`) and cleaned into passages, as a Job the bell tracks — everything after that is the same as for an upload. **Scanned PDFs** are OCR'd during ingestion when the server has `tesseract` and `pdftoppm` (`apt install tesseract-ocr poppler-utils`): pages without a text layer are rendered at 300 dpi and read by tesseract, so a fully scanned PDF and the scanned pages of a mixed one both come through. Without the tools, the upload fails with a message saying what to install. `BREWSLM_OCR=0` disables it; `BREWSLM_OCR_LANG` (tesseract codes joined by `+`, default `eng`) and `BREWSLM_OCR_DPI` tune it. OCR text keeps its errors — check the extracted text before relying on it.

Pick a **Layout**: *Plain text*, *Multi-page, with headers and footers*, or *Scanned (OCR'd) multi-page* (`layout: "scanned"`: the pages are typeset, degraded like a scan into an image-only PDF and OCR'd on ingestion — for training a model that reads scans; needs tesseract). **Multi-page, with headers and footers** (`layout: "paged"`, `words_per_page`) to split each document into pages with invented header / footer lines — letterheads, "Page 2 of 5", confidentiality lines, print dates — so a model trained on them learns that page furniture is not data. `POST /api/projects/{id}/flows/seed-documents` `{kinds, genres, count, words, layout?, words_per_page?, backend?, ignore_benchmark_values?}`; defaults at `GET …/seed-documents/defaults`. **The prompt is checked against your benchmarks first**: if *what the documents must contain*, a genre or the domain hint carries a value from a benchmark's gold rows (an id, a plate, a name the benchmark expects as an answer), the request is refused — `400 PROMPT_CARRIES_BENCHMARK_VALUES` with the offending values, their types and which field holds them — because the generation model copies examples word for word and the benchmark would then measure memorisation. *Check against benchmarks* on the card is the dry run (`POST /api/projects/{id}/synthetic/prompt-check` `{fields}`); describe the shape instead ("employee ids like EMP-nnnnn"), or, when the flagged value is not a benchmark's in your text, *Write anyway* (`ignore_benchmark_values: true`). See [External benchmarks → Gold values in your training rows](external-benchmarks.md#gold-values-in-your-training-rows-contamination). The walkthrough that starts from nothing is [Sensitive-data tagging from zero](sensitive-data-tagging.md).

Row files are cleaned row by row, so their columns are preserved. Documents are cleaned as text and split into passages (`chunk_size`, `chunk_overlap`). Passages **start and end on sentence boundaries**: sentences (or lines) are packed into a passage until the next one would exceed `chunk_size`, and the overlap is the last whole sentence(s) of the previous passage, up to `chunk_overlap` characters, repeated at the start of the next. Only a single sentence longer than `chunk_size` is cut by length. Before this, passages were cut by character count and 403 of the legal demo's 467 passages began mid-word — a passage whose key sentence is cut in half is one retrieval can find but a reader can't use.

**Repeated page headers and footers are removed** before a document is split into passages (on by default; the *Remove repeated page headers and footers* checkbox on **Data** → **Prepare**, `remove_page_furniture` on the cleaning endpoints). A long PDF prints the same lines on every page — a running title, "Page 9 of 142", a print stamp — and text extraction keeps them inline, so without this they sit in the middle of passages, the documents → Q&A flow writes questions about them and retrieval indexes them. The PDF parser keeps each page break (a form feed on its own line; the cleaned text has a blank line there, as before), and only the first and last four non-empty lines of a page are looked at. A line there is removed when, with its numbers ignored, it appears on at least half of the pages (and at least 3); when it is a page number on its own ("Page 9", "Page 9 of 142", "- 9 -", "9 / 142", "[9/142]", "p. 9", a bare number as a page's first or last line); or when it is a short running head whose words repeat on 3 or more pages while its numbers change ("Chapter 1 Filing Information 7", "… 9"). A footer glued onto the last body line by extraction ("…you are responsible for Page 10 of 142") is cut off and the body text kept. Nothing in the middle of a page is touched, and a document with fewer than 3 pages, a text file without page breaks and row files (CSV, JSONL, …) are left alone. Each cleaned document reports `furniture_lines_removed` and a `page_furniture` block (`pages`, `furniture_segments_trimmed`, `by_rule`, up to 8 `examples`), shown in the *Cleaning results* section with the examples; the setting is stored on the document, so re-cleaning without the field (the PII autofix does) keeps it. On IRS Publication 17 (142 pages): 301 lines and 209 fused footers removed, passages carrying page furniture 173 of 1,103 → 1 of 1,063 (the cover page's one-off proof stamp). **Turn it off** when the model must read page layout — a span tagger learning that "Page 2 of 5" is not data; *Write sample documents* always cleans with it off, since its paged and scanned layouts put headers and footers in on purpose.

### UI

**Data** → **Prepare** → **Clean All Documents**. The *Cleaning results* Details section shows rows before / after, dedup ratio, PII findings, and for a paged document how many header / footer lines were removed (with examples).

### CLI

```sh
brewslm dataset clean --project 1 --dataset tickets_v1
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/datasets/clean \
  -H "Content-Type: application/json" \
  -d '{"dataset_name": "tickets_v1"}'
```

### Reason codes you might hit

| Code | Means |
|---|---|
| `cleaning_outlier_threshold_exceeded` | Outlier removal would drop more rows than the threshold allows. Lower the threshold in the domain pack overlay or bring more data. |
| `cleaning_pii_block` | PII scan blocked the dataset. Review the findings; either redact at source or relax the block via the domain pack. |

## Optional — Synthetic augmentation

If your dataset is small (< a few hundred rows), the synthetic stage can use an LLM judge to fabricate plausible additional Q&A pairs. Only useful for question / extraction tasks; bad for chat-style data.

### UI

**Data** → **Generate** → **Generate N rows**. Pick the seed dataset, target count, and LLM (defaults to an inexpensive small model). Review samples before merging.

### CLI

```sh
brewslm synthetic generate --project 1 \
  --seed-dataset tickets_v1 \
  --count 200 \
  --strategy q_and_a
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/synthetic/generate \
  -H "Content-Type: application/json" \
  -d '{"seed_dataset":"tickets_v1","count":200,"strategy":"q_and_a"}'
```

### Cloud LLM cost

Local models (Ollama, a teacher on your own machine or LAN) cost nothing and are never counted. Every call to a cloud model — Anthropic, OpenAI, DeepSeek or another hosted OpenAI-compatible endpoint — is metered with the provider's own token counts:

- **Background jobs** (synthesis, sample documents, the documents → Q&A flow, relabels and answer keys, lift checks and retrieval comparisons judged by a cloud model) carry `usage` (per model: calls, input / output / cache-write / cache-read tokens, a list-price estimate), `cost_usd` and `tokens` in their result. The notification bell adds "12k tokens (~$0.04 at list price)" to the outcome line, and "spent …" on a job that failed or was cancelled — tokens spent are spent.
- **Operations that are not jobs** — the LLM answer key (`llm_cost` in the response), the AI plan strategy pass, the built-in-checks judge in an evaluation and distillation teacher capture — record the same figures and add them to the project's spend log.
- **Playground chats** with a cloud OpenAI-compatible endpoint (any API URL that is not this machine or your LAN) are logged as `playground_chat`, chat and streaming alike, and the reply carries `llm_cost`. A stream asks the provider for its token counts (`stream_options.include_usage`). If the provider sends none, the tokens are estimated at about four characters per token, and the log entry and the spend tally (`estimated_operations`) say so. Ollama, llama.cpp, the mock runtime and chatting with a trained run in-process are free and not logged. A logging failure never fails a chat.
- **Prompt caching**: the instructions that repeat on every call (judge rules, labelling conventions, the span-synthesis types and rules, the documents → Q&A instructions) go to Anthropic as a cached block, billed at a tenth of the input price on a cache hit. A block shorter than the model's minimum cacheable length (about 1,000–4,000 tokens depending on the model) is simply sent uncached, so short prompts cost what they did before.

The **Cloud LLM spend (last 30 days)** card on the **Data** → **Generate** step totals it per project: tokens, the estimated dollars, a row per model, and a line per kind of operation. The dollar figure is a **list-price estimate** from `llm_pricing` (override a family's price with `LLM_PRICES_JSON`, e.g. `{"sonnet": [3, 15]}`); your provider's invoice is the truth.

```sh
curl http://localhost:8000/api/projects/1/llm-spend?days=30
```

**Monthly budget (a hard stop for API credits).** Set one on the same card (**Set a monthly budget**: an amount in dollars and a warn-at share, default 80%), or through the API. The card shows "This month: ~$4.10 of $5.00 (82%)" for the calendar month to date (UTC), whatever window the rest of the card covers. The line is amber once spend passes the warn-at share and red once it is over. The Coach's Synthetic stage gives a warning at the warn-at share and a critical nudge (`synthetic:llm-budget`) once you are over.

The budget **stops metered cloud-API calls** (Anthropic, OpenAI, DeepSeek, and teacher endpoints on non-local hosts) once the month's spend reaches it: starting a job pinned to a cloud model answers `402` with `error_code: llm_budget_exceeded` (`metadata`: `scope`, `monthly`, `spent_usd`), and a job that crosses the cap mid-run fails with "API budget reached (...) - switch to a local or subscription backend". One call may overshoot the cap by its own cost, because the spend is only known after the call. `warn_at` stays advisory.

There is also an **account-wide cap across all projects**: set `LLM_MONTHLY_BUDGET_USD` (environment, or the runtime settings screen; blank = none). The card then adds "All projects this month: ~$x of $y (API credits)". The project budget and the account cap both apply; whichever is reached first blocks.

Local models (Ollama, vLLM, LAN endpoints) and **subscription CLI** calls (the `command` backend, recorded at $0) are never blocked and never counted against either cap. The card shows subscription calls and tokens on a separate "Subscription CLI" line. Dollar figures use the same list-price estimate as the rest of the card.

```sh
curl -X PUT http://localhost:8000/api/projects/1/llm-budget \
  -H 'Content-Type: application/json' -d '{"monthly": 5, "warn_at": 0.8}'
curl -X PUT http://localhost:8000/api/projects/1/llm-budget -d '{"monthly": null}' -H 'Content-Type: application/json'  # clear
```

## Step 3 — Dataset prep

### What it does

Joins cleaned + synthetic rows (if any), runs the chosen adapter, splits train/val/test, and writes the prepared records to `DATA_DIR/projects/{id}/prepared/`.

**Safe defaults.** You don't need to set any of these; each is reported in `prepared/manifest.json` and in the split result.

- **Duplicates are removed before splitting** (`dedup_rows`, on by default). This covers exact and near-duplicate rows, matched the same way as the leakage check, so a fresh split doesn't leak rows between train and test. `dedup_report` says how many were dropped. Set `dedup_rows: false` to keep them.
- **Tool lists are ignored when matching.** On tool-calling rows (a tool list ahead of the user request), the dedup and the leakage check compare rows without the tool list, so two different requests behind the same tool list are not called duplicates. A real copy or a reworded copy of the request is still caught. The leakage signal says how many lines it ignored.
- **Optional: ignore lines most rows share.** For other datasets that carry a long shared block (a system prompt, a fixed instruction block), tick **Ignore lines most rows share** in the Data Health Report (`PUT /api/projects/{id}/data-health/settings` with `{"ignore_shared_lines": true}`; off by default). Lines found in at least half of all rows (at least 20 rows and 200 characters of such lines) are then ignored too. The set is worked out once from the whole corpus before the split's dedup and saved with the split, so the rescan after **Re-split with dedup** checks exactly what the dedup checked. Re-split after changing the setting.
- **Class labels are balanced across splits** (`auto_stratify`, on by default). When you set neither *stratify by* nor *disjoint by*, and the rows carry a categorical `label` (2–50 repeating values), the split is stratified by it, so rare classes still reach val and test. The manifest shows `stratify_auto: true`. Your own stratify or disjoint choice always wins.
- **Your answer key is never trained on** (unless you ask). The default sources are cleaned + synthetic rows. Answer-key rows (practice `gold_dev` and final `gold_test`) are what the model is scored against, and the train↔gold leakage check would flag any that ended up in training. Before, practice answer-key rows were a default source, so the defaults themselves tripped that check. To train on the practice answer key anyway, pass `include_types: ["cleaned", "synthetic", "gold_dev"]`.
- **Cleaned rows alongside synthetic or imported rows.** If a project has both, the labelled cleaned rows (uploaded CSV/XLSX/JSONL) are kept, and only *unlabelled document passages* are left out, because passages with no answers dilute supervised training. Before, the whole cleaned set was dropped. The counts appear under `include_types_resolution.cleaned_filter`. Documents-only projects are unaffected, because their continued pretraining uses the passages.
- **Rows whose input would be their own label or answer record.** A classification row with no recognised text column (the fallback would train on `Text: <label>`), or a structured-extraction row with no document column (the fallback would put the gold JSON in the prompt), is left out and counted under `include_types_resolution.input_rejected` (the split form shows the count and reasons); a column you mapped as the text is always used as the input, so those rows are kept; if every row is left out, the split stops with an error telling you to name the input column with a field mapping. Classification now reads `sentence`, `comment`, `review` and `premise`+`hypothesis` / `sentence1`+`sentence2` pairs as the text.

**The split form** (Data › Split) shows the ratios, the seed, the keep-test choice and **Run Split**. The adapter and task profile, the saved presets, the adapter / field-mapping JSON, *Use active domain runtime defaults*, the chat template, *stratify by* / *disjoint by* and **Preview Effective Config** are under its **Advanced** section (⌘K: "Split: advanced"). Values there are still sent when the section is closed.

The split form **hydrates from the active prepared version** on open: if the project has already been prepared, the stratify/disjoint field, ratios, seed, and chat template default to the config that produced the current splits (read from `prepared/manifest.json`) rather than empty fields — so a re-run reproduces the active split unless you change something. A "♻️ Reusing the active prepared version's split config" hint names which fields were filled. Edit any field to override. **Keep the current N test examples** (`keep_test: true`) keeps the active test split exactly and re-divides only train / validation — rows with the same text as a test row never move into training — so a run trained after you add data is scored on the same rows as the run before (the manifest's `keep_test` block reports what was kept and excluded).

**Use my own train / val / test files.** If your split is already decided (a benchmark with a fixed test set, a previous project's files), use the **I already have train / validation / test files** card at the top of **Data › Sources** (step 1), or the split form's *Use my own train / val / test files* button. Pick your files together (up to three; validation and test are optional): each file's role comes from a word in its name (`train` / `training`; `val` / `valid` / `validation` / `dev`; `test` / `testing`, e.g. `squad_dev.jsonl`), and you can change it per file or mark a file *Not used*. A file per role, the overlap choice, the chat template and a column mapping are under the card's **Advanced** section. After an import on Sources, **Continue to Train** goes straight to training: Prepare, Labels, Generate and Split are optional for your own files. Both places send the same request. Rows keep the file they came from: no ratio, no shuffle, no dedup. Rows that cannot be used (a line that is not valid JSON, a CSV row with the wrong number of columns, rows still waiting in the review queue, rows the mapping cannot read) stop the import with their file line numbers grouped by file and reason (a CSV header is line 1, so its first row is line 2); a train row whose input also appears in validation or test stops it too ("Stop and show me", which then offers *Drop the overlapping rows from train and import again*) or is dropped from train only ("Drop the overlapping rows from train"). A validation/test overlap always stops. If none of your columns is recognised as the input (say `utterance` and `reply`), or most rows' input would be their own answer, the import stops (one row whose input happens to equal its answer does not stop it) and lists the columns so you can pick the question and answer columns and import again, rather than guessing which one to compare. Importing without a test file while you already have one asks you to tick *Drop my current test file* first. The result card lists the rows per split, how many inputs repeat inside a split (kept), the leak report, the dataset version and the source filenames. Afterwards training, evaluation and the lift check read the prepared files exactly as after a random split, and a later random split with *Keep the current N test examples* keeps your test rows. Your test file is never mixed back into train or validation: a re-split without that option is refused until you keep the test examples or import new files. The *Chat template* choice matches the split form's.

:::note Canonical split-config key
`prepared/manifest.json` carries the split config under **`resolved_split_config`** (`{train_ratio, val_ratio, test_ratio, seed, chat_template}`) — the same shape the split API response returns. This is the canonical key readers should use (the split-form hydration and the "Re-split with dedup" inheritance both read it). The older top-level `seed`/`chat_template` and `ratios: {train, val, test}` fields are still written for back-compat; manifests prepared before `resolved_split_config` was persisted fall back to those and pick up the canonical key on their next Prepare. The manifest also reflects the **activated** version, not just the latest run — activating an older version via the *Dataset versions* Details section of **Data** → **Split** restores its `manifest.json` over the active file.
:::

### Data Health Report (D1+D2 of the data-quality arc)

The **Data** → **Split** step's **Data health and leakage** Details section (`?step=dataprep&open=health`) holds an aggregated **Data Health Report** — a single panel that pulls every data-quality signal scattered across the platform (ingestion, cleaning, shape vs task type, classification balance) into one traffic-light scorecard. Backed by `GET /api/projects/{id}/data-health`.

Each signal row carries:

- **Severity badge** — `ok` / `warn` / `block`, matching the Coach + trainability-forecast palette so the same red means the same thing across panels.
- **Plain-English summary** — the actual problem, in words a non-technical user can act on. Sits above the technical headline (which is still rendered for users who want the numbers).
- **"Why this matters" expander** — closed by default, one-click expand. The point is to teach the consequence at training time, not to wall users with text.
- **Suggested action chip** — informational, navigates to the relevant tab.
- **Preview button** (D3/D4, where applicable) — green button next to the action chip when the platform can resolve the signal. Opens a per-item diff modal; the destructive change only lands after the user clicks Apply in the modal. See "Auto-fixes (preview-then-apply)" below.

The top of the panel is an overall verdict: `ok` ("all clear"), `warn` ("warnings to address"), or `block` ("training won't produce reliable results until these are fixed"), with severity counts. The overall is the worst of all signals — any block bubbles up.

Groups, in order:

| Group | What it covers |
|---|---|
| Ingestion | Document count, parse-failure rate (warn at 10%, block at 25%). |
| Cleaning | PII findings + redaction status, low-quality fraction (block at 30%), duplicate-document share via `text_hash` (block at 30%). |
| Shape vs task type | Task type chosen? Train/val/test prepared? Corpus size above the task type's minimum? |
| Class balance | Classification-only: delegated to the trainability forecast's existing signals (`class_imbalance`, `per_class_minimum_unmet`, `label_vocab_fragmented`, `single_class_dominance`) so the report and the Coach share one source of truth for the thresholds. |

Empty groups (e.g. Balance for non-classification task types) are silently skipped.

#### Auto-fixes (preview-then-apply) — D3 + D4

Every signal that carries an `autofix_kind` hint surfaces a green **Preview: …** button on the row. Clicking opens a modal that shows the **per-item diff** the fix would produce (filenames being dropped, keep-vs-drop pairs for dedup, label merge map for canonicalisation, PII finding counts) — no destructive change lands until the user clicks Apply inside that modal.

The contract is:

1. UI POSTs `/data-health/autofix/preview` with `{fix_kind}`. The server returns `{would_apply_count, summary, items, safe_to_apply, details}` without mutating anything.
2. The modal renders the `items` list. If `safe_to_apply: false`, the Apply button is disabled and a "Safety guard" callout explains why.
3. On Apply, UI POSTs `/data-health/autofix`. The endpoint runs the matching transform and returns `{applied_count, summary, details}` — the panel surfaces that as a toast and refreshes the report.

| Signal | Fix kind | What it does |
|---|---|---|
| `ingestion.parse_failure_rate` | `drop_failed_docs` | Deletes every `RawDocument` with `status=ERROR` plus its on-disk artefacts (raw file + `.extracted.txt` / `.cleaned.txt` / `.chunks.jsonl` sidecars). Failed parses have no extracted text — they were already useless. Preview lists each filename + the parse error string so the user can see *which* files would be dropped. |
| `cleaning.duplicate_chunks` | `dedupe_duplicate_docs` | Groups `ACCEPTED` docs by `metadata_.text_hash`; for each group of >1, keeps the lowest-id occurrence and deletes the rest. Pure dedup, no semantic change. Preview shows each duplicate set as a "keep ✓ / drop −" group so the user picks up which copy survives. |
| `cleaning.pii_unredacted` | `redact_pii` | Re-runs `clean_document(..., redact=True)` on every doc that has PII findings but `redact_pii` flag unset. Cleaning is itself idempotent — this just re-renders the cleaned text with PII replaced by `[REDACTED]`. Skips docs that aren't yet cleaned (would require running the full pipeline; the user should click Clean first). Preview lists each affected doc + its PII finding count. |
| `balance.label_vocab_fragmented` | `canonicalise_labels` (D4) | Classification-only. Groups labels by their normalised form (lowercase + collapsed whitespace), picks the most-common variant as canonical (ties broken alphabetically), and rewrites every gold-set JSONL row whose label sits in a non-canonical bucket. Idempotent (re-running on already-canonicalised gold is a no-op). Preview shows the merge map: `"Positive" (3) + "POSITIVE" (1) → "positive" (15 canonical)`. Refuses on non-classification recipes (`safe_to_apply: false`). |

**Task-type-aware PII guard**: for `structured_extraction` task types (PII detection, NER, entity extraction) the source-document PII IS the training signal — auto-redacting it would destroy what the model needs to learn. For these projects, the data-health signal flips to `ok` severity with explanatory copy, the **Preview** button is hidden in the panel, the preview endpoint returns `safe_to_apply: false` with `details.blocked_reason = "span_extraction_needs_pii"` so the modal can't apply, and a direct call to `POST /data-health/autofix` with `fix_kind=redact_pii` returns 400. If you need redaction for a separate non-training use, do it manually on a copy of the cleaned outputs.

**Endpoints**:

- `POST /api/projects/{id}/data-health/autofix/preview` — `{fix_kind}` → `{would_apply_count, summary, items, safe_to_apply, details}`. Read-only.
- `POST /api/projects/{id}/data-health/autofix` — `{fix_kind}` → `{applied_count, summary, details}`. Mutating; UI is expected to call `/preview` first.
- `GET /api/projects/{id}/data-health/autofix/supported` — `{fix_kinds: [...]}`. Lists every kind the server understands.

Further fixes (drop-low-quality docs, truncation, row drops) follow the same preview-then-apply pattern and ship in D5+.

### UI

**Data** → **Split** → **Run prep**. Settings:

- **Adapter** — defaults to the project default (`auto` if you haven't pinned one). See [Adapter examples](../getting-started/adapter-studio-examples.md).
- **Train / val / test split** — default 80/10/10.
- **Seed** — for reproducibility.
- **Resolved Defaults panel** below shows every applied setting + its source (`config` / `recipe` / `domain_pack` / `default`).

### CLI

```sh
brewslm dataset prepare --project 1 \
  --dataset tickets_v1 \
  --adapter-id auto \
  --train 0.8 --val 0.1 --test 0.1 \
  --seed 42
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/datasets/prepare \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_name":"tickets_v1",
    "adapter_id":"auto",
    "split":{"train":0.8,"val":0.1,"test":0.1},
    "seed":42
  }'
```

### Reason codes you might hit

| Code | Means |
|---|---|
| `adapter_schema_mismatch` | The picked adapter couldn't match the data shape. Run `adapter infer` to find a better fit. |
| `adapter_field_resolution_failed` | A required field is missing. Run `dataset profile` to see what's actually there. |

## What's in the prepared dir

```
prepared/
├── train.jsonl          # canonical records, one per line
├── val.jsonl
├── test.jsonl
├── manifest.json        # adapter id, split seed, source dataset version
└── stats.json           # row counts, token estimates, length quantiles
```

`manifest.json` is what `train rerun` reads to reproduce the prep step exactly.

## Tokenization

Stage 7. Runs the base model's tokenizer over the prepared records and writes the result back under `prepared/`. Triggered automatically by the training stage, so most users never touch it directly.

If you do need to inspect:

```sh
brewslm dataset tokenize --project 1 --dataset tickets_v1 --base-model 12
```

### Token-length distribution across splits (V3 ML-native viz)

**Train** → **More options** → *Tokenization* lands on the **TokenLengthDistributionPanel** before the single-split deep-dive: a grouped histogram with one bar per `(bucket, split)` so train / validation / test render on the same axis. Backed by `POST /api/projects/{id}/tokenization/analyze-splits`, which orchestrates the existing single-split analyze across all three splits in one call.

Reading the overlay:

- **Grouped histogram** — the bucket axis is fixed (`0-256` → `256-512` → `512-1024` → `1024-2048` → `2048+`). Three bars per group, one per split, coloured train (blue) / validation (green) / test (orange).
- **Per-split percentile table** — `samples`, `p50`, `p95`, `p99`, `max`, `truncated`. The `truncated` column flags rows where the prepared sample exceeded the configured `max_seq_length` — those rows get cut at training time. Bigger projects often discover that the long tail of test exceeds train's coverage; this is where it surfaces.
- **Distribution-shift note** — when test's p95 is more than **+30%** above train's p95, a one-line honest beat fires: "test p95 = X tokens vs train p95 = Y; model trained with `max_seq_length=Z` will silently truncate longer test rows at eval". Below +30% the note stays silent — that gap is within sampling variance and warning on it would cry wolf.
- **Missing-splits chip** — when dataset prep hasn't materialised all three splits yet (train is first), the panel renders what it has and names the rest in a chip. The grouped histogram fills in as the missing splits land.

## Quality checklist

Before kicking off training, verify on the **Data** → **Split** step (the form and its *Data health and leakage* and *Dataset versions* Details):

1. No empty prompts/targets (the prep stage rejects these; the count appears in `stats.json`).
2. Train / val splits are non-overlapping (the seeded shuffle guarantees this).
3. Class balance — if you're doing classification, the per-label histogram in `stats.json` should not be hugely skewed.
4. Sensitive content handled per policy — the PII block from cleaning is visible in the audit log.

## Common upstream mistakes

| Mistake | Symptom | Fix |
|---|---|---|
| Training on noisy scraped text | Eval bounces around, lots of `adapter_schema_mismatch`. | Stricter cleaning + dedup. |
| Mixing two task shapes in one dataset | Adapter `auto` chooses something weird; some rows fail validation. | Split into two projects or pick a multi-task adapter. |
| No validation split | Training "passes" but real eval is bad. | Use the 80/10/10 default. |
| Ignoring class imbalance for classification | Model collapses to majority class. | Resample or class-weight in the training preset. |

Fixing these wins more than hyperparameter tuning.

## Next

- [Newbie autopilot](newbie-autopilot.md) — let the planner pick every step above.
- [Training](training.md) — what to do with prepared records.
- [Adapter examples](../getting-started/adapter-studio-examples.md) — common adapter mappings.
