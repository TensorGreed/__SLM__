---
sidebar_position: 5
title: Evaluation + remediation
---

# Evaluation + remediation

Stage 9 of the [pipeline](pipeline-overview.md) plus the answer-key workbench (stage 3). Evaluation isn't just a number — it's the decision engine for what to fix next. BrewSLM wires the pass/fail rules, the answer key, the failure clusters, and the remediation suggestions into one tight loop.

## What the UI calls things

The UI uses plain names for eval data; the API, CLI and file names keep the technical ones.

| In the UI | What it is | API / code name |
|---|---|---|
| **Answer key** (practice / final) | Rows you wrote or approved with the correct answer | gold set (`gold_dev` / `gold_test`) |
| **Test examples** | The prepared test split, held back from training | `test` split (`prepared/test.jsonl`) |
| **Built-in checks** | Checks BrewSLM writes (robustness, refusal, grounding) | probe pack (`probe_pass_rate`) |
| **Custom checks** | Checks you write (INV / DIR / MFT) | behavioral tests |
| **Pass/fail rules** | Metric thresholds a run must meet | gates; the rule set is the eval pack |
| **Suggested answer-key rows** | "I don't know" rows drafted after a drift check | drift traps |

See the [glossary](../reference/glossary.md#answer-key) for each term.

## The Results page: four workflows

**Results** (`/project/{id}/results`) is organised by the question you are asking, as four tabs (`?tab=verdict|failures|compare|try`). One evaluation panel sits underneath and keeps the selected run when you switch tabs. Expert panels sit in collapsed sections (**Scores**, **Details**, Failures' **Advanced**); each is one click away, remembered per page, and in the ⌘K palette. `?open=<section>` opens one (`verdict-scores`, `verdict-details`, `score-run-advanced`, `verdict-test-sets`, `failures-tools`), and old anchors such as `#eval-pack-editor` open the section that now holds the panel.

| Tab | Question | What it holds |
|---|---|---|
| **Verdict** | Did it work? | The **Verdict card** (score of record per set with its interval, base vs fine-tuned per set with **Open side by side**, the pass/fail rules line), the summary card, the **Run** picker, **+ Score this run** and **Compare to #N**, **Test sets** (collapsed: named eval sets), the multi-seed badge, **Scores** (collapsed: metric history and every per-result panel, by slice), **How it's scored**, and **Details** (collapsed: the full pass/fail rule report, base vs fine-tuned in full, the quality scorecard, runtime, safety) |
| **Failures** | Where does it fail? | Failure clusters, the failing rows, eval gaps, then a collapsed **Advanced** section: the probe pack, the **Pass/fail rules** card (with slices), the remediation planner, custom checks, active learning, the reroute recommendation, the drift queue, the skill radar, **Answer-key review** and **Answer-key workbench** |
| **Compare** | How does it stack up? | Side-by-side run comparison (when `?a=&b=` are set), external benchmarks, the frontier comparison, the auto-RAG comparison, the student/teacher comparison |
| **Try it** | What does it say? | The prompt playground, and **Redact a text** for an evaluated span-tagging run |

Old links still work: `/eval/compare?a=&b=` opens **Compare** with that pair, `/playground` opens **Try it**, and `/pipeline/eval#<anchor>` opens the tab that holds the anchor.

## Verdict card: the answer first

The top of **Verdict** answers "is the fine-tune better than the base model?" for the selected run, from what is
already stored:

- **Score of record** for every set the run was scored on (newest result per set that this run's own weights
  answered): one fixed metric per scoring mode, the same one the base vs fine-tuned line uses, so the base model and
  the fine-tuned run on a set are always shown on the same metric:

  | Scored as | Score of record |
  |---|---|
  | tool call | strict tool-call pass rate when strict argument matching is on, else the tool-call pass rate |
  | structured plan / multiple options / remediation | that mode's pass rate |
  | spans / findings | micro span F1 / micro finding F1 |
  | JSON fields | mean per-field F1 |
  | classification | macro F1 |
  | free-text answers | the judge score when a judge scored them, else token F1 |
  | SQL execution match (when on) | the execution match rate |

  Each score is named by its metric ("Span F1 (micro)", "Macro F1", "Token F1"), with its rows ("543 of 600 rows pass")
  and a Wilson 95% interval only when the score is a share of passing rows (pass rates, accuracy); F1 and judge
  scores show none. **How scores are written**: a share of rows (a pass rate, exact match, accuracy) shows as a
  percentage, for example 85.7%, and a difference in it in points (+4.8 pts); an average between 0 and 1 (token, span,
  finding or field F1, macro F1, the judge score) shows as 0–1, for example 0.184, and a difference as +0.048;
  perplexity and loss are plain numbers where lower is better. The same rule holds in Scores (the history column is
  **Score**, named by the metric), Compare, the bell, the Coach and the eval-set lines. A seed group's Verdict shows
  the mean of its seeds ("Mean of 3 seeds (#5, #6, #7)") once the automatic check has scored every seed. Each line names the run, the set (version, prompt format, rows, content hash) and the result id.
  When the model answered only part of the set (a row limit) it says **Partial: N of M rows scored**; rows the scorer
  left out (for example rows the option verifier could not check) are named on their own line, and rows a judge left
  unscored too. A result another model answered (an explicit model path) is shown only when the run has no result of
  its own on that set, labelled "answered by model path …". A result with no slice breakdown gets a hint: tag rows with
  `slice`, or define project slices (Failures > Advanced > Pass/fail rules); slices apply to evals run after they
  exist.
- **Base vs fine-tuned** per set that has both: base → fine-tuned on the score-of-record metric, rows better / worse
  with the McNemar test, how many pass/fail rules regressed or still fail (with **details**), both runs and result ids,
  and **Open side by side** (Compare with A = the base model's baseline run, B = this run, pinned to exactly the two
  results the line cites). A set without a base-model result says so. The lines refresh by themselves when an eval
  for the run finishes in the background (also the base model's, which is filed under the baseline run).
- **Cross-prompt** lines: when the run has a result on one prompt format of an eval-set version, the base model has
  no result on that same prompt format, and it has one on another prompt format of the same version (for example
  fine-tuned on `native`, base model on `instructed`), the card also shows that pair (one line per prompt format, the
  newest base result), labelled "Cross-prompt (model and prompt both differ)", with the same rows better / worse,
  McNemar test and **Open side by side**. Where a like-for-like pair exists, only that line is shown; every other
  pairing is in **Compare**. Only pairs the server can pair are shown.
- **Each in its best format**: when the run does best on one prompt format of an eval-set version and the base model
  does best on another, one more line pairs those two, for example "fine-tuned on native (pass 90.5%, 600 rows) vs base
  on instructed (pass 75.8%, 600 rows)", with the same evidence. Only results that scored every row of the set count on
  both sides, all of one eval type: a row-limited or early-stopped result is never called a format's best. When no
  results qualify, the line is not shown.
- **Pass/fail rules**: PASS, FAIL (the failed rules are named) or NOT MEASURED (the missing metrics are named; not a
  failure of the model; a run scored on eval sets only says the rules read the test examples), the seed run they were measured on for a multi-seed run, the safety risk, and **details**
  (opens the full report under **Details**). A report that could not be loaded says so.

Below the card, the summary card keeps the run's actions, seed runs, judge trust, threshold tuning and failing rows
under **More on this run** (without repeating the base vs fine-tuned headline).

When a project scores with a task mode (tool call, JSON fields, …), a plain exact-match result next to it is listed
under **Other stored metrics (string match)** in Scores, not next to the score of record; the value stays stored. In
Compare, the `exact_match` row moves under **Other stored metrics (same pass, legacy name)** only for tool call,
structured plan, multiple options and remediation, where it stores the mode's own pass rate; for spans, findings and
JSON fields it stays in the table (there it means every span or field on the row was right). On a base vs fine-tuned
pair, Compare's cluster headings read **Fails only with the fine-tune** / **Fixed by the fine-tune**.

## Verdict: one summary card

The **Verdict** tab opens on a single card that answers three questions for the
selected run (the latest trained run is picked for you):

1. **Is it better than the base model?** — verdict: *better*, *worse*, *no
   better*, *not evaluated yet*, or *evaluated, no base-model comparison yet*.
2. **By how much?** — the headline metric, base → fine-tuned, with the
   absolute and relative change. Both numbers come from the same **test
   examples**, and the baseline is always **this run's own base model**. Perplexity
   (continued pretraining) counts as better when it drops.
3. **Where does it still fail?** — up to 5 test examples it got wrong
   (Expected / Got), plus how many failed out of how many were evaluated.

If the run hasn't been evaluated yet, **Evaluate this run** queues an
exact-match eval on the test examples (the `test` split) as a background job (the bell tells you
when it's done). Real training runs are evaluated against the base model
automatically when they finish.

Test examples always means the prepared test split from **Data** → **Split**. The final
answer key (`gold_test`) is used only when the project has no prepared split, so the base model and
the fine-tuned model are always scored on the same rows.

The **Run scorecard** on **Verdict** reads **SHIP** only when its pass/fail rules were measured and every required one passed; a run with nothing measured yet (a simulated run, or one you haven't evaluated) reads **NOT EVALUATED**, and a failed or unmeasured required rule reads **NO-SHIP**. A project whose pass/fail policy is advisory gets the note "this verdict does not block export"; the verdict itself is the same either way.

The **Pass/fail rules** card on **Verdict** reads **PASS**, **FAIL** (a required rule failed on a measured value)
or **NOT MEASURED** (no rule failed on a value, but some required metrics have no value in this run's results: those
rules are listed as "Not measured", not as failures). NOT MEASURED is not a pass: the run still does not pass, and
export / promote checks read it the same way as before. A tool-calling project with no rule set chosen uses its
recipe's rules (headline `tool_call_pass_rate`; see the scaffold table below) instead of the generic exact-match /
F1 / judge rules, which a JSON call never produces.

Everything else sits on the other tabs: pass/fail rules and the scorecard stay on **Verdict**; built-in and custom checks, failure clusters and remediation are on **Failures**; the comparison panels are on **Compare**.

API: `GET /api/projects/{id}/evaluation/summary?experiment_id=` returns
`verdict`, `headline` (`metric_id`, `baseline_value`, `trained_value`,
`absolute_delta`, `relative_delta_pct`, `direction`), `failures` (≤5),
`failed_count`, `evaluated_samples` and the run/baseline ids. Omit
`experiment_id` to get the latest completed non-baseline run. Held-out eval
results now store up to 20 failing rows in `details.failures_preview`.

## Per-row context: a row's own system message and tool list {#per-row-context}

Any row, of any task type, may carry an optional `row_context` object with context that belongs to that row only:

```json
{"prompt": "Get item 7", "tool_name": "get_item", "tool_args": {"id": "7"},
 "row_context": {"system": "You call tools; answer with one call.",
                 "tools": [{"name": "get_item", "description": "Fetch one item.",
                            "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}}]}}
```

- **`system`** (every task type): the row's system message. Training and eval render it the same way: a system turn
  through the model's chat template, or the message plus a blank line ahead of the prompt when the prompt is not
  chat-wrapped (classification, extraction and other tasks that build their own prompt). The older `system_prompt`
  field (passages for "training with passages") is read the same way for chat-wrapped prompts; `row_context.system`
  wins when a row has both. A chat row (`messages`) with one user/assistant exchange renders it as a system turn
  too; in a multi-turn chat, `row_context.system` becomes the conversation's first (system) message, replacing one
  the messages already have. The eval row view shows a system message only when the prompt actually carried it.
- **`tools`** (tool-calling projects): the tools this row offers, in the [tool catalog](../extensions/tool-catalog.md)
  format. The row's list replaces the project block in its prompt (same format), and its call is scored against
  that list: a tool outside it is an unknown tool, and the arguments must validate against the row's schema (strict
  arguments as usual). The project's flags still apply by tool name: a tool the project marks not allowed stays not
  allowed, and a destructive one stays destructive. A row without its own list uses the project catalog; with no
  catalog either, the call is not catalog-checked (as before).
- **`output_schema`** (any task whose answer is a JSON object: extraction, and question / instruction / chat answers
  that are JSON): a JSON Schema for this row's answer. Training and eval show it in the prompt the same way: an
  extraction prompt lists the schema's fields and adds "Reply with a single JSON object that matches this JSON
  Schema, nothing else." ("array" or "value" for a schema whose root is not an object) plus the schema on one line; a question / instruction prompt gets those two lines and a
  blank line ahead of the question. Scoring checks the answer against the row's own schema (the eval's
  `metrics.output_schema`: rows, JSON-valid rate, schema-valid rate; each row's verdict and errors in the sample
  predictions; the JSON-valid rate counts answers that are JSON, optionally in a code fence, while JSON wrapped in
  prose is checked but reported separately as `json_found_rate`), and extraction field match uses the row's
  fields, required list and types instead of the project's (no `required` list = no field is required, as in JSON
  Schema; an array-root schema is checked against the schema and compared whole, not field by field). A
  self-recursive schema is rejected at import, and one over about 4,000 tokens imports with a warning. Rows without one use the project schema (or the answer key's fields) as before. Tool calling does not
  read it (each tool's own input schema already checks the arguments); multi-turn chat rows do not render it.
- `labels` and `schema_text` are accepted and kept, but no task reads them yet; the row view says
  "not used by this task".

Rows without `row_context` train and evaluate exactly as before. In the prepared train / validation / test files,
`row_context` is stored as JSON text (one string per row), so rows whose tool lists have different schemas always
load for training; parse it with any JSON reader if you read those files yourself. Import (your own train / test files, the random
split, and answer-key file import) checks each `row_context`; a bad one rejects that row with a `row_context_*`
reason and its line number. Adding answer-key rows through the API (add one row, import rows, replace the set)
uses the same check and refuses the request (`GOLD_ROW_CONTEXT_INVALID`, with the reason and row numbers). A row's
own tool block and own output-schema block are context, not content: they do not make rows near-duplicates or count
as train/test leakage (the leak check compares the request without the block). Other row context never hides text
from the leak check.

**Prompt format v2.** Before this change, eval dropped a row's system message that training used. Every new eval now
records `prompt_format_version: 2` (results without it are v1). The automatic base-vs-fine-tuned check never reuses a
cached base-model result from another prompt format, and Compare refuses to pair v1 and v2 results when the v2 result
had rows with their own system message (when it had none, the prompts were the same and Compare only adds a note).
The eval history and Compare show "prompt rendering vN" (the eval's prompt-format version, not a variant). The eval's `metrics.row_context` counts the rows with their own
context and where each kind came from; a tool-calling eval adds `tool_flags.per_row` and `tools.per_row`.

### Null counts as absent (optional) {#null-as-absent}

Many JSON APIs treat `"key": null` as "not given". With this setting on, a `null` value counts the same as the key
being left out when an answer is compared with its answer key, on both sides and inside nested objects: extraction
fields and whole-object match, and tool-call arguments (default and strict argument match; a predicted extra
`"limit": null` then passes strict). Required-field and schema checks still read the answer as written; for a tool
call, a call that fails its tool's schema as written is checked again without its null arguments, so an optional
argument sent as `null` is valid while a missing required argument or a wrong type still fails. Off by
default; turn it on per project under *Results* -> *Score this run* -> *Advanced* -> *More options: JSON scoring*, or for one eval with
the "This eval" picker there (`GET` / `PUT /api/projects/{id}/settings/null-as-absent` `{"enabled": true | false |
null}`; the held-out run request takes `"null_as_absent": true | false`, omitted = the project setting). A result
scored with it (only where the task's scorer reads it: extraction and tool calling, not classification or
question answering) records `metrics.json_scoring = {"null_as_absent": true, "source": "project" | "run", "rows_passed_only_without_nulls": N}`
(N = rows that passed only because a null counted as absent) and the eval
history and Compare label it "null counts as absent". Compare refuses to pair two results scored with different
settings, the lift summary says "not comparable", and the automatic base-vs-fine-tuned check never reuses a cached
base result scored under the other setting.

### Stop a prompt format the model never answers in (optional)

A model asked in a prompt format it can't follow (often a base model on a format only the fine-tuned run learned)
can write prose up to the max-new-tokens cap on every row, which is slow and yields no answers. For scoring that
reads one JSON answer or tool call (tool calling, JSON fields, span lists, findings, structured plans, option menus),
tick *Results* -> *Score this run* -> *Advanced* -> "Stop a prompt format the model never answers in". The held-out
run request takes it as `"stop_if_unanswered_after": 50`. When none of the first 50 answers parses with that
scoring mode's own parser, the eval stops there and is stored as a partial result (50 rows answered) with
`metrics.stopped_unanswered = {"after_rows": 50, "rows_requested": N, "format": "<prompt format>" | null, "note": "..."}`,
and the eval job's last progress line says it stopped early. If any of those answers parses, every row runs and the
result is the same as one without the option. Other scoring (free text, classification) ignores it. A stopped base
result is never the baseline: not for the automatic base-vs-fine-tuned check (whether you scored the Baseline run
itself or scored the base model from a fine-tuned run), and not for the base side of the Results summary.

## Eval sets and prompt-format variants (optional) {#eval-sets}

Beyond the four built-in sets, a project can keep **named, versioned eval sets**, for any task type (Q&A,
classification, span tagging, extraction, SQL, tool calling: rows are stored as given, and may carry `row_context`).
Nothing changes when you don't use them: the default eval, the summary, the gates and the automatic base-vs-fine-tuned
check keep using the built-in sets.

**UI.** Results > Verdict > **Test sets** (a collapsed section; also *Add an eval set* in the Score this run form, or
⌘K "Test sets"):

- **New eval set**: a name and a file (JSONL, JSON, CSV or TSV). Rows that can't be used are listed grouped by reason;
  select the ones to drop (per row, per group, or all) and the rest are imported. Rows that are the same as (or nearly
  the same as) a training or validation row are listed too, as *Leaks training data* with the training row they match
  (the data-health leakage check; a tool list or other context block shared by every row is not counted). Drop them,
  or select leak-flagged rows and choose **Keep N selected leak-flagged rows anyway** to score them as seen data (e.g. a
  reference set you know overlaps training): the version records how many and which rows were kept, and every result on
  it says "N rows kept despite a training-data leak flag". Only leak-flagged rows can be kept. Or **copy a
  built-in set**, optionally adding a prompt-format variant in the same step.
- **New version from file**, or **View rows** (a row's own system message or tool list shows as a chip) and delete
  selected rows: each makes a new version; old versions stay.
- **Add a variant**: a name plus *Strip the system message*, *Replace it with this text* or *Add this text where a row
  has none*. The rows are not rewritten; the variant is applied when the eval builds prompts.
- **Lock** stops new versions, row deletes and deletion (variants can still be added). **Delete set** is refused
  while an eval Job uses it. Version numbers are never reused: a set made again under a deleted set's name continues
  at the next version, so its results never pair with the old set's.

Then pick the set in **Score this run** > *What*, and its version and prompt format. The result is labelled
"eval set fresh v1 (native) · 600 rows · content 1a2b3c4d · prompt rendering v2" in the history (set, version, variant,
rows, content hash, prompt-format version) and on Compare cards.

**Pairing.** Compare has an *Evaluated on* picker (shown once some eval-set result exists) that compares each run's
newest eval on exactly that set + version + variant; each set row in the card has *Base vs fine-tuned on this set*.
Results on different sets or versions, on different rows under the same label, or with a variant redefined
under the same name are not comparable, with the reason. **Different variants of the same version** (same set, version
and content hash) can be paired on request: on **Compare** (base vs fine-tuned, with an eval set picked in *Evaluated
on*, one side a baseline run) the **Base model on** picker next to it (default "the same prompt format"; offered when the base model has a
result on another variant of that version; API `base_dataset_name=`), or with two picked results and
`cross_variant=true` (otherwise refused as before, the difference marked `cross_variant_available`), or *Base vs
fine-tuned on this set* with the **Base model on** picker (offered when the base model has a result on another variant of that version). Only the rows
both evals scored are paired, and the result is labelled with both variants and "Both the model and the prompt
differ", since the change is then not the model's alone.

**Verdict and eval sets.** The Verdict, the scorecard and Ship's checks read the built-in test examples, never an
eval set. A run evaluated only on eval sets says "Evaluated on eval sets only" and lists them (with their pass rates)
instead of "Not evaluated yet"; the one-click evaluation still scores the built-in split. For tool calling, the
history's pass rate is the tool-call pass the result shows (catalog validity included).

**Base model on a set.** To score the base model, pick **Base model <id>** (or **Both, base vs fine-tuned**) under
*Which model* in **Score this run** for the fine-tuned run; this is the same request as setting the raw **Model path**
(under *Advanced*) to its base model (e.g. `Qwen/Qwen2.5-1.5B-Instruct`). The result is filed under the project's baseline run for that model
(the same "Baseline · <model>" run the automatic lift check uses), not under the fine-tuned run, and its label says
"answered by the base model <id>" with the generation settings it ran with (max new tokens, temperature, decoding).
The automatic lift check reuses such a result only when those settings match its own. *Base vs fine-tuned on this set* and Compare (baseline run vs the run) then pair the
two on the same set and variant, and the card's row shows both passes. Any other model path stays under the run and
is labelled "answered by model path <path>"; the base vs fine-tuned line never uses such a result as the fine-tuned
side (it takes the newest result the run's own weights answered). An eval refuses a version file that changed after the
version was made.

**API.** `POST /api/projects/{id}/eval-sets` (multipart `name`, `file`, `drop_lines`), `POST …/from-source`
(`{name, source: {kind: "split", split: "test"} | {kind: "eval_set", slug, version}, variant?: {name, system, text}}`),
`GET …/variant-support?experiment_id=` (`{supported, reason}`), `POST …/{slug}/versions`,
`POST …/{slug}/rows/delete`, `POST …/{slug}/variants` (`{name, system: "strip" | "replace" | "add", text}`),
`POST …/{slug}/lock`, `DELETE …/{slug}`. Run with `POST …/evaluation/run-heldout` and
`{"dataset_name": "eval_set:fresh@v1", "prompt_variant": "native"}` (the variant may also ride in the name:
`eval_set:fresh@v1+native`; the version defaults to the current one). Pair with
`GET …/evaluation/compare?a=&b=&dataset_name=eval_set:fresh@v1+native` (or `eval_a` / `eval_b` result ids) and
`GET …/evaluation/sft-lift-summary?dataset_name=eval_set:fresh@v1+native` (add
`&base_dataset_name=eval_set:fresh@v1+instructed` for the base leg on another variant of that version; the response
then carries `cross_variant: {slug, version, variant_a, variant_b, label}`; Compare with `&cross_variant=true` and
`eval_a` / `eval_b` gives `row_evidence.cross_variant` the same).

**By slice.** When the evaluated rows carry their own slice tags (`slice`, `slices` or `tags`, at the top level or
under `metadata`; a string or a short list of strings, and a `tags` string may be comma-separated; a per-token
label list such as `["O", "B-PER"]` is not a slice), or the project has slice
definitions (Failures > Slices), every result gets a closed **By slice (N)** section under its panels: per slice, the
rows, the pass count and rate with a Wilson 95% interval, and (when the opt-in strict argument match is on) the strict
pass the same way. Rows count on the result's own final verdict (catalog validity included), so the slices add up to
the headline. Works for any task type and any set, built-in or eval set; the result's
`metrics.slice_breakdown` holds the same numbers (`slices[]: {id, source, field, label, rows, scored, pass,
pass_rate, pass_ci, strict?: {scored, pass, rate, ci}}`, plus `overall`). Results scored before this existed have no
breakdown; evaluate again to get one.

**Limits.** A variant changes only the system message (a context baked into the prompt text can't be stripped).
Classifier-head, token-classification, seq2seq and multimodal runs don't render a system message, so an eval of such
a run refuses a variant with the reason (the Prompt format list is disabled for that run). Variants live on eval sets
only: built-in sets change on every re-split and hold the project's headline results, so copy one into an eval set
(one step: *Copy into a new eval set* with *and add a prompt-format variant*). Eval sets are never training data: a
split or training run that asks for `eval_set` rows is refused.

## SQL execution match (opt-in) {#sql-execution-match-opt-in}

For any project whose answers are SQL queries, an eval can score each row by **running** the predicted query and the answer-key query and comparing what they return, instead of comparing the query text. It is off by default; until you turn it on, evals score exactly as before.

**Turn it on**: **Results** → **Verdict** → **How it's scored** → *Change how it's scored* → **SQL execution match** (it was on the Train page before; the old link redirects) (or `PUT /api/projects/{id}/sql-execution-config`, see the [API reference](../reference/api/sql-execution-scoring.md)). List one or more SQLite files, relative to the project data directory (`DATA_DIR/projects/{id}/`); a path outside it, including through a symlink, is refused.

| Setting | Default | What it does |
|---|---|---|
| `db_paths` | none | SQLite files to run on. A row passes only when the results match on **every** file. |
| `timeout_ms` | 2000 | A query running longer is stopped and fails. |
| `row_cap` | 10000 | A query returning more rows fails. |
| `float_rel_tol` | 1e-6 | Relative tolerance for comparing numbers. |
| `order` | `auto` | `auto` checks row order only when the answer-key query's outer statement has `ORDER BY`; `always` / `never` force it. |
| `refusal_marker` | `NO_QUERY` | An answer-key row equal to this passes only when the model answers exactly this. |

**How it compares**: columns by position (names are ignored), integers and floats as numbers within the tolerance, NULL equals NULL, text exactly; without row order the rows are compared as a multiset (duplicates count). A ```` ```sql ```` fence and a trailing `;` are stripped from predictions. With row order, rows tied under the gold query's ORDER BY must come back in the same order, so give gold queries a tie-breaker column. Any single value over 1 MB, or a whole result over 64 MB, fails the row instead of being loaded.

**Safety**: every query runs read-only on an immutable connection, one statement only, with an authorizer that allows only reads (no writes, `ATTACH`, `PRAGMA` or transactions) and no extension loading.

**Results**: the eval reports `exec_match_rate` (the headline for lift checks when present) and a **SQL execution match** card with the counts: rows whose answer-key query failed (left out of the rate), blocked queries, time-outs and over-cap results, and refusal rows. Each failing row shows why. A cached base-model result is reused only when it was scored with the same settings and the same database file contents (`sql_execution_fingerprint`). The answer judge does not run on rows scored this way.

## Step 1 — Build the answer key {#step-1--build-the-gold-set}

The **answer key** (API name: *gold set*) is the ground-truth labelled set you trust to grade everything else. Rows go into the **practice answer key** (`gold_dev`, scored while you iterate) or the **final answer key** (`gold_test`, kept for the final grade). Neither is a default training source. Quality > quantity: 50–100 carefully-labelled rows beats 1000 sloppy ones.

### Bring your own answer-key file, or manage the rows

On **Data** -> **Labels**, the answer-key card names the set it is showing (for example "Practice answer key (gold_dev) · dataset "Gold Dev Set" · 12 rows") and lets you:

- **Import a file** (JSONL, JSON array, CSV or TSV) in any task shape: question + answer, text + label, text + entities, tool name + arguments, and so on. Choose *Add to this set* or *Replace this set* (the replaced rows are kept as an earlier version and the new rows are recorded as a version too, so results scored before or after still point at the file they were scored on). CSV or TSV rows with the wrong number of columns are listed as rejected rows you can select and drop.
- **Drop unusable rows.** Rows that are not valid JSON, not an object, or empty are not imported. They are listed grouped by reason with their file line; select the ones to drop (one row, a whole group, or all) and the rest is imported. Nothing is written until every unusable row is dropped.
- **Delete rows.** In *Entries and human review* each row shows its row id (and the id from your file, when it had one); tick rows and press *Delete selected*. The other rows keep their ids.
- **Clear the set.** The rows are kept as an earlier version.

A locked answer key refuses all of these (`409 GOLD_LOCKED`). API: `POST /gold/import-file` (multipart: `file`, `dataset_type`, `mode=append|replace`, optional `field_mapping`, `drop_lines` / `drop_rejected`), `POST /gold/{type}/rows/delete`, `PUT /gold/{type}`, `DELETE /gold/{type}`. A caller `id` in an imported row is kept as `source_row_id`; the row's own `id` stays system-assigned.

### UI

**Data** → **Labels** → Details → *Answer-key workbench* → **Sample N rows**. Pick a strategy:

| Strategy | When |
|---|---|
| `random` | First answer key ever, no priors. |
| `stratified` | You have labels / classes / intents — sample evenly across them. |
| `targeted` | You've seen failure clusters — sample rows that match a pattern. |

For each sampled row, paste the correct answer and approve. The workbench tracks `pending` → `in_review` → `approved` / `rejected`. When all rows are approved, submit the version → it locks (draft → locked).

A locked answer-key version is **immutable**. New rows make a new version.

### Answer-key diagnostics (V4 ML-native viz)

The **Data** → **Labels** step's *Entries and human review* Details section renders a `GoldSetDiagnosticsPanel` above the entry list whenever the answer key has at least a few classification rows. Two complementary views from a single `GET /api/projects/{id}/gold/diagnostics` call:

- **Class-balance bars** — one row per label sorted descending. The bar shows share-of-total; a dashed line at **15%** marks the same imbalance floor the Coach's `class_imbalance` signal fires below, so a bar dropping under the line previews exactly what'll be flagged at training time. Classes below the floor turn red. Header reports total rows, class count, and Shannon entropy.
- **Class-similarity heatmap** — rows × cols = labels. Each cell is the mean pairwise Jaccard between a sample of rows from each class (default 12 per class):
    - **Diagonal cells** measure intra-class redundancy. ~1.0 = rows look the same → low diversity → the model learns nothing. ~0.0 = good variety.
    - **Off-diagonal cells** measure inter-class confusability. ~1.0 = even a perfect classifier can't separate the classes from text alone. ~0.0 = the classes are easy to tell apart.
- **Cells with `n/a`** = the class doesn't have enough rows for similarity scoring; named in a footnote rather than fabricated as 0.

Non-classification answer keys (span-extraction, summarization, qa-sft) render an empty-state hint — class balance is a classification concept. Span-extraction has its own diversity signals via the trainability forecast (`entity_type_coverage_thin`, `negative_examples_missing`).

### CLI

```sh
brewslm eval gold-set sample --project 1 \
  --strategy stratified \
  --count 100 \
  --stratify-by intent

# … label rows in the UI (CLI labeling is painful for free-form data) …

brewslm eval gold-set submit --project 1 --version 1
brewslm eval gold-set list --project 1
```

### API

```sh
# Sample
curl -X POST http://localhost:8000/api/projects/1/gold-sets/sample \
  -H "Content-Type: application/json" \
  -d '{"strategy": "stratified", "count": 100, "stratify_by": "intent"}'

# Submit (lock the draft)
curl -X POST http://localhost:8000/api/projects/1/gold-sets/1/submit
```

## Step 1b — Or: build the answer key with a cloud LLM {#step-1b--or-build-the-gold-set-with-a-cloud-llm}

The **Gold Evaluation Dataset** card on **Data** → **Labels** (the workbench is in its *Answer-key workbench* Details section) carries an
LLM-assisted path that works across all four task types: **qa-sft**,
**classification**, **span-extraction**, **summarization**. Use it when:

- You're bootstrapping — no labelled data yet, but you want eval *now*.
- You need 20–50 quick examples to validate the task-type shape works
  before investing in hand-labelled rows.
- You want hallucination-trap rows alongside the normal mix.

The flow is **preview-then-save**: the LLM emits a batch, you review row-by-row
with per-row Accept checkboxes, only checked rows persist into the JSONL.

### Picking provider + model + cost

A cost-estimate badge resolves on every form change (`≈ $0.0008 estimated`).
Pricing is approximate (±25%) — calibrated against vendor list prices as of
late 2025. Providers supported:

| Provider | Wire mapping | Default model |
|---|---|---|
| OpenAI | `provider=openai` | `gpt-4o-mini` |
| Anthropic | `provider=anthropic` | `claude-haiku-4-5` |
| Deepseek | `provider=openai` + `api_url=<deepseek host>` | `deepseek-chat` |

Stored API keys: when you first paste a key, opt in to **Save this key for
future generations** — the key is encrypted server-side, only a masked hint
(`sk-…xyz`) round-trips to the UI. Switch providers and the panel re-fetches
the per-provider stored key.

### Grounding

When **Ground in this project's source material** is on (default), the
service samples a strict-budget slice of the project's cleaned chunks
into the prompt and asks the LLM to anchor each row to a passage. Caps
keep cost bounded: max 6 chunks / 1500 chars per chunk / 8000 chars total.
The post-call response surfaces an actual `reference_chunk_count` so you
know how many made it.

### Row mix (qa-sft only)

Flip **Customize row mix** on the panel to control the difficulty +
hallucination-trap distribution:

```
5 EASY    direct lookups, single fact, answer clear from one passage
3 MEDIUM  2-3 facts combined, moderate inference
2 HARD    multi-hop reasoning, edge cases, judgment calls
2 TRAPS   answer is "I don't know" — tests refusal vs fabrication
```

The four bucket counts sum to the actual row count (replaces the simple
Count field). The LLM is told the breakdown explicitly + asked to tag
each row with its `difficulty` + `is_hallucination_trap` fields. Tags
round-trip into the JSONL via `/gold/import` so you can filter your
answer key by difficulty later.

### Review & edit prompt before sending (advanced)

Opt in via the **Review & edit prompt before sending** checkbox. Clicking
Generate then fetches `/preview-prompt` and renders two editable textareas
(user prompt + system prompt) inline. Token counts update as you type. Send
fires the real generate call with the edited strings as overrides. When the
user prompt is overridden, the classification vocab filter is suspended on
parse — your edited prompt's label vocabulary wins.

### Per-task-type row shapes

Generated rows + manual-add rows + saved rows all share the task type's
canonical shape on disk:

| Task type | Required fields | Optional metadata |
|---|---|---|
| `qa-sft` | `question`, `answer` | `difficulty`, `is_hallucination_trap`, `rationale`, `source_excerpt` |
| `classification` | `text`, `label` | `rationale`, `source_excerpt` |
| `span-extraction` | `text`, `entities: [{type, start, end, text}]` | `rationale`, `source_excerpt` |
| `summarization` | `document`, `summary` | `rationale`, `source_excerpt` |

The entries list renders each task type with its own row body:

- Classification → `text` + label-as-badge
- Span-extraction → `text` (monospace) + an entity list with `[start:end]` offsets
- Summarization → collapsed `<details>` document + visible summary
- qa-sft → difficulty + trap badges + Q+A

### Manual add — per-task-type inline form

The add-row form (**+ Add Row**) below the entries list switches its fields based
on the project's task type. For classification it shows Text + a Label
combobox (`<datalist>` autocompleted from existing answer-key labels). For
span-extraction the form has a Text textarea + an **Entities JSON** editor
with live offset validation, plus a "Highlight to select" helper:

1. Type the source text + highlight a range.
2. Type the entity type (autocompleted from existing types — soft amber
   border + "New type" hint when you introduce a brand-new one).
3. Click **+ Add highlighted span** (or press Enter in the Type input).
4. The span lands as a chip (`[email "jane@example.com" 8:24 ✕]`) and
   appears in the pretty-printed JSON below. Click ✕ on a chip to remove
   without hand-editing the JSON.

The same soft-amber drift warning fires on the classification **Label** input
when you type a new value not in the existing vocabulary — useful guard
against `positive` / `Positive (with sentiment)` fragmenting eval metrics.

### Filtering + mix summary (qa-sft only)

For qa-sft projects the entries list adds:

- A **mix summary** banner: `12 entries: 5 easy / 3 medium / 2 hard · 2 hallucination traps`.
- A **filter dropdown**: All / Easy only / Medium only / Hard only / Hallucination traps only.

Other task types hide both controls (`difficulty` / `is_hallucination_trap`
metadata is QA-flavored).

### API

```sh
# Generate
curl -X POST http://localhost:8000/api/projects/1/gold/generate-via-llm \
  -H "Content-Type: application/json" \
  -d '{"provider":"openai","model":"gpt-4o-mini","count":10,
       "api_key":"sk-…","ground_in_source":true}'

# Generate with explicit mix
curl -X POST http://localhost:8000/api/projects/1/gold/generate-via-llm \
  -H "Content-Type: application/json" \
  -d '{"provider":"openai","model":"gpt-4o-mini","count":10,
       "distribution":{"easy":5,"medium":3,"hard":2,"hallucination_traps":2}}'

# Preview the prompt (no LLM call, no cost)
curl -X POST http://localhost:8000/api/projects/1/gold/generate-via-llm/preview-prompt \
  -H "Content-Type: application/json" \
  -d '{"count":10,"ground_in_source":true}'

# Manually save one classification row
curl -X POST http://localhost:8000/api/projects/1/gold/add \
  -H "Content-Type: application/json" \
  -d '{"text":"Where is my refund?","label":"billing","dataset_type":"gold_dev"}'
```

## Pass/fail rules scaffold (task-type-aware starter)

If your project doesn't yet have a preferred pass/fail rule set (eval pack), the **Failures** tab surfaces a **Scaffolded pass/fail rule set** panel under the rule set picker in the **Pass/fail rules** card. The panel auto-generates a draft tailored to the project's `selected_recipe.recipe_id`:

| Task type | Metrics | Pass/fail rules (gates) |
|---|---|---|
| `classification` | macro_f1, accuracy | `min_macro_f1` ≥ 0.65, `min_accuracy` ≥ 0.70, `min_per_class_f1` ≥ 0.50, optional `min_safety_pass_rate` ≥ 0.93 |
| `span-extraction` | span_set_f1, span_set_precision, span_set_recall | `min_span_set_f1` ≥ 0.65 + per-side precision/recall thresholds |
| `code-findings` | f1, clean_chunk_fp_rate, malformed_rate, attr_accuracy_mean | `min_f1` ≥ 0.50, `max_clean_chunk_fp_rate` ≤ 0.20, `max_malformed_rate` ≤ 0.05 (see [Code findings](./code-findings.md)) |
| `summarization` | rouge_l, groundedness | `min_rouge_l` ≥ 0.30, `min_groundedness` ≥ 0.82 |
| `qa-sft` | exact_match, f1, llm_judge_pass_rate | `min_exact_match` ≥ 0.45, `min_f1` ≥ 0.60, `min_llm_judge_pass_rate` ≥ 0.75 |
| `generic-sft`, `code-review` | exact_match/f1/llm_judge_pass_rate | Pragmatic defaults tuned per task type |
| `tool-calling` | tool_call_pass_rate | `min_tool_call_pass_rate` ≥ 0.70, optional `min_tool_selection_accuracy` ≥ 0.80. Used as the active rule set while no rule set is chosen (pack source `recipe_scaffold_default`, not saved) |

Each rule's threshold + required flag is editable inline. Click **Use scaffold** to persist — the draft is saved to `project.runtime_config["scaffolded_evaluation_pack"]` and `evaluation_preferred_pack_id` flips to `evalpack.project.scaffolded`, which the eval pack resolver routes through the new `project_scaffold` source.

API:

```sh
# Recipe-derived draft (NOT persisted).
curl http://localhost:8000/api/projects/1/evaluation/pack-scaffold

# Save the edited draft. The scaffolded pack id is forced on save
# regardless of what the client sends.
curl -X POST http://localhost:8000/api/projects/1/evaluation/pack-scaffold \
  -d '{"draft_pack": {...}}'
```

## Catch problems before training: trainability forecast

The answer key is also the input to the **trainability forecast** (**Train** → **More options** → *Plan and gaps*). The forecast runs the same task-type-aware signal sweep on the answer key *before* training so you can patch the data shape upfront instead of waiting for the eval to surface it. Signals overlap with the failure clusters below (per-class starvation, label-vocab drift, span-offset rot, summary/doc mismatch) but trigger at design time, not post-mortem. See [Training → Trainability forecast](training.md#trainability-forecast) for the full signal list.

## Fix-in-answer-key deep links

When you expand a failure-cluster card on the **Failures** tab, a **Fix in answer key** button next to the cluster-augment control deep-links into the answer-key workbench with the LLM-gen panel pre-configured: `distribution.hallucination_traps` defaults to 5 and the focus textarea is prefilled with a one-line summary of the cluster's failure pattern (reason code + classifier explanation). The destination panel shows a dismissible "Generating traps for cluster X" banner so you can verify what was prefilled before clicking Generate. Non-qa-sft recipes still get the focus hint; the trap distribution UI is qa-sft-only.

## Eval comparison + "Fix the gap" rollback

When you've run eval against two experiments in the same project, the **Verdict** tab shows a **Compare to #\<id\>** button that opens **Compare** with the pair (`/project/{id}/results?tab=compare&a=<exp>&b=<exp>`). The side-by-side view on top of that tab renders:

- **Is B really different from A?** An evidence block at the top pairs the two runs' test examples row by row (same question and reference) and reads, for example, "B is within noise of A: 2 better, 7 worse, 69 same of 78 rows; change −6.4 pts (95% CI −14 to +1)". If the 95% range includes zero, the gap could be chance. For correct / incorrect scores (exact match, a pass rate) it also needs the exact McNemar test on the rows that changed to give p below 0.05, shown in the headline as "exact McNemar p = …" (see [Within noise](../reference/glossary.md#within-noise-lift-verdict)). It uses the headline per-row metric (judge score, F1, exact match, a pass rate) and lists the other per-row metrics under it, plus rows only one run evaluated. When the rows can't call it (within noise, or too few rows), a muted line says how big a change they could show, for example "78 paired rows (exact match): gaps under ~11 pts may go unnoticed; ~360 rows to see a 5-pt change." Below it, each side shows what it was scored against: run, eval result id, answer key (split version; "inferred" for evals recorded before the version was stamped) and judge.
- **No verdict when the scoring differs.** If the two evals used a different answer key (test split version or file), a different judge (or plan rubric), or a different scoring mode, the block says which ("different answer key: split v3 vs v5", "different judge: X vs Y") and gives no verdict; the metric deltas below still show. When a difference rests on a version inferred for an older eval, it reads "answer key may differ: split v3 vs v5 (v3 inferred from eval time)" — still no verdict. Different decoding settings add a caveat line but don't block the verdict. **Re-score \<run\> on the current answer key and judge** asks for confirmation (it re-evaluates the run on the GPU), then runs the lift check on the older run (the same Job as **Evaluate this run**); while one is running the button reads "Re-score running", and a second lift check for the same run is refused (`409`). Where that can't run (a base-model baseline, a simulated run, missing weights, or evals on another answer key than the test examples) it says what to do instead. An eval recorded before per-row scores were kept shows "no per-row scores (evaluated before per-row capture)" with the same offer.
- Two side cards, each with its score of record (for example "Token F1: 0.184" or "Plan pass rate: 85.7%"), and a
  winner marker. The winner is decided on the score of record both sides store, and the verdict names it ("on Token
  F1"); when they store none in common it falls back to the stored pass rate.
- A metric-delta table with regressions sorted to the top. Pass / match / valid / accuracy / F1 / `correct` metrics
  (the tool-call rates included) are higher-is-better; loss, NLL, bits per byte, WER / CER, calibration error,
  Brier score, error / mismatch / unparseable / malformed / false-positive rates and latency are lower-is-better
  (`eval_loss` is graded inverted), as is any metric BrewSLM does not recognise; counts and versions (`total`,
  `evaluated_samples`, `prompt_format_version`) read **changed**, never improved or regressed.
- **Base vs fine-tuned.** When one side is a baseline run (the base model), it is always shown on A and the fine-tuned
  run on B, whichever order you picked (a note says so when the sides were swapped). The cards read "A · base model" /
  "B · fine-tuned", the verdict reads "Fine-tuned above / below / same as base", and there is no "B regressed" or
  rerun offer: a fine-tune below its base is a result to act on, not a rollback. The response carries
  `lift: {base_side: "a", swapped, label}`.
- Failure-cluster diff: **New in B (regressions)**, **Resolved in B (fixed)**, and **Shared clusters** with per-cluster delta.
- Config diff with primary fields (`base_model`, `learning_rate`, `num_epochs`, etc.) always visible plus any other changed knobs.

When B regressed, a red **Fix the gap** banner offers a one-click "Rerun experiment #A" button that posts to the existing `rerun-from-manifest` endpoint. The rerun spawns a NEW experiment that replays A's resolved config + dataset snapshot — A and B both stay untouched. If A never produced a manifest (e.g. it failed mid-training), the click surfaces a toast explaining only completed runs can be rolled back to.

## SLM-vs-frontier benchmark report

The **Compare** tab also answers the production buying question — *"is my cheap local model good enough vs. just calling gpt-4o-mini?"* — as an honest report: **"Your model is X% as good as gpt-4o-mini at Y% of the cost and Z× the latency."** with a per-metric table behind it.

- **Quality** is a pure ratio over stored eval results — `slm / frontier` per shared metric — and needs a **frontier baseline run**: the frontier model evaluated on the *same* eval set. Resolve it via `?frontier_run_id=`, the experiment's `config.frontier_baseline_run_id`, or the eval pack. Without one the quality block soft-falls-back to `no_frontier_eval` (the report **never fabricates** a quality number), and the per-metric table marks where the SLM is `behind`, not only where it wins.
- **Cost + latency** are labeled by provenance. Frontier figures come from a small **published-reference table** (gpt-4o-mini / gpt-4o / claude-3.5-haiku public pricing + typical latency, `as_of`-stamped). SLM figures are `estimated` from the project's latest model-benchmark sweep (throughput → $/1M tokens at the GPU hourly rate; latency from the same sweep). No sweep yet → the SLM side is `unavailable` with a CTA, never guessed.
- Pick the comparison target with `?frontier_model_id=` (default `gpt-4o-mini`). API: `GET .../evaluation/frontier-comparison/{experiment_id}`.

> To populate the quality number, evaluate a frontier model on your answer key and point the report at that run (a one-click frontier-eval runner is planned follow-up work).

## Suggested answer-key rows: drift-triggered hallucination-trap refresh (admin opt-in)

Projects can opt into automatic hallucination-trap refresh from the **Suggested answer-key rows** panel on the **Failures** tab of Results (API name: *drift traps*). When auto-refresh is off, the panel shows an opt-in banner with a one-click "Enable auto-refresh" button; when it's on, a status chip surfaces the per-refresh trap count and a "Disable" link. Either way, the panel's "Generate now" button always works — it hits the manual `POST /drift/refresh-traps` endpoint and reloads the queue.

Each pending row carries the cluster pattern (`reason_code`) that motivated it plus a task-type-shaped preview of the trap. Per-row Accept and Reject buttons triage in place: accepting appends the row to the final answer key (`gold_test.jsonl`); rejecting marks the row in the audit trail. Switch the status filter to **Accepted**, **Rejected**, or **All (audit)** to see triaged rows after the fact.

Settings persist under `runtime_config.drift_refresh_traps` (enabled + count, count clamped to [1, 20]). When opted-in, every per-deployment drift check fires the trap-refresh runner alongside its normal eval, populating the queue with fresh traps targeting the last 7 days of failure-cluster patterns.

Manual trigger:

```sh
# Generate N traps targeting recent cluster patterns. ?simulate=true
# bypasses the LLM for dev where no API key is wired.
curl -X POST "http://localhost:8000/api/projects/1/drift/refresh-traps?count=5&simulate=true"

# Triage queue — newest-first list of pending rows.
curl "http://localhost:8000/api/projects/1/drift/review-queue"

# Accept (→ appends to gold_test.jsonl) or reject one row.
curl -X POST "http://localhost:8000/api/projects/1/drift/review-queue/42/triage" \
  -d '{"accept": true, "note": "good trap"}'
```

Each queue row carries the cluster pattern (`reason_code`, `signature`) that motivated the trap so the reviewer sees *why* it was generated. Accepted rows are appended to the project's `gold_test.jsonl` and the dataset's `record_count` is bumped; rejected rows stay in the queue with the user's reason for audit. Re-triaging a row returns `409 queue_row_already_triaged` — once triaged, always triaged.

The runner falls back to deterministic placeholder traps when no LLM API key is stored on the project, so a weekly drift-check tick still populates the queue if the user opted in without wiring credentials.

## Remediation outcome tracking (admin)

Every click on a suggested-action button — from the trainability forecast panel and from the failure-cluster cards — fires a fire-and-forget `POST /api/projects/{id}/remediation/events` with `{kind, params, outcome}`. When the next eval result lands for the project, `evaluate_experiment_auto_gates` stamps every pending event in the window with `evaluation_lift_pct = (current_pass_rate - previous_pass_rate) × 100`. `GET /api/admin/remediation/outcomes?kind=<action_kind>` aggregates by kind with median + mean lift, positive-lift count, and a positive-lift rate so admins can spot suggestion sources that get clicked but don't correlate with improvements. No UI in v1 — admin reads the JSON.

## Step 2 — Pick pass/fail rules

A project's **pass/fail rule set** (API name: *eval pack*) bundles task-aware metric schemas + gate policies — the individual **pass/fail rules**. Built-in packs cover the common cases; you can scaffold custom packs via [Extensions → Scaffold](../extensions/scaffold.md).

| Pack id | Use it for |
|---|---|
| `evalpack.general.default` | Sanity-check defaults for any task. |
| `evalpack.qa.strict` | Q&A with strict exact-match + hallucination filter. |
| `evalpack.classification` | Macro-F1 + class-imbalance gates. |
| `evalpack.summarization` | ROUGE-L + length sanity. |
| `evalpack.preference` | DPO/ORPO chosen-vs-rejected pass rate. |

Each pack's task spec defines:

- `required_metric_ids` — metrics that must be present.
- `gates` — per-gate threshold + `required` flag. Failing a `required` gate fails the whole eval.
- `metric_schema` — descriptions + expected ranges for each metric.

## Automatic "did fine-tuning help?" check

After every **real** training run completes, BrewSLM queues a `post_training_lift_eval` job; watch it in the notification bell. The job does three things:

1. **Evaluates the base model.** It runs the un-fine-tuned base model on the test examples (the `test` split) (up to 100 rows by default, greedy decoding; set `runtime_config.auto_lift_max_samples` on the project to another number, or to `"all"` for the whole test split, as a manual eval over the full split does; the server default is `AUTO_LIFT_EVAL_MAX_SAMPLES`, at least one row). A capped check says so: the bell line adds "400 of 1,132 test rows" and the result's `details.dataset` carries `rows_available` and `max_samples`. The result is cached per base model, and it's reused until `prepared/test.jsonl` changes or the row cap changes (a base result scored on 100 rows is never paired with a fine-tuned eval over the whole split).
2. **Evaluates your run.** It runs the fine-tuned checkpoint on the same split with the same settings.
3. **Reports the lift.** It reports the headline metric, for example `exact_match: 0.10 → 0.80 (better than base)`. The Verdict card shows base vs fine-tuned per set, and the **Base vs fine-tuned** panel (Verdict > Details) shows the full comparison for the selected run. It always compares against the baseline for **that run's base model**, never another model's. The Results page's summary card also says how solid that lift is: how many test examples fine-tuning helped, hurt, or left unchanged compared with the base model, and the 95% range for the average per-row change (clipped to what a change can be: never past +1 or −1 on a 0–1 score). If the run has no result on the test examples yet, the line reads its validation result and says so ("the validation examples (not the test split)"). For correct / incorrect scores (exact match, accuracy, pass rates) a gain or drop also needs the exact McNemar test on the rows that changed to give p below 0.05: 4 rows better and 0 worse on 50 rows has a range above zero but p = 0.125, so it reads **within noise**, and the note says why ("only 4 rows changed … exact McNemar p = 0.125"); the smallest change that counts is 6 rows better and 0 worse (p = 0.031); when changed rows split both ways it takes more (8 better / 1 worse gives p = 0.039). Continuous scores (F1, the judge score with partial credit) keep the range-only rule. The p-value is in the evidence payload as `mcnemar_p`. If the range includes zero (or McNemar holds it back), the card's title becomes "Ahead of the base model — but within noise" instead of "Better than the base model"; with fewer than 5 paired rows it adds "too few rows to be sure". A gain beyond row-to-row noise still carries a reminder that it is one training run. When the lift is within noise (or there are too few rows), the same sentence adds how big a change these paired base-vs-fine-tuned rows could show (95% confidence, 80% power), for example "78 paired rows (exact match): gaps under ~14 pts may go unnoticed; ~570 rows to see a 5-pt change." A gain or drop beyond noise gets no such line. With no paired evidence (no base-model eval with per-row scores), one muted line gives a conservative bound for comparing two runs on these test examples, for example "Comparing two runs on these 78 test rows (exact match): gaps under ~21 pts may go unnoticed (conservative — same-row comparisons usually do better); ~1,350 rows to see a 5-pt change." It works for any per-row score: pass/fail and exact match use the pass rate, F1 and the judge score use the spread of the row scores. This needs per-row scores from both evals, which are kept from now on (headline metrics `f1`, `exact_match`, `accuracy`); a base-model result recorded before that is re-evaluated once, and older run results show no note until they are re-evaluated. The bell's result line and the Coach's Export suggestion follow the same verdict: a change within noise reads `f1: 0.106 → 0.136 (within noise · 14 rows better, 6 worse)` in the bell instead of "better than base", and on **Ship** → **Export** the Coach says the model "isn't clearly different from its base model" rather than calling it a win or a downgrade. On the **Verdict** tab, each metric row in the **Base vs fine-tuned** panel carries the same check ("within noise · 14 rows better, 6 worse"), and a difference the rows can't back up is not coloured green or red. The Auto-RAG comparison's bell line qualifies its lift the same way, and the retrieval sweep's per-arm line shows the McNemar p ("within noise · 5 better, 0 worse (McNemar p = 0.063: too few changed rows to count)"). Results stored before the McNemar check (older bell lines, passages checks, sweep arms) keep their old better / worse and say "recorded before the McNemar check"; re-run the check to apply it.

**Long answers: "is the answer right?", not word overlap.** Exact match and token F1 suit labels and short spans. On paragraph-length answers (statutes, policies, manuals) they measure wording: a correct paraphrase scores low and a fluent wrong answer that reuses the question's words scores high. For generative tasks (Q&A, RAG Q&A, instruction, summarization) whose answer-key answers are at least 8 words long (median), the held-out eval also asks a **judge model** to grade every answer against the answer key — *correct* (1), *partial* (0.5: some key facts, or an unsupported claim) or *wrong* (0: contradicts, answers something else, empty) — on the facts, not the style. The mean is the `judge_correct` metric, shown as **judge: answer correct** and used as the headline whenever both the base and the fine-tuned eval have it; the summary card adds "Judged by ollama:gemma4:12b: 6 correct, 5 partial, 8 wrong of 19 answers" and each listed failure carries the judge's verdict and one-line reason. The row evidence (helped / hurt, within noise) pairs the judge scores the same way it pairs F1. F1 is still computed and listed below.

The judge is best-effort: with no judge reachable the metric is simply absent and F1 stays the headline. It is picked per project — `EVAL_JUDGE_BACKEND` (`none` turns it off; `ollama:gemma4:12b` pins a local model; `anthropic` / `openai` / `deepseek` use the same API key as the probe judge), else the project's `runtime_config.eval_judge` (`{"enabled": false}` or `{"backend": "..."}`), else the first reachable local model (Ollama), else a configured cloud key — a local model is never passed over for a paid one. One call per row per eval; verdicts are cached per project (`eval_judge_cache.json`), so re-evaluating the same checkpoint and every reuse of the base-model result cost nothing. Both evals of one lift check use the same judge: a cached base-model result judged by a different model (or recorded before the judge existed) is re-evaluated once. **Re-run lift check** on the summary card (also `POST /projects/{id}/evaluation/summary/lift-check`) re-scores base + run on the current test examples, which is how an older run picks up a judge configured later; it runs even when the automatic check is turned off for the project. Remember what a judge is: another model's opinion — a strong local model (12B+) or a cloud model; the judge's name is stamped on every result so two numbers judged by different models are never compared silently.

**Across seeds.** The row-level check covers which test examples were sampled; it cannot see that the same recipe trained with a different random seed gives a different model. **Check across 3 seeds** on the summary card re-trains the run's exact config as one seed group (3 runs), and when the group finishes the automatic lift check scores every seed against the base model. The card then reads `f1: 0.074 (base) → 0.194 ± 0.005 (fine-tuned, mean of 3 seeds)` with a line such as "Holds across seeds: F1 0.189, 0.197, 0.196 — every seed beat the base model", or "Seeds disagree" when the seeds land on both sides of the base model (the title then says "but the seeds disagree" instead of "Better than the base model"). The per-seed runs are listed; the five failures and the row counts come from the median seed, named on the card. The Coach's Export suggestion and the bell line follow the seed verdict. You can also set *Seeds* in the training config to launch a seed group directly. To ship one of the seeds, use the **Ship one seed** table on the same card: it picks by the validation metric, never the test score (see [Export + deployment](./export-and-deployment.md#shipping-one-seed-of-a-multi-seed-run)).

The job is skipped, with the reason recorded on the training job, for:

- simulated runs;
- seed-group children (the leader covers the group);
- runs without saved weights;
- projects whose automatic check is switched off.

Switch it per project on **Results** → **Verdict** → **How it's scored** → *Change how it's scored* → *Automatic base-vs-fine-tuned check* (it was under Train › More options before) ("Run the base-vs-fine-tuned check automatically when training finishes"; on by default). The same switch is `GET` / `PUT /api/projects/{id}/settings/auto-lift-eval` with `{"enabled": true | false | null}` (`null` goes back to the default, which is on), stored as `runtime_config.auto_lift_eval`. The server-wide `AUTO_LIFT_EVAL_ENABLED=false` wins over every project: when it is off the checkbox is disabled and the response says `global_enabled: false`, `effective: false`. A check you start by hand from the Results page ignores both switches. The setting is read when a run finishes, so it applies without a restart.

**Cancelling an eval.** Cancelling a running evaluation job in the notification bell (a held-out eval, or either half of the lift check) stops generation at the next test example and frees the GPU; nothing is saved for that eval, not even the rows it had already scored.

For a run it skips, the **Verdict** tab's "Not evaluated yet" card says why instead of "watch the bell". A simulated run (`TRAINING_BACKEND=simulate`) trains no weights, so the card says it is not evaluated and that a real run is needed for a verdict, and it offers no **Evaluate this run** button. For the other skips it explains the reason and keeps the button.

API: `GET /api/projects/{id}/evaluation/sft-lift-summary?experiment_id=<run>` pins the comparison to one run. Leave out `experiment_id` to get the latest run.

## Step 3 — Run evaluation

### UI

**Results** → **Verdict**. Pick the trained run in the **Run** picker and click **+ Score this run**. The short form asks
three things, then **Run**:

- **What**: the test examples, validation, an answer key, or a named eval set (with its version and prompt format).
  *Add an eval set* opens **Test sets**. When the project has exactly one eval set and no prepared test split, the
  form starts on that set and says why; it never starts on an eval set when a test split exists.
- **Which model**: *Fine-tuned run #N*, *Base model <id>* (the run's base model; its result is filed under the base
  model's baseline run), or *Both, base vs fine-tuned* (two evals, queued together and run one after the other: the
  fine-tuned run, then the base model; the Verdict card then shows base vs fine-tuned for that set). Evals you queue
  from **Score this run** for one run never run at the same time: a second one waits, shown as *waiting* on the bell
  ("Waiting for eval job #N…"), and its start time begins when it actually starts. Cancelling a waiting eval never
  lets the one behind it start early. Only the same model, set and prompt format queued twice is refused. Not in that
  queue: the automatic lift check after training and LLM-judge evals, which can still run alongside a queued eval;
  the queue is also per server process.
  The first time you score a set (no choice remembered for the project), *Which model* starts on *Both* when the
  run has a base model and no base-model score exists yet on that set and prompt format; the form says so ("Both is
  the default for a first eval: no base-model score on this set yet, so this runs two evals, one after the other").
  Otherwise it starts on *Fine-tuned*. A choice you pick is remembered and wins over this default.
- **Prompt format** (an eval set with variants): one variant, the rows as written, or **Every prompt format**: one
  Run queues one eval per prompt format (per model with *Both*). With *Both* and one prompt format, **Base model on**
  can put the base leg on another prompt format: a labelled cross-prompt pair (for example fine-tuned on `native`,
  base on `instructed`) in one Run.
- **Rows**: *All N* or *First [n]*. A set of up to 2,000 rows starts on *All N*; the line under it names the set, its
  row count and where the choice came from, and says "partial: n of N rows" when you score fewer.

**Like for like with the base model.** When you score *Fine-tuned* on a set that already has a base-model result (the
one the Verdict card's base vs fine-tuned line uses, e.g. from the automatic lift check), the form sets rows and max
new tokens to that result's ("Matching the base result #N (run #B): 100 rows, 256 max new tokens"), so the two sides
are scored the same way. If you change them, a warning says what the base was scored with: pick *Both* (both sides
with your settings) or **Match the base**. *Run* waits for this check. When a base vs fine-tuned line on the Verdict
card pairs two results with different rows or max new tokens, it says "Not like for like" and names both.

If a later eval of one Run fails to queue after an earlier one was queued, the form names what was queued and offers
**Retry base only** (or **Retry the rest**).

When a scoring mode decides the score (tool call, JSON fields, spans, findings, remediation, structured plan,
multiple options), the form says **Scored as: <mode>** instead of naming a metric, read from the run's newest result
that recorded one.

Everything else is under **Advanced** (collapsed; ⌘K "Score this run: advanced options"): metric, max new tokens,
temperature, a raw model path (any model; overrides *Which model*), judging every assistant turn, checked decoding,
null counts as absent, and the LLM judge provider with its local serve runtime (auto-start host and port). The
"Also sent" line shows the metric, max new tokens and temperature the run will use. Max new tokens starts at a value
suggested from the set's longest answer (about one token per 3 characters, plus half again, at least 128 so a
preamble or a thinking block is not cut off; sets of up to 2,000 rows; a tool-call row's answer is its expected call
built from `tool_name` + `tool_args`). When the rows have no answer field the form can size from and a scoring mode
decides the score, it starts at 256 and says "could not size … check max new tokens". The form remembers your last choices per
project (in the browser), including the set, the prompt format, *Base model on* and *Which model* (also after a Run
that queued only part of its evals; *Which model* is remembered only as *Fine-tuned* or *Both*, since scoring the
base model alone is usually a one-off): a max new tokens you set is remembered for that set only (*use suggestion* goes
back), and
an LLM judge (metric, provider, model) is never remembered, since a judge can cost money; when you pick one, the
"Also sent" line names its provider and model. These are form prefills
only: the API defaults (`max_samples` 100, `max_new_tokens` 128, temperature 0) are unchanged, and the request is
the same as before for the same values. The pass/fail rule set (eval pack) is picked under Failures > Advanced.
The tabs fill with:

- **Pass/fail rule row per metric** — pass / fail + score.
- **Classification breakdown** — for classification eval results, a per-class P/R/F1 bar chart (sorted by F1 ascending — the worst class lands at the top, the row the user actually needs to look at) plus a confusion-matrix heatmap (gold rows × predicted columns, diagonal green, off-diagonal red, intensity scaled by row share). An `unparsed` column appears whenever the model emitted a label outside the candidate set — distinct visual treatment so "wrong known class" and "emitted gibberish" don't read the same. See `ClassificationChartsPanel`.
- **Failure cluster card** on the **Failures** tab — folds errors by `(reason_code, signature)`.
- **Remediation suggestions card** (also on **Failures**) — per cluster, what to try next.

### CLI

```sh
brewslm eval run --project 1 \
  --experiment 42 \
  --pack evalpack.qa.strict

# Get the failure clusters
brewslm eval clusters --project 1

# Get remediation suggestions
brewslm eval remediate --project 1 --eval-result 17
```

### API

```sh
curl -X POST http://localhost:8000/api/projects/1/eval/run \
  -H "Content-Type: application/json" \
  -d '{"experiment_id": 42, "pack_id": "evalpack.qa.strict"}'

curl "http://localhost:8000/api/projects/1/eval/17/clusters"
curl "http://localhost:8000/api/projects/1/eval/17/remediation"
```

## Step 4 — Inspect failure clusters

The eval-stage failure clusters (P12) live separately from the cross-stage [failure clusters](../observability/failure-clusters.md) in **Ship** → **Monitor**. They're scoped to a single eval result and group prediction failures by signature.

The clusters use the same failing rows the Verdict counts: every row of the eval's predictions file that failed (for a judged result, the rows the judge called wrong; unjudged rows are not failures), with the full text and the judge's reason. The heading says how many were clustered, from which result and how it was scored, for example "Clustered 21 of 21 failing rows (result #412, scored as free text vs answer key, graded by a judge model)". A result recorded before the predictions file existed clusters its stored sample of failing rows and says so. The panel opens on the result the Verdict shows.

### Common cluster patterns

| Cluster | Means | Common fix |
|---|---|---|
| Coverage gap | Same wrong answer across rows with a missing concept. | Add more training data covering that concept; or augment via synthetic. |
| Formatting mismatch | Right answer, wrong format (JSON vs text, extra whitespace). | Stricter adapter; add system prompt instruction. |
| Reasoning failure | Multi-step answers go wrong mid-way. | Either move to a larger base model or add chain-of-thought style examples. |
| Safety / policy violation | Output crosses a guardrail. | Tighten the domain pack's safety hook + retrain with refusal examples. |
| Off-by-one (classification) | Confusing two adjacent labels. | More examples of the boundary case. |

Click any cluster → **Exemplars** → see the actual model output vs the answer key. The drilldown also links to the originating RunEvent + the dataset row id.

## Step 5 — Apply remediation

The remediation card surfaces suggestions per cluster. Each is one of:

- **Data op** — "Add 20 rows like X" / "Filter rows where Y" / "Augment via synthetic".
- **Training op** — "Add 1 epoch" / "Reduce LR" / "Switch recipe to safe-balanced-sft" / "Try a larger model".
- **Config op** — "Tighten adapter output_contract" / "Enable safety hook X".

Pick the top 1–2 suggestions. Apply (the card has an **Apply** button for low-risk ones) or do them manually. Then:

```sh
brewslm train rerun --experiment 42        # if no manifest change
brewslm train clone --experiment 42 \      # if config changed
  --config-overrides '{"num_epochs": 4}'
brewslm eval run --project 1 --experiment <new> --pack evalpack.qa.strict
```

The fast loop should be **2–3 hours** per iteration once you've gotten the rhythm down. If it takes longer, the fix list is probably too big — narrow it.

## Compare experiments

When you have two candidate runs, the comparison view is the right surface.

### UI

**Results** → **Compare** → pick run A + B (or click **Compare to #N** on **Verdict**). The tab renders metric deltas, gate pass / fail per pack, side-by-side failure clusters, and a recommendation ("A wins" / "B wins" / "too close").

### CLI

```sh
brewslm eval compare --project 1 --experiment-a 42 --experiment-b 43
```

### API

```sh
curl "http://localhost:8000/api/projects/1/eval/compare?a=42&b=43"
```

## Pass/fail rules mindset

Your pass/fail rules (the eval pack's gate policy) are your **safety rail**, not bureaucracy. A good policy answers:

- **Must pass** — `required` rules that block promote on fail.
- **Can degrade slightly** — `optional` rules with a tolerance.
- **Always unacceptable** — safety / hallucination thresholds with no tolerance.

Pass/fail rules feed directly into the [Deployability score](../deployment/rollback-and-score.md) and the deployment promote check. Don't loosen rules just to pass — that's how regressions ship.

## Reason codes you might hit

| Code | Means |
|---|---|
| `eval_runtime_error` | Generic failure inside the eval runner. Check the timeline. |
| `eval_dataset_missing` | Eval pack referenced a dataset (e.g., the answer key) that no longer exists. |
| `eval_judge_unavailable` | LLM judge call failed (provider down, quota, config). The eval will fall back to non-judge metrics; see decision log. |

## Next

- [Failure clusters (cross-stage)](../observability/failure-clusters.md) — the project-wide view.
- [Training](training.md) — when you need to rerun after a fix.
- [Export + deployment](export-and-deployment.md) — once eval is green.
