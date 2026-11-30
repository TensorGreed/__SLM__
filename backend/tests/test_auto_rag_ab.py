"""Tests for the Phase 9c A/B harness (pure-function pieces).

End-to-end training + eval isn't unit-tested here — that's what the
live run produces. These tests exercise the harness's correctness-
critical pure pieces:

  * qa-sft flatten reads ``input.question`` + ``expected.answer`` from
    the template's nested shape.
  * 70/15/15 split matches ``demo_project_service`` (consistent with
    what a real demo project would train + eval on).
  * llama3 prompt format matches train.py's ``_qa_to_chat_text`` —
    inference uses the same chat template training used.
  * RAG-prompt builder prepends a system message preamble before
    the user turn (mirrors the playground's insert-after-system
    behavior).
  * Generated-answer cleaner strips the prompt prefix + the trailing
    ``<|eot_id|>`` so token-level F1 scores the answer only.
  * Gate criterion enforces both the lift threshold AND the non-
    overlapping bands check on the one QA-SFT template.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("AUTH_ENABLED", "false")
os.environ.setdefault("DB_REQUIRE_ALEMBIC_HEAD", "false")
os.environ.setdefault("ALLOW_SQLITE_AUTOCREATE", "true")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.auto_rag_ab import (  # noqa: E402
    GATE_MIN_LIFT_PCT,
    QA_SFT_TEMPLATES,
    RunResult,
    TemplateSummary,
    _build_inference_prompt,
    _build_rag_preamble,
    _clean_generated_answer,
    _flatten_qa_row,
    _format_llama3_inference_prompt,
    _format_llama3_rag_prompt,
    _generation_cap,
    _stop_token_ids,
    _split_70_15_15,
    aggregate_results,
    apply_gate,
    format_markdown_block,
    prepare_template_splits,
)


# ─────────────────────────────────────────────────────────────────────
# Flatten + split (lightly different from curriculum_ab's variants)
# ─────────────────────────────────────────────────────────────────────


class FlattenAndSplitTests(unittest.TestCase):
    def test_flatten_qa_row_from_template_shape(self):
        row = {
            "key": "g001",
            "input": {"question": "Can I roll over PTO?"},
            "expected": {"answer": "Up to 5 days."},
            "rationale": "ignored",
        }
        flat = _flatten_qa_row(row)
        self.assertEqual(flat, {"question": "Can I roll over PTO?", "answer": "Up to 5 days."})

    def test_flatten_drops_rows_missing_question_or_answer(self):
        # Missing answer.
        self.assertIsNone(_flatten_qa_row(
            {"input": {"question": "Q?"}, "expected": {}}
        ))
        # Missing question.
        self.assertIsNone(_flatten_qa_row(
            {"input": {}, "expected": {"answer": "A."}}
        ))
        # Wrong shape entirely.
        self.assertIsNone(_flatten_qa_row(
            {"question": "flat shape (the flatten expects nested)", "answer": "x"}
        ))

    def test_split_70_15_15_on_200_rows(self):
        rows = [{"i": i} for i in range(200)]
        train, val, test = _split_70_15_15(rows)
        # 200/7 = 28; matches demo_project_service._split_rows.
        self.assertEqual(len(train), 144)
        self.assertEqual(len(val), 28)
        self.assertEqual(len(test), 28)
        # Deterministic + non-overlapping (no shuffle).
        self.assertEqual(train[0]["i"], 0)
        self.assertEqual(val[0]["i"], 144)
        self.assertEqual(test[0]["i"], 172)


# ─────────────────────────────────────────────────────────────────────
# Live template prep — catches drift if the QA template ever changes
# shape away from what the harness's flatten() expects.
# ─────────────────────────────────────────────────────────────────────


class LiveTemplatePrepTests(unittest.TestCase):
    def test_policy_qa_style_flattens_at_least_95pct(self):
        for slug in QA_SFT_TEMPLATES:
            with self.subTest(template=slug), TemporaryDirectory() as td:
                counts = prepare_template_splits(slug, Path(td))
                # 200 gold rows; ≥ 95% must survive the flatten.
                self.assertGreaterEqual(
                    counts["train"], 130,
                    f"{slug}: train rows dropped low ({counts['train']}/200)",
                )
                self.assertGreater(counts["val"], 0)
                self.assertGreater(counts["test"], 0)
                train_path = Path(td) / "train.jsonl"
                with train_path.open() as f:
                    row = json.loads(f.readline())
                self.assertIn("question", row)
                self.assertIn("answer", row)


# ─────────────────────────────────────────────────────────────────────
# Prompt builders — without-RAG and with-RAG must produce the same
# user turn shape so the A/B compares like with like, modulo the
# prepended preamble.
# ─────────────────────────────────────────────────────────────────────


class PromptBuilderTests(unittest.TestCase):
    def test_inference_prompt_uses_llama3_headers_and_ends_with_assistant_marker(self):
        prompt = _format_llama3_inference_prompt("What's the policy?")
        # User turn opens with the user header.
        self.assertIn("<|start_header_id|>user<|end_header_id|>", prompt)
        # User turn ends with eot, then the assistant header opens.
        self.assertIn("<|eot_id|><|start_header_id|>assistant<|end_header_id|>", prompt)
        # Ends in the assistant header's body (model fills in here).
        self.assertTrue(prompt.endswith("\n\n"))

    def test_rag_prompt_inserts_system_preamble_before_user_turn(self):
        retrieved = [
            {"question": "How many PTO?", "answer": "Up to 5."},
            {"question": "Can I email PII?", "answer": "No."},
        ]
        prompt = _format_llama3_rag_prompt("What about today?", retrieved)
        # System block opens FIRST (before the user block).
        sys_pos = prompt.find("<|start_header_id|>system<|end_header_id|>")
        usr_pos = prompt.find("<|start_header_id|>user<|end_header_id|>")
        self.assertGreaterEqual(sys_pos, 0)
        self.assertGreater(usr_pos, sys_pos)
        # Both retrieved Q&As surface in the preamble body.
        self.assertIn("How many PTO?", prompt)
        self.assertIn("Up to 5.", prompt)
        self.assertIn("Can I email PII?", prompt)
        # The user's actual question is still in the user turn.
        self.assertIn("What about today?", prompt)

    def test_rag_preamble_numbers_pairs_for_citation(self):
        retrieved = [
            {"question": "Q1", "answer": "A1"},
            {"question": "Q2", "answer": "A2"},
            {"question": "Q3", "answer": "A3"},
        ]
        preamble = _build_rag_preamble(retrieved)
        # Pair numbering [1] [2] [3] — the prompt asks the model
        # to cite by number, so the format must be consistent.
        self.assertIn("[1]", preamble)
        self.assertIn("[2]", preamble)
        self.assertIn("[3]", preamble)
        self.assertIn("Reference Q&A pairs", preamble)


class _ChatMLTokenizer:
    """A tokenizer with a ChatML chat template (SmolLM2 / Qwen shape)."""

    chat_template = "chatml"
    eos_token_id = 2
    unk_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return body + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 2}.get(token, self.unk_token_id)


class _NoTemplateTokenizer:
    chat_template = None
    eos_token_id = 7
    unk_token_id = None

    def convert_tokens_to_ids(self, token):
        return {"<|eot_id|>": 9}.get(token)


class ChatTemplatePromptTests(unittest.TestCase):
    """The harness must prompt a model in ITS chat format — it used to send
    Llama-3 headers to every model, so ChatML models scored ~0 in both arms."""

    def test_uses_the_tokenizers_chat_template(self):
        prompt, used = _build_inference_prompt(_ChatMLTokenizer(), " What's the policy? ")
        self.assertTrue(used)
        self.assertEqual(prompt, "<|im_start|>user\nWhat's the policy?<|im_end|>\n<|im_start|>assistant\n")
        self.assertNotIn("<|start_header_id|>", prompt)

    def test_rag_arm_puts_the_preamble_in_a_system_turn(self):
        prompt, used = _build_inference_prompt(
            _ChatMLTokenizer(), "What about today?", [{"question": "How many PTO?", "answer": "Up to 5."}]
        )
        self.assertTrue(used)
        self.assertLess(prompt.find("<|im_start|>system"), prompt.find("<|im_start|>user"))
        self.assertIn("[1] Q: How many PTO?", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        # An empty retrieval still keeps the with-RAG arm's system turn.
        empty, _ = _build_inference_prompt(_ChatMLTokenizer(), "Q?", [])
        self.assertIn("<|im_start|>system", empty)

    def test_falls_back_to_llama3_headers_without_a_template(self):
        prompt, used = _build_inference_prompt(_NoTemplateTokenizer(), "Q?")
        self.assertFalse(used)
        self.assertEqual(prompt, _format_llama3_inference_prompt("Q?"))
        rag, used = _build_inference_prompt(_NoTemplateTokenizer(), "Q?", [{"question": "a", "answer": "b"}])
        self.assertFalse(used)
        self.assertIn("<|start_header_id|>system<|end_header_id|>", rag)

    def test_stop_tokens_are_the_ones_the_tokenizer_has(self):
        # ChatML: <|im_end|> is the EOS (deduped); no <|eot_id|> (maps to unk).
        self.assertEqual(_stop_token_ids(_ChatMLTokenizer()), [2])
        self.assertEqual(_stop_token_ids(_NoTemplateTokenizer()), [7, 9])


class _WordTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


class GenerationCapTests(unittest.TestCase):
    """The budget is sized to the project's answers: a flat 200 tokens let a
    model that never stops bury a correct first sentence under filler."""

    def test_cap_is_headroom_over_the_longest_training_answer(self):
        rows = [{"answer": "one two three"}, {"answer": " ".join(["w"] * 40)}, {"question": "no answer"}]
        self.assertEqual(_generation_cap(_WordTokenizer(), rows), 60)

    def test_cap_is_bounded(self):
        from scripts.auto_rag_ab import GENERATION_MAX_NEW_TOKENS, GENERATION_MIN_NEW_TOKENS

        self.assertEqual(_generation_cap(_WordTokenizer(), [{"answer": "Yes."}]), GENERATION_MIN_NEW_TOKENS)
        long_rows = [{"answer": " ".join(["w"] * 500)}]
        self.assertEqual(_generation_cap(_WordTokenizer(), long_rows), GENERATION_MAX_NEW_TOKENS)
        # No usable answers → the upper bound, not zero.
        self.assertEqual(_generation_cap(_WordTokenizer(), []), GENERATION_MAX_NEW_TOKENS)


class BaseOnlyFlagTests(unittest.TestCase):
    def test_base_only_is_opt_in(self):
        from scripts.auto_rag_ab import _parse_args

        self.assertFalse(_parse_args(["--project", "3"]).base_only)
        self.assertTrue(_parse_args(["--project", "3", "--base-only"]).base_only)


class GeneratedAnswerCleanerTests(unittest.TestCase):
    def test_strips_prompt_prefix_and_eot_tail(self):
        decoded = (
            "<|start_header_id|>user<|end_header_id|>\n\n"
            "What's the policy?<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            "Up to five PTO days carry over.<|eot_id|>"
        )
        self.assertEqual(_clean_generated_answer(decoded), "Up to five PTO days carry over.")

    def test_handles_missing_eot_tail(self):
        # When generate hits max_new_tokens before emitting eot, the
        # cleaner still returns whatever the assistant emitted.
        decoded = (
            "<|start_header_id|>user<|end_header_id|>\n\nQ?<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            "Partial answer with no eot"
        )
        self.assertEqual(_clean_generated_answer(decoded), "Partial answer with no eot")

    def test_only_returns_the_final_assistant_turn_in_multi_turn_decode(self):
        """If the model echoed the prompt + a stray prior assistant
        turn, the cleaner pulls the LAST assistant header's body."""
        decoded = (
            "<|start_header_id|>system<|end_header_id|>\n\nReference Q&A pairs ...<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\nQ?<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            "The real answer<|eot_id|>"
        )
        self.assertEqual(_clean_generated_answer(decoded), "The real answer")


# ─────────────────────────────────────────────────────────────────────
# Gate + aggregation
# ─────────────────────────────────────────────────────────────────────


class GateAndAggregationTests(unittest.TestCase):
    def _summary(self, slug: str, on: list[float], off: list[float]) -> TemplateSummary:
        return TemplateSummary(template=slug, on_f1s=on, off_f1s=off)

    def test_gate_passes_with_5pct_lift_and_separated_bands(self):
        summaries = {
            "policy-qa-style": self._summary(
                "policy-qa-style",
                on=[0.65, 0.66, 0.67, 0.68, 0.69],
                off=[0.55, 0.56, 0.57, 0.58, 0.59],
            ),
        }
        decision = apply_gate(summaries)
        self.assertTrue(decision.passed, decision.reason)

    def test_gate_fails_on_lift_below_threshold(self):
        summaries = {
            "policy-qa-style": self._summary(
                "policy-qa-style",
                on=[0.61, 0.62, 0.63, 0.61, 0.62],   # ~+3% over off
                off=[0.59, 0.60, 0.61, 0.59, 0.60],
            ),
        }
        decision = apply_gate(summaries)
        self.assertFalse(decision.passed)
        self.assertIn(f"< {GATE_MIN_LIFT_PCT}%", decision.reason)

    def test_gate_fails_on_overlapping_bands_despite_lift(self):
        summaries = {
            "policy-qa-style": self._summary(
                "policy-qa-style",
                # 30% lift in mean but huge variance → bands overlap.
                on=[0.30, 0.95, 0.45, 0.85, 0.55],
                off=[0.40, 0.50, 0.45, 0.55, 0.50],
            ),
        }
        decision = apply_gate(summaries)
        self.assertFalse(decision.passed)
        self.assertIn("bands overlap", decision.reason)

    def test_gate_fails_on_empty_summaries(self):
        decision = apply_gate({})
        self.assertFalse(decision.passed)
        self.assertIn("no successful runs", decision.reason)

    def test_aggregate_drops_failed_runs(self):
        runs = [
            RunResult(template="t", seed=0, without_rag_f1=None, with_rag_f1=None,
                      train_runtime_seconds=10, eval_runtime_seconds=10,
                      output_dir="", error="OOM"),
            RunResult(template="t", seed=0, without_rag_f1=0.5, with_rag_f1=0.7,
                      train_runtime_seconds=10, eval_runtime_seconds=10, output_dir=""),
        ]
        summaries = aggregate_results(runs)
        # Failed run dropped silently; surviving run shows up.
        self.assertEqual(summaries["t"].off_f1s, [0.5])
        self.assertEqual(summaries["t"].on_f1s, [0.7])


class MarkdownFormatterTests(unittest.TestCase):
    def test_pass_message_and_table_render(self):
        summaries = {
            "policy-qa-style": TemplateSummary(
                template="policy-qa-style",
                on_f1s=[0.65, 0.66, 0.67, 0.68, 0.69],
                off_f1s=[0.55, 0.56, 0.57, 0.58, 0.59],
            ),
        }
        gate = apply_gate(summaries)
        md = format_markdown_block(
            [], summaries, gate,
            base_model="HuggingFaceTB/SmolLM2-135M-Instruct",
            num_epochs=3, seeds=[0, 1, 2, 3, 4],
        )
        self.assertIn("policy-qa-style", md)
        self.assertIn("Gate: PASS", md)
        self.assertIn("Phase 9d cleared to ship", md)
        # 1-template caveat is in the markdown for auditability.
        self.assertIn("one** QA-SFT template", md)

    def test_fail_message_keeps_phase_9b_alive(self):
        summaries = {
            "policy-qa-style": TemplateSummary(
                template="policy-qa-style",
                on_f1s=[0.61, 0.62, 0.63, 0.61, 0.62],
                off_f1s=[0.59, 0.60, 0.61, 0.59, 0.60],
            ),
        }
        gate = apply_gate(summaries)
        md = format_markdown_block(
            [], summaries, gate, base_model="m", num_epochs=3, seeds=[0, 1, 2, 3, 4],
        )
        self.assertIn("Gate: FAIL", md)
        # Surfacing that auto-RAG remains usable as opt-in.
        self.assertIn("power-user", md)


from scripts import auto_rag_ab as harness  # noqa: E402


class DocumentsCorpusAndJudgeTests(unittest.TestCase):
    def test_comparison_file_names_never_collide(self):
        names = {
            harness.comparison_file_name(base_only=b, corpus=c)
            for b in (False, True) for c in ("qa", "documents")
        }
        self.assertEqual(names, {"comparison.json", "comparison_base.json",
                                 "comparison_documents.json", "comparison_base_documents.json"})
        # The base decoded with its own settings (strongest-baseline rule) never
        # replaces the neutral comparison the passages verdict reads.
        self.assertEqual(
            harness.comparison_file_name(base_only=True, corpus="documents", decoding="model"),
            "comparison_base_documents_model_decoding.json",
        )

    def test_document_preamble_becomes_the_system_message(self):
        class Tok:
            chat_template = "x"

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return "|".join(f"{m['role']}:{m['content']}" for m in messages)

        prompt, used = harness._build_inference_prompt(Tok(), "Q?", None, preamble="Passages: [1] text")
        self.assertTrue(used)
        self.assertEqual(prompt, "system:Passages: [1] text|user:Q?")

    def _arm(self, label, k, reranker, scores, *, judged=True):
        """An arm with per-row records scored ``scores`` (judge or f1)."""
        records = []
        for i, sc in enumerate(scores):
            rec = {"question": f"Q{i}?", "reference": "ref", "generated": "g", "f1": sc if not judged else 0.0}
            if judged:
                rec["judge"] = {"score": sc, "verdict": "correct" if sc == 1 else "partial" if sc else "wrong", "reason": ""}
            records.append(rec)
        mean = sum(scores) / len(scores)
        return {"label": label, "retrieval": {"k": k, "reranker": reranker}, "records": records,
                "judge": {"judge": "j"} if judged else None, "judge_score": mean if judged else None,
                "on_mean_f1": mean, "f1s": scores}

    def test_sweep_vs_current_carries_mcnemar_p_on_binary_judge_scores(self):
        base = [0] * 30
        five_up = list(base)
        for i in range(5):
            five_up[i] = 1  # 5 better, 0 worse: p = 0.0625, held back
        arms = [self._arm("top-3", 3, None, base), self._arm("top-5", 5, None, five_up)]
        best = harness.pick_best_retrieval(arms, current_retrieval={"k": 3, "reranker": None})
        vs = arms[1]["vs_current"]
        self.assertAlmostEqual(vs["mcnemar_p"], 0.0625)
        self.assertEqual(vs["verdict"], "within_noise")
        self.assertEqual(best["label"], "top-3")

    def test_sweep_keeps_the_incumbent_unless_beaten_beyond_noise(self):
        base = [1, 0, 1, 0.5, 0, 1, 0, 0.5, 1, 0, 0.5, 1, 0, 0, 1, 0.5, 0, 1, 0]
        # A couple of rows better, a couple worse: higher mean, within noise.
        noisy = list(base); noisy[1] = 1; noisy[4] = 0.5; noisy[0] = 0.5; noisy[2] = 0
        # Many rows better, none worse: beyond noise.
        clear = [min(1.0, v + 0.5) for v in base]
        arms = [self._arm("top-3", 3, None, base), self._arm("top-5", 5, None, noisy),
                self._arm("top-3 + reranker", 3, "default", clear)]
        best = harness.pick_best_retrieval(arms, current_retrieval={"k": 3, "reranker": None})
        self.assertEqual(best["label"], "top-3 + reranker")
        self.assertTrue(arms[0]["is_current"])
        self.assertEqual(arms[1]["vs_current"]["verdict"], "within_noise")
        self.assertEqual(arms[2]["vs_current"]["verdict"], "better")
        # Partial-credit judge scores: continuous, so no McNemar p (the key is still carried).
        self.assertIn("mcnemar_p", arms[2]["vs_current"])
        self.assertIsNone(arms[2]["vs_current"]["mcnemar_p"])
        decision = harness.sweep_decision(arms, best)
        self.assertTrue(decision["switched"])
        self.assertIn("beats top-3 beyond row noise", decision["reason"])

        # Only the noisy candidate: the incumbent stays even with a lower mean.
        arms = [self._arm("top-3", 3, None, base), self._arm("top-5", 5, None, noisy)]
        best = harness.pick_best_retrieval(arms, current_retrieval={"k": 3, "reranker": None})
        self.assertEqual(best["label"], "top-3")
        decision = harness.sweep_decision(arms, best)
        self.assertFalse(decision["switched"])
        self.assertIn("no arm beat it beyond row noise", decision["reason"])

        # The incumbent is the project's setting even when listed later.
        arms = [self._arm("top-3", 3, None, base), self._arm("top-3 + reranker", 3, "default", clear)]
        best = harness.pick_best_retrieval(arms, current_retrieval={"k": 3, "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2"})
        self.assertTrue(arms[1]["is_current"])
        self.assertEqual(best["label"], "top-3 + reranker", "a worse candidate never displaces the incumbent")

        # Unjudged arms pair on F1 the same way.
        arms = [self._arm("top-3", 3, None, base, judged=False), self._arm("top-5", 5, None, clear, judged=False)]
        self.assertEqual(harness.pick_best_retrieval(arms, current_retrieval=None)["label"], "top-5")

    def test_users_head_to_head_pins_break_a_within_noise_tie(self):
        base = [1, 0, 1, 0.5, 0, 1, 0, 0.5, 1, 0, 0.5, 1, 0, 0, 1, 0.5, 0, 1, 0]
        noisy = list(base); noisy[1] = 1; noisy[4] = 0.5; noisy[0] = 0.5; noisy[2] = 0
        worse = [max(0.0, v - 0.5) for v in base]
        key = lambda k, r: f"{k}|{r or ''}"
        rerank_id = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        prefer_rerank = {
            key(3, None): {"offered": 3, "chosen": 1, "share": 0.333},
            key(3, rerank_id): {"offered": 3, "chosen": 2, "share": 0.667},
        }
        # Within noise on the judge + users chose it 2 of 3 times → switch.
        arms = [self._arm("top-3", 3, None, base), self._arm("top-3 + reranker", 3, "default", noisy)]
        best = harness.pick_best_retrieval(arms, current_retrieval={"k": 3, "reranker": None}, user_preference=prefer_rerank)
        self.assertEqual(best["label"], "top-3 + reranker")
        self.assertTrue(best["user_preferred"])
        self.assertEqual(arms[1]["user_choices"]["chosen"], 2)
        reason = harness.sweep_decision(arms, best)["reason"]
        self.assertIn("users chose it 2 of 3 times head-to-head", reason)
        # Worse beyond noise: clicks don't override the judge.
        arms = [self._arm("top-3", 3, None, base), self._arm("top-3 + reranker", 3, "default", worse)]
        best = harness.pick_best_retrieval(arms, current_retrieval={"k": 3, "reranker": None}, user_preference=prefer_rerank)
        self.assertEqual(best["label"], "top-3")
        # One pin is not a preference.
        one_pin = {key(3, rerank_id): {"offered": 1, "chosen": 1, "share": 1.0}}
        arms = [self._arm("top-3", 3, None, base), self._arm("top-3 + reranker", 3, "default", noisy)]
        self.assertEqual(harness.pick_best_retrieval(arms, current_retrieval={"k": 3, "reranker": None}, user_preference=one_pin)["label"], "top-3")

    def test_current_retrieval_is_read_from_runtime_config(self):
        self.assertIsNone(harness._current_retrieval(None))
        self.assertIsNone(harness._current_retrieval('{"rag_first": true}'))
        self.assertEqual(harness._current_retrieval('{"auto_rag_retrieval": {"k": 5, "reranker": "default"}}'),
                         {"k": 5, "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2", "pool": None, "chunk_size": None})
        self.assertTrue(harness._same_retrieval({"k": 3, "reranker": None}, {"k": 3, "reranker": None, "pool": 20}),
                        "a pool without a reranker changes nothing")
        self.assertFalse(harness._same_retrieval({"k": 3, "reranker": "default"}, {"k": 3, "reranker": "default", "pool": 20}))
        self.assertFalse(harness._same_retrieval({"k": 3}, {"k": 3, "chunk_size": 600}))

    def test_single_arm_defaults_to_the_served_retrieval(self):
        """Without a sweep and without explicit retrieval args the one arm
        is what the project serves, so the comparison predicts the playground
        (it used to score plain top-3 whatever the project served)."""
        import inspect

        sig = inspect.signature(harness.run_project_comparison)
        self.assertIsNone(sig.parameters["rag_k"].default)
        src = inspect.getsource(harness.run_project_comparison)
        self.assertIn("single = dict(current_retrieval)", src)

    def test_sweep_stages_follow_the_running_best(self):
        """Stage 1 is the k × reranker grid (+ an incumbent outside it, first);
        stage 2 varies the reranker pool only when the best reranks; stage 3
        (documents) tries the other passage sizes, skipping the cleaning's own."""
        stages = harness.sweep_stages({"k": 7, "reranker": None}, documents=True, own_chunk_size=880)
        self.assertEqual([name for name, _ in stages], ["k_reranker", "pool", "chunk_size"])
        first = stages[0][1](None)
        self.assertEqual([harness.retrieval_label(c) for c in first][:2], ["top-7", "top-3"])
        self.assertEqual(len(first), 1 + len(harness.RETRIEVAL_SWEEP))
        self.assertEqual([harness.retrieval_label(c) for c in first][-2:],
                         ["top-3 + reranker bge-reranker-v2-m3", "top-5 + reranker bge-reranker-v2-m3"])
        self.assertEqual(stages[1][1]({"k": 5, "reranker": None, "pool": None, "chunk_size": None}), [])
        pools = stages[1][1]({"k": 3, "reranker": "default", "pool": None, "chunk_size": None})
        self.assertEqual([c["pool"] for c in pools], list(harness.RETRIEVAL_SWEEP_POOLS))
        # top-5's default pool is already 20 (4 × k): that arm would be a repeat.
        pools = stages[1][1]({"k": 5, "reranker": "default", "pool": None, "chunk_size": None})
        self.assertEqual([c["pool"] for c in pools], [50])
        chunks = stages[2][1]({"k": 5, "reranker": "default", "pool": 50, "chunk_size": None})
        self.assertEqual([c["chunk_size"] for c in chunks], [600, 1200], "900 is within 15% of the cleaning's 880")
        self.assertTrue(all(c["pool"] == 50 for c in chunks), "the chunk stage keeps the best pool")
        self.assertEqual([name for name, _ in harness.sweep_stages(None, documents=False)], ["k_reranker", "pool"])
        self.assertTrue(harness._same_retrieval({"k": 3, "reranker": "default"}, {"k": 3, "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2"}))
        self.assertFalse(harness._same_retrieval({"k": 3, "reranker": None}, {"k": 5, "reranker": None}))

    def test_judge_annotates_both_arms_and_is_skipped_for_short_answers(self):
        from unittest import mock

        from app.services import answer_judge_service as judge_svc

        long = "The head of a government institution shall retain a record of any use of personal information."
        off = [{"question": "Q1?", "reference": long, "generated": "no idea"},
               {"question": "Q2?", "reference": long, "generated": "x"}]
        on = [{"question": "Q1?", "reference": long, "generated": "the head retains a record"},
              {"question": "Q2?", "reference": long, "generated": "y"}]

        async def judge(q, r, p):
            return (1.0, "correct", "ok", 0) if "retains" in p else (0.0, "wrong", "no", 0)

        async def resolve(db, pid, project):
            return judge_svc.ResolvedJudge(label="fake:judge", judge=judge)

        with mock.patch.object(judge_svc, "resolve_answer_judge", resolve), \
                mock.patch.object(judge_svc, "project_cache", lambda pid: None):
            summary = harness._judge_comparison_rows(999, off, on)
        self.assertEqual(summary["judge"], "fake:judge")
        self.assertEqual(summary["without_rag"]["score"], 0.0)
        self.assertEqual(summary["with_rag"]["score"], 0.5)
        self.assertEqual(on[0]["judge"]["verdict"], "correct")
        self.assertEqual(off[0]["judge"]["verdict"], "wrong")
        short = [{"question": "Q?", "reference": "Section 8", "generated": "x"}]
        self.assertIsNone(harness._judge_comparison_rows(999, short, short))

    def test_retrieval_judge_splits_wrong_answers_into_missed_and_misread(self):
        """With document passages on the records and a judge that can also
        check retrieval, every with-RAG row gets found / missed (+ the
        passage), and the summary splits the wrong answers."""
        from unittest import mock

        from app.services import answer_judge_service as judge_svc

        long = "The head of a government institution shall retain a record of any use of personal information."
        off = [{"question": f"Q{i}?", "reference": long, "generated": "no idea"} for i in range(3)]
        on = [
            # right answer, passage held it
            {"question": "Q0?", "reference": long, "generated": "the head retains a record", "retrieved_passages": ["s. 9: the head shall retain a record"]},
            # wrong answer although the passage held it → the model misread it
            {"question": "Q1?", "reference": long, "generated": "nothing", "retrieved_passages": ["s. 9: the head shall retain a record", "s. 10 fees"]},
            # wrong answer, passages about something else → retrieval missed it
            {"question": "Q2?", "reference": long, "generated": "nothing", "retrieved_passages": ["s. 10 fees"]},
        ]

        async def judge(q, r, p):
            return (1.0, "correct", "ok", 0) if "retains" in p else (0.0, "wrong", "no", 0)

        async def retrieval_judge(q, r, passages):
            for i, text in enumerate(passages, start=1):
                if "retain a record" in text:
                    return ("found", i, "s. 9 states it", 0)
            return ("missed", None, "only fees", 0)

        async def resolve(db, pid, project):
            return judge_svc.ResolvedJudge(label="fake:judge", judge=judge, retrieval_judge=retrieval_judge)

        with mock.patch.object(judge_svc, "resolve_answer_judge", resolve), \
                mock.patch.object(judge_svc, "project_cache", lambda pid: None):
            summary = harness._judge_comparison_rows(999, off, on)
        self.assertEqual(on[0]["retrieval_judge"], {"verdict": "found", "passage": 1, "reason": "s. 9 states it"})
        self.assertEqual(on[1]["retrieval_judge"]["verdict"], "found")
        self.assertEqual(on[2]["retrieval_judge"], {"verdict": "missed", "passage": None, "reason": "only fees"})
        split = summary["with_rag"]["retrieval"]
        self.assertEqual((split["found"], split["missed"], split["found_rate"]), (2, 1, 0.6667))
        self.assertEqual((split["wrong_missed"], split["wrong_misread"], split["correct_missed"]), (1, 1, 0))
        self.assertNotIn("retrieval", summary["without_rag"])

    def test_judge_resolution_sees_the_projects_pinned_judge(self):
        """The harness has no async session, so it hands the resolver the
        project's stored runtime_config (JSON text from SQLite) — without it
        a pinned judge was skipped for the automatic pick."""
        from unittest import mock

        from app.services import answer_judge_service as judge_svc

        long = "The head of a government institution shall retain a record of any use of personal information."
        rows = [{"question": "Q1?", "reference": long, "generated": "x"}]
        seen = []

        async def judge(q, r, p):
            return (0.0, "wrong", "no", 0)

        async def resolve(db, pid, project):
            seen.append(project)
            return judge_svc.ResolvedJudge(label="fake:judge", judge=judge)

        stored = json.dumps({"eval_judge": {"enabled": True, "backend": "ollama:big-judge"}})
        with mock.patch.object(judge_svc, "resolve_answer_judge", resolve), \
                mock.patch.object(judge_svc, "project_cache", lambda pid: None):
            harness._judge_comparison_rows(999, rows, [dict(r) for r in rows], stored)
            harness._judge_comparison_rows(999, rows, [dict(r) for r in rows], None)
        self.assertEqual(seen[0].runtime_config["eval_judge"]["backend"], "ollama:big-judge")
        self.assertIsNone(seen[1])

class DisplayedRelativeLiftTests(unittest.TestCase):
    def test_no_percentage_off_a_near_zero_base(self):
        from scripts.auto_rag_ab import MIN_BASE_FOR_RELATIVE_LIFT, displayed_relative_lift_pct

        self.assertIsNone(displayed_relative_lift_pct(0.056, 0.727))
        self.assertIsNone(displayed_relative_lift_pct(0.0, 0.5))
        self.assertIsNone(displayed_relative_lift_pct(None, 0.5))
        self.assertAlmostEqual(displayed_relative_lift_pct(0.4, 0.5), 25.0)
        self.assertAlmostEqual(displayed_relative_lift_pct(MIN_BASE_FOR_RELATIVE_LIFT, 0.2), 100.0)


class TinyBaseComparisonTests(unittest.TestCase):
    """run_project_comparison off a base under MIN_BASE_FOR_RELATIVE_LIFT:
    relative lift is None and the summary print must not crash on it."""

    def test_comparison_with_near_zero_base_does_not_crash(self):
        import sqlite3
        from unittest import mock

        from app.config import settings
        from app.services import auto_rag_service

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_file = tmp_path / "cmp.db"
            with sqlite3.connect(db_file) as con:
                con.execute(
                    "CREATE TABLE experiments (id INTEGER, project_id INTEGER, output_dir TEXT, "
                    "base_model TEXT, status TEXT, completed_at TEXT)"
                )
                con.execute("CREATE TABLE projects (id INTEGER, base_model_name TEXT, runtime_config TEXT)")
                con.execute("INSERT INTO projects VALUES (7, 'tiny/base', NULL)")
            prepared = tmp_path / "projects" / "7" / "prepared"
            prepared.mkdir(parents=True)
            row = {"question": "What is the capital?", "answer": "Paris"}
            (prepared / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            (prepared / "val.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")

            def fake_eval(*, with_rag, val_rows, **_kw):
                score = 0.6 if with_rag else 0.05  # base under the 0.1 floor
                records = [
                    {"question": r["question"], "reference": r["answer"], "generated": "x", "f1": score,
                     "retrieved_row_count": 1, "retrieved_sources": []}
                    for r in val_rows
                ]
                return [score] * len(val_rows), records

            with mock.patch.object(settings, "DATABASE_URL", f"sqlite+aiosqlite:///{db_file}"), \
                    mock.patch.object(settings, "DATA_DIR", tmp_path), \
                    mock.patch.object(auto_rag_service, "qa_index_is_current", lambda _p: True), \
                    mock.patch.object(harness, "evaluate_with_inference", fake_eval), \
                    mock.patch.object(harness, "_judge_comparison_rows", lambda *a, **k: None):
                payload = harness.run_project_comparison(7, base_only=True)

        summary = payload["summary"]
        self.assertIsNone(summary["relative_lift_pct"])
        self.assertAlmostEqual(summary["absolute_lift"], 0.55)
        self.assertAlmostEqual(summary["off_mean_f1"], 0.05)


if __name__ == "__main__":
    unittest.main()
