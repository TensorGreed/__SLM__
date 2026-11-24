"""Automatic post-training lift eval (Wave 1b).

Pins:
  * eligibility — simulated runs, baselines, seed-group children, runs
    without weights and opted-out projects are skipped with a reason;
  * the runner evaluates base + fine-tuned on the same split and returns
    the paired lift; a fresh baseline result is reused, not recomputed;
  * the lift summary pairs a run with *its own* base model's baseline and
    can be pinned to a specific experiment;
  * the strongest-baseline rule: a base model whose own generation_config
    differs from neutral decoding is scored both ways, the higher is the bar,
    and both results are kept and reused.

Uses a private engine per test (like test_sft_lift_summary_service), so
the shared StaticPool engine caveat doesn't apply.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

os.environ["DEBUG"] = "false"

import app.models  # noqa: F401
from app.database import Base
from app.models.experiment import EvalResult, Experiment, ExperimentStatus, TrainingMode
from app.models.project import Project
from app.services import post_training_eval_service as svc
from app.services.sft_lift_summary_service import compute_sft_lift_summary

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _write_adapter_dir(root: Path) -> str:
    model_dir = root / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "adapter_config.json").write_text('{"base_model_name_or_path": "x"}')
    (model_dir / "adapter_model.safetensors").write_bytes(b"\0" * 8)
    return str(root)


class LiftEvalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.engine = create_async_engine(
            f"sqlite+aiosqlite:///{self.root / 'lift.db'}", future=True
        )
        self.sf = async_sessionmaker(self.engine, class_=AsyncSession, expire_on_commit=False)
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        self.eval_calls: list[dict] = []
        self.legacy_results = False
        self.undecoded_results = False
        self.seed_scores: dict[int, float] = {}
        # The LLM answer judge is resolved per lift check (a local Ollama
        # would be picked up on a dev box); tests set it explicitly.
        self.judge = None
        self.result_judge_block: dict | None = None

        async def _resolve(db, project):
            return self.judge

        self._judge_patch = mock.patch.object(svc, "_resolve_lift_judge", _resolve)
        self._judge_patch.start()
        # The base model's own decoding settings when they differ from
        # neutral (None: same → one base eval). Patched so no test reads a
        # real generation_config.
        self.own_settings: dict | None = None
        self.own_base_score = 0.1
        self._own_patch = mock.patch(
            "app.services.decoding_settings.model_decoding_differs", lambda ref: self.own_settings
        )
        self._own_patch.start()

    async def asyncTearDown(self):
        self._own_patch.stop()
        self._judge_patch.stop()
        await self.engine.dispose()
        self._tmp.cleanup()

    async def _project(self, runtime_config: dict | None = None) -> int:
        async with self.sf() as db:
            p = Project(
                name=f"lift-{uuid4().hex[:8]}",
                description="",
                base_model_name=BASE,
                runtime_config=runtime_config or {},
            )
            db.add(p)
            await db.commit()
            return p.id

    async def _run(self, project_id: int, *, base_model: str = BASE, **overrides) -> int:
        out = _write_adapter_dir(self.root / uuid4().hex)
        fields = dict(
            project_id=project_id,
            name=f"run-{uuid4().hex[:6]}",
            status=ExperimentStatus.COMPLETED,
            training_mode=TrainingMode.SFT,
            base_model=base_model,
            output_dir=out,
            config={"_runtime": {"backend": "external"}},
        )
        fields.update(overrides)
        async with self.sf() as db:
            exp = Experiment(**fields)
            db.add(exp)
            await db.commit()
            return exp.id

    async def _fake_heldout(self, db, *, experiment_id, model_path, **kwargs):
        self.eval_calls.append({"experiment_id": experiment_id, "model_path": model_path, **kwargs})
        is_base = model_path is not None
        own_decoding = kwargs.get("decoding") == "model"
        # Per-seed scores for seed-group tests (keyed by child id).
        score = self.seed_scores.get(experiment_id, 0.8) if not is_base else (
            self.own_base_score if own_decoding else 0.1
        )
        metrics = {"exact_match": score, "prompt_format_version": 2}  # real held-out evals stamp it
        if own_decoding:
            from app.services.decoding_settings import model_decoding_record

            metrics["inference"] = {"decoding": model_decoding_record(self.own_settings or {})}
        elif not self.undecoded_results:
            # Real held-out evals record how they decoded (lift evals: greedy).
            from app.services.decoding_settings import decoding_record, generation_kwargs

            metrics["inference"] = {"decoding": decoding_record(generation_kwargs(max_new_tokens=1, temperature=0.0))}
        # Opt-in checked decoding: a real eval records the applied policy in its decoding record.
        from app.services.checked_decoding_service import normalize_policy, policy_record

        checked = policy_record(normalize_policy(kwargs.get("checked_decoding")))
        if checked is not None and isinstance(metrics.get("inference"), dict):
            metrics["inference"]["decoding"] = {**metrics["inference"]["decoding"], "checked_decoding": checked}
        if self.result_judge_block is not None:
            metrics["judge"] = dict(self.result_judge_block)
            if "score" in self.result_judge_block:
                metrics["judge_correct"] = self.result_judge_block["score"]
        details = {} if self.legacy_results else {
            "row_scores": {"keys": [f"k{i}" for i in range(10)],
                           # Base model: only row 0 right. Fine-tuned run: rows 0-7.
                           "correct": [int(i == 0) if is_base else int(i < 8) for i in range(10)]},
        }
        if getattr(self, "record_tokens", False):
            # A real held-out eval records the max new tokens it was asked for.
            details["inference"] = {"max_new_tokens_requested": kwargs.get("max_new_tokens")}
        if getattr(self, "stamp_eval_input", False):
            # A real held-out eval stamps the eval-input hash of the file it read.
            details["dataset"] = {"eval_input_sha256": svc._current_eval_input_sha256(kwargs["project_id"])}
        er = EvalResult(
            experiment_id=experiment_id,
            dataset_name=kwargs["dataset_name"],
            eval_type=kwargs["eval_type"],
            metrics=metrics,
            pass_rate=score,
            # Real held-out evals record per-row scores (for pairing the
            # base and fine-tuned results row by row).
            details=details,
        )
        db.add(er)
        await db.flush()
        return er

    async def _skip_reason(self, exp_id: int) -> str | None:
        async with self.sf() as db:
            exp = await db.get(Experiment, exp_id)
            project = await db.get(Project, exp.project_id)
            return svc.auto_lift_skip_reason(exp, project)

    # ── eligibility ────────────────────────────────────────────────

    async def test_real_completed_run_is_eligible(self):
        pid = await self._project()
        self.assertIsNone(await self._skip_reason(await self._run(pid)))

    async def test_skip_reasons(self):
        pid = await self._project()
        cases = {
            "simulated_run": {"config": {"_runtime": {"backend": "simulate"}}},
            "baseline_experiment": {"config": {"is_baseline": True}},
            "seed_group_child": {"seed_group_id": "g1", "seed_value": 7},
            "not_completed": {"status": ExperimentStatus.FAILED},
            "no_model_weights": {"output_dir": str(self.root / "empty")},
        }
        for expected, overrides in cases.items():
            with self.subTest(expected):
                exp_id = await self._run(pid, **overrides)
                self.assertEqual(await self._skip_reason(exp_id), expected)

    async def test_a_seed_child_can_be_evaluated_by_hand(self):
        pid = await self._project()
        exp_id = await self._run(pid, seed_group_id="g9", seed_value=7)
        async with self.sf() as db:
            exp = await db.get(Experiment, exp_id)
            project = await db.get(Project, exp.project_id)
            self.assertEqual(svc.auto_lift_skip_reason(exp, project), "seed_group_child")
            self.assertIsNone(svc.auto_lift_skip_reason(exp, project, manual=True))

    async def test_project_opt_out(self):
        pid = await self._project({"auto_lift_eval": False})
        self.assertEqual(await self._skip_reason(await self._run(pid)), "disabled_for_project")

    # ── runner ─────────────────────────────────────────────────────

    async def test_runner_evaluates_base_then_finetuned_and_reports_lift(self):
        pid = await self._project()
        exp_id = await self._run(pid)
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=exp_id)

        self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None])
        self.assertEqual({c["dataset_name"] for c in self.eval_calls}, {"test"})
        self.assertFalse(out["baseline_reused"])
        self.assertEqual(out["lift_status"], "ok")
        self.assertEqual(out["headline"]["direction"], "improved")
        async with self.sf() as db:
            base = await db.get(Experiment, out["baseline_experiment_id"])
            self.assertTrue(base.config["is_baseline"])
            self.assertEqual(base.base_model, BASE)

    async def test_encoder_classifier_is_scored_alone(self):
        pid = await self._project()
        exp_id = await self._run(pid, config={"task_type": "classification"})
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout), \
                mock.patch.object(svc, "base_is_causal_lm", return_value=False):
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=exp_id)
        self.assertEqual([c["model_path"] for c in self.eval_calls], [None], "no base-model eval")
        self.assertEqual((out["kind"], out["lift_status"]), ("head_eval", "no_baseline"))
        # A classifier on a causal LM keeps its zero-shot baseline.
        self.eval_calls.clear()
        exp2 = await self._run(pid, config={"task_type": "classification"})
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout), \
                mock.patch.object(svc, "base_is_causal_lm", return_value=True):
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=exp2)
        self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None])

    async def test_baseline_without_row_scores_is_re_evaluated_once(self):
        """A cached base-model result from before per-row scores were kept
        can't be paired row by row — it is recomputed, then reused."""
        pid = await self._project()
        first, second, third = await self._run(pid), await self._run(pid), await self._run(pid)
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            self.legacy_results = True
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            self.legacy_results = False
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)
            self.assertFalse(out["baseline_reused"])
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=third)
            self.assertTrue(out["baseline_reused"])

    async def test_checked_decoding_one_policy_for_both_evals_and_the_cache_keys_on_it(self):
        """Checked decoding (opt-in): the lift check resolves the policy once and passes it to the
        base AND the fine-tuned eval; a cached base eval without it is not the bar for a checked
        run (and vice versa), while one under the same policy is reused."""
        from app.services.checked_decoding_service import with_project_policy

        pid = await self._project()
        first, second, third, fourth = [await self._run(pid) for _ in range(4)]
        out = await self._lift(pid, first)  # project setting off
        self.assertEqual([c["checked_decoding"]["enabled"] for c in self.eval_calls], [False, False])
        async with self.sf() as db:
            project = await db.get(Project, pid)
            project.runtime_config = with_project_policy(project.runtime_config, {"enabled": True, "mode": "repair"})
            await db.commit()
        self.eval_calls.clear()
        out = await self._lift(pid, second)
        self.assertFalse(out["baseline_reused"], "an unchecked base eval is not the bar for a checked run")
        self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None])
        self.assertEqual({c["checked_decoding"]["mode"] for c in self.eval_calls}, {"repair"})
        self.assertTrue(all(c["checked_decoding"]["enabled"] for c in self.eval_calls))
        out = await self._lift(pid, third)
        self.assertTrue(out["baseline_reused"], "same policy: the cached base eval is reused")
        # A per-check override wins over the project setting and keys the cache too.
        self.eval_calls.clear()
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(
                    db, project_id=pid, experiment_id=fourth, checked_decoding={"enabled": False}
                )
        self.assertTrue(out["baseline_reused"], "the first (unchecked) base eval matches an off override")
        self.assertEqual([c["checked_decoding"]["enabled"] for c in self.eval_calls], [False])

    async def test_checked_decoding_reaches_span_and_head_runs_and_passage_runs_say_not_applied(self):
        """The resolved policy is threaded into the span and head-only branches (their engines record
        ``engine_unsupported``); a passage-trained run's harness has no checked decoding, so the
        Job result says ``run_type_unsupported`` instead of silently ignoring it."""
        pid = await self._project()
        override = {"enabled": True, "mode": "resample", "max_attempts": 2}
        head = await self._run(pid, config={"task_type": "classification"})
        span = await self._run(pid, config={"task_type": "token_classification"})
        passage = await self._run(pid, config={"passage_prompts": True})
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout), \
                mock.patch.object(svc, "base_is_causal_lm", return_value=False), \
                mock.patch.object(svc, "project_has_answer_key", return_value=False), \
                mock.patch.object(svc, "project_type_regimes", return_value={}), \
                mock.patch.object(svc, "span_block", return_value={}):
            for exp_id in (head, span):
                self.eval_calls.clear()
                async with self.sf() as db:
                    await svc.run_post_training_lift_eval(
                        db, project_id=pid, experiment_id=exp_id, checked_decoding=override
                    )
                with self.subTest(exp_id=exp_id):
                    self.assertEqual(len(self.eval_calls), 1)
                    self.assertTrue(self.eval_calls[0]["checked_decoding"]["enabled"])
                    self.assertEqual(self.eval_calls[0]["checked_decoding"]["max_attempts"], 2)

        async def fake_reader(db, *, project, experiment, report, comparison_fn=None):
            return {"kind": "passage_reader_eval", "experiment_id": experiment.id}

        with mock.patch("app.services.passage_reader_eval_service.run_passage_reader_evaluation", fake_reader):
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(
                    db, project_id=pid, experiment_id=passage, checked_decoding=override
                )
            self.assertEqual(out["checked_decoding"]["skipped"], "run_type_unsupported")
            self.assertEqual(out["checked_decoding"]["policy"]["max_attempts"], 2)
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=passage)
            self.assertNotIn("checked_decoding", out, "off: the result is unchanged")

    async def test_baseline_decoded_differently_is_re_evaluated_once(self):
        """A cached base-model result from before decoding was recorded (it
        inherited the model's own repetition penalty) is not paired with a
        fine-tuned eval decoded without one — it is recomputed, then reused."""
        pid = await self._project()
        first, second, third = await self._run(pid), await self._run(pid), await self._run(pid)
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            self.undecoded_results = True
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            self.undecoded_results = False
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)
            self.assertFalse(out["baseline_reused"])
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=third)
            self.assertTrue(out["baseline_reused"])

    async def _lift(self, pid: int, exp_id: int) -> dict:
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            async with self.sf() as db:
                return await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=exp_id)

    async def test_run_token_budget_auto_is_sized_from_the_test_answers_and_keys_the_base_cache(self):
        """Phase 7l: a run's ``auto_lift_max_new_tokens: "auto"`` sizes both evals' budget from the test
        split's longest answer (300 chars -> 160 tokens). For such a run, a cached base result scored with
        another budget is not reused (the base is re-run) and one with the same budget is. A run with no
        budget key (source "setting") reuses the cached base exactly as before phase 7l: no budget check."""
        from app.config import settings

        self.record_tokens = True
        pid = await self._project()
        prepared = self.root / "projects" / str(pid) / "prepared"
        prepared.mkdir(parents=True)
        (prepared / "test.jsonl").write_text(
            '{"question": "q1", "answer": "' + "x" * 300 + '"}\n{"question": "q2", "answer": "short"}\n',
            encoding="utf-8",
        )
        quick = {"_runtime": {"backend": "external"}, "auto_lift_max_new_tokens": "auto", "run_preset": "quick_cpu",
                 "max_steps": 60}
        plain_first = await self._run(pid)
        first = await self._run(pid, config=quick)
        plain = await self._run(pid)
        again = await self._run(pid, config=quick)
        default = int(settings.AUTO_LIFT_EVAL_MAX_NEW_TOKENS)
        with mock.patch.object(settings, "DATA_DIR", self.root):
            out = await self._lift(pid, plain_first)
            self.assertEqual([c["max_new_tokens"] for c in self.eval_calls], [default, default])
            self.assertEqual(out["max_new_tokens_source"], "setting")
            self.assertNotIn("run_preset", out)
            self.eval_calls.clear()
            out = await self._lift(pid, first)
            self.assertFalse(out["baseline_reused"], "a base result at the setting's budget is not the bar for 160")
            self.assertEqual([c["max_new_tokens"] for c in self.eval_calls], [160, 160])
            self.assertEqual((out["max_new_tokens"], out["max_new_tokens_source"]), (160, "run_auto"))
            self.assertEqual((out["run_preset"], out["max_steps"]), ("quick_cpu", 60))
            self.eval_calls.clear()
            out = await self._lift(pid, plain)
            self.assertTrue(out["baseline_reused"], "a run without the new keys reuses the cached base as before")
            self.assertEqual([c["max_new_tokens"] for c in self.eval_calls], [default])
            self.eval_calls.clear()
            out = await self._lift(pid, again)
            self.assertTrue(out["baseline_reused"], "same budget: the cached base result is reused")
            self.assertEqual([c["max_new_tokens"] for c in self.eval_calls], [160])

    async def test_project_token_budget_and_results_without_a_record(self):
        """A project's ``auto_lift_max_new_tokens`` (int) applies when the run sets none; a cached base
        result that recorded no budget stands only for the setting's default budget."""
        from app.config import settings

        pid = await self._project({"auto_lift_max_new_tokens": 96})
        exp_id = await self._run(pid)
        async with self.sf() as db:
            project = await db.get(Project, pid)
            exp = await db.get(Experiment, exp_id)
            self.assertEqual(svc.lift_max_new_tokens(project, exp), (96, "project"))
        legacy = EvalResult(experiment_id=1, dataset_name="test", eval_type="exact_match", metrics={}, details={})
        default = int(settings.AUTO_LIFT_EVAL_MAX_NEW_TOKENS)
        self.assertTrue(svc._base_token_budget_matches(legacy, {"max_new_tokens": default}))
        self.assertFalse(svc._base_token_budget_matches(legacy, {"max_new_tokens": 96}))
        self.assertTrue(svc._base_token_budget_matches(legacy, None))

    async def test_base_scored_both_ways_and_its_own_decoding_is_the_bar_when_higher(self):
        """Qwen2.5-Instruct ships repetition penalty 1.1: the base is scored
        neutral AND with its own settings; the higher (own: 0.5) is the bar
        the lift is measured from, and both are reused next time."""
        self.own_settings = {"num_beams": 1, "repetition_penalty": 1.1, "no_repeat_ngram_size": 0}
        self.own_base_score = 0.5
        pid = await self._project()
        first, second = await self._run(pid), await self._run(pid)
        out = await self._lift(pid, first)
        self.assertEqual(
            [(c["model_path"], c.get("decoding", "neutral")) for c in self.eval_calls],
            [(BASE, "neutral"), (BASE, "model"), (None, "neutral")],
        )
        bar = out["baseline_bar"]
        self.assertEqual((bar["chosen"], bar["metric_id"], bar["neutral"], bar["model"]), ("model", "exact_match", 0.1, 0.5))
        self.assertEqual(bar["model_settings"]["repetition_penalty"], 1.1)
        self.assertEqual(out["baseline_eval_result_id"], bar["model_eval_result_id"])
        self.assertEqual(out["headline"]["baseline_value"], 0.5)
        async with self.sf() as db:
            lift = await compute_sft_lift_summary(db, pid, experiment_id=first)
        self.assertEqual(lift["baseline"]["eval_result_id"], bar["model_eval_result_id"])
        self.assertEqual(lift["baseline"]["decoding_bar"]["chosen"], "model")

        self.eval_calls.clear()
        out = await self._lift(pid, second)
        self.assertEqual([c["model_path"] for c in self.eval_calls], [None], "both base results reused")
        self.assertTrue(out["baseline_reused"])
        self.assertEqual(out["headline"]["baseline_value"], 0.5)

    async def test_neutral_stays_the_bar_when_the_models_own_decoding_scores_lower(self):
        """The own-settings result is newer but lower: the lift summary skips
        it and pairs the run with the neutral result."""
        self.own_settings = {"num_beams": 1, "repetition_penalty": 1.1, "no_repeat_ngram_size": 0}
        self.own_base_score = 0.05
        pid = await self._project()
        exp_id = await self._run(pid)
        out = await self._lift(pid, exp_id)
        bar = out["baseline_bar"]
        self.assertEqual(bar["chosen"], "neutral")
        self.assertEqual(out["baseline_eval_result_id"], bar["neutral_eval_result_id"])
        self.assertGreater(bar["model_eval_result_id"], bar["neutral_eval_result_id"])
        self.assertEqual(out["headline"]["baseline_value"], 0.1)
        async with self.sf() as db:
            lift = await compute_sft_lift_summary(db, pid, experiment_id=exp_id)
        self.assertEqual(lift["baseline"]["eval_result_id"], bar["neutral_eval_result_id"])

    async def test_base_with_neutral_settings_is_scored_once(self):
        pid = await self._project()
        out = await self._lift(pid, await self._run(pid))
        self.assertEqual([c.get("decoding", "neutral") for c in self.eval_calls if c["model_path"]], ["neutral"])
        self.assertEqual((out["baseline_bar"]["chosen"], out["baseline_bar"]["reason"]), ("neutral", "no_other_settings"))

    async def test_a_newer_unmarked_base_eval_never_replaces_the_bar(self):
        """The own-settings bar stands although a later neutral eval (its
        model eval failed, or the quickstart tile) is newer and unmarked."""
        self.own_settings = {"num_beams": 1, "repetition_penalty": 1.1, "no_repeat_ngram_size": 0}
        self.own_base_score = 0.5
        pid = await self._project()
        exp_id = await self._run(pid)
        out = await self._lift(pid, exp_id)
        async with self.sf() as db:
            await self._fake_heldout(
                db, experiment_id=out["baseline_experiment_id"], model_path=BASE, dataset_name="test", eval_type="exact_match",
            )
            await db.commit()
            lift = await compute_sft_lift_summary(db, pid, experiment_id=exp_id)
        self.assertEqual(lift["baseline"]["eval_result_id"], out["baseline_bar"]["model_eval_result_id"])

    async def test_a_later_single_bar_clears_the_earlier_choice(self):
        """Own settings chosen first; later the base reads as neutral-only
        (config unreadable): the neutral result is the bar, the old own-
        settings result no longer is."""
        self.own_settings = {"num_beams": 1, "repetition_penalty": 1.1, "no_repeat_ngram_size": 0}
        self.own_base_score = 0.5
        pid = await self._project()
        first, second = await self._run(pid), await self._run(pid)
        await self._lift(pid, first)
        self.own_settings = None
        out = await self._lift(pid, second)
        self.assertEqual(out["baseline_bar"]["chosen"], "neutral")
        async with self.sf() as db:
            lift = await compute_sft_lift_summary(db, pid, experiment_id=second)
        self.assertEqual(lift["baseline"]["eval_result_id"], out["baseline_bar"]["neutral_eval_result_id"])
        self.assertEqual(out["headline"]["baseline_value"], 0.1)

    async def test_perplexity_is_not_scored_twice(self):
        self.own_settings = {"num_beams": 1, "repetition_penalty": 1.1, "no_repeat_ngram_size": 0}
        pid = await self._project()
        exp_id = await self._run(pid)
        with mock.patch.object(svc, "eval_type_for_project", return_value="perplexity"):
            out = await self._lift(pid, exp_id)
        self.assertEqual([c.get("decoding", "neutral") for c in self.eval_calls if c["model_path"]], ["neutral"])
        self.assertEqual(out["baseline_bar"]["reason"], "perplexity")

    def test_choose_baseline_bar_is_strict_and_respects_lower_is_better(self):
        self.assertEqual(svc.choose_baseline_bar({"f1": 0.4}, {"f1": 0.4})["chosen"], "neutral", "tie keeps neutral")
        self.assertEqual(svc.choose_baseline_bar({"judge_correct": 0.3, "f1": 0.9}, {"judge_correct": 0.5, "f1": 0.1})["metric_id"], "judge_correct")
        self.assertEqual(svc.choose_baseline_bar({"perplexity": 9.0}, {"perplexity": 7.0})["chosen"], "model")
        self.assertEqual(svc.choose_baseline_bar({"f1": 0.4}, {})["chosen"], "neutral")

    async def test_baseline_judged_by_another_judge_is_re_evaluated(self):
        """Both evals of one lift check must share a judge: a cached base
        result judged by a different model (or not judged at all) is re-run;
        one marked "not a long-answer task" is reused."""
        from app.services.answer_judge_service import ResolvedJudge

        async def _noop(q, r, p):
            return None

        pid = await self._project()
        first, second, third, fourth = [await self._run(pid) for _ in range(4)]
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            # No judge configured yet: a plain result.
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            # A judge appears: the unjudged base result can't pair → re-run.
            self.judge = ResolvedJudge(label="ollama:judge-a", judge=_noop)
            self.result_judge_block = {"judge": "ollama:judge-a", "score": 0.5}
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)
            self.assertFalse(out["baseline_reused"])
            self.assertIs(self.eval_calls[-1]["answer_judge"], self.judge)
            self.assertEqual(out["headline"]["metric_id"], "judge_correct")
            # Same judge: reused.
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=third)
            self.assertTrue(out["baseline_reused"])
            # Different judge: re-run.
            self.judge = ResolvedJudge(label="anthropic:judge-b", judge=_noop)
            self.result_judge_block = {"judge": "anthropic:judge-b", "score": 0.6}
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=fourth)
            self.assertFalse(out["baseline_reused"])

    async def test_base_left_unjudged_by_an_outage_is_not_reused(self):
        """Judge resilience A1: a base result whose judge was unreachable (breaker paused / no verdicts)
        is no bar -- the next lift check re-runs the base; the Job result says the judge is incomplete
        while a leg of it is."""
        from app.services.answer_judge_service import ResolvedJudge

        async def _noop(q, r, p):
            return None

        pid = await self._project()
        first, second, third = [await self._run(pid) for _ in range(3)]
        self.judge = ResolvedJudge(label="ollama:judge-a", judge=_noop)
        paused = {"judge": "ollama:judge-a", "score": None, "judged": 0, "unjudged": 10, "status": "paused",
                  "unjudged_reasons": {"transient_error": 3, "judge_unreachable": 7}}
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            self.result_judge_block = paused
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            self.assertEqual(out["judge_status"], "paused")
            self.assertEqual(out["judge_unjudged"], 10)
            self.assertEqual(out["judge_unjudged_reasons"], {"transient_error": 3, "judge_unreachable": 7})
            # The judge is back: the paused base is re-run, not reused.
            self.result_judge_block = {"judge": "ollama:judge-a", "score": 0.5, "judged": 10, "unjudged": 0}
            base_calls = sum(1 for c in self.eval_calls if c["model_path"] is not None)
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)
            self.assertFalse(out["baseline_reused"])
            self.assertEqual(sum(1 for c in self.eval_calls if c["model_path"] is not None), base_calls + 1)
            self.assertNotIn("judge_status", out)
            # A complete base is reused as before.
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=third)
            self.assertTrue(out["baseline_reused"])

    async def test_old_or_unparseable_gaps_never_warn_and_a_blip_base_is_reused(self):
        """M2: a base stored before unjudged rows carried reasons (``unjudged: 2``, no reasons) is reused
        and adds no "judge incomplete"; neither do unparseable-only gaps. A leg with one row lost to a
        blip IS reported (an outage, ``judge_kind``), and the lift verdict is still in the result (the bell
        appends the warning)."""
        from app.services.answer_judge_service import ResolvedJudge

        async def _noop(q, r, p):
            return None

        pid = await self._project()
        first, second, third, fourth = [await self._run(pid) for _ in range(4)]
        self.judge = ResolvedJudge(label="ollama:judge-a", judge=_noop)
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            self.result_judge_block = {"judge": "ollama:judge-a", "score": 0.5, "judged": 8, "unjudged": 2}
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            self.assertNotIn("judge_status", out, "a pre-reason block never warns")
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)
            self.assertTrue(out["baseline_reused"])
            self.assertNotIn("judge_status", out)
            self.result_judge_block = {"judge": "ollama:judge-a", "score": 0.5, "judged": 685, "unjudged": 3,
                                       "status": "partial", "unjudged_reasons": {"unparseable": 3}}
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=third)
            self.assertNotIn("judge_status", out, "unparseable-only gaps: a re-run would not fix them")
            self.assertIn("lift_status", out)
            self.result_judge_block = {"judge": "ollama:judge-a", "score": 0.5, "judged": 687, "unjudged": 1,
                                       "status": "partial", "unjudged_reasons": {"transient_error": 1}}
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=fourth)
            self.assertEqual(out["judge_status"], "partial")
            self.assertEqual(out["judge_kind"], "answer judge")
            self.assertIsNotNone(out.get("headline"), "the lift verdict is still reported")

    async def test_short_answer_task_reuses_the_baseline_with_a_judge_configured(self):
        from app.services.answer_judge_service import ResolvedJudge

        async def _noop(q, r, p):
            return None

        pid = await self._project()
        first, second = await self._run(pid), await self._run(pid)
        self.judge = ResolvedJudge(label="ollama:judge-a", judge=_noop)
        self.result_judge_block = {"skipped": "not_long_answer_task"}
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)
        self.assertTrue(out["baseline_reused"])
        self.assertEqual(out["headline"]["metric_id"], "exact_match")

    async def test_job_result_carries_row_evidence_for_the_bell(self):
        """The bell line is built from the Job result: it needs the row-level
        verdict so "better than base" isn't announced for a change that could
        be chance. Results without per-row scores carry no evidence."""
        pid = await self._project()
        exp_id = await self._run(pid)
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=exp_id)
        evidence = out["evidence"]
        # Fake rows: base gets only row 0 right, the run gets rows 0-7 right.
        self.assertEqual((evidence["n"], evidence["better"], evidence["worse"], evidence["same"]), (10, 7, 0, 3))
        self.assertEqual(evidence["verdict"], "better")
        # Additive: the exact McNemar p on the 0/1 rows (7 better, 0 worse → 2/128).
        self.assertEqual(set(evidence), {"verdict", "n", "better", "worse", "same", "mcnemar_p"})
        self.assertAlmostEqual(evidence["mcnemar_p"], 0.015625)

        legacy_exp = await self._run(pid)
        self.legacy_results = True
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            async with self.sf() as db:
                legacy = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=legacy_exp)
        self.assertEqual(legacy["lift_status"], "ok")
        self.assertIsNone(legacy["evidence"])

    async def _seed_group(self, pid: int, seeds: list[int]) -> tuple[int, list[int]]:
        """A finished seed group: a leader (never trained itself, borrows a
        child's output_dir) + one COMPLETED child per seed."""
        group = uuid4().hex
        leader = await self._run(pid, name="smol · 3 seeds", seed_group_id=group,
                                 config={"_runtime": {"backend": "external"}, "num_seeds": len(seeds)})
        children = [
            await self._run(pid, name=f"smol (seed={seed})", seed_group_id=group, seed_value=seed)
            for seed in seeds
        ]
        return leader, children

    async def test_seed_group_leader_is_checked_across_every_seed(self):
        """Before: the leader was evaluated as one run (its first child's
        weights) and reported under its own name. Now every seed is scored
        against one base-model result and the spread across seeds is
        reported."""
        pid = await self._project()
        leader, children = await self._seed_group(pid, [1, 2, 3])
        self.seed_scores = {children[0]: 0.7, children[1]: 0.8, children[2]: 0.75}
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=leader)

        # One base eval, then one eval per child — never the leader itself.
        evaluated = [c["experiment_id"] for c in self.eval_calls if c["model_path"] is None]
        self.assertEqual(evaluated, children)
        self.assertEqual(sum(1 for c in self.eval_calls if c["model_path"] == BASE), 1)
        self.assertEqual(out["experiment_id"], leader)
        self.assertEqual(out["n_seeds"], 3)
        self.assertEqual([s["seed_value"] for s in out["seeds"]], [1, 2, 3])
        self.assertEqual([s["headline"]["trained_value"] for s in out["seeds"]], [0.7, 0.8, 0.75])
        head = out["headline"]
        self.assertEqual((head["metric_id"], head["baseline_value"], head["trained_value"]), ("exact_match", 0.1, 0.75))
        self.assertEqual((head["direction"], head["n_seeds"]), ("improved", 3))
        ev = out["seed_evidence"]
        self.assertEqual((ev["kind"], ev["n"], ev["verdict"]), ("seeds", 3, "better"))
        self.assertTrue(ev["all_better"])
        self.assertEqual(ev["values"], [0.7, 0.8, 0.75])
        self.assertIsNone(out["evidence"])  # row evidence is per seed

    async def test_phase_7k_seed_group_lift_check_writes_the_leader_aggregate(self):
        """The leader's aggregate was written when the last child finished training, before this check scored
        the children, so the leader had none ("Not scored yet"). The check writes it after scoring every seed,
        once (a second check leaves it alone)."""
        from sqlalchemy import select as _select

        pid = await self._project()
        leader, children = await self._seed_group(pid, [1, 2, 3])
        self.seed_scores = {children[0]: 0.7, children[1]: 0.8, children[2]: 0.75}
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=leader)
            self.assertEqual(out["leader_aggregates_written"], ["test::exact_match"])
            async with self.sf() as db:
                again = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=leader)
            self.assertEqual(again["leader_aggregates_written"], [])
        async with self.sf() as db:
            rows = (await db.execute(_select(EvalResult).where(
                EvalResult.experiment_id == leader, EvalResult.is_aggregate.is_(True)))).scalars().all()
        self.assertEqual(len(rows), 1)
        agg = rows[0]
        self.assertAlmostEqual(agg.pass_rate, 0.75)
        per_seed = agg.details["per_seed"]
        self.assertEqual([s["seed_value"] for s in per_seed], [1, 2, 3])
        self.assertEqual([s["experiment_id"] for s in per_seed], children)
        self.assertEqual(agg.details["n_succeeded"], 3)

    async def test_seed_group_that_disagrees_is_within_noise(self):
        pid = await self._project()
        leader, children = await self._seed_group(pid, [1, 2, 3])
        self.seed_scores = {children[0]: 0.35, children[1]: 0.08, children[2]: 0.12}
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=leader)
        self.assertEqual(out["headline"]["direction"], "improved")  # the mean says so…
        self.assertEqual(out["seed_evidence"]["verdict"], "within_noise")  # …the seeds don't agree
        self.assertFalse(out["seed_evidence"]["all_better"])

    async def test_seed_group_leader_is_eligible_without_its_own_weights(self):
        """The leader's output_dir is empty (it never trained) — the check
        used to skip it as "no_model_weights" and the group got no lift
        check at all."""
        pid = await self._project()
        async with self.sf() as db:
            leader = Experiment(project_id=pid, name="g", status=ExperimentStatus.COMPLETED,
                                training_mode=TrainingMode.SFT, base_model=BASE,
                                output_dir=str(self.root / "empty-leader"), seed_group_id=uuid4().hex, config={})
            db.add(leader)
            await db.commit()
            leader_id = leader.id
        self.assertIsNone(await self._skip_reason(leader_id))

    async def test_seed_group_job_title_names_the_seed_count(self):
        pid = await self._project()
        leader, _children = await self._seed_group(pid, [1, 2])
        started: dict = {}

        async def _fake_start_job(db, **kwargs):
            started.update(kwargs)
            return mock.Mock(id=77)

        with mock.patch("app.services.jobs_service.start_job", _fake_start_job):
            async with self.sf() as db:
                out = await svc.start_post_training_lift_job(db, project_id=pid, experiment_id=leader)
        self.assertEqual(out, {"started": True, "job_id": 77})
        self.assertIn(f"run #{leader} (2 seeds)", started["title"])

    async def test_second_run_reuses_fresh_baseline(self):
        pid = await self._project()
        first, second = await self._run(pid), await self._run(pid)
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)
        self.assertTrue(out["baseline_reused"])
        self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None, None])

    async def test_changing_the_row_cap_re_runs_the_base(self):
        """A base result scored on the default 100 rows is not paired with a whole-split fine-tuned eval."""
        pid = await self._project()
        first, second = await self._run(pid), await self._run(pid)
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            async with self.sf() as db:
                project = await db.get(Project, pid)
                project.runtime_config = {**(project.runtime_config or {}), "auto_lift_max_samples": "all"}
                await db.commit()
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)
        self.assertFalse(out["baseline_reused"])
        self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None, BASE, None])
        self.assertEqual(self.eval_calls[-1]["max_samples"], svc.WHOLE_SPLIT_MAX_SAMPLES)

    # ── base-result reuse across a re-stamped test file (content hash) ──

    def _write_split(self, pid: int, rows: list[dict], *, mtime_offset: float, manifest: dict | None = None) -> None:
        import json
        import os
        import time

        prep = Path(svc.settings.DATA_DIR) / "projects" / str(pid) / "prepared"
        prep.mkdir(parents=True, exist_ok=True)
        path = prep / "test.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (prep / "manifest.json").write_text(json.dumps(manifest or {"task_profile": "qa"}), encoding="utf-8")
        stamp = time.time() + mtime_offset
        os.utime(path, (stamp, stamp))

    async def _restamp_case(self, *, new_rows: list[dict], new_manifest: dict | None = None) -> dict:
        rows = [{"question": f"q{i}", "answer": f"a{i}", "_source_document_id": 1, "_source_document": "test.jsonl"}
                for i in range(3)]
        pid = await self._project()
        first, second = await self._run(pid), await self._run(pid)
        self.stamp_eval_input = True
        with mock.patch.object(svc.settings, "DATA_DIR", self.root / "data"), \
                mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            self._write_split(pid, rows, mtime_offset=-3600)
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            self.assertFalse(out["baseline_reused"])
            self.assertIsNone(out["baseline_reuse_basis"])
            # The test file is rewritten after the base eval (its mtime is newer).
            self._write_split(pid, new_rows or rows, mtime_offset=3600, manifest=new_manifest)
            async with self.sf() as db:
                return await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)

    async def test_restamped_test_file_with_the_same_rows_reuses_the_base(self):
        # A re-import re-stamps every row with the new document's id: same rows, new bytes and mtime.
        restamped = [{"question": f"q{i}", "answer": f"a{i}", "_source_document_id": 9, "_source_document": "new.jsonl"}
                     for i in range(3)]
        out = await self._restamp_case(new_rows=restamped)
        self.assertTrue(out["baseline_reused"])
        self.assertEqual(out["baseline_reuse_basis"], "content")
        self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None, None], "no second base eval")

    async def test_changed_test_rows_re_run_the_base(self):
        changed = [{"question": f"q{i}", "answer": f"other {i}"} for i in range(3)]
        out = await self._restamp_case(new_rows=changed)
        self.assertFalse(out["baseline_reused"])
        self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None, BASE, None])

    async def test_same_rows_with_changed_eval_settings_re_run_the_base(self):
        # The eval reads the prepared manifest too: a changed task profile / output schema is a new input.
        for manifest in ({"task_profile": "classification"},
                         {"task_profile": "qa", "output_schema": {"scoring_mode": "field_match"}}):
            self.eval_calls = []
            with self.subTest(manifest=manifest):
                out = await self._restamp_case(new_rows=[], new_manifest=manifest)
                self.assertFalse(out["baseline_reused"])
                self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None, BASE, None])

    async def _restored_snapshot_case(self, *, restored_rows: list[dict]) -> dict:
        rows_b = [{"question": f"q{i}", "answer": f"b{i}"} for i in range(3)]
        pid = await self._project()
        first, second = await self._run(pid), await self._run(pid)
        self.stamp_eval_input = True
        with mock.patch.object(svc.settings, "DATA_DIR", self.root / "data"), \
                mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            self._write_split(pid, rows_b, mtime_offset=-3600)
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            # "Make active" on an older version: copy2 restores the snapshot with its OLD mtime, so the
            # base result just recorded is newer than the live file.
            self._write_split(pid, restored_rows, mtime_offset=-7200)
            async with self.sf() as db:
                return await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)

    async def test_restored_older_snapshot_with_other_rows_re_runs_the_base(self):
        rows_a = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(3)]
        out = await self._restored_snapshot_case(restored_rows=rows_a)
        self.assertFalse(out["baseline_reused"], "a base scored on another test set must not be reused")
        self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None, BASE, None])

    async def test_restored_snapshot_with_the_same_rows_still_reuses_on_mtime(self):
        rows_b = [{"question": f"q{i}", "answer": f"b{i}"} for i in range(3)]
        out = await self._restored_snapshot_case(restored_rows=rows_b)
        self.assertTrue(out["baseline_reused"])
        self.assertEqual(out["baseline_reuse_basis"], "mtime")
        self.assertEqual([c["model_path"] for c in self.eval_calls], [BASE, None, None])

    async def test_undecodable_test_file_does_not_fail_the_lift_hash(self):
        pid = await self._project()
        with mock.patch.object(svc.settings, "DATA_DIR", self.root / "data"):
            prep = Path(svc.settings.DATA_DIR) / "projects" / str(pid) / "prepared"
            prep.mkdir(parents=True, exist_ok=True)
            # A lone surrogate (a truncated emoji, escaped) is valid JSON but not encodable UTF-8.
            (prep / "test.jsonl").write_text('{"question": "q\\ud83d", "answer": "a"}\n', encoding="utf-8")
            (prep / "manifest.json").write_text("{}", encoding="utf-8")
            self.assertIsInstance(svc._current_eval_input_sha256(pid), str)
            with mock.patch("app.services.dataset_service.split_content_hash", side_effect=UnicodeEncodeError(
                    "utf-8", "x", 0, 1, "surrogates not allowed")):
                self.assertIsNone(svc._current_eval_input_sha256(pid))

    async def test_fresh_base_result_is_reused_on_the_mtime_rule(self):
        pid = await self._project()
        first, second = await self._run(pid), await self._run(pid)
        with mock.patch("app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout):
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=first)
            async with self.sf() as db:
                out = await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=second)
        self.assertEqual(out["baseline_reuse_basis"], "mtime")

    async def test_ineligible_run_raises_with_reason(self):
        pid = await self._project()
        exp_id = await self._run(pid, config={"_runtime": {"backend": "simulate"}})
        async with self.sf() as db:
            with self.assertRaisesRegex(ValueError, "simulated_run"):
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=exp_id)

    async def test_start_job_never_raises_and_reports_skip(self):
        pid = await self._project()
        exp_id = await self._run(pid, config={"is_baseline": True})
        async with self.sf() as db:
            out = await svc.start_post_training_lift_job(db, project_id=pid, experiment_id=exp_id)
        self.assertEqual(out, {"started": False, "skipped_reason": "baseline_experiment"})

    # ── lift pairing ───────────────────────────────────────────────

    async def test_lift_ignores_other_base_models_baseline(self):
        pid = await self._project()
        other_run = await self._run(pid, base_model="Qwen/Qwen2.5-1.5B-Instruct")
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            async with self.sf() as db:
                await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=other_run)
        smol_run = await self._run(pid)
        async with self.sf() as db:
            db.add(EvalResult(
                experiment_id=smol_run, dataset_name="test", eval_type="exact_match",
                metrics={"exact_match": 0.5}, details={},
            ))
            await db.commit()
        async with self.sf() as db:
            summary = await compute_sft_lift_summary(db, pid, experiment_id=smol_run)
        self.assertEqual(summary["status"], "no_baseline")

    async def test_lift_can_be_pinned_to_an_older_run(self):
        pid = await self._project()
        first, second = await self._run(pid), await self._run(pid)
        with mock.patch(
            "app.services.evaluation_service.run_heldout_evaluation", self._fake_heldout
        ):
            for exp_id in (first, second):
                async with self.sf() as db:
                    await svc.run_post_training_lift_eval(db, project_id=pid, experiment_id=exp_id)
        async with self.sf() as db:
            pinned = await compute_sft_lift_summary(db, pid, experiment_id=first)
            latest = await compute_sft_lift_summary(db, pid)
        self.assertEqual(pinned["trained"]["experiment_id"], first)
        self.assertEqual(latest["trained"]["experiment_id"], second)
        async with self.sf() as db:
            baselines = (await db.execute(
                select(Experiment).where(Experiment.project_id == pid)
            )).scalars().all()
        self.assertEqual(sum(1 for e in baselines if (e.config or {}).get("is_baseline")), 1)


if __name__ == "__main__":
    unittest.main()
