"""D1 of the data-quality arc — aggregated Data Health Report.

Covers:
- Empty project: no documents → ingestion.no_documents block.
- Recipe-not-selected: shape.no_recipe_selected block.
- Per-group severity bubbling into the top-level `overall`.
- Cleaning signals fire when there are uploads but no cleaning yet.
- Plain-English + why-it-matters carries through every signal.
"""

from __future__ import annotations

import asyncio
import json
import os
import unittest
import uuid
from pathlib import Path

TEST_DB_PATH = Path(__file__).resolve().parent / "data_health.db"
TEST_DATA_DIR = Path(__file__).resolve().parent / "data_health_data"

os.environ["AUTH_ENABLED"] = "false"
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{TEST_DB_PATH.as_posix()}"
os.environ["DATA_DIR"] = TEST_DATA_DIR.as_posix()
os.environ["DEBUG"] = "false"
os.environ["DB_REQUIRE_ALEMBIC_HEAD"] = "false"
os.environ["ALLOW_SQLITE_AUTOCREATE"] = "true"

from fastapi.testclient import TestClient  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import async_session_factory  # noqa: E402
from app.main import app  # noqa: E402
from app.models.dataset import (  # noqa: E402
    Dataset, DatasetType, DocumentStatus, RawDocument,
)


def _signal_by_id(body: dict, signal_id: str) -> dict | None:
    for group in body["groups"]:
        for sig in group["signals"]:
            if sig["id"] == signal_id:
                return sig
    return None


def _all_signal_ids(body: dict) -> list[str]:
    return [s["id"] for g in body["groups"] for s in g["signals"]]


class DataHealthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings.AUTH_ENABLED = False
        settings.DATA_DIR = TEST_DATA_DIR.resolve()
        settings.ensure_dirs()
        for suffix in ("", "-shm", "-wal"):
            p = Path(f"{TEST_DB_PATH.as_posix()}{suffix}")
            if p.exists():
                p.unlink()
        TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls._cm = TestClient(app)
        cls.client = cls._cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._cm.__exit__(None, None, None)

    def _create_project(self, recipe_id: str | None = None) -> int:
        body: dict = {"name": f"dh-{uuid.uuid4().hex[:8]}"}
        resp = self.client.post("/api/projects", json=body)
        self.assertEqual(resp.status_code, 201, resp.text)
        pid = int(resp.json()["id"])
        if recipe_id:
            # Set the recipe on the project.
            async def _set():
                async with async_session_factory() as db:
                    from app.models.project import Project
                    proj = await db.get(Project, pid)
                    proj.selected_recipe = {"recipe_id": recipe_id}
                    await db.commit()
            asyncio.run(_set())
        return pid

    def _add_docs(
        self,
        project_id: int,
        *,
        statuses: list[DocumentStatus],
        cleaned: bool = False,
        with_pii: bool = False,
        pii_redacted: bool = False,
        with_dups: bool = False,
        quality_scores: list[float] | None = None,
    ) -> None:
        """Seed RawDocuments + their parent Dataset."""
        async def _add():
            async with async_session_factory() as db:
                ds = Dataset(
                    project_id=project_id,
                    name="raw",
                    dataset_type=DatasetType.RAW,
                    file_path="",
                    record_count=len(statuses),
                )
                db.add(ds)
                await db.flush()
                for i, status in enumerate(statuses):
                    meta: dict = {}
                    if cleaned:
                        meta["cleaned_path"] = f"/tmp/doc-{i}.cleaned.txt"
                        meta["text_hash"] = (
                            "duplicate-hash"
                            if (with_dups and i % 2 == 0)
                            else f"unique-{uuid.uuid4().hex[:8]}"
                        )
                        meta["pii_findings"] = (
                            [{"type": "email", "match": "a@b", "position": 0}] * 6
                            if with_pii
                            else []
                        )
                        if pii_redacted:
                            meta["redact_pii"] = True
                    quality = quality_scores[i] if quality_scores and i < len(quality_scores) else 0.7
                    db.add(RawDocument(
                        dataset_id=ds.id,
                        filename=f"doc-{i}.txt",
                        file_type="txt",
                        file_path=f"/tmp/doc-{i}.txt",
                        file_size_bytes=100,
                        source="upload",
                        sensitivity="internal",
                        status=status,
                        quality_score=quality if cleaned else None,
                        chunk_count=5 if cleaned else 0,
                        metadata_=meta,
                    ))
                await db.commit()
        asyncio.run(_add())

    # ── Tests ────────────────────────────────────────────────────

    def test_empty_project_returns_block_on_ingestion_and_shape(self):
        pid = self._create_project()
        resp = self.client.get(f"/api/projects/{pid}/data-health")
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        # Top-level overall = block because no docs + no recipe.
        self.assertEqual(body["overall"], "block")
        # Both block signals fire.
        no_docs = _signal_by_id(body, "ingestion.no_documents")
        self.assertIsNotNone(no_docs)
        assert no_docs is not None
        self.assertEqual(no_docs["severity"], "block")
        # Plain-English text is present (D1 contract).
        self.assertTrue(no_docs["plain_english"])
        self.assertTrue(no_docs["why_it_matters"])
        no_recipe = _signal_by_id(body, "shape.no_recipe_selected")
        self.assertIsNotNone(no_recipe)
        assert no_recipe is not None
        self.assertEqual(no_recipe["severity"], "block")

    def test_uploads_present_but_no_cleaning_warns(self):
        pid = self._create_project()
        self._add_docs(pid, statuses=[DocumentStatus.ACCEPTED] * 5, cleaned=False)
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        not_run = _signal_by_id(body, "cleaning.not_run")
        self.assertIsNotNone(not_run)
        assert not_run is not None
        self.assertEqual(not_run["severity"], "warn")
        # Parse-failure signal reports 0 errors as ok.
        parse = _signal_by_id(body, "ingestion.parse_failure_rate")
        self.assertEqual(parse["severity"], "ok")

    def test_parse_failure_rate_above_block_threshold_surfaces_warn(self):
        pid = self._create_project()
        # 6 errors / 20 docs = 30% > 25% block threshold.
        statuses = [DocumentStatus.ERROR] * 6 + [DocumentStatus.ACCEPTED] * 14
        self._add_docs(pid, statuses=statuses, cleaned=False)
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        parse = _signal_by_id(body, "ingestion.parse_failure_rate")
        self.assertIsNotNone(parse)
        assert parse is not None
        # At/above block threshold the signal severity is at least warn;
        # 30% above the 25% block bucket means it's escalated to block.
        self.assertEqual(parse["severity"], "block")
        self.assertEqual(parse["context"]["errored"], 6)
        # Plain-English mentions "couldn't be read" so a non-technical
        # reader knows what failed.
        self.assertIn("couldn't be read", parse["plain_english"])

    def test_pii_unredacted_fires_when_findings_exist_without_redact_flag(self):
        pid = self._create_project()
        self._add_docs(
            pid,
            statuses=[DocumentStatus.ACCEPTED] * 3,
            cleaned=True,
            with_pii=True,
            pii_redacted=False,
        )
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        pii = _signal_by_id(body, "cleaning.pii_unredacted")
        self.assertIsNotNone(pii)
        assert pii is not None
        # 6 findings/doc * 3 docs = 18 — above warn floor, below 50 block.
        self.assertEqual(pii["context"]["pii_findings"], 18)
        self.assertEqual(pii["severity"], "warn")

    def test_pii_redacted_surfaces_ok_when_flag_set(self):
        pid = self._create_project()
        self._add_docs(
            pid,
            statuses=[DocumentStatus.ACCEPTED] * 3,
            cleaned=True,
            with_pii=True,
            pii_redacted=True,
        )
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        pii = _signal_by_id(body, "cleaning.pii_unredacted")
        self.assertIsNotNone(pii)
        assert pii is not None
        self.assertEqual(pii["severity"], "ok")
        self.assertIn("redacted", pii["headline"].lower())

    def test_duplicate_chunks_detected_via_text_hash(self):
        pid = self._create_project()
        self._add_docs(
            pid,
            statuses=[DocumentStatus.ACCEPTED] * 10,
            cleaned=True,
            with_dups=True,  # every other doc shares "duplicate-hash"
        )
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        dup = _signal_by_id(body, "cleaning.duplicate_chunks")
        self.assertIsNotNone(dup)
        assert dup is not None
        # 5 docs share the same hash → 4 duplicates beyond the first.
        self.assertEqual(dup["context"]["duplicate_count"], 4)
        # 4/10 = 40% > 30% block threshold.
        self.assertEqual(dup["severity"], "block")

    def test_low_quality_docs_above_threshold_warn(self):
        pid = self._create_project()
        # 4 docs below quality threshold (0.3 < 0.4), 6 above. 40% > 30% block.
        scores = [0.3] * 4 + [0.8] * 6
        self._add_docs(
            pid,
            statuses=[DocumentStatus.ACCEPTED] * 10,
            cleaned=True,
            quality_scores=scores,
        )
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        lq = _signal_by_id(body, "cleaning.low_quality_docs")
        self.assertIsNotNone(lq)
        assert lq is not None
        self.assertEqual(lq["context"]["low_quality_count"], 4)
        self.assertEqual(lq["severity"], "block")

    def test_no_documents_signal_clears_when_dataset_import_seeded_labelled_rows(self):
        """A project ingested via dataset-import (classification corpora
        land here) has no ``RawDocument`` rows but real labelled-row
        Datasets. The ingestion signal must recognise that path and
        flip from ``block`` to ``ok`` — otherwise every classification
        project gets a permanent false-positive block."""
        pid = self._create_project()

        async def _seed_labelled():
            async with async_session_factory() as db:
                # Mimics dataset-import: writes a SYNTHETIC Dataset
                # with record_count populated, but no RawDocument rows.
                ds = Dataset(
                    project_id=pid,
                    name="dataset-import",
                    dataset_type=DatasetType.SYNTHETIC,
                    file_path=f"/tmp/dataset-import-{pid}.jsonl",
                    record_count=4_000,
                )
                db.add(ds)
                await db.commit()
        asyncio.run(_seed_labelled())

        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        sig = _signal_by_id(body, "ingestion.no_documents")
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig["severity"], "ok")
        self.assertEqual(sig["context"]["labelled_row_count"], 4_000)
        self.assertEqual(sig["context"]["ingest_path"], "dataset_import")
        # The headline should mention the row count so a glance at
        # the panel tells the user the import landed.
        self.assertIn("4000", sig["headline"])

    def test_no_documents_block_persists_when_neither_path_has_data(self):
        """Empty project (no RawDocuments AND no dataset-import rows) →
        still ``block``. The fix only relaxes the signal when there's
        actual labelled-row content."""
        pid = self._create_project()
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        sig = _signal_by_id(body, "ingestion.no_documents")
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig["severity"], "block")

    def test_overall_aggregates_to_worst_severity(self):
        """A single block signal anywhere → overall=block. A single warn
        with no blocks → overall=warn. All ok → overall=ok."""
        pid = self._create_project()  # no docs, no recipe — both block
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        self.assertEqual(body["overall"], "block")
        # Severity summary reflects the actual counts.
        self.assertGreaterEqual(body["severity_summary"]["block"], 2)


    # ── Train ↔ gold leakage ─────────────────────────────────────

    def _add_jsonl_dataset(
        self,
        project_id: int,
        dataset_type: DatasetType,
        rows: list[dict],
    ) -> None:
        """Write ``rows`` to a JSONL file under DATA_DIR and register a
        Dataset row pointing at it — mirrors how dataset-prep / import
        land train + gold splits on disk."""
        out_dir = TEST_DATA_DIR / f"proj-{project_id}"
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{dataset_type.value}-{uuid.uuid4().hex[:8]}.jsonl"
        path = out_dir / fname
        with path.open("w", encoding="utf-8") as fp:
            for row in rows:
                fp.write(json.dumps(row) + "\n")

        async def _add():
            async with async_session_factory() as db:
                db.add(Dataset(
                    project_id=project_id,
                    name=dataset_type.value,
                    dataset_type=dataset_type,
                    file_path=str(path),
                    record_count=len(rows),
                ))
                await db.commit()
        asyncio.run(_add())

    def test_leakage_block_when_gold_test_rows_in_train(self):
        """Gold-test rows that are exact copies of training rows →
        leakage.gold_train_overlap block, overall block, headline calls
        out GOLD_TEST."""
        pid = self._create_project()
        shared = [{"input": f"customer ticket number {i} about a refund request"}
                  for i in range(8)]
        self._add_jsonl_dataset(pid, DatasetType.TRAIN, shared)
        # All 5 gold-test rows are copied straight out of the train set.
        self._add_jsonl_dataset(pid, DatasetType.GOLD_TEST, shared[:5])

        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        sig = _signal_by_id(body, "leakage.gold_train_overlap")
        self.assertIsNotNone(sig, _all_signal_ids(body))
        assert sig is not None
        self.assertEqual(sig["severity"], "block")
        self.assertEqual(sig["context"]["leaked"], 5)
        self.assertEqual(sig["context"]["per_split"]["gold_test"]["leaked"], 5)
        self.assertIn("final answer key", sig["headline"])
        self.assertEqual(body["overall"], "block")
        # Honest contract: plain-English + why carry through.
        self.assertTrue(sig["plain_english"])
        self.assertTrue(sig["why_it_matters"])
        # No unsafe one-click delete offered.
        self.assertIsNone(sig["autofix_kind"])

    def test_leakage_detects_near_duplicate_paraphrase(self):
        """A gold row that's a one-word paraphrase of a train row
        (Jaccard ≥ 0.9) is caught as a near-duplicate leak — the sneaky
        synthetic-paraphrase case, not just exact copies."""
        pid = self._create_project()
        base = "the quick brown fox jumps over the lazy dog near the river"
        train = [{"input": base}] + [
            {"input": f"unrelated training sentence number {i} entirely"}
            for i in range(9)
        ]
        self._add_jsonl_dataset(pid, DatasetType.TRAIN, train)
        # One extra token → near-duplicate, not exact.
        self._add_jsonl_dataset(
            pid, DatasetType.GOLD_DEV, [{"input": base + " bank"}]
        )

        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        sig = _signal_by_id(body, "leakage.gold_train_overlap")
        self.assertIsNotNone(sig, _all_signal_ids(body))
        assert sig is not None
        self.assertEqual(sig["context"]["leaked"], 1)
        self.assertEqual(
            sig["context"]["examples"][0]["match_kind"], "near_duplicate"
        )

    def test_no_leakage_when_gold_disjoint_from_train(self):
        """Disjoint gold + train → leakage.no_overlap ok signal, not the
        overlap signal."""
        pid = self._create_project()
        self._add_jsonl_dataset(pid, DatasetType.TRAIN, [
            {"input": f"training example {i} talking about widgets"}
            for i in range(10)
        ])
        self._add_jsonl_dataset(pid, DatasetType.GOLD_TEST, [
            {"input": f"held out gold example {i} about gadgets"}
            for i in range(5)
        ])

        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        self.assertIsNone(_signal_by_id(body, "leakage.gold_train_overlap"))
        ok_sig = _signal_by_id(body, "leakage.no_overlap")
        self.assertIsNotNone(ok_sig, _all_signal_ids(body))
        assert ok_sig is not None
        self.assertEqual(ok_sig["severity"], "ok")

    def test_leakage_self_hides_without_both_sides(self):
        """No leakage signal at all when there's a gold set but no
        training corpus (or vice-versa) — the absence is flagged by
        other groups, not by a misleading 'all clear'."""
        pid = self._create_project()
        # Gold only, no train/cleaned/synthetic.
        self._add_jsonl_dataset(pid, DatasetType.GOLD_TEST, [
            {"input": f"gold only example {i}"} for i in range(5)
        ])
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        ids = _all_signal_ids(body)
        self.assertNotIn("leakage.gold_train_overlap", ids)
        self.assertNotIn("leakage.no_overlap", ids)

    def test_prepared_split_val_in_train_blocks(self):
        """Validation rows copied straight out of the train split →
        leakage.split_overlap block, per-pair val_in_train recorded,
        worst-pair named in the headline."""
        pid = self._create_project()
        train = [{"input": f"prepared training row {i} about shipping"}
                 for i in range(10)]
        self._add_jsonl_dataset(pid, DatasetType.TRAIN, train)
        # All 5 val rows are also in train → 100% of val leaks.
        self._add_jsonl_dataset(pid, DatasetType.VALIDATION, train[:5])

        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        sig = _signal_by_id(body, "leakage.split_overlap")
        self.assertIsNotNone(sig, _all_signal_ids(body))
        assert sig is not None
        self.assertEqual(sig["severity"], "block")
        self.assertEqual(sig["context"]["per_pair"]["val_in_train"]["leaked"], 5)
        self.assertIn("val rows also in train", sig["headline"])
        # Drill-down example carries source + matched excerpt.
        ex = sig["context"]["examples"][0]
        self.assertEqual(ex["source"], "train")
        self.assertEqual(ex["split"], "val")
        self.assertTrue(ex["matched_excerpt"])
        self.assertEqual(body["overall"], "block")

    def test_prepared_split_test_in_val_detected(self):
        """Test rows shared with validation (train disjoint) → the
        val↔test pair is what fires, not train↔test."""
        pid = self._create_project()
        self._add_jsonl_dataset(pid, DatasetType.TRAIN, [
            {"input": f"unique train row {i} on returns"} for i in range(10)
        ])
        val = [{"input": f"shared eval row {i} on cancellations"}
               for i in range(6)]
        self._add_jsonl_dataset(pid, DatasetType.VALIDATION, val)
        self._add_jsonl_dataset(pid, DatasetType.TEST, val[:3])

        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        sig = _signal_by_id(body, "leakage.split_overlap")
        self.assertIsNotNone(sig, _all_signal_ids(body))
        assert sig is not None
        self.assertEqual(sig["context"]["per_pair"]["test_in_val"]["leaked"], 3)
        self.assertEqual(sig["context"]["per_pair"]["test_in_train"]["leaked"], 0)

    def test_prepared_splits_disjoint_emit_ok(self):
        pid = self._create_project()
        self._add_jsonl_dataset(pid, DatasetType.TRAIN, [
            {"input": f"train {i} alpha"} for i in range(10)])
        self._add_jsonl_dataset(pid, DatasetType.VALIDATION, [
            {"input": f"val {i} beta"} for i in range(5)])
        self._add_jsonl_dataset(pid, DatasetType.TEST, [
            {"input": f"test {i} gamma"} for i in range(5)])

        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        self.assertIsNone(_signal_by_id(body, "leakage.split_overlap"))
        ok_sig = _signal_by_id(body, "leakage.splits_held_out")
        self.assertIsNotNone(ok_sig, _all_signal_ids(body))
        assert ok_sig is not None
        self.assertEqual(ok_sig["severity"], "ok")

    def test_prepared_split_self_hides_with_single_split(self):
        """Only a train split → no pair to compare → no split signal."""
        pid = self._create_project()
        self._add_jsonl_dataset(pid, DatasetType.TRAIN, [
            {"input": f"train only {i}"} for i in range(8)])
        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        ids = _all_signal_ids(body)
        self.assertNotIn("leakage.split_overlap", ids)
        self.assertNotIn("leakage.splits_held_out", ids)

    def test_leakage_below_block_fraction_warns_not_blocks(self):
        """A small leak (< 10% of gold) is a loud warning, not a hard
        block — but it never silently passes."""
        pid = self._create_project()
        train = [{"input": f"training row {i} about onboarding flows"}
                 for i in range(40)]
        self._add_jsonl_dataset(pid, DatasetType.TRAIN, train)
        # 1 leaked of 20 gold = 5% < 10% block fraction.
        gold = [{"input": "training row 0 about onboarding flows"}] + [
            {"input": f"clean held out gold {i} about billing"}
            for i in range(19)
        ]
        self._add_jsonl_dataset(pid, DatasetType.GOLD_DEV, gold)

        body = self.client.get(f"/api/projects/{pid}/data-health").json()
        sig = _signal_by_id(body, "leakage.gold_train_overlap")
        self.assertIsNotNone(sig, _all_signal_ids(body))
        assert sig is not None
        self.assertEqual(sig["severity"], "warn")
        self.assertEqual(sig["context"]["leaked"], 1)


class QuestionSideLeakageTests(unittest.TestCase):
    """App fixes slice 1 (O): a held-out row that asks a training question with a reworded answer
    is flagged; whole-row matching alone missed it."""

    TRAIN = [
        {"question": "How do I reset my password?", "answer": "Open Settings, Security, click Reset password; a link arrives by email."},
        {"question": "Where can I download my invoice?", "answer": "Billing, History, then click any row for the PDF."},
    ]

    def test_gold_scan_flags_a_question_only_overlap(self):
        from app.services.data_health_service import _scan_leakage_rows

        gold = {"gold_dev": [], "gold_test": [
            {"question": "How do I reset my password?", "answer": "Security settings hold a reset button that emails a one-time link."},
            {"question": "What payment methods are accepted for annual plans?", "answer": "Cards and invoices."},
        ]}
        scan = _scan_leakage_rows(self.TRAIN, gold)
        self.assertEqual(scan["total_leaked"], 1)
        self.assertEqual(scan["question_leaked"], 1)
        self.assertEqual(scan["test_leaked"], 1)
        self.assertEqual(scan["examples"][0]["match_kind"], "question_exact")
        self.assertEqual(scan["examples"][0]["matched_excerpt"], "How do I reset my password?")

    def test_split_scan_flags_a_question_only_overlap(self):
        from app.services.data_health_service import _scan_prepared_split_pairs

        test = [{"question": "how do I reset my password", "answer": "A different wording of the answer entirely here."}]
        scan = _scan_prepared_split_pairs({"train": self.TRAIN, "val": [], "test": test})
        self.assertEqual(scan["total_leaked"], 1)
        self.assertEqual(scan["question_leaked"], 1)
        self.assertEqual(scan["per_pair"]["test_in_train"]["question_leaked"], 1)

    def test_rows_without_a_question_field_are_not_question_matched(self):
        from app.services.data_health_service import _scan_prepared_split_pairs

        train = [{"prompt": "Summarise the following text.", "response": "A short summary of one thing."}]
        test = [{"prompt": "Summarise the following text.", "response": "Something else, entirely unrelated words."}]
        scan = _scan_prepared_split_pairs({"train": train, "val": [], "test": test})
        self.assertEqual(scan["question_leaked"], 0)

    def test_templated_questions_over_different_passages_are_not_leaks(self):
        """Review round: the same question over a different passage is a different example."""
        from app.services.data_health_service import _scan_leakage_rows, _scan_prepared_split_pairs

        q = "What is the total amount due?"
        train = [
            {"question": q, "context": f"Statement {i}: amount due {i * 10} units.", "answer": f"{i * 10} units"}
            for i in range(1, 6)
        ]
        test = [
            {"question": q, "context": "Statement 99: amount due 990 units.", "answer": "990 units"},
            {"question": q, "context": "Statement 98: amount due 980 units.", "answer": "980 units"},
        ]
        self.assertEqual(_scan_prepared_split_pairs({"train": train, "val": [], "test": test})["question_leaked"], 0)
        self.assertEqual(_scan_leakage_rows(train, {"gold_test": test})["question_leaked"], 0)

    def test_question_over_a_different_input_passage_is_not_a_leak_even_once(self):
        from app.services.data_health_service import _scan_prepared_split_pairs

        train = [{"input": {"question": "Who signed it?", "document": "Letter A, signed by the clerk."}, "answer": "The clerk"}]
        test = [{"input": {"question": "Who signed it?", "document": "Letter B, signed by the mayor."}, "answer": "The mayor"}]
        self.assertEqual(_scan_prepared_split_pairs({"train": train, "val": [], "test": test})["question_leaked"], 0)

    def test_question_asked_by_many_train_rows_is_a_template(self):
        from app.services.data_health_service import _scan_prepared_split_pairs

        train = [{"question": "Summarize this ticket.", "answer": f"Summary number {i} of a ticket."} for i in range(3)]
        test = [{"question": "Summarize this ticket.", "answer": "An unrelated summary with other words."}]
        self.assertEqual(_scan_prepared_split_pairs({"train": train, "val": [], "test": test})["question_leaked"], 0)

    def test_repeated_faq_question_without_context_is_still_flagged(self):
        from app.services.data_health_service import _scan_prepared_split_pairs

        test = [{"question": "Where can I download my invoice?", "answer": "Go to Billing > History; each row has a PDF."}]
        scan = _scan_prepared_split_pairs({"train": self.TRAIN, "val": [], "test": test})
        self.assertEqual(scan["question_leaked"], 1)
        # Same question with the SAME context is still a leak.
        train = [{"question": "Who signed it?", "context": "Letter A, signed by the clerk.", "answer": "The clerk"}]
        same = [{"question": "Who signed it?", "context": "Letter A, signed by the clerk.", "answer": "It was the clerk."}]
        self.assertEqual(_scan_prepared_split_pairs({"train": train, "val": [], "test": same})["question_leaked"], 1)


if __name__ == "__main__":
    unittest.main()
