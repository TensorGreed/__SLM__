"""Data intake says what it did (app fixes slice 4B).

S: the phone pattern catches spaced / parenthesised numbers; the redaction
   preview reports what PII redaction would change without writing anything;
   cleaning can keep chosen PII types and reports what it actually redacted /
   masked (a found-but-kept toxicity span is not "masked").
T: a project whose only upload is still pending is "in_progress", not
   "healthy".
U: a Hub import served from the local cache is recorded as ``cached`` (not
   ``live``) and still records the licence its card / dataset info states,
   without touching the network; a reused earlier import says so.

The Hub libraries are stubbed: nothing here touches the network.
"""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import settings
from app.database import async_session_factory
from app.main import app
from app.models.dataset import DocumentStatus, RawDocument
from app.services.cleaning_service import _cleaned_dir, detect_pii, redact_pii
from app.services.ingestion_service import get_or_create_raw_dataset, ingest_remote_dataset

_CM = TestClient(app)


def setUpModule() -> None:  # noqa: N802
    _CM.__enter__()


def tearDownModule() -> None:  # noqa: N802
    _CM.__exit__(None, None, None)


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.client = _CM
        resp = self.client.post("/api/projects", json={"name": f"intake-{uuid4().hex[:6]}", "description": ""})
        self.assertEqual(resp.status_code, 201, resp.text)
        self.pid = resp.json()["id"]
        self.base = f"/api/projects/{self.pid}"

    def seed_doc(self, filename: str, rows: list[dict] | None = None, *, status=DocumentStatus.ACCEPTED) -> int:
        folder = Path(settings.DATA_DIR) / "intake-tests" / str(self.pid)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / filename
        if rows is not None:
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        else:
            path.write_text("pending upload", encoding="utf-8")

        async def go() -> int:
            async with async_session_factory() as db:
                raw = await get_or_create_raw_dataset(db, self.pid)
                doc = RawDocument(dataset_id=raw.id, filename=filename, file_type=path.suffix.lstrip("."),
                                  file_path=str(path), source="upload", status=status, metadata_={})
                db.add(doc)
                raw.record_count += 1
                await db.commit()
                return doc.id

        return asyncio.run(go())


class PhonePatternTests(unittest.TestCase):
    def test_spaced_and_parenthesised_numbers_are_redacted_whole(self):
        for text in ("call (555) 123-4567 now", "555 - 123 - 4567", "+1 555.123.4567", "555 123 4567", "5551234567"):
            out = redact_pii(text)
            self.assertIn("[REDACTED_PHONE]", out, text)
            self.assertNotRegex(out, r"\d{3}", text)
            self.assertNotIn("(", out.replace("[REDACTED_PHONE]", ""), "no stray parenthesis left behind")

    def test_non_phone_numbers_are_not_phones(self):
        self.assertEqual(redact_pii("released 2024-11-30"), "released 2024-11-30")
        self.assertEqual([f["type"] for f in detect_pii("host 192.168.1.100")], ["ip_address"])
        self.assertEqual(redact_pii("ref x555-123-4567"), "ref x555-123-4567", "never starts mid-token")

    def test_types_limit_redaction(self):
        text = "mail a@b.com or call 555 123 4567"
        self.assertEqual(redact_pii(text, {"email"}), "mail [REDACTED_EMAIL] or call 555 123 4567")


ROWS = [
    {"question": "How do I reach support?", "answer": "Mail help@example.com or call (555) 123-4567."},
    {"question": "Opening hours?", "answer": "Nine to five, you idiot."},
    {"question": "Phone again?", "answer": "555 - 123 - 4567"},
]


class RedactionPreviewAndCleanTests(_Base):
    def test_preview_counts_what_would_change_and_writes_nothing(self):
        doc_id = self.seed_doc("faq.jsonl", ROWS)
        path = Path(settings.DATA_DIR) / "intake-tests" / str(self.pid) / "faq.jsonl"
        before = path.read_text(encoding="utf-8")
        resp = self.client.post(f"{self.base}/cleaning/redaction-preview", json={"document_ids": [doc_id]})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["by_type"], {"email": 1, "phone": 2})
        self.assertEqual((body["documents_changed"], body["rows_changed"], body["fields_changed"]), (1, 2, 2))
        self.assertEqual(body["rows_scanned"], 3)
        self.assertTrue(body["examples"])
        example = body["examples"][0]
        self.assertEqual((example["document_id"], example["filename"], example["field"]), (doc_id, "faq.jsonl", "answer"))
        self.assertIn("help@example.com", example["before"])
        self.assertIn("[REDACTED_EMAIL]", example["after"])
        self.assertEqual(path.read_text(encoding="utf-8"), before, "preview writes nothing")
        docs = {d["id"]: d for d in self.client.get(f"{self.base}/ingestion/documents").json()}
        self.assertFalse(docs[doc_id].get("chunk_count"), "not cleaned by the preview")

        only_email = self.client.post(
            f"{self.base}/cleaning/redaction-preview", json={"document_ids": [doc_id], "keep_pii_types": ["phone"]}
        ).json()
        self.assertEqual((only_email["by_type"], only_email["rows_changed"]), ({"email": 1}, 1))

    def test_preview_reads_unextracted_text_like_cleaning_and_rejects_unknown_types(self):
        # No .extracted.txt yet: cleaning would synthesize it from the file,
        # so the preview scans the same text (in memory, writing nothing).
        unread = self.seed_doc("notes.txt", None, status=DocumentStatus.PENDING)
        path = Path(settings.DATA_DIR) / "intake-tests" / str(self.pid) / "notes.txt"
        path.write_text("reach me at someone@example.org", encoding="utf-8")
        body = self.client.post(f"{self.base}/cleaning/redaction-preview", json={"document_ids": [unread]}).json()
        self.assertEqual(body["documents"][0]["status"], "text")
        self.assertEqual(body["by_type"], {"email": 1})
        self.assertFalse(path.with_suffix(".extracted.txt").exists(), "preview writes nothing")
        path.write_text("   ", encoding="utf-8")
        empty = self.client.post(f"{self.base}/cleaning/redaction-preview", json={"document_ids": [unread]}).json()
        self.assertEqual(empty["documents"][0]["status"], "not_processed")
        self.assertEqual(empty["matches"], 0)
        bad = self.client.post(
            f"{self.base}/cleaning/redaction-preview", json={"document_ids": [unread], "keep_pii_types": ["phon"]}
        )
        self.assertEqual(bad.status_code, 400, bad.text)

    def test_preview_drops_page_furniture_like_cleaning(self):
        doc_id = self.seed_doc("manual.txt", None)
        path = Path(settings.DATA_DIR) / "intake-tests" / str(self.pid) / "manual.txt"
        pages = [
            f"Contact desk@corp.example for copies\nBody text of page {i} about the topic at hand.\n"
            f"More body text here {'call 555 123 4567' if i == 2 else 'nothing else'}.\nPage {i} of 5"
            for i in range(1, 6)
        ]
        path.with_suffix(".extracted.txt").write_text("\n\f\n".join(pages), encoding="utf-8")
        on = self.client.post(f"{self.base}/cleaning/redaction-preview", json={"document_ids": [doc_id]}).json()
        self.assertEqual(on["by_type"], {"phone": 1}, "the repeated header is furniture: cleaning drops it")
        off = self.client.post(
            f"{self.base}/cleaning/redaction-preview", json={"document_ids": [doc_id], "remove_page_furniture": False}
        ).json()
        self.assertEqual(off["by_type"], {"email": 5, "phone": 1})

    def test_clean_keeps_chosen_types_and_reports_what_it_did(self):
        doc_id = self.seed_doc("faq.jsonl", ROWS)
        resp = self.client.post(
            f"{self.base}/cleaning/clean",
            json={"document_id": doc_id, "redact_pii": True, "keep_pii_types": ["phone"], "redact_toxicity": False},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        result = resp.json()
        self.assertTrue(result["pii_redacted"])
        self.assertEqual(result["pii_redacted_types"], ["email"])
        self.assertEqual(result["pii_kept_types"], ["phone"])
        self.assertEqual(len(result["toxicity_findings"]), 1, "found ...")
        self.assertFalse(result["toxicity_masked"], "... but not masked: masking was off")
        text = "".join(f.read_text(encoding="utf-8") for f in _cleaned_dir(self.pid).rglob("*.jsonl"))
        self.assertIn("[REDACTED_EMAIL]", text)
        self.assertIn("(555) 123-4567", text, "phone kept as chosen")
        self.assertIn("idiot", text)

        off = self.client.post(
            f"{self.base}/cleaning/clean", json={"document_id": doc_id, "redact_pii": False, "redact_toxicity": True}
        ).json()
        self.assertFalse(off["pii_redacted"])
        self.assertEqual(off["pii_kept_types"], ["email", "phone"])
        self.assertTrue(off["toxicity_masked"])


class SourcesVerdictTests(_Base):
    def test_a_lone_pending_upload_is_in_progress_not_healthy(self):
        self.seed_doc("notes.txt", None, status=DocumentStatus.PENDING)
        body = self.client.get(f"{self.base}/data-studio/sources").json()
        self.assertEqual(body["verdict"], "in_progress")
        self.assertEqual(body["totals"]["pending_documents"], 1)
        self.assertIn("sources_in_progress", {i["id"] for i in body["issues"]})

    def test_accepted_sources_are_healthy(self):
        self.seed_doc("faq.jsonl", ROWS)
        self.assertEqual(self.client.get(f"{self.base}/data-studio/sources").json()["verdict"], "healthy")


def _rows(n: int) -> list[dict]:
    return [{"instruction": f"row-{i}", "input": "", "output": f"out-{i}"} for i in range(n)]


class _Loaded(list):
    """A loaded dataset: iterable rows plus ``info.license``."""

    def __init__(self, rows, licence):
        super().__init__(rows)
        self.info = SimpleNamespace(license=licence)


def _no_network(*_a, **_k):
    raise AssertionError("a cached import must not ask the Hub")


class HubImportCacheTests(_Base):
    def ingest(self, identifier: str, **kw) -> dict:
        async def go():
            async with async_session_factory() as db:
                out = await ingest_remote_dataset(
                    db=db, project_id=self.pid, source_type="huggingface", identifier=identifier,
                    max_samples=10, use_saved_secrets=False, **kw,
                )
                await db.commit()
                return out

        return asyncio.run(go())

    def hf_source(self, locator: str) -> dict:
        sources = self.client.get(f"{self.base}/provenance/sources").json()["sources"]
        return next(s for s in sources if s["locator"] == locator)

    def test_offline_import_is_cached_and_keeps_the_loaded_licence(self):
        with mock.patch("datasets.load_dataset", return_value=_Loaded(_rows(12), "apache-2.0")), \
                mock.patch("datasets.config.HF_HUB_OFFLINE", True), \
                mock.patch("app.services.provenance_service.hf_cached_card_licence", return_value=None), \
                mock.patch("datasets.get_dataset_infos", side_effect=_no_network), \
                mock.patch("huggingface_hub.HfApi", side_effect=_no_network):
            out = self.ingest("toy/offline")
        self.assertEqual(out["source_mode"], "cached")
        self.assertEqual(self.hf_source("toy/offline")["licence"], "apache-2.0")

    def test_cache_fallback_warning_marks_cached_and_reads_the_cached_card(self):
        def load(identifier, **_kw):
            logging.getLogger("datasets.load").warning(
                f"Using the latest cached version of the dataset since {identifier} couldn't be found on the Hugging Face Hub"
            )
            return _rows(12)

        with tempfile.TemporaryDirectory() as tmp:
            card = Path(tmp) / "README.md"
            card.write_text("---\nlicense: cc-by-sa-4.0\n---\n# toy\n", encoding="utf-8")
            with mock.patch("datasets.load_dataset", side_effect=load), \
                    mock.patch("huggingface_hub.try_to_load_from_cache", return_value=str(card)), \
                    mock.patch("datasets.get_dataset_infos", side_effect=_no_network), \
                    mock.patch("huggingface_hub.HfApi", side_effect=_no_network):
                out = self.ingest("toy/cached-card")
        self.assertEqual(out["source_mode"], "cached")
        self.assertEqual(self.hf_source("toy/cached-card")["licence"], "cc-by-sa-4.0")

    def test_live_import_stays_live_and_a_repeat_reuses_the_earlier_rows(self):
        infos = {"default": SimpleNamespace(license="mit")}
        with mock.patch("datasets.load_dataset", return_value=_rows(12)), \
                mock.patch("app.services.provenance_service.hf_cached_card_licence", return_value=None), \
                mock.patch("datasets.get_dataset_infos", return_value=infos):
            first = self.ingest("toy/live")
        self.assertEqual(first["source_mode"], "live")
        self.assertEqual(self.hf_source("toy/live")["licence"], "mit")
        with mock.patch("datasets.load_dataset", side_effect=_no_network):
            again = self.ingest("toy/live")
        self.assertTrue(again["already_exists"])
        self.assertEqual(again["source_mode"], "cached")
        self.assertEqual(again["reused_document_id"], first["document_id"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


class KeptTypesAreHonouredTests(_Base):
    """The redaction choice is stored on the document; a type the preview
    never saw is still redacted (exclusion, not inclusion); Data Health and
    its autofix keep what the user kept."""

    def _meta(self, doc_id: int) -> dict:
        async def go() -> dict:
            async with async_session_factory() as db:
                return dict((await db.get(RawDocument, doc_id)).metadata_ or {})

        return asyncio.run(go())

    def _set_meta(self, doc_id: int, **values) -> None:
        async def go() -> None:
            async with async_session_factory() as db:
                doc = await db.get(RawDocument, doc_id)
                doc.metadata_ = {**(doc.metadata_ or {}), **values}
                await db.commit()

        asyncio.run(go())

    def test_unlisted_types_are_still_redacted_and_the_choice_is_stored(self):
        rows = [{"q": "x", "a": "mail a@b.com, call 555 123 4567, ssn 123-45-6789"}]
        doc_id = self.seed_doc("rows.jsonl", rows)
        result = self.client.post(
            f"{self.base}/cleaning/clean", json={"document_id": doc_id, "redact_pii": True, "keep_pii_types": ["phone"]}
        ).json()
        self.assertEqual(result["pii_redacted_types"], ["email", "ssn"])
        meta = self._meta(doc_id)
        self.assertEqual((meta["redact_pii"], meta["pii_keep_types"]), (True, ["phone"]))
        # A later clean that does not say keeps the stored choice.
        again = self.client.post(f"{self.base}/cleaning/clean", json={"document_id": doc_id, "redact_pii": True}).json()
        self.assertEqual(again["pii_kept_types"], ["phone"])
        reset = self.client.post(
            f"{self.base}/cleaning/clean", json={"document_id": doc_id, "redact_pii": True, "keep_pii_types": []}
        ).json()
        self.assertEqual(reset["pii_kept_types"], [])

    def test_data_health_and_autofix_keep_the_kept_types(self):
        doc_id = self.seed_doc("note.txt", None)
        path = Path(settings.DATA_DIR) / "intake-tests" / str(self.pid) / "note.txt"
        path.write_text("Mail a@b.com or call 555 123 4567 for the long answer to this question.", encoding="utf-8")
        cleaned = self.client.post(
            f"{self.base}/cleaning/clean", json={"document_id": doc_id, "redact_pii": True, "keep_pii_types": ["phone"]}
        )
        self.assertEqual(cleaned.status_code, 200, cleaned.text)
        findings = [{"type": "email", "match": "a@b.com", "position": 5}, {"type": "phone", "match": "555", "position": 20}]
        self._set_meta(doc_id, pii_findings=findings)
        health = self.client.get(f"{self.base}/data-health").json()
        signal = next(s for g in health["groups"] for s in g["signals"] if s["id"] == "cleaning.pii_unredacted")
        self.assertEqual(signal["severity"], "ok")
        self.assertIn("kept as you chose: phone", signal["headline"])
        preview = self.client.post(f"{self.base}/data-health/autofix/preview", json={"fix_kind": "redact_pii"})
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["would_apply_count"], 0)

        # Cleaned once with redaction off, the stored keep list still holds:
        # the autofix redacts the email and keeps the phone.
        off = self.client.post(f"{self.base}/cleaning/clean", json={"document_id": doc_id, "redact_pii": False})
        self.assertEqual(off.status_code, 200, off.text)
        self._set_meta(doc_id, pii_findings=findings)
        fixed = self.client.post(f"{self.base}/data-health/autofix", json={"fix_kind": "redact_pii"})
        self.assertEqual(fixed.status_code, 200, fixed.text)
        self.assertEqual(fixed.json()["applied_count"], 1)
        text = path.with_suffix(".cleaned.txt").read_text(encoding="utf-8")
        self.assertIn("[REDACTED_EMAIL]", text)
        self.assertIn("555 123 4567", text)
