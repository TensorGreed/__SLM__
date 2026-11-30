"""Slice 4A: an export serves like the scored model.

W: serve.py formats prompts the way held-out eval does (chat template unless the task builds its own
prompt) and binds HOST (default 127.0.0.1; the Dockerfile sets 0.0.0.0).
V: the opt-in Ollama smoke test (mocked transport -- never a real Ollama).
X: release-notes licences / row counts from the provenance ledger + prepared split counts.
S10-e: a generic model card for any Hugging Face export without a specialised one.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings
from app.database import Base, async_session_factory
from app.main import app
from app.models.dataset import Dataset, DatasetType, DocumentStatus, RawDocument
from app.models.experiment import Experiment, ExperimentStatus
from app.models.export import Export, ExportFormat, ExportStatus
from app.services import export_service
from app.services import ollama_smoke_service as smoke
from app.services import provenance_service as prov
from app.services.model_card_service import build_generic_model_card, evaluation_from_summary
from _job_wait import wait_for_jobs_idle

_CM = TestClient(app)


def setUpModule() -> None:  # noqa: N802
    _CM.__enter__()


def tearDownModule() -> None:  # noqa: N802
    _CM.__exit__(None, None, None)


def _load_script(fmt: ExportFormat, **kwargs) -> dict:
    ns: dict = {"__name__": "serve_under_test"}
    exec(compile(export_service._generate_inference_script(fmt, **kwargs), "serve.py", "exec"), ns)  # noqa: S102
    return ns


class _ChatTokenizer:
    chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False and add_generation_prompt is True
        return "".join(f"<|{m['role']}|>{m['content']}" for m in messages) + "<|assistant|>"


class ServeScriptTests(unittest.TestCase):
    def test_hf_and_onnx_wrap_the_prompt_in_the_chat_template_like_eval(self):
        for fmt in (ExportFormat.HUGGINGFACE, ExportFormat.DOCKER, ExportFormat.ONNX):
            ns = _load_script(fmt)
            req = ns["InferenceRequest"](prompt="What is 2+2?")
            self.assertEqual(ns["format_prompt"](req, _ChatTokenizer()), ("<|user|>What is 2+2?<|assistant|>", "chat_template", None), fmt)
            req = ns["InferenceRequest"](prompt="Q", system="Be brief.")
            self.assertEqual(ns["format_prompt"](req, _ChatTokenizer())[0], "<|system|>Be brief.<|user|>Q<|assistant|>")
            # An explicit raw request, or a tokenizer without a template: the prompt as written (eval's fallback).
            # The response says why it fell back.
            self.assertEqual(
                ns["format_prompt"](ns["InferenceRequest"](prompt="Q", raw=True), _ChatTokenizer()),
                ("Q", "raw", "the request asked for raw"),
            )
            self.assertEqual(
                ns["format_prompt"](ns["InferenceRequest"](prompt="Q", system="S"), object()),
                ("S\n\nQ", "raw", "the tokenizer has no chat template; sent as written"),
            )
            # Neither a prompt nor messages: 422, nothing generated.
            with self.assertRaises(ns["HTTPException"]) as ctx:
                ns["require_input"](ns["InferenceRequest"]())
            self.assertEqual(ctx.exception.status_code, 422)
            ns["require_input"](ns["InferenceRequest"](messages=[{"role": "user", "content": "hi"}]))
            dialogue = ns["InferenceRequest"](messages=[{"role": "user", "content": "hi"}])
            self.assertEqual(ns["format_prompt"](dialogue, object())[0], "user: hi\nassistant: ")
            # Greedy by default, as evaluated (was temperature 0.7 for HF).
            self.assertEqual(ns["InferenceRequest"]().temperature, 0.0)

    def test_task_that_builds_its_own_prompt_serves_raw_by_default(self):
        ns = _load_script(ExportFormat.HUGGINGFACE, chat_template=False)
        self.assertFalse(ns["APPLY_CHAT_TEMPLATE"])
        self.assertEqual(ns["format_prompt"](ns["InferenceRequest"](prompt="Label: x"), _ChatTokenizer()), ("Label: x", "raw", None))
        with mock.patch.dict("os.environ", {"CHAT_TEMPLATE": "off"}):
            self.assertFalse(_load_script(ExportFormat.HUGGINGFACE)["APPLY_CHAT_TEMPLATE"])

    def test_every_script_binds_host_env_default_loopback_and_dockerfile_opens_it(self):
        for fmt in ExportFormat:
            script = export_service._generate_inference_script(fmt)
            self.assertIn('host=os.getenv("HOST", "127.0.0.1")', script, fmt)
            self.assertNotIn('host="0.0.0.0"', script, fmt)
            self.assertIn("ENV HOST=0.0.0.0", export_service._generate_dockerfile(fmt), fmt)

    def test_builtin_serve_plan_passes_host_and_port_to_serve_py(self):
        from app.services import serve_service

        with tempfile.TemporaryDirectory() as tmp:
            plan = serve_service._build_builtin_template(
                run_dir=Path(tmp), export_format="huggingface", host="0.0.0.0", port=9001, prompt="hi",
            )
        self.assertIn("HOST=0.0.0.0 PORT=9001 python serve.py", plan["command"])
        self.assertEqual((plan["launch_spec"]["env"]["HOST"], plan["launch_spec"]["env"]["PORT"]), ("0.0.0.0", "9001"))
        self.assertFalse(any("adjust script" in n for n in plan["notes"]))

    def test_gguf_uses_the_files_chat_template_else_raw_completion(self):
        ns = _load_script(ExportFormat.GGUF, gguf_name="quantized_4bit.gguf", gguf_params={"num_predict": 64})
        calls: list = []

        class FakeLlama:
            def __init__(self, template):
                self.metadata = {"tokenizer.chat_template": template} if template else {}

            def create_chat_completion(self, **kw):
                calls.append(("chat", kw))
                return {"choices": [{"message": {"content": "four"}}], "usage": {"total_tokens": 9}}

            def __call__(self, prompt, **kw):
                calls.append(("raw", prompt, kw))
                return {"choices": [{"text": "four"}], "usage": {"total_tokens": 9}}

        ns["llm"] = FakeLlama("{{ x }}")
        out = asyncio.run(ns["generate"](ns["InferenceRequest"](prompt="2+2?", system="Be brief.")))
        self.assertEqual((out.text, out.prompt_format), ("four", "chat_template"))
        kind, kw = calls[-1]
        self.assertEqual(kind, "chat")
        self.assertEqual(kw["messages"], [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}])
        self.assertEqual((kw["max_tokens"], kw["temperature"]), (64, 0.0))
        ns["llm"] = FakeLlama(None)
        out = asyncio.run(ns["generate"](ns["InferenceRequest"](prompt="2+2?")))
        self.assertEqual((calls[-1][0], calls[-1][1], out.prompt_format), ("raw", "2+2?", "raw"))
        self.assertEqual(out.prompt_format_note, "the GGUF file carries no chat template; sent as written")
        with self.assertRaises(ns["HTTPException"]) as ctx:
            asyncio.run(ns["generate"](ns["InferenceRequest"](prompt="  ")))
        self.assertEqual(ctx.exception.status_code, 422)

    def test_chat_default_follows_the_eval_handler_rule(self):
        exp = SimpleNamespace(id=1, config={"task_type": "classification"})
        wraps = SimpleNamespace(profile_id="classification", wraps_own_prompt=lambda: True)
        plain = SimpleNamespace(profile_id="qa", wraps_own_prompt=lambda: False)
        target = "app.services.eval_task_handler_service.build_eval_context"
        with mock.patch(target, return_value=(SimpleNamespace(manifest={}), wraps)):
            self.assertFalse(export_service.serve_chat_template_default(1, exp)["apply"])
        with mock.patch(target, return_value=(SimpleNamespace(manifest={}), plain)):
            self.assertTrue(export_service.serve_chat_template_default(1, exp)["apply"])
        with mock.patch(target, side_effect=RuntimeError("no manifest")):
            self.assertTrue(export_service.serve_chat_template_default(1, exp)["apply"])


def _gguf_package(root: Path) -> Path:
    run_dir = root / f"run-{uuid4().hex[:6]}"
    (run_dir / "model").mkdir(parents=True)
    gguf = run_dir / "model" / "quantized_4bit.gguf"
    gguf.write_bytes(b"GGUF-test-bytes")
    export_service.write_gguf_decoding(
        run_dir, gguf, {"temperature": 0, "repeat_penalty": 1.0, "num_predict": 512}, "eval #3",
        template={"written": True, "family": "chatml", "lines": [
            'TEMPLATE """{{ .System }}\n{{ .Prompt }}"""', 'SYSTEM """You help."""', 'PARAMETER stop "<|im_end|>"',
        ]},
    )
    return run_dir


class _FakeOllama:
    def __init__(self, *, answer: str = "I can help with questions.", has_blob: bool = False,
                 create_error: Exception | None = None, delete_status: int = 200):
        self.answer, self.has_blob, self.calls = answer, has_blob, []
        self.create_error, self.delete_status = create_error, delete_status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.method in ("POST", "DELETE") and not path.startswith("/api/blobs") and request.content else None
        self.calls.append((request.method, path, body))
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.9.0"})
        if path.startswith("/api/blobs/"):
            if request.method == "HEAD":
                return httpx.Response(200 if self.has_blob else 404)
            request.read()
            return httpx.Response(201)
        if path == "/api/create":
            if self.create_error is not None:
                raise self.create_error
            return httpx.Response(200, json={"status": "success"})
        if path == "/api/generate":
            return httpx.Response(200, json={"response": self.answer, "eval_count": 7})
        if path == "/api/delete":
            return httpx.Response(self.delete_status)
        return httpx.Response(404)


class OllamaSmokeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_modelfile_parse(self):
        spec = smoke.parse_modelfile((_gguf_package(self.root) / "Modelfile").read_text())
        self.assertEqual(spec["from"], "./model/quantized_4bit.gguf")
        self.assertEqual(spec["template"], "{{ .System }}\n{{ .Prompt }}")
        self.assertEqual(spec["system"], "You help.")
        self.assertEqual(spec["parameters"], {"stop": ["<|im_end|>"], "temperature": 0, "repeat_penalty": 1.0, "num_predict": 512})

    def test_loads_asks_checks_and_removes_the_temporary_model(self):
        fake = _FakeOllama()
        run_dir = _gguf_package(self.root)
        result = asyncio.run(smoke.run_ollama_smoke_test(
            run_dir, prompt="Hello?", host="http://ollama.test:1", model_name="brewslm-smoke-t",
            transport=httpx.MockTransport(fake),
        ))
        self.assertTrue(result["ok"], result)
        self.assertEqual((result["prompt"], result["answer_excerpt"], result["deleted"]), ("Hello?", "I can help with questions.", True))
        self.assertIn("generate_s", result["timings"])
        steps = [(m, p.split("/sha256:")[0]) for m, p, _ in fake.calls]
        self.assertEqual(steps, [("GET", "/api/version"), ("HEAD", "/api/blobs"), ("POST", "/api/blobs"),
                                 ("POST", "/api/create"), ("POST", "/api/generate"), ("DELETE", "/api/delete")])
        create = fake.calls[3][2]
        self.assertEqual(list(create["files"]), ["quantized_4bit.gguf"])
        self.assertTrue(create["files"]["quantized_4bit.gguf"].startswith("sha256:"))
        self.assertEqual((create["template"], create["system"]), ("{{ .System }}\n{{ .Prompt }}", "You help."))
        self.assertEqual(fake.calls[4][2]["options"], {"num_predict": 128})
        self.assertEqual(fake.calls[5][2], {"model": "brewslm-smoke-t"})

    def test_empty_answer_fails_and_still_removes_the_model(self):
        fake = _FakeOllama(answer="  ", has_blob=True)
        result = asyncio.run(smoke.run_ollama_smoke_test(
            _gguf_package(self.root), host="http://ollama.test:1", transport=httpx.MockTransport(fake),
        ))
        self.assertFalse(result["ok"])
        self.assertIn("empty", result["message"])
        self.assertEqual(result["prompt"], smoke.DEFAULT_SMOKE_PROMPT)
        self.assertNotIn(("POST", "/api/blobs"), [(m, p.split("/sha256:")[0]) for m, p, _ in fake.calls])
        self.assertEqual(fake.calls[-1][1], "/api/delete")

    def test_unreachable_ollama_is_a_clear_message_and_nothing_else_runs(self):
        def refuse(request):
            raise httpx.ConnectError("refused", request=request)

        result = asyncio.run(smoke.run_ollama_smoke_test(
            _gguf_package(self.root), host="http://ollama.test:1", transport=httpx.MockTransport(refuse),
        ))
        self.assertFalse(result["ok"])
        self.assertEqual(result["stage"], "connect")
        self.assertIn("No Ollama reachable at http://ollama.test:1", result["message"])
        self.assertFalse(result["created"])

    def test_a_create_that_errors_is_still_cleaned_up_404_is_harmless(self):
        fake = _FakeOllama(create_error=httpx.ReadTimeout("slow"), delete_status=404)
        result = asyncio.run(smoke.run_ollama_smoke_test(
            _gguf_package(self.root), host="http://ollama.test:1", model_name="brewslm-smoke-x",
            transport=httpx.MockTransport(fake),
        ))
        self.assertFalse(result["ok"])
        self.assertFalse(result["created"])
        self.assertTrue(result["create_attempted"])
        self.assertEqual(fake.calls[-1][1], "/api/delete", "delete runs even though create errored")
        self.assertTrue(result["deleted"], "a 404 on delete means nothing was left behind")
        self.assertNotIn("ollama rm", result["message"])

    def test_a_failed_delete_names_the_model_and_host_and_drops_credentials(self):
        fake = _FakeOllama(delete_status=500)
        result = asyncio.run(smoke.run_ollama_smoke_test(
            _gguf_package(self.root), host="http://user:secret@ollama.test:1", model_name="brewslm-smoke-y",
            transport=httpx.MockTransport(fake),
        ))
        self.assertTrue(result["ok"])
        self.assertFalse(result["deleted"])
        self.assertIn("brewslm-smoke-y", result["message"])
        self.assertIn("ollama rm brewslm-smoke-y", result["message"])
        self.assertEqual(result["host"], "http://ollama.test:1")
        self.assertNotIn("secret", json.dumps(result))

    def test_configured_host_comes_from_ollama_host(self):
        with mock.patch.dict("os.environ", {"OLLAMA_HOST": "10.1.2.3:9999"}):
            self.assertEqual(smoke.configured_ollama_host(), "http://10.1.2.3:9999")


class SmokeEndpointTests(unittest.TestCase):
    def setUp(self):
        self.pid = _CM.post("/api/projects", json={"name": f"smoke-{uuid4().hex[:6]}", "description": ""}).json()["id"]
        self.out = settings.DATA_DIR / "exports-test" / uuid4().hex[:8]
        self.out.mkdir(parents=True)

    def _export(self, fmt: ExportFormat) -> int:
        run_dir = _gguf_package(self.out)

        async def go() -> int:
            async with async_session_factory() as db:
                exp = Experiment(project_id=self.pid, name="r", status=ExperimentStatus.COMPLETED, base_model="toy", config={})
                db.add(exp)
                await db.flush()
                export = Export(project_id=self.pid, experiment_id=exp.id, export_format=fmt, status=ExportStatus.COMPLETED,
                                output_path=str(self.out), manifest={"run_dir": run_dir.name})
                db.add(export)
                await db.commit()
                return export.id

        return asyncio.run(go())

    def test_endpoint_runs_the_smoke_test_and_keeps_the_result_on_the_manifest(self):
        eid = self._export(ExportFormat.GGUF)
        fake = _FakeOllama()
        real = smoke.run_ollama_smoke_test

        async def with_fake(run_dir, **kw):
            kw["transport"] = httpx.MockTransport(fake)
            return await real(run_dir, **kw)

        with mock.patch.object(smoke, "run_ollama_smoke_test", with_fake):
            res = _CM.post(f"/api/projects/{self.pid}/export/{eid}/smoke-test", json={"prompt": "Say hi"})
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertTrue(body["ok"], body)
        self.assertEqual((body["export_id"], body["prompt"]), (eid, "Say hi"))
        self.assertTrue(body["model"].startswith(f"brewslm-smoke-e{eid}-"))
        listed = {e["id"]: e for e in _CM.get(f"/api/projects/{self.pid}/export/list").json()}
        self.assertTrue(listed[eid]["manifest"]["smoke_test"]["ok"])

    def test_non_gguf_export_is_a_400(self):
        eid = self._export(ExportFormat.HUGGINGFACE)
        res = _CM.post(f"/api/projects/{self.pid}/export/{eid}/smoke-test", json={})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertEqual(_CM.post(f"/api/projects/{self.pid}/export/987654/smoke-test", json={}).status_code, 404)
        self.assertEqual(
            _CM.post(f"/api/projects/{self.pid}/export/{eid}/smoke-test?async_job=true", json={}).status_code, 400,
            "a bad request is refused before any Job starts",
        )

    def _run_async(self, fake: "_FakeOllama", eid: int) -> dict:
        real = smoke.run_ollama_smoke_test

        async def with_fake(run_dir, **kw):
            kw["transport"] = httpx.MockTransport(fake)
            return await real(run_dir, **kw)

        with mock.patch.object(smoke, "run_ollama_smoke_test", with_fake):
            res = _CM.post(f"/api/projects/{self.pid}/export/{eid}/smoke-test?async_job=true", json={"prompt": "Hi"})
            self.assertEqual(res.status_code, 202, res.text)
            job = res.json()
            self.assertEqual(job["kind"], "export_smoke_test")
            self.assertEqual(job["params"]["export_id"], eid)
            wait_for_jobs_idle(_CM)
        return _CM.get(f"/api/jobs/{job['id']}").json()

    def test_async_job_runs_the_smoke_test_and_records_it(self):
        eid = self._export(ExportFormat.GGUF)
        job = self._run_async(_FakeOllama(), eid)
        self.assertEqual(job["status"], "succeeded", job)
        self.assertTrue(job["result"]["ok"])
        listed = {e["id"]: e for e in _CM.get(f"/api/projects/{self.pid}/export/list").json()}
        self.assertTrue(listed[eid]["manifest"]["smoke_test"]["ok"])

    def test_async_job_fails_with_the_message_when_the_model_answers_nothing(self):
        eid = self._export(ExportFormat.GGUF)
        job = self._run_async(_FakeOllama(answer=" "), eid)
        self.assertEqual(job["status"], "failed", job)
        self.assertIn("empty", job["error"])
        listed = {e["id"]: e for e in _CM.get(f"/api/projects/{self.pid}/export/list").json()}
        self.assertFalse(listed[eid]["manifest"]["smoke_test"]["ok"], "the failed result is still recorded")


class ModelCardTests(unittest.TestCase):
    SUMMARY = {
        "experiment_id": 5, "dataset_name": "test", "evaluated_samples": 120, "eval_result_id": 77,
        "headline": {"metric_id": "exact_match", "baseline_value": 0.31, "trained_value": 0.52, "absolute_delta": 0.21},
        "evidence": {"n": 120, "ci_low": 0.12, "ci_high": 0.3, "verdict": "better", "better": 30, "worse": 5, "same": 85},
    }

    def test_card_has_warning_first_verdict_interval_and_link(self):
        evaluation = evaluation_from_summary(self.SUMMARY)
        card = build_generic_model_card(base_model="org/base-1b", task="qa", experiment_id=5, project_name="Demo",
                                        evaluation=evaluation, training_mode="sft", merged_adapter=True)
        self.assertTrue(card.startswith("---\nlibrary_name: transformers\npipeline_tag: text-generation\nbase_model: org/base-1b\n"))
        self.assertLess(card.index("For education and demonstration only"), card.index("## Model"))
        self.assertIn("expert", card)
        self.assertIn("| exact_match | 0.31 | 0.52 | +0.210 | +0.120 to +0.300 |", card)
        self.assertIn("**Verdict:** better than the base model", card)
        self.assertIn("120 paired rows", card)
        self.assertIn("https://brewslm.com", card)
        self.assertIn("apply_chat_template", card)
        self.assertIn("## Limitations", card)

    def test_rows_without_paired_evidence_are_not_called_paired(self):
        summary = {**self.SUMMARY, "evidence": {}}
        card = build_generic_model_card(base_model="org/base-1b", task="qa", evaluation=evaluation_from_summary(summary))
        self.assertIn("120 rows evaluated", card)
        self.assertNotIn("paired rows", card)

    def test_no_comparison_makes_no_score_claim(self):
        self.assertIsNone(evaluation_from_summary({"verdict": "not_evaluated", "headline": None}))
        card = build_generic_model_card(base_model="/local/path", task=None, evaluation=None, chat_template=False)
        self.assertIn("makes no score claim", card)
        self.assertNotIn("base_model:", card)
        self.assertIn("no chat template", card)


class ExportPackageTests(unittest.IsolatedAsyncioTestCase):
    """A full HF export on its own engine (the shared one is never touched)."""

    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._patch = mock.patch.object(settings, "DATA_DIR", self.root)
        self._patch.start()
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{self.root / 'x.db'}", future=True)
        self.sf = async_sessionmaker(self.engine, class_=AsyncSession, expire_on_commit=False)
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def asyncTearDown(self):
        await self.engine.dispose()
        self._patch.stop()
        self._tmp.cleanup()

    async def test_hf_export_carries_card_serving_licences_and_split_rows(self):
        from app.models.project import Project
        from app.services.export_service import create_export, run_export

        out = self.root / "run"
        (out / "model").mkdir(parents=True)
        (out / "model" / "config.json").write_text("{}")
        (out / "model" / "model.safetensors").write_bytes(b"w")
        async with self.sf() as db:
            project = Project(name=f"card-{uuid4().hex[:6]}", description="", base_model_name="org/toy-model")
            db.add(project)
            await db.flush()
            from_docs = await prov.create_source(db, project.id, kind="upload", title="Uploaded notes", locator="notes.jsonl")
            nothing = await prov.create_source(db, project.id, kind="url", title="Web pages", locator="https://example.com/")
            raw = Dataset(project_id=project.id, name="Raw", dataset_type=DatasetType.RAW)
            db.add(raw)
            await db.flush()
            db.add(RawDocument(dataset_id=raw.id, filename="notes.jsonl", file_type="jsonl", file_path="notes.jsonl",
                               source="upload", status=DocumentStatus.ACCEPTED, license_info="Apache-2.0",
                               data_source_id=from_docs.id))
            exp = Experiment(project_id=project.id, name="run", status=ExperimentStatus.COMPLETED,
                             base_model="org/toy-model", output_dir=str(out), config={})
            db.add(exp)
            await db.flush()
            prepared = self.root / "projects" / str(project.id) / "prepared"
            prepared.mkdir(parents=True)
            # An older prepared manifest: split counts, no per-source provenance.
            (prepared / "manifest.json").write_text(json.dumps({"splits": {"train": 8, "val": 1, "test": 2}}))
            export = await create_export(db, project.id, exp.id, ExportFormat.HUGGINGFACE)
            export = await run_export(db, project.id, export.id, run_smoke_tests=False)
            await db.commit()
        manifest = export.manifest or {}
        self.assertEqual(export.status, ExportStatus.COMPLETED, manifest.get("error"))
        run_dir = Path(export.output_path) / manifest["run_dir"]

        # S10-e: a generic card, no score claim without a comparison.
        card = (run_dir / "model" / "README.md").read_text()
        self.assertIn("For education and demonstration only", card)
        self.assertIn("makes no score claim", card)
        self.assertIn("base_model: org/toy-model", card)
        self.assertEqual(manifest["model_card"]["kind"], "generic")
        self.assertFalse(manifest["model_card"]["evaluated"])
        self.assertIn("model/README.md", {a["path"] for a in manifest["artifacts"]})

        # W: serving recorded + the script binds HOST.
        self.assertTrue(manifest["serving"]["chat_template"])
        self.assertIn('os.getenv("HOST", "127.0.0.1")', (run_dir / "serve.py").read_text())
        self.assertIn("ENV HOST=0.0.0.0", (run_dir / "Dockerfile").read_text())
        notes = (run_dir / "RELEASE_NOTES.md").read_text()
        self.assertIn("- Serving: `python serve.py` wraps each request in the model's chat template", notes)
        self.assertIn("- Model card: README.md (no held-out comparison recorded; no score claim)", notes)

        # X: licence from the documents, "not recorded" only when nothing recorded one; no fake 0/0/0.
        block = manifest["provenance"]
        by_title = {s["title"]: s for s in block["sources"]}
        self.assertEqual((by_title["Uploaded notes"]["licence"], by_title["Uploaded notes"]["licence_source"]),
                         ("Apache-2.0", "documents"))
        self.assertIsNone(by_title["Web pages"]["licence"])
        self.assertEqual(block["split_totals"], {"train": 8, "val": 1, "test": 2})
        self.assertFalse(block["per_source_counts"])
        self.assertIn("Uploaded notes (upload, notes.jsonl): licence Apache-2.0, from its documents", notes)
        self.assertIn("Web pages (url, https://example.com/): licence not recorded (not verified)", notes)
        self.assertIn("rows not recorded per source", notes)
        self.assertNotIn("rows train 0 / val 0 / test 0", notes)
        self.assertIn("- Rows in the splits: train 8 / val 1 / test 2 (the current prepared splits)", notes)
        _ = nothing

    async def test_recorded_source_that_no_longer_exists_keeps_its_rows_and_licence(self):
        from app.models.project import Project

        async with self.sf() as db:
            project = Project(name=f"gone-{uuid4().hex[:6]}", description="", base_model_name="org/toy-model")
            db.add(project)
            await db.flush()
            live = await prov.create_source(db, project.id, kind="predefined_split", title="Predefined train split")
            prepared = self.root / "projects" / str(project.id) / "prepared"
            prepared.mkdir(parents=True)
            (prepared / "manifest.json").write_text(json.dumps({"provenance": {
                "by_source": {
                    str(live.id): {"title": "Predefined train split", "licence": "CC-BY-4.0", "train": 30, "val": 0, "test": 0},
                    "99999": {"title": "Old import", "kind": "hf", "licence": "MIT", "train": 0, "val": 4, "test": 6},
                },
                "unattributed": {"train": 2, "val": 0, "test": 0},
            }}))
            block = await prov.export_provenance(db, project.id, None)
        by_title = {s["title"]: s for s in block["sources"]}
        self.assertEqual((by_title["Predefined train split"]["licence"], by_title["Predefined train split"]["licence_source"]),
                         ("CC-BY-4.0", "recorded"))
        self.assertEqual((by_title["Old import"]["val"], by_title["Old import"]["test"], by_title["Old import"]["current"]),
                         (4, 6, False))
        self.assertEqual(block["split_totals"], {"train": 32, "val": 4, "test": 6})
        self.assertEqual(block["licences"], {"CC-BY-4.0": 30, "MIT": 4})
        notes = prov.release_notes_section(block)
        self.assertIn("Old import (no longer in the project)", notes)
        self.assertIn("licence CC-BY-4.0, as recorded when the splits were prepared", notes)
        self.assertIn("- Rows not traced to a source: train 2 / val 0 / test 0", notes)


if __name__ == "__main__":
    unittest.main()
