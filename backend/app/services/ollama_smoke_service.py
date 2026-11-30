"""Opt-in smoke test of a GGUF export through Ollama: load the packaged model, ask it one prompt, check
the answer is not empty, then remove the temporary model.

Uses the Ollama host BrewSLM is configured with (``OLLAMA_HOST``, the synthetic-data backend's host);
never runs on its own (the Ship page's "Run smoke test" button / ``POST .../export/{id}/smoke-test``).
Steps over Ollama's HTTP API: ``GET /api/version`` (reachable?), the GGUF uploaded as a blob
(``HEAD`` / ``POST /api/blobs/sha256:<digest>``, skipped when Ollama already has it), ``POST /api/create``
with the package's ``Modelfile`` settings (``TEMPLATE`` / ``SYSTEM`` / ``PARAMETER``), ``POST
/api/generate`` (one prompt, not streamed), and ``DELETE /api/delete`` -- always, once ``/api/create``
was attempted (a create that timed out or errored may still have made the model; a 404 on delete is
harmless and counts as removed). ``transport`` is injectable (tests use ``httpx.MockTransport``; no real Ollama)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

DEFAULT_SMOKE_PROMPT = "Reply with one short sentence: what can you help with?"
SMOKE_MAX_NEW_TOKENS = 128
ANSWER_EXCERPT_CHARS = 400
_CHUNK = 1024 * 1024


def configured_ollama_host() -> str:
    """``OLLAMA_HOST`` as BrewSLM reads it (default ``http://localhost:11434``), with a scheme."""
    from app.services.synth_backends.ollama import DEFAULT_OLLAMA_HOST

    host = str(os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).strip().rstrip("/")
    if not re.match(r"^https?://", host):
        host = f"http://{host}"
    return host


def display_host(host: str) -> str:
    """``host`` without any ``user:pass@`` part -- what is saved on the manifest and shown."""
    return re.sub(r"^(https?://)[^/@]*@", r"\1", str(host or ""))


def parse_modelfile(text: str) -> dict[str, Any]:
    """``{from, template, system, parameters}`` of a Modelfile BrewSLM wrote (``write_gguf_decoding``):
    ``FROM`` (JSON-quoted or bare), ``TEMPLATE`` / ``SYSTEM`` in triple quotes, ``PARAMETER`` lines
    (``stop`` collected into a list; numbers parsed)."""
    out: dict[str, Any] = {"from": None, "template": None, "system": None, "parameters": {}}
    for key in ("TEMPLATE", "SYSTEM"):
        m = re.search(rf'^{key}\s+"""(.*?)"""', text, re.S | re.M)
        if m:
            out[key.lower()] = m.group(1)
    stripped = re.sub(r'^(TEMPLATE|SYSTEM)\s+""".*?"""', "", text, flags=re.S | re.M)
    params: dict[str, Any] = {}
    for line in stripped.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("FROM "):
            raw = line[5:].strip()
            try:
                out["from"] = json.loads(raw) if raw.startswith('"') else raw
            except ValueError:
                out["from"] = raw.strip('"')
            continue
        m = re.match(r"^PARAMETER\s+(\S+)\s+(.+)$", line, re.I)
        if not m:
            continue
        name, raw = m.group(1), m.group(2).strip()
        value: Any
        if raw.startswith('"'):
            try:
                value = json.loads(raw)
            except ValueError:
                value = raw.strip('"')
        else:
            try:
                value = int(raw)
            except ValueError:
                try:
                    value = float(raw)
                except ValueError:
                    value = raw
        if name == "stop":
            params.setdefault("stop", []).append(value)
        else:
            params[name] = value
    out["parameters"] = params
    return out


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def _file_chunks(path: Path):
    with path.open("rb") as handle:
        while True:
            chunk = await asyncio.to_thread(handle.read, _CHUNK)
            if not chunk:
                break
            yield chunk


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict) and body.get("error"):
            return str(body["error"])[:300]
    except ValueError:
        pass
    return (resp.text or f"HTTP {resp.status_code}")[:300]


async def run_ollama_smoke_test(
    run_dir: Path,
    *,
    prompt: str | None = None,
    host: str | None = None,
    model_name: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    progress: Callable[[float, str], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Smoke-test one GGUF export folder. Never raises for an Ollama problem: the result says what
    failed (``ok`` False, ``stage``, ``message``). ``progress(fraction, message)`` hears each stage
    (the ``export_smoke_test`` Job publishes it). The saved / shown host never carries credentials."""
    host = (host or configured_ollama_host()).rstrip("/")
    shown = display_host(host)

    async def report(fraction: float, message: str) -> None:
        if progress is not None:
            await progress(fraction, message)

    prompt = str(prompt or "").strip() or DEFAULT_SMOKE_PROMPT
    name = model_name or f"brewslm-smoke-{uuid.uuid4().hex[:10]}"
    started = time.monotonic()
    result: dict[str, Any] = {
        "ok": False, "stage": "package", "host": shown, "model": name, "prompt": prompt,
        "answer_excerpt": None, "answer_chars": 0, "timings": {}, "created": False,
        "create_attempted": False, "deleted": None,
        "message": "", "ran_at": datetime.now(timezone.utc).isoformat(),
    }

    def finish(message: str, *, ok: bool = False) -> dict[str, Any]:
        result["ok"] = ok
        result["message"] = message
        result["timings"]["total_s"] = round(time.monotonic() - started, 2)
        return result

    modelfile = run_dir / "Modelfile"
    if not modelfile.is_file():
        return finish("This export has no Modelfile; the smoke test runs a GGUF export through Ollama.")
    spec = parse_modelfile(modelfile.read_text(encoding="utf-8"))
    gguf = (run_dir / str(spec.get("from") or "")).resolve() if spec.get("from") else None
    if gguf is None or not gguf.is_file() or not gguf.resolve().is_relative_to(run_dir.resolve()):
        return finish("The Modelfile's FROM does not name a GGUF file inside this export.")

    async with httpx.AsyncClient(base_url=host, transport=transport, timeout=httpx.Timeout(30.0)) as client:
        result["stage"] = "connect"
        await report(0.05, f"Connecting to Ollama at {shown}")
        try:
            version = await client.get("/api/version", timeout=5.0)
            version.raise_for_status()
            result["ollama_version"] = (version.json() or {}).get("version")
        except (httpx.HTTPError, ValueError) as exc:
            return finish(
                f"No Ollama reachable at {shown} ({type(exc).__name__}). Start Ollama there, or point "
                "OLLAMA_HOST at a running one, then run the smoke test again."
            )

        result["stage"] = "upload"
        await report(0.15, "Uploading the GGUF")
        t0 = time.monotonic()
        try:
            digest = "sha256:" + await asyncio.to_thread(_sha256, gguf)
            head = await client.head(f"/api/blobs/{digest}")
            if head.status_code != 200:
                up = await client.post(
                    f"/api/blobs/{digest}", content=_file_chunks(gguf), timeout=httpx.Timeout(600.0),
                )
                if up.status_code >= 400:
                    return finish(f"Ollama refused the GGUF upload: {_error_text(up)}")
        except httpx.HTTPError as exc:
            return finish(f"Uploading the GGUF to Ollama failed: {exc}")
        result["timings"]["upload_s"] = round(time.monotonic() - t0, 2)

        try:
            result["stage"] = "create"
            await report(0.5, f"Loading the temporary model {name}")
            t0 = time.monotonic()
            body: dict[str, Any] = {"model": name, "files": {gguf.name: digest}, "stream": False}
            for key in ("template", "system"):
                if spec.get(key):
                    body[key] = spec[key]
            if spec.get("parameters"):
                body["parameters"] = spec["parameters"]
            # Marked before the POST: a create that times out or errors may still have made the
            # model, so the finally-block always tries to remove it.
            result["create_attempted"] = True
            try:
                created = await client.post("/api/create", json=body, timeout=httpx.Timeout(600.0))
            except httpx.HTTPError as exc:
                return finish(f"Creating the temporary Ollama model failed: {exc}")
            if created.status_code >= 400:
                return finish(f"Ollama could not create the temporary model: {_error_text(created)}")
            result["created"] = True
            result["timings"]["create_s"] = round(time.monotonic() - t0, 2)

            result["stage"] = "generate"
            await report(0.7, "Asking the test prompt")
            t0 = time.monotonic()
            num_predict = spec.get("parameters", {}).get("num_predict")
            options = {"num_predict": min(int(num_predict), SMOKE_MAX_NEW_TOKENS)
                       if isinstance(num_predict, int) and num_predict > 0 else SMOKE_MAX_NEW_TOKENS}
            try:
                gen = await client.post(
                    "/api/generate",
                    json={"model": name, "prompt": prompt, "stream": False, "options": options},
                    timeout=httpx.Timeout(300.0),
                )
            except httpx.HTTPError as exc:
                return finish(f"The prompt did not get an answer: {exc}")
            result["timings"]["generate_s"] = round(time.monotonic() - t0, 2)
            if gen.status_code >= 400:
                return finish(f"Ollama could not answer the prompt: {_error_text(gen)}")
            try:
                payload = gen.json()
            except ValueError:
                payload = {}
            answer = str((payload or {}).get("response") or "")
            result["answer_chars"] = len(answer)
            result["answer_excerpt"] = answer.strip()[:ANSWER_EXCERPT_CHARS]
            if isinstance(payload, dict) and payload.get("eval_count") is not None:
                result["tokens_generated"] = payload.get("eval_count")
            if not answer.strip():
                return finish("The model loaded but answered with empty text.")
            result["stage"] = "done"
            return finish("The model loaded in Ollama and answered the prompt.", ok=True)
        finally:
            if result["create_attempted"]:
                try:
                    gone = await client.request("DELETE", "/api/delete", json={"model": name}, timeout=30.0)
                    # 404: the model was never made (or is already gone) -- nothing left behind.
                    result["deleted"] = gone.status_code < 400 or gone.status_code == 404
                except httpx.HTTPError:
                    result["deleted"] = False
                if not result["deleted"]:
                    result["message"] = (
                        f"{result['message']} The temporary model {name} may still be loaded in Ollama at "
                        f"{shown}; remove it with `ollama rm {name}`."
                    ).strip()
