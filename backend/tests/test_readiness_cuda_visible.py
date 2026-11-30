"""App fixes slice 3 (S0-2): ``brewslm doctor``'s GPU check honours CUDA_VISIBLE_DEVICES."""

from __future__ import annotations

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch

from app.config import settings
from app.services import readiness_service as svc

_SMI = "0, GPU-aaaa1111, Card Zero, 24576\n1, GPU-bbbb2222, Card One, 81920"


def test_visible_devices_parsing():
    with patch.dict(os.environ, {}, clear=True):
        assert svc._cuda_visible_devices() is None
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=True):
        assert svc._cuda_visible_devices() == []
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}, clear=True):
        assert svc._cuda_visible_devices() == []
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1, 0"}, clear=True):
        assert svc._cuda_visible_devices() == ["1", "0"]


def test_visible_gpu_lines_filters_by_index_and_uuid():
    lines = _SMI.splitlines()
    assert svc._visible_gpu_lines(lines, None) == ["Card Zero, 24576", "Card One, 81920"]
    assert svc._visible_gpu_lines(lines, ["1"]) == ["Card One, 81920"]
    assert svc._visible_gpu_lines(lines, ["GPU-aaaa"]) == ["Card Zero, 24576"]
    assert svc._visible_gpu_lines(lines, []) == []


def _readiness(env: dict[str, str]) -> dict:
    project = MagicMock()
    project.id = 1
    session = MagicMock()
    session.get = AsyncMock(return_value=project)
    factory = MagicMock()
    factory.return_value.__aenter__ = AsyncMock(return_value=session)
    factory.return_value.__aexit__ = AsyncMock(return_value=False)
    run = MagicMock()
    run.return_value.returncode = 0
    run.return_value.stdout = _SMI
    prev = settings.STRICT_EXECUTION_MODE
    settings.STRICT_EXECUTION_MODE = False
    try:
        with patch.object(svc, "async_session_factory", factory), \
                patch("shutil.which", return_value="/usr/bin/nvidia-smi"), \
                patch("subprocess.run", run), \
                patch.dict(os.environ, env, clear=True):
            out = asyncio.run(svc.get_project_readiness(1))
    finally:
        settings.STRICT_EXECUTION_MODE = prev
    return next(c for c in out["checks"] if c["id"] == "gpu")


def test_doctor_lists_only_the_visible_gpu():
    gpu = _readiness({"CUDA_VISIBLE_DEVICES": "1"})
    assert gpu["status"] == "pass"
    assert "Card One" in gpu["message"] and "Card Zero" not in gpu["message"]
    assert "CUDA_VISIBLE_DEVICES=1" in gpu["message"]


def test_doctor_warns_when_every_gpu_is_hidden():
    gpu = _readiness({"CUDA_VISIBLE_DEVICES": "-1"})
    assert gpu["status"] == "warn"
    assert "hides every GPU" in gpu["message"]


def test_doctor_unset_lists_all_gpus():
    gpu = _readiness({})
    assert gpu["status"] == "pass"
    assert "Card Zero" in gpu["message"] and "Card One" in gpu["message"]


def test_unresolvable_visible_ids_are_info_not_hidden():
    """Review round: MIG / unknown-UUID / PCI ids may still resolve in CUDA; never claim "hides every GPU"."""
    for value in ("MIG-1234abcd-5678", "GPU-ffff9999", "0000:01:00.0"):
        gpu = _readiness({"CUDA_VISIBLE_DEVICES": value})
        assert gpu["status"] == "pass", value
        assert gpu.get("level") == "info", value
        assert "visible devices not resolvable" in gpu["message"], value
        assert "hides every GPU" not in gpu["message"], value


def test_an_out_of_range_index_still_warns():
    gpu = _readiness({"CUDA_VISIBLE_DEVICES": "7"})
    assert gpu["status"] == "warn"
    assert "hides every GPU" in gpu["message"]
