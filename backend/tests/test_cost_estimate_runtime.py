"""The cost estimate follows the run's training runtime (app-fix slice 2, items A + B).

- A simulated run (``builtin.simulate``, named or reached through ``auto`` + ``TRAINING_BACKEND=simulate``)
  answers ``simulated: true`` with zero GPU hours / USD / CO2, so the launch confirm hides the estimate.
- The built-in runtimes that train on this server's own hardware (``builtin.external_celery``,
  ``builtin.local_process``) cost $0 (``pricing.source: local_hardware``); the time / CO2 estimate stays.
- The response names the resolved ``runtime_id``.
"""

from __future__ import annotations

import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

client: TestClient | None = None


def setUpModule():  # noqa: N802 - unittest convention
    global client
    client = TestClient(app)
    client.__enter__()


def tearDownModule():  # noqa: N802 - unittest convention
    client.__exit__(None, None, None)


def _project() -> int:
    resp = client.post("/api/projects", json={"name": f"cost-runtime-{time.time_ns()}", "description": "x"})
    assert resp.status_code == 201, resp.text
    return int(resp.json()["id"])


def _estimate(project_id: int, config: dict) -> dict:
    resp = client.post(
        f"/api/projects/{project_id}/training/plan/estimate-cost",
        json={"config": {"training_mode": "sft", "num_epochs": 3, **config},
              "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct", "target_profile_id": "vllm_server"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


class CostEstimateRuntimeTests(unittest.TestCase):
    def test_named_simulate_runtime_is_simulated_with_no_cost(self):
        body = _estimate(_project(), {"training_runtime_id": "builtin.simulate"})
        self.assertTrue(body["simulated"])
        self.assertEqual(body["runtime_id"], "builtin.simulate")
        self.assertEqual((body["gpu_hours"], body["usd"], body["co2_kg"]), (0.0, 0.0, 0.0))
        self.assertEqual(body["pricing"]["source"], "simulated")

    def test_auto_runtime_on_a_simulate_server_is_simulated(self):
        with patch.object(settings, "TRAINING_BACKEND", "simulate"):
            body = _estimate(_project(), {"training_runtime_id": "auto"})
            omitted = _estimate(_project(), {})
        for item in (body, omitted):
            self.assertTrue(item["simulated"])
            self.assertEqual(item["runtime_id"], "builtin.simulate")
            self.assertEqual(item["usd"], 0.0)

    def test_local_runtimes_cost_nothing_on_local_hardware(self):
        for runtime_id in ("builtin.local_process", "builtin.external_celery"):
            body = _estimate(_project(), {"training_runtime_id": runtime_id})
            self.assertFalse(body["simulated"], runtime_id)
            self.assertEqual(body["runtime_id"], runtime_id)
            self.assertEqual(body["usd"], 0.0, runtime_id)
            self.assertEqual(body["pricing"], {"hourly_rate_usd": 0.0, "source": "local_hardware"})
            self.assertGreater(body["gpu_hours"], 0)
            self.assertGreater(body["co2_kg"], 0)

    def test_auto_runtime_on_an_external_server_is_local_hardware(self):
        with patch.object(settings, "TRAINING_BACKEND", "external"):
            body = _estimate(_project(), {"training_runtime_id": "auto"})
        self.assertEqual(body["runtime_id"], "builtin.external_celery")
        self.assertEqual(body["pricing"]["source"], "local_hardware")
        self.assertEqual(body["usd"], 0.0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
