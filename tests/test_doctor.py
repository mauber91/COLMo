from __future__ import annotations

import httpx

from colmo.doctor import run_diagnostics


def test_offline_doctor_validates_committed_phase1_inputs():
    checks = run_diagnostics(
        "configs/experiments/phase1-five-task.yaml",
        "configs/pricing/phase1.yaml",
    )
    assert checks
    assert all(check.passed for check in checks)


def test_online_doctor_requires_the_configured_model_alias():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "qwen36-ultimate"}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        checks = run_diagnostics(
            "configs/experiments/phase2-gx10-smoke.yaml",
            "configs/pricing/phase1.yaml",
            online=True,
            client=client,
        )
    assert checks[-1].name == "local endpoint"
    assert checks[-1].passed
