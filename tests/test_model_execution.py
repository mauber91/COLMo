from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import httpx
import pytest

from colmo.config import AppConfig, ModelProvider
from colmo.harness.adapters.base import (
    GenerationConfig,
    LLMResponse,
    Message,
    ModelInvocationError,
)
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.adapters.mock import DeterministicMockAdapter
from colmo.harness.model_execution import (
    ModelConfigurationError,
    ModelRole,
    build_model_execution,
)
from colmo.pricing import ModelPricing, PricingMethod, PricingRegistry


def _pricing() -> PricingRegistry:
    return PricingRegistry(
        pricing_version="test-v1",
        evaluation_date="2026-08-19",
        models={
            "cloud_supervisor": ModelPricing(
                pricing_method=PricingMethod.TOKEN,
                input_per_million_tokens=2.0,
                output_per_million_tokens=8.0,
                cached_input_per_million_tokens=1.0,
            ),
            "local_worker": ModelPricing(
                pricing_method=PricingMethod.GPU_RUNTIME,
                gpu_hour_cost=1.5,
                electricity_per_gpu_hour=0.5,
            ),
        },
    )


def _config(
    *,
    cloud_provider: ModelProvider = ModelProvider.OPENAI,
    local_provider: ModelProvider = ModelProvider.OPENAI_COMPATIBLE,
    cache_path: str | None = None,
) -> AppConfig:
    return AppConfig.model_validate(
        {
            "cloud": {
                "provider": cloud_provider,
                "model": "cloud-model",
                "api_key_env": "TEST_CLOUD_KEY",
                "pricing_key": "cloud_supervisor",
            },
            "local": {
                "provider": local_provider,
                "model": "local-model",
                "base_url": "http://local.test/v1",
                "api_key_env": "TEST_LOCAL_KEY",
                "pricing_key": "local_worker",
            },
            "experiment": {
                "generation": {"max_tokens": 321},
                "timeout_seconds": 17,
                "cache_path": cache_path,
            },
        }
    )


def test_configured_providers_build_priced_supervisor_and_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_CLOUD_KEY", "cloud-secret")
    execution = build_model_execution(_config(), _pricing())

    assert isinstance(execution.supervisor, CloudAdapter)
    assert not isinstance(execution.supervisor, LocalAdapter)
    assert execution.supervisor.provider == "openai"
    assert execution.supervisor.max_tokens == 321
    assert execution.supervisor.timeout_seconds == 17
    assert execution.supervisor.estimate_cost(
        LLMResponse(
            content="answer",
            input_tokens=100,
            cached_input_tokens=40,
            output_tokens=20,
        )
    ) == pytest.approx(0.00032)

    assert isinstance(execution.worker, LocalAdapter)
    assert execution.worker.provider == "openai_compatible"
    assert execution.worker.estimate_cost(
        LLMResponse(content="answer", latency_ms=3_600_000)
    ) == pytest.approx(2.0)


def test_deterministic_provider_requires_an_explicit_offline_adapter() -> None:
    config = _config(cloud_provider=ModelProvider.DETERMINISTIC)

    with pytest.raises(ModelConfigurationError, match="deterministic.*supervisor"):
        build_model_execution(config, _pricing())

    deterministic = DeterministicMockAdapter(
        "cloud-model",
        default_response="answer",
        input_cost_per_1m=2.0,
        output_cost_per_1m=8.0,
        cached_input_cost_per_1m=1.0,
        provider="deterministic",
    )
    execution = build_model_execution(
        config,
        _pricing(),
        overrides={ModelRole.SUPERVISOR: deterministic},
    )

    assert execution.supervisor is deterministic


def test_live_providers_reject_dry_run_instead_of_silently_using_mock_output() -> None:
    with pytest.raises(
        ModelConfigurationError,
        match="dry_run.*live provider.*supervisor.*worker",
    ):
        build_model_execution(_config(), _pricing(), dry_run=True)


def test_live_providers_reject_response_cache_before_creating_it(tmp_path: Path) -> None:
    cache_path = tmp_path / "responses.sqlite"
    config = _config(cache_path=str(cache_path))

    with pytest.raises(
        ModelConfigurationError,
        match="response cache.*live provider.*supervisor.*worker",
    ):
        build_model_execution(config, _pricing())

    assert not cache_path.exists()


def test_invalid_endpoint_and_conflicting_inline_pricing_fail_before_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_CLOUD_KEY", "cloud-secret")
    invalid_endpoint = _config()
    invalid_endpoint.local.base_url = "local.test/v1"

    with pytest.raises(ModelConfigurationError, match="absolute HTTP"):
        build_model_execution(invalid_endpoint, _pricing())

    conflicting_pricing = _config()
    conflicting_pricing.local.gpu_hour_cost = 9.0

    with pytest.raises(ModelConfigurationError, match="inline gpu_hour_cost.*disagrees"):
        build_model_execution(conflicting_pricing, _pricing())


def test_offline_overrides_remain_usable_with_dry_run_and_cache_config(
    tmp_path: Path,
) -> None:
    config = _config(
        cloud_provider=ModelProvider.DETERMINISTIC,
        local_provider=ModelProvider.MOCK,
        cache_path=str(tmp_path / "offline-responses.sqlite"),
    )
    supervisor = DeterministicMockAdapter(
        "cloud-model",
        input_cost_per_1m=2.0,
        output_cost_per_1m=8.0,
        cached_input_cost_per_1m=1.0,
        provider="deterministic",
    )
    worker = DeterministicMockAdapter(
        "local-model",
        gpu_hour_cost=2.0,
        role="local",
        provider="mock",
    )

    execution = build_model_execution(
        config,
        _pricing(),
        overrides={
            ModelRole.SUPERVISOR: supervisor,
            ModelRole.WORKER: worker,
        },
        dry_run=True,
    )

    assert execution.supervisor is supervisor
    assert execution.worker is worker
    assert not Path(config.experiment.cache_path or "").exists()


def test_async_generation_honors_every_per_call_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = CloudAdapter(model="model", api_key_env="UNSET_TEST_KEY")
    captured: list[GenerationConfig] = []

    def fake_call(messages: list[Message], config: GenerationConfig) -> LLMResponse:
        captured.append(config)
        return LLMResponse(content="ok", model="served", provider=adapter.provider)

    monkeypatch.setattr(adapter, "_call_api", fake_call)
    response = asyncio.run(
        adapter.generate(
            [Message("user", "hello")],
            GenerationConfig(
                temperature=0.2,
                max_tokens=77,
                top_p=0.8,
                seed=9,
                response_format={"type": "json_object"},
            ),
        )
    )

    assert response.content == "ok"
    assert captured == [
        GenerationConfig(
            temperature=0.2,
            max_tokens=77,
            top_p=0.8,
            seed=9,
            response_format={"type": "json_object"},
        )
    ]
    payload = adapter.build_payload(
        [Message("user", "hello")],
        temperature=0.2,
        response_format={"type": "json_object"},
        max_tokens=77,
        top_p=0.8,
        seed=9,
    )
    assert payload["max_tokens"] == 77
    assert payload["top_p"] == 0.8
    assert payload["seed"] == 9


def test_openai_compatible_adapter_fingerprints_exact_transmitted_body() -> None:
    transmitted = b""

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal transmitted
        transmitted = request.content
        return httpx.Response(
            200,
            json={
                "model": "served-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            },
        )

    adapter = CloudAdapter(
        model="requested-model",
        base_url="http://cloud.test/v1",
        transport=httpx.MockTransport(respond),
    )
    response = asyncio.run(
        adapter.generate(
            [Message("user", 'hello\n"quoted"')],
            GenerationConfig(
                temperature=0.2,
                max_tokens=77,
                top_p=0.8,
                seed=9,
                response_format={"type": "json_object"},
            ),
        )
    )

    assert json.loads(transmitted)["seed"] == 9
    assert response.requested_model == "requested-model"
    assert response.served_model == "served-model"
    assert response.cost_estimate_complete is True
    assert response.request_bytes == len(transmitted)
    assert response.request_sha256 == hashlib.sha256(transmitted).hexdigest()


def test_missing_provider_model_identity_remains_unknown() -> None:
    adapter = CloudAdapter(
        model="requested-model",
        base_url="http://cloud.test/v1",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}]},
            )
        ),
    )

    response = asyncio.run(
        adapter.generate([Message("user", "hello")], GenerationConfig())
    )

    assert response.model == "requested-model"
    assert response.requested_model == "requested-model"
    assert response.served_model is None
    assert response.cost_estimate_complete is False


def test_invalid_provider_model_identity_becomes_a_typed_invocation_failure() -> None:
    adapter = CloudAdapter(
        model="requested-model",
        base_url="http://cloud.test/v1",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                json={
                    "model": 123,
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )
        ),
    )

    with pytest.raises(ModelInvocationError) as raised:
        asyncio.run(adapter.generate([Message("user", "hello")], GenerationConfig()))

    assert raised.value.metadata.kind.value == "invalid_response"
    assert raised.value.metadata.served_model is None
    assert raised.value.metadata.cost_estimate_complete is True
    assert raised.value.metadata.input_tokens == 1


def test_invalid_live_response_retains_reported_usage_cost_and_request() -> None:
    transmitted = b""

    def invalid(request: httpx.Request) -> httpx.Response:
        nonlocal transmitted
        transmitted = request.content
        return httpx.Response(
            200,
            json={
                "model": "served-v2",
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 20},
                },
            },
        )

    times = iter((5.0, 5.1))
    adapter = CloudAdapter(
        model="requested-model",
        base_url="http://cloud.test/v1",
        input_cost_per_1m=2.0,
        cached_input_cost_per_1m=1.0,
        output_cost_per_1m=8.0,
        transport=httpx.MockTransport(invalid),
        clock=lambda: next(times),
    )

    with pytest.raises(ModelInvocationError) as raised:
        asyncio.run(adapter.generate([Message("user", "hello")], GenerationConfig()))

    failure = raised.value.metadata
    assert failure.kind.value == "invalid_response"
    assert failure.input_tokens == 100
    assert failure.output_tokens == 20
    assert failure.cached_input_tokens == 20
    assert failure.served_model == "served-v2"
    assert failure.estimated_cost_usd == pytest.approx(0.00034)
    assert failure.cost_estimate_complete is True
    assert failure.request_bytes == len(transmitted)
    assert failure.request_sha256 == hashlib.sha256(transmitted).hexdigest()


def test_failed_cloud_call_marks_unreported_token_cost_incomplete() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("cloud timed out", request=request)

    times = iter((8.0, 8.25))
    adapter = CloudAdapter(
        model="requested-model",
        base_url="http://cloud.test/v1",
        input_cost_per_1m=2.0,
        output_cost_per_1m=8.0,
        transport=httpx.MockTransport(timeout),
        clock=lambda: next(times),
    )

    with pytest.raises(ModelInvocationError) as raised:
        asyncio.run(adapter.generate([Message("user", "hello")], GenerationConfig()))

    failure = raised.value.metadata
    assert failure.latency_ms == 250.0
    assert failure.estimated_cost_usd == 0.0
    assert failure.cost_estimate_complete is False
