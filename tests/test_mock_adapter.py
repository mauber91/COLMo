import asyncio

import pytest

from colmo.harness.adapters.base import GenerationConfig, LLMResponse, Message, ModelClient
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.mock import (
    MALFORMED_JSON,
    TIMEOUT,
    DeterministicMockAdapter,
)
from colmo.harness.cache import ResponseCache


def test_substring_routing_token_accounting_and_payload_are_deterministic():
    adapter = DeterministicMockAdapter(
        "mock-supervisor",
        responses={"question A": "the answer", "question": "wrong fallback"},
        default_response="default",
        input_cost_per_1m=2.0,
        output_cost_per_1m=10.0,
        latency_ms=25.0,
    )
    messages = [Message("system", "rules"), Message("user", "question A")]

    response = adapter.complete(messages, temperature=0.2)

    assert response.content == "the answer"
    assert (response.input_tokens, response.output_tokens) == (3, 2)
    assert adapter.calls[0].matched_key == "question A"
    assert adapter.estimate_cost(response) == pytest.approx(26 / 1_000_000)
    assert adapter.serialize_payload(adapter.build_payload(messages, temperature=0.2)) == (
        b'{"messages":[{"content":"rules","role":"system"},{"content":"question A","role":"user"}],'
        b'"model":"mock-supervisor","temperature":0.2}'
    )


def test_async_generate_implements_model_client_protocol():
    adapter = DeterministicMockAdapter("mock", {"hello": "world"})

    response = asyncio.run(adapter.generate([Message("user", "hello")], GenerationConfig()))

    assert isinstance(adapter, ModelClient)
    assert response.content == "world"
    assert len(adapter.calls) == 1


def test_failure_scenarios_are_deterministic_and_recorded():
    adapter = DeterministicMockAdapter(
        "mock", {"bad": str(MALFORMED_JSON), "slow": str(TIMEOUT)}
    )

    assert adapter.complete([Message("user", "bad")]).content == '{"answer": '
    with pytest.raises(TimeoutError, match="deterministic mock timeout"):
        adapter.complete([Message("user", "slow")])
    assert [call.matched_key for call in adapter.calls] == ["bad", "slow"]


def test_gpu_runtime_cost_takes_precedence_over_token_pricing():
    adapter = DeterministicMockAdapter(
        "local-mock",
        default_response="answer",
        latency_ms=3_600_000,
        input_cost_per_1m=999.0,
        output_cost_per_1m=999.0,
        gpu_hour_cost=1.25,
        role="local",
    )

    assert adapter.estimate_cost(adapter.complete([Message("user", "prompt")])) == 1.25


def test_mock_accepts_task_cache_namespace_without_affecting_output():
    adapter = DeterministicMockAdapter("mock", responses={"q": "answer"})
    response = adapter.complete([Message("user", "q")], cache_namespace="task-1")
    assert response.content == "answer"


def test_dry_run_does_not_read_or_write_the_live_response_cache(tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite")
    live = CloudAdapter(model="same-model", cache=cache, dry_run=False)
    prompt = [Message("user", "cache isolation")]
    cached_response = DeterministicMockAdapter("same-model", default_response="live cached").complete(prompt)
    cache.put("same-model", live._cache_key(prompt, 0.0, None), 0.0, cached_response)

    dry = CloudAdapter(model="same-model", cache=cache, dry_run=True)
    response = dry.complete(prompt)

    assert response.content != "live cached"
    assert response.raw == {}


def test_live_cache_is_namespaced_by_task(tmp_path):
    adapter = CloudAdapter(
        model="model", cache=ResponseCache(tmp_path / "responses.sqlite"), dry_run=False
    )
    call_count = 0

    def fake_call(messages, temperature, response_format):
        nonlocal call_count
        call_count += 1
        return LLMResponse(content=f"call-{call_count}", model="model")

    adapter._call_api = fake_call
    messages = [Message("user", "identical prompt")]
    assert adapter.complete(messages, cache_namespace="task-a").content == "call-1"
    assert adapter.complete(messages, cache_namespace="task-a").content == "call-1"
    assert adapter.complete(messages, cache_namespace="task-b").content == "call-2"
