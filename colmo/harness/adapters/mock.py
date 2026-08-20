"""Deterministic, programmable model adapter for orchestration tests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from colmo.harness.adapters.base import GenerationConfig, LLMResponse, Message, ModelResponse


class MockScenario(StrEnum):
    """Built-in outcomes for failure-path tests."""

    MALFORMED_JSON = "__mock_malformed_json__"
    TIMEOUT = "__mock_timeout__"


MALFORMED_JSON = MockScenario.MALFORMED_JSON
TIMEOUT = MockScenario.TIMEOUT


@dataclass(frozen=True)
class MockCall:
    messages: tuple[Message, ...]
    config: GenerationConfig
    matched_key: str | None


class DeterministicMockAdapter:
    """A substring-routed mock with cloud/local adapter compatibility.

    The first key in insertion order that occurs in the concatenated message
    content selects its response.  Values may be normal strings or one of the
    ``MALFORMED_JSON`` and ``TIMEOUT`` scenarios.  An unmatched call returns
    ``default_response``.  All token counts are reproducible whitespace-token
    counts, deliberately simple so test expectations stay transparent.
    """

    def __init__(
        self,
        model: str,
        responses: dict[str, str] | None = None,
        default_response: str = "",
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
        cached_input_cost_per_1m: float | None = None,
        latency_ms: float = 1.0,
        role: str = "cloud",
        gpu_hour_cost: float | None = None,
        provider: str = "mock",
    ):
        self.model = model
        self.responses = dict(responses or {})
        self.default_response = default_response
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.cached_input_cost_per_1m = cached_input_cost_per_1m
        self.latency_ms = latency_ms
        self.role = role
        self.provider = provider
        self.gpu_hour_cost = gpu_hour_cost
        self.calls: list[MockCall] = []

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        cache_namespace: str = "",
        max_tokens: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> LLMResponse:
        del cache_namespace  # Mocks never read or write a response cache.
        config = GenerationConfig(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            seed=seed,
            response_format=response_format,
        )
        request_bytes, request_sha256 = self._request_metadata(messages, config)
        joined = "\n".join(message.content for message in messages)
        matched_key, selected = self._select_response(joined)
        self.calls.append(MockCall(tuple(messages), config, matched_key))

        if selected == MockScenario.TIMEOUT:
            raise TimeoutError("deterministic mock timeout")
        if selected == MockScenario.MALFORMED_JSON:
            selected = '{"answer": '

        content = selected
        return LLMResponse(
            content=content,
            input_tokens=sum(self._token_count(message.content) for message in messages),
            output_tokens=self._token_count(content),
            latency_ms=self.latency_ms,
            model=self.model,
            requested_model=self.model,
            served_model=self.model,
            provider=self.provider,
            request_bytes=request_bytes,
            request_sha256=request_sha256,
            raw={"mock": True, "matched_key": matched_key},
        )

    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> ModelResponse:
        return self.complete(
            messages,
            temperature=config.temperature,
            response_format=config.response_format,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            seed=config.seed,
        )

    def estimate_cost(self, response: LLMResponse) -> float:
        if self.gpu_hour_cost is not None:
            return response.latency_ms / 3_600_000 * self.gpu_hour_cost
        non_cached_input = response.input_tokens - response.cached_input_tokens
        cached_rate = (
            self.cached_input_cost_per_1m
            if self.cached_input_cost_per_1m is not None
            else self.input_cost_per_1m
        )
        return (
            non_cached_input * self.input_cost_per_1m / 1_000_000
            + response.cached_input_tokens * cached_rate / 1_000_000
            + response.output_tokens * self.output_cost_per_1m / 1_000_000
        )

    def build_payload(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        *,
        max_tokens: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
            "temperature": temperature,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p
        if seed is not None:
            payload["seed"] = seed
        return payload

    @staticmethod
    def serialize_payload(payload: dict[str, Any]) -> bytes:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def _request_metadata(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> tuple[int, str]:
        payload = self.build_payload(
            messages,
            temperature=config.temperature,
            response_format=config.response_format,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            seed=config.seed,
        )
        serialized = self.serialize_payload(payload)
        return len(serialized), hashlib.sha256(serialized).hexdigest()

    def _select_response(self, joined_messages: str) -> tuple[str | None, str]:
        for key, response in self.responses.items():
            if key in joined_messages:
                return key, response
        return None, self.default_response

    @staticmethod
    def _token_count(text: str) -> int:
        return len(text.split())
