from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx

from colmo.harness.adapters.base import (
    GenerationConfig,
    InvocationFailureKind,
    InvocationFailureMetadata,
    LLMResponse,
    Message,
    ModelInvocationError,
    ModelResponse,
)

if TYPE_CHECKING:
    from colmo.harness.cache import ResponseCache


class CloudAdapter:
    """OpenAI-compatible cloud API adapter (works with OpenAI, proxies)."""

    def __init__(
        self,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
        cached_input_cost_per_1m: float | None = None,
        cache: ResponseCache | None = None,
        dry_run: bool = False,
        max_tokens: int | None = None,
        timeout_seconds: float = 120.0,
        extra_body: dict[str, Any] | None = None,
        provider: str = "openai_compatible",
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.cached_input_cost_per_1m = cached_input_cost_per_1m
        self.cache = cache
        self.dry_run = dry_run
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.extra_body = dict(extra_body or {})
        self.provider = provider
        self.transport = transport
        self.clock = clock
        self.role = "cloud"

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
        config = GenerationConfig(
            temperature=temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            top_p=top_p,
            seed=seed,
            response_format=response_format,
        )
        return self._complete(messages, config, cache_namespace=cache_namespace)

    def _complete(
        self,
        messages: list[Message],
        config: GenerationConfig,
        *,
        cache_namespace: str,
    ) -> LLMResponse:
        # A dry run must be self-contained: cached production responses would
        # make a supposedly deterministic test depend on prior experiments.
        # It also must not populate the live cache with mock responses.
        if self.dry_run:
            response = self._mock_response(messages)
            serialized = self.serialize_payload(self._build_payload(messages, config))
            response.request_bytes = len(serialized)
            response.request_sha256 = hashlib.sha256(serialized).hexdigest()
            return response

        prompt_key = f"{cache_namespace}\0{self._cache_key_from_config(messages, config)}"
        if self.cache:
            cached = self.cache.get(self.model, prompt_key, config.temperature)
            if cached:
                return cached

        resp = self._call_api(messages, config)

        if self.cache:
            self.cache.put(self.model, prompt_key, config.temperature, resp)
        return resp

    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> ModelResponse:
        """Generate with per-call settings taking precedence over adapter defaults."""
        effective = config.model_copy(
            update={
                "max_tokens": (
                    config.max_tokens if config.max_tokens is not None else self.max_tokens
                )
            }
        )
        return await asyncio.to_thread(
            self._complete,
            messages,
            effective,
            cache_namespace="",
        )

    def estimate_cost(self, response: LLMResponse) -> float:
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

    def _call_api(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = self._build_payload(messages, config)
        serialized_payload = self.serialize_payload(payload)
        request_sha256 = hashlib.sha256(serialized_payload).hexdigest()

        start = self.clock()
        input_tokens = 0
        output_tokens = 0
        cached_input_tokens = 0
        usage_complete = False
        served_model: str | None = None
        latency_ms: float | None = None
        try:
            with httpx.Client(
                timeout=self.timeout_seconds,
                transport=self.transport,
            ) as client:
                r = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    content=serialized_payload,
                )
                r.raise_for_status()
                data = r.json()
            latency_ms = (self.clock() - start) * 1000

            reported_model = data.get("model")
            usage = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
            prompt_details = usage.get("prompt_tokens_details") or {}
            input_tokens = self._usage_count(usage.get("prompt_tokens", 0), "prompt_tokens")
            output_tokens = self._usage_count(
                usage.get("completion_tokens", 0), "completion_tokens"
            )
            cached_input_tokens = self._usage_count(
                prompt_details.get("cached_tokens", 0), "cached_tokens"
            )
            if cached_input_tokens > input_tokens:
                raise ValueError("cached_tokens cannot exceed prompt_tokens")
            usage_complete = "prompt_tokens" in usage and "completion_tokens" in usage
            if reported_model is not None and (
                not isinstance(reported_model, str) or not reported_model.strip()
            ):
                raise ValueError("provider model identity must be a non-empty string")
            served_model = reported_model
            message = data["choices"][0]["message"]
            content = message.get("content")
            if not content and message.get("reasoning"):
                # Reasoning models (e.g. Qwen on vLLM) may exhaust budget in the thinking trace.
                content = message["reasoning"]
            return LLMResponse(
                content=(content or "").strip(),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                latency_ms=latency_ms,
                model=served_model or self.model,
                requested_model=self.model,
                served_model=served_model,
                provider=self.provider,
                request_bytes=len(serialized_payload),
                request_sha256=request_sha256,
                cost_estimate_complete=self._success_cost_estimate_complete(
                    usage_complete=usage_complete
                ),
                raw=data,
            )
        except Exception as exc:
            if latency_ms is None:
                latency_ms = (self.clock() - start) * 1000
            accounting_response = LLMResponse(
                content="",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                latency_ms=latency_ms,
            )
            metadata = InvocationFailureMetadata(
                kind=self._failure_kind(exc),
                message=f"{type(exc).__name__}: {exc}",
                requested_model=self.model,
                served_model=served_model,
                provider=self.provider,
                latency_ms=latency_ms,
                estimated_cost_usd=self.estimate_cost(accounting_response),
                cost_estimate_complete=self._failure_cost_estimate_complete(
                    usage_complete=usage_complete
                ),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                request_bytes=len(serialized_payload),
                request_sha256=request_sha256,
            )
            raise ModelInvocationError(metadata) from exc

    def _success_cost_estimate_complete(self, *, usage_complete: bool) -> bool:
        """Token cost is complete only when both provider usage counts are present."""
        return usage_complete

    def _failure_cost_estimate_complete(self, *, usage_complete: bool) -> bool:
        """Token-priced failures are complete only when the provider reports usage."""
        return usage_complete

    @staticmethod
    def _usage_count(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"provider {name} must be a non-negative integer")
        return value

    @staticmethod
    def _failure_kind(exc: Exception) -> InvocationFailureKind:
        if isinstance(exc, httpx.TimeoutException):
            return InvocationFailureKind.TIMEOUT
        if isinstance(exc, httpx.NetworkError):
            return InvocationFailureKind.CONNECTION
        if isinstance(exc, httpx.HTTPStatusError):
            return InvocationFailureKind.HTTP_STATUS
        if isinstance(
            exc,
            (json.JSONDecodeError, AttributeError, KeyError, IndexError, TypeError, ValueError),
        ):
            return InvocationFailureKind.INVALID_RESPONSE
        return InvocationFailureKind.OTHER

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
        """Build the exact JSON body sent to the OpenAI-compatible endpoint."""
        return self._build_payload(
            messages,
            GenerationConfig(
                temperature=temperature,
                max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
                top_p=top_p,
                seed=seed,
                response_format=response_format,
            ),
        )

    def _build_payload(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": config.temperature,
        }
        if config.response_format:
            payload["response_format"] = config.response_format
        if config.max_tokens is not None:
            payload["max_tokens"] = config.max_tokens
        if config.top_p is not None:
            payload["top_p"] = config.top_p
        if config.seed is not None:
            payload["seed"] = config.seed
        reserved_fields = {
            "model",
            "messages",
            "temperature",
            "response_format",
            "max_tokens",
            "top_p",
            "seed",
        }
        reserved = reserved_fields.intersection(self.extra_body)
        if reserved:
            raise ValueError(f"extra_body cannot override reserved fields: {sorted(reserved)}")
        payload.update(self.extra_body)
        return payload

    @staticmethod
    def serialize_payload(payload: dict[str, Any]) -> bytes:
        """Serialize a request deterministically so accounting matches transmitted bytes."""
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

    def _mock_response(self, messages: list[Message]) -> LLMResponse:
        last = messages[-1].content[:200]
        mock = {
            "subtasks": [
                {
                    "id": "t1",
                    "type": "extract",
                    "instruction": "Extract relevant answer span",
                    "chunk_id": "chunk_0",
                }
            ],
            "answer": f"[dry-run mock response for: {last[:80]}...]",
            "verified": True,
            "evidence": "chunk_0: dry-run evidence span",
        }
        text = json.dumps(mock)
        return LLMResponse(
            content=text,
            input_tokens=sum(len(m.content.split()) for m in messages),
            output_tokens=len(text.split()),
            latency_ms=1.0,
            model=self.model,
            requested_model=self.model,
            served_model=self.model,
            provider=self.provider,
        )

    def _cache_key(
        self,
        messages: list[Message],
        temperature: float,
        response_format: dict[str, Any] | None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> str:
        return self._cache_key_from_config(
            messages,
            GenerationConfig(
                temperature=temperature,
                max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
                top_p=top_p,
                seed=seed,
                response_format=response_format,
            ),
        )

    def _cache_key_from_config(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> str:
        payload = {
            "provider": self.provider,
            "base_url": self.base_url,
            "messages": [(m.role, m.content) for m in messages],
            "response_format": config.response_format,
            "max_tokens": config.max_tokens,
            "top_p": config.top_p,
            "seed": config.seed,
            "extra_body": self.extra_body,
        }
        return json.dumps(payload, sort_keys=True)
