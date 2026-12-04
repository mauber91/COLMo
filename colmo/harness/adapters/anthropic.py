"""Native Anthropic Messages API adapter implementing COLMo's ModelClient protocol."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections.abc import Callable
from typing import Any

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

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicAdapter:
    """Anthropic Messages API client (Claude Sonnet / Opus / Haiku)."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key_env: str = "ANTHROPIC_API_KEY",
        base_url: str = "https://api.anthropic.com",
        input_cost_per_1m: float = 3.0,
        output_cost_per_1m: float = 15.0,
        cached_input_cost_per_1m: float | None = 0.3,
        max_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        provider: str = "anthropic",
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        self.model = model
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env, "")
        self.base_url = base_url.rstrip("/")
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.cached_input_cost_per_1m = cached_input_cost_per_1m
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.provider = provider
        self.transport = transport
        self.clock = clock
        self.role = "cloud"

    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> ModelResponse:
        effective = config.model_copy(
            update={
                "max_tokens": (
                    config.max_tokens if config.max_tokens is not None else self.max_tokens
                )
            }
        )
        return await asyncio.to_thread(self._call_api, messages, effective)

    def estimate_cost(self, response: LLMResponse) -> float:
        non_cached = max(0, response.input_tokens - response.cached_input_tokens)
        cached_rate = (
            self.cached_input_cost_per_1m
            if self.cached_input_cost_per_1m is not None
            else self.input_cost_per_1m
        )
        return (
            non_cached * self.input_cost_per_1m / 1_000_000
            + response.cached_input_tokens * cached_rate / 1_000_000
            + response.output_tokens * self.output_cost_per_1m / 1_000_000
        )

    def _build_payload(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        chat_messages: list[dict[str, str]] = []
        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "assistant" if msg.role == "assistant" else "user"
                chat_messages.append({"role": role, "content": msg.content})
        if not chat_messages:
            chat_messages.append({"role": "user", "content": ""})

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": config.max_tokens or self.max_tokens,
            "temperature": config.temperature,
            "messages": chat_messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if config.top_p is not None:
            payload["top_p"] = config.top_p
        return payload

    @staticmethod
    def serialize_payload(payload: dict[str, Any]) -> bytes:
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

    def _call_api(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> LLMResponse:
        headers = {
            "x-api-key": self.api_key or os.environ.get(self.api_key_env, ""),
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        payload = self._build_payload(messages, config)
        serialized = self.serialize_payload(payload)
        request_sha256 = hashlib.sha256(serialized).hexdigest()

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
                resp = client.post(
                    f"{self.base_url}/v1/messages",
                    headers=headers,
                    content=serialized,
                )
                resp.raise_for_status()
                data = resp.json()
            latency_ms = (self.clock() - start) * 1000

            reported_model = data.get("model")
            served_model = reported_model if isinstance(reported_model, str) else None
            usage = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
            raw_in = int(usage.get("input_tokens", 0))
            cached_input_tokens = int(usage.get("cache_read_input_tokens", 0))
            cache_creation = int(usage.get("cache_creation_input_tokens", 0))
            input_tokens = raw_in + cached_input_tokens + cache_creation
            output_tokens = int(usage.get("output_tokens", 0))
            usage_complete = "input_tokens" in usage and "output_tokens" in usage

            blocks = data.get("content", [])
            text_parts = [
                str(block.get("text", ""))
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            content = "\n".join(part for part in text_parts if part).strip()

            return LLMResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                latency_ms=latency_ms,
                model=served_model or self.model,
                requested_model=self.model,
                served_model=served_model,
                provider=self.provider,
                request_bytes=len(serialized),
                request_sha256=request_sha256,
                cost_estimate_complete=usage_complete,
                raw=data,
            )
        except Exception as exc:
            if latency_ms is None:
                latency_ms = (self.clock() - start) * 1000
            accounting = LLMResponse(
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
                estimated_cost_usd=self.estimate_cost(accounting),
                cost_estimate_complete=usage_complete,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                request_bytes=len(serialized),
                request_sha256=request_sha256,
            )
            raise ModelInvocationError(metadata) from exc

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
