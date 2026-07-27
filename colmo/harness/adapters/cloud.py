from __future__ import annotations

import asyncio
import json
import os
import time
from typing import TYPE_CHECKING, Any

import httpx

from colmo.harness.adapters.base import GenerationConfig, LLMResponse, Message, ModelResponse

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
    ):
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
        self.role = "cloud"

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        cache_namespace: str = "",
    ) -> LLMResponse:
        # A dry run must be self-contained: cached production responses would
        # make a supposedly deterministic test depend on prior experiments.
        # It also must not populate the live cache with mock responses.
        if self.dry_run:
            return self._mock_response(messages)

        prompt_key = f"{cache_namespace}\0{self._cache_key(messages, temperature, response_format)}"
        if self.cache:
            cached = self.cache.get(self.model, prompt_key, temperature)
            if cached:
                return cached

        resp = self._call_api(messages, temperature, response_format)

        if self.cache:
            self.cache.put(self.model, prompt_key, temperature, resp)
        return resp

    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> ModelResponse:
        """Provider-neutral async interface while the legacy harness remains synchronous."""
        return await asyncio.to_thread(
            self.complete,
            messages,
            config.temperature,
            config.response_format,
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
        temperature: float,
        response_format: dict[str, Any] | None,
    ) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = self.build_payload(messages, temperature, response_format)
        serialized_payload = self.serialize_payload(payload)

        start = time.perf_counter()
        with httpx.Client(timeout=self.timeout_seconds) as client:
            r = client.post(
                f"{self.base_url}/chat/completions", headers=headers, content=serialized_payload
            )
            r.raise_for_status()
            data = r.json()
        latency_ms = (time.perf_counter() - start) * 1000

        message = data["choices"][0]["message"]
        content = message.get("content")
        if not content and message.get("reasoning"):
            # Reasoning models (e.g. Qwen on vLLM) may exhaust budget in the thinking trace.
            content = message["reasoning"]
        usage = data.get("usage", {})
        prompt_details = usage.get("prompt_tokens_details") or {}
        return LLMResponse(
            content=(content or "").strip(),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            cached_input_tokens=prompt_details.get("cached_tokens", 0),
            latency_ms=latency_ms,
            model=data.get("model") or self.model,
            raw=data,
        )

    def build_payload(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the exact JSON body sent to the OpenAI-compatible endpoint."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if response_format:
            payload["response_format"] = response_format
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        reserved = set(payload).intersection(self.extra_body)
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
        )

    def _cache_key(
        self,
        messages: list[Message],
        temperature: float,
        response_format: dict[str, Any] | None,
    ) -> str:
        payload = {
            "messages": [(m.role, m.content) for m in messages],
            "response_format": response_format,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
        }
        return json.dumps(payload, sort_keys=True)
