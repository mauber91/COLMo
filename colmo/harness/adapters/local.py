from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx

from colmo.harness.adapters.base import LLMResponse, Message
from colmo.harness.adapters.cloud import CloudAdapter

if TYPE_CHECKING:
    from colmo.harness.cache import ResponseCache


class LocalAdapter(CloudAdapter):
    """Local model on DGX Spark via OpenAI-compatible endpoint (vLLM/Ollama)."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str = "LOCAL_API_KEY",
        cache: ResponseCache | None = None,
        dry_run: bool = False,
        max_tokens: int | None = None,
        timeout_seconds: float = 120.0,
        gpu_hour_cost: float = 0.0,
        extra_body: dict[str, Any] | None = None,
        provider: str = "openai_compatible",
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        super().__init__(
            model=model,
            api_key_env=api_key_env,
            base_url=base_url,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            cached_input_cost_per_1m=0.0,
            cache=cache,
            dry_run=dry_run,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            extra_body=extra_body,
            provider=provider,
            transport=transport,
            clock=clock,
        )
        # OpenAI-compatible local servers commonly require a syntactically valid
        # bearer token even when authentication is disabled.
        if not os.environ.get(api_key_env):
            self.api_key = "EMPTY"
        self.role = "local"
        self.gpu_hour_cost = gpu_hour_cost

    def estimate_cost(self, response: LLMResponse) -> float:
        """Estimate local cost from measured inference time under a GPU-hour scenario."""
        return response.latency_ms / 3_600_000 * self.gpu_hour_cost

    def _success_cost_estimate_complete(self, *, usage_complete: bool) -> bool:
        """Elapsed runtime is sufficient for the configured local cost scenario."""
        del usage_complete
        return True

    def _failure_cost_estimate_complete(self, *, usage_complete: bool) -> bool:
        """Elapsed runtime is sufficient for the configured local cost scenario."""
        del usage_complete
        return True

    def _mock_response(self, messages: list[Message]) -> LLMResponse:
        resp = super()._mock_response(messages)
        resp.content = resp.content.replace("dry-run", "local-dry-run")
        return resp
