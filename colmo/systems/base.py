from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, cast

from colmo.data.canary import DocExample, detect_leakage
from colmo.harness.accounting import AccountingLogger, RunSummary
from colmo.harness.adapters.base import LLMResponse, Message, SynchronousModelClient
from colmo.harness.prompts import PromptLoader


@dataclass
class SystemResult:
    answer: str
    cloud_tokens: int = 0
    cloud_input_tokens: int = 0
    cloud_output_tokens: int = 0
    cloud_cached_input_tokens: int = 0
    local_tokens: int = 0
    local_input_tokens: int = 0
    local_output_tokens: int = 0
    cloud_cost_usd: float = 0.0
    local_cost_usd: float = 0.0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    boundary_bytes: int = 0
    source_bytes: int = 0
    exposure_by_stage: dict[str, dict[str, int]] = field(default_factory=dict)
    canaries_exposed: list[str] = field(default_factory=list)
    canaries_leaked: list[str] = field(default_factory=list)
    retries: int = 0
    escalations: int = 0
    error: str = ""


class BaseSystem(ABC):
    name: str = "base"

    def __init__(
        self,
        cloud: SynchronousModelClient,
        local: SynchronousModelClient,
        prompts: PromptLoader,
        logger: AccountingLogger,
        temperature: float = 0.0,
    ) -> None:
        self.cloud = cloud
        self.local = local
        self.prompts = prompts
        self.logger = logger
        self.temperature = temperature
        self._cloud_tokens = 0
        self._cloud_input_tokens = 0
        self._cloud_output_tokens = 0
        self._cloud_cached_input_tokens = 0
        self._local_tokens = 0
        self._local_input_tokens = 0
        self._local_output_tokens = 0
        self._cloud_cost_usd = 0.0
        self._local_cost_usd = 0.0
        self._cost_usd = 0.0
        self._boundary_bytes = 0
        self._source_bytes = 0
        self._exposure_by_stage: dict[str, dict[str, int]] = {}
        self._canaries_leaked: list[str] = []

    @abstractmethod
    def run(self, example: DocExample) -> SystemResult:
        ...

    def _cloud_call(
        self,
        stage: str,
        messages: list[Message],
        example_id: str = "",
        **kwargs: Any,
    ) -> LLMResponse:
        adapter = cast(SynchronousModelClient, kwargs.pop("adapter", self.cloud))
        source_texts = cast(list[str], kwargs.pop("source_texts", []))
        candidate_canaries = cast(
            list[str], kwargs.pop("canaries", kwargs.pop("canaries_sent", []))
        )
        # Accepted temporarily for compatibility; exposure is always derived from the payload.
        kwargs.pop("boundary_bytes", None)
        subtask_id = str(kwargs.pop("subtask_id", ""))
        payload = adapter.build_payload(
            messages,
            temperature=self.temperature,
            response_format=kwargs.get("response_format"),
        )
        serialized_bytes = adapter.serialize_payload(payload)
        boundary = len(serialized_bytes)
        payload_sha256 = hashlib.sha256(serialized_bytes).hexdigest()
        message_text = "\n".join(message.content for message in messages)
        canaries = detect_leakage(message_text, candidate_canaries)
        # Count only source-derived strings actually present in this payload. Deduplicate within a call.
        present_sources = {text for text in source_texts if text and text in message_text}
        source_bytes = sum(len(text.encode("utf-8")) for text in present_sources)

        resp = adapter.complete(
            messages,
            temperature=self.temperature,
            cache_namespace=example_id,
            **kwargs,
        )
        cost = adapter.estimate_cost(resp)
        self._canaries_leaked.extend(canaries)

        self._cloud_tokens += resp.total_tokens
        self._cloud_input_tokens += resp.input_tokens
        self._cloud_output_tokens += resp.output_tokens
        self._cloud_cached_input_tokens += resp.cached_input_tokens
        self._cloud_cost_usd += cost
        self._cost_usd += cost
        self._boundary_bytes += boundary
        self._source_bytes += source_bytes
        stage_exposure = self._exposure_by_stage.setdefault(
            stage, {"calls": 0, "input_tokens": 0, "boundary_bytes": 0, "source_bytes": 0}
        )
        stage_exposure["calls"] += 1
        stage_exposure["input_tokens"] += resp.input_tokens
        stage_exposure["boundary_bytes"] += boundary
        stage_exposure["source_bytes"] += source_bytes

        self.logger.record_llm_call(
            system=self.name,
            stage=stage,
            role="cloud",
            model=resp.model,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            cost_usd=cost,
            cached_input_tokens=resp.cached_input_tokens,
            boundary_bytes=boundary,
            source_bytes=source_bytes,
            payload_sha256=payload_sha256,
            canaries_sent=canaries,
            example_id=example_id,
            subtask_id=subtask_id,
        )
        return resp

    def _local_call(
        self,
        stage: str,
        messages: list[Message],
        example_id: str = "",
        **kwargs: Any,
    ) -> LLMResponse:
        subtask_id = str(kwargs.pop("subtask_id", ""))
        resp = self.local.complete(
            messages,
            temperature=self.temperature,
            cache_namespace=example_id,
            **kwargs,
        )
        self._local_tokens += resp.total_tokens
        self._local_input_tokens += resp.input_tokens
        self._local_output_tokens += resp.output_tokens
        cost = self.local.estimate_cost(resp)
        self._local_cost_usd += cost
        self._cost_usd += cost

        self.logger.record_llm_call(
            system=self.name,
            stage=stage,
            role="local",
            model=resp.model,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            cost_usd=cost,
            boundary_bytes=0,
            example_id=example_id,
            subtask_id=subtask_id,
        )
        return resp

    def _finalize(
        self, example: DocExample, answer: str, start: float, **kwargs: Any
    ) -> SystemResult:
        summary = RunSummary(
            system=self.name,
            example_id=example.id,
            success=not kwargs.get("error"),
            answer=answer,
            gold=example.gold_answer,
            total_cloud_tokens=self._cloud_tokens,
            total_cloud_input_tokens=self._cloud_input_tokens,
            total_cloud_output_tokens=self._cloud_output_tokens,
            total_cloud_cached_input_tokens=self._cloud_cached_input_tokens,
            total_local_tokens=self._local_tokens,
            total_local_input_tokens=self._local_input_tokens,
            total_local_output_tokens=self._local_output_tokens,
            cloud_cost_usd=self._cloud_cost_usd,
            local_cost_usd=self._local_cost_usd,
            total_cost_usd=self._cost_usd,
            total_latency_ms=(time.perf_counter() - start) * 1000,
            total_boundary_bytes=self._boundary_bytes,
            total_source_bytes=self._source_bytes,
            exposure_by_stage=self._exposure_by_stage,
            canaries_exposed=list(set(self._canaries_leaked)),
            canaries_leaked=list(set(self._canaries_leaked)),
            retries=kwargs.get("retries", 0),
            escalations=kwargs.get("escalations", 0),
            error=kwargs.get("error", ""),
        )
        self.logger.log_run(summary)
        return SystemResult(
            answer=answer,
            cloud_tokens=self._cloud_tokens,
            cloud_input_tokens=self._cloud_input_tokens,
            cloud_output_tokens=self._cloud_output_tokens,
            cloud_cached_input_tokens=self._cloud_cached_input_tokens,
            local_tokens=self._local_tokens,
            local_input_tokens=self._local_input_tokens,
            local_output_tokens=self._local_output_tokens,
            cloud_cost_usd=self._cloud_cost_usd,
            local_cost_usd=self._local_cost_usd,
            cost_usd=self._cost_usd,
            latency_ms=summary.total_latency_ms,
            boundary_bytes=self._boundary_bytes,
            source_bytes=self._source_bytes,
            exposure_by_stage=self._exposure_by_stage,
            canaries_exposed=summary.canaries_exposed,
            canaries_leaked=summary.canaries_leaked,
            retries=summary.retries,
            escalations=summary.escalations,
            error=summary.error,
        )

    def _reset_counters(self) -> None:
        self._cloud_tokens = 0
        self._cloud_input_tokens = 0
        self._cloud_output_tokens = 0
        self._cloud_cached_input_tokens = 0
        self._local_tokens = 0
        self._local_input_tokens = 0
        self._local_output_tokens = 0
        self._cloud_cost_usd = 0.0
        self._local_cost_usd = 0.0
        self._cost_usd = 0.0
        self._boundary_bytes = 0
        self._source_bytes = 0
        self._exposure_by_stage = {}
        self._canaries_leaked = []

    def _parse_json(self, text: str) -> dict[str, Any]:
        text = text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            text = text.removeprefix("json")
        return cast(dict[str, Any], json.loads(text))
