from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from colmo.data.canary import DocExample, detect_leakage
from colmo.harness.accounting import AccountingLogger, RunSummary
from colmo.harness.adapters.base import Message


@dataclass
class SystemResult:
    answer: str
    cloud_tokens: int = 0
    local_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    boundary_bytes: int = 0
    canaries_leaked: list[str] = field(default_factory=list)
    retries: int = 0
    escalations: int = 0
    error: str = ""


class BaseSystem(ABC):
    name: str = "base"

    def __init__(self, cloud, local, prompts, logger: AccountingLogger, temperature: float = 0.0):
        self.cloud = cloud
        self.local = local
        self.prompts = prompts
        self.logger = logger
        self.temperature = temperature
        self._cloud_tokens = 0
        self._local_tokens = 0
        self._cost_usd = 0.0
        self._boundary_bytes = 0
        self._canaries_leaked: list[str] = []

    @abstractmethod
    def run(self, example: DocExample) -> SystemResult:
        ...

    def _cloud_call(self, stage: str, messages: list[Message], example_id: str = "", **kwargs):
        boundary = kwargs.pop("boundary_bytes", 0)
        canaries = kwargs.pop("canaries_sent", [])
        subtask_id = kwargs.pop("subtask_id", "")
        resp = self.cloud.complete(messages, temperature=self.temperature, **kwargs)
        cost = self.cloud.estimate_cost(resp)
        leaked = detect_leakage(resp.content, canaries) if canaries else []
        self._canaries_leaked.extend(leaked)

        self._cloud_tokens += resp.total_tokens
        self._cost_usd += cost
        self._boundary_bytes += boundary

        self.logger.record_llm_call(
            system=self.name,
            stage=stage,
            role="cloud",
            model=resp.model,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            cost_usd=cost,
            boundary_bytes=boundary,
            canaries_sent=canaries,
            example_id=example_id,
            subtask_id=subtask_id,
        )
        return resp

    def _local_call(self, stage: str, messages: list[Message], example_id: str = "", **kwargs):
        subtask_id = kwargs.pop("subtask_id", "")
        resp = self.local.complete(messages, temperature=self.temperature, **kwargs)
        self._local_tokens += resp.total_tokens

        self.logger.record_llm_call(
            system=self.name,
            stage=stage,
            role="local",
            model=resp.model,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            cost_usd=0.0,
            boundary_bytes=0,
            example_id=example_id,
            subtask_id=subtask_id,
        )
        return resp

    def _track_boundary(self, text: str, canaries: list[str]) -> tuple[int, list[str]]:
        leaked = detect_leakage(text, canaries)
        self._canaries_leaked.extend(leaked)
        return len(text.encode("utf-8")), leaked

    def _finalize(self, example: DocExample, answer: str, start: float, **kwargs) -> SystemResult:
        summary = RunSummary(
            system=self.name,
            example_id=example.id,
            success=not kwargs.get("error"),
            answer=answer,
            gold=example.gold_answer,
            total_cloud_tokens=self._cloud_tokens,
            total_local_tokens=self._local_tokens,
            total_cost_usd=self._cost_usd,
            total_latency_ms=(time.perf_counter() - start) * 1000,
            total_boundary_bytes=self._boundary_bytes,
            canaries_leaked=list(set(self._canaries_leaked)),
            retries=kwargs.get("retries", 0),
            escalations=kwargs.get("escalations", 0),
            error=kwargs.get("error", ""),
        )
        self.logger.log_run(summary)
        return SystemResult(
            answer=answer,
            cloud_tokens=self._cloud_tokens,
            local_tokens=self._local_tokens,
            cost_usd=self._cost_usd,
            latency_ms=summary.total_latency_ms,
            boundary_bytes=self._boundary_bytes,
            canaries_leaked=summary.canaries_leaked,
            retries=summary.retries,
            escalations=summary.escalations,
            error=summary.error,
        )

    def _reset_counters(self):
        self._cloud_tokens = 0
        self._local_tokens = 0
        self._cost_usd = 0.0
        self._boundary_bytes = 0
        self._canaries_leaked = []

    def _parse_json(self, text: str) -> dict:
        text = text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text)
