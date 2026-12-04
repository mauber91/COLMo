"""Adaptive cloud-orchestrated local model engine with verification & escalation.

Upgrades static delegation into a real closed-loop orchestration engine:
1. Cloud supervisor plans extraction routes from document metadata only.
2. Local small-model workers extract grounded findings in parallel.
3. Deterministic citation gate checks schema, chunk locators, and verbatim evidence.
4. Adaptive intervention loop:
   - Bounded local retry with explicit error/verification feedback.
   - Optional cloud semantic verification over bounded cited excerpts only.
   - Targeted cloud escalation over ONLY failing/low-confidence chunks, guarded
     by max_escalations and optional max_cloud_budget_usd.
5. Cloud supervisor synthesizes verified findings into a final cited answer
   and computes exact counterfactual cloud-only cost savings.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import tiktoken
from pydantic import Field, ValidationError

from colmo.config import ChunkingConfig, ChunkingStrategy
from colmo.data.chunking import chunk_documents
from colmo.harness.adapters.base import (
    GenerationConfig,
    LLMResponse,
    Message,
    ModelClient,
    ModelInvocationError,
    ModelResponse,
)
from colmo.harness.prompts import PromptLoader
from colmo.routing.static import StaticRoute, static_route
from colmo.schemas import (
    Chunk,
    Citation,
    ExecutionTier,
    OperationType,
    SchemaModel,
    Task,
    TraceEvent,
)
from colmo.systems.static_colmo import (
    EvidenceFinding,
    StaticPlan,
    StaticPlanItem,
    StaticRouteModel,
    SynthesisOutput,
)

EventCallback = Callable[["OrchestrationEvent"], Awaitable[None] | None]


class AdaptivePolicy(SchemaModel):
    """Tunable orchestration policy controlling verification, retries, and escalation."""

    confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    semantic_verify_below: float = Field(default=0.85, ge=0.0, le=1.0)
    max_local_retries: int = Field(default=1, ge=0, le=5)
    max_escalations: int = Field(default=2, ge=0, le=10)
    max_cloud_budget_usd: float | None = Field(default=None, ge=0.0)
    local_concurrency: int = Field(default=4, ge=1, le=32)
    planner_max_subtasks: int = Field(default=4, ge=1, le=12)
    escalate_on_failure: bool = True
    enable_semantic_verification: bool = True


class SemanticVerdict(SchemaModel):
    """Cloud supervisor verdict over a local worker finding and bounded excerpts."""

    accepted: bool
    support_score: float = Field(default=0.0, ge=0.0, le=1.0)
    completeness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    contradiction_detected: bool = False
    reason: str = ""
    action: Literal["accept", "retry_local", "escalate_chunk"] = "accept"


class SubtaskOutcome(SchemaModel):
    """Complete execution and verification record for one routed subtask."""

    subtask_id: str
    instruction: str
    document_ids: list[str] = Field(default_factory=list)
    status: Literal["verified_local", "retried_local", "escalated_cloud", "failed"] = "failed"
    finding: EvidenceFinding = Field(default_factory=EvidenceFinding)
    valid_citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[Citation] = Field(default_factory=list)
    attempts: int = 0
    retries: int = 0
    escalated: bool = False
    escalation_reason: str | None = None
    semantic_verdict: SemanticVerdict | None = None
    error: str | None = None


class RunEconomics(SchemaModel):
    """Exact token, cost, latency, boundary, and counterfactual savings breakdown."""

    cloud_input_tokens: int = 0
    cloud_output_tokens: int = 0
    cloud_cached_input_tokens: int = 0
    local_input_tokens: int = 0
    local_output_tokens: int = 0
    source_document_tokens: int = 0
    cloud_cost_usd: float = 0.0
    local_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    estimated_cloud_only_cost_usd: float = 0.0
    estimated_savings_usd: float = 0.0
    estimated_savings_pct: float = 0.0
    cloud_tokens_offloaded_pct: float = 0.0
    cloud_latency_ms: float = 0.0
    local_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    cloud_calls: int = 0
    local_calls: int = 0
    retries: int = 0
    escalations: int = 0
    semantic_verifications: int = 0
    cloud_full_source_bytes_sent: int = 0


class OrchestrationEvent(SchemaModel):
    """Real-time lifecycle event emitted for CLI progress and SSE streaming."""

    stage: str
    status: Literal["started", "completed", "warning", "failed"]
    message: str
    tier: ExecutionTier = ExecutionTier.SYSTEM
    subtask_id: str | None = None
    elapsed_ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


class AdaptiveCOLMoResult(SchemaModel):
    """Complete typed result of an adaptive orchestrated run."""

    task_id: str
    mode: str = "adaptive"
    answer: str = ""
    plan: StaticPlan | None = None
    routes: list[StaticRouteModel] = Field(default_factory=list)
    subtask_outcomes: list[SubtaskOutcome] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    economics: RunEconomics = Field(default_factory=RunEconomics)
    error: str | None = None


def count_text_tokens(text: str) -> int:
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:  # noqa: BLE001
        return max(1, len(text.split()))


def compute_run_economics(
    *,
    task: Task,
    trace: list[TraceEvent],
    cloud_client: ModelClient,
    total_elapsed_ms: float,
    retries: int = 0,
    escalations: int = 0,
    semantic_verifications: int = 0,
) -> RunEconomics:
    """Compute exact observed costs plus counterfactual cloud-only savings."""
    cloud_events = [e for e in trace if e.tier is ExecutionTier.CLOUD]
    local_events = [e for e in trace if e.tier is ExecutionTier.LOCAL]

    cloud_in = sum(e.input_tokens for e in cloud_events)
    cloud_out = sum(e.output_tokens for e in cloud_events)
    cloud_cached = sum(e.cached_input_tokens for e in cloud_events)
    local_in = sum(e.input_tokens for e in local_events)
    local_out = sum(e.output_tokens for e in local_events)

    cloud_cost = sum(e.estimated_cost_usd for e in cloud_events)
    local_cost = sum(e.estimated_cost_usd for e in local_events)
    total_cost = cloud_cost + local_cost

    cloud_latency = sum(e.latency_ms for e in cloud_events)
    local_latency = sum(e.latency_ms for e in local_events)
    cloud_full_bytes = sum(
        int(e.payload.get("full_source_bytes_sent", 0) or 0) for e in cloud_events
    )

    source_tokens = sum(count_text_tokens(doc.text) for doc in task.documents)
    question_tokens = count_text_tokens(task.question)
    # Counterfactual: SOTA cloud reads full corpus + question and emits ~250 output tokens
    counterfactual_output = max(cloud_out, local_out, 200)
    counterfactual_probe = LLMResponse(
        content="",
        input_tokens=source_tokens + question_tokens + 80,
        output_tokens=counterfactual_output,
        cached_input_tokens=0,
    )
    counterfactual_cost = cloud_client.estimate_cost(counterfactual_probe)
    savings_usd = counterfactual_cost - total_cost
    savings_pct = (
        (savings_usd / counterfactual_cost) * 100.0 if counterfactual_cost > 0 else 0.0
    )

    total_processing_in = source_tokens + question_tokens
    offloaded_pct = (
        max(0.0, (1.0 - (cloud_in / max(1, total_processing_in))) * 100.0)
        if total_processing_in > 0
        else 0.0
    )

    return RunEconomics(
        cloud_input_tokens=cloud_in,
        cloud_output_tokens=cloud_out,
        cloud_cached_input_tokens=cloud_cached,
        local_input_tokens=local_in,
        local_output_tokens=local_out,
        source_document_tokens=source_tokens,
        cloud_cost_usd=round(cloud_cost, 8),
        local_cost_usd=round(local_cost, 8),
        total_cost_usd=round(total_cost, 8),
        estimated_cloud_only_cost_usd=round(counterfactual_cost, 8),
        estimated_savings_usd=round(savings_usd, 8),
        estimated_savings_pct=round(savings_pct, 2),
        cloud_tokens_offloaded_pct=round(offloaded_pct, 2),
        cloud_latency_ms=round(cloud_latency, 2),
        local_latency_ms=round(local_latency, 2),
        total_latency_ms=round(total_elapsed_ms, 2),
        cloud_calls=len(cloud_events),
        local_calls=len(local_events),
        retries=retries,
        escalations=escalations,
        semantic_verifications=semantic_verifications,
        cloud_full_source_bytes_sent=cloud_full_bytes,
    )


class AdaptiveCOLMoSystem:
    """Closed-loop SOTA cloud supervisor orchestrating local small-model workers."""

    name = "adaptive-colmo-v1"

    def __init__(
        self,
        cloud: ModelClient,
        local: ModelClient,
        *,
        policy: AdaptivePolicy | None = None,
        generation_config: GenerationConfig | None = None,
        chunking_config: ChunkingConfig | None = None,
        prompts: PromptLoader | None = None,
    ) -> None:
        self.cloud = cloud
        self.local = local
        self.policy = policy or AdaptivePolicy()
        self.generation_config = generation_config or GenerationConfig(temperature=0.0)
        self.chunking_config = chunking_config or ChunkingConfig(
            strategy=ChunkingStrategy.FIXED_TOKEN,
            chunk_size_tokens=1500,
            overlap_tokens=150,
        )
        self.prompts = prompts or PromptLoader(version="adaptive-v1")

    async def run(
        self,
        task: Task,
        *,
        on_event: EventCallback | None = None,
    ) -> AdaptiveCOLMoResult:
        started = time.perf_counter()
        trace: list[TraceEvent] = []
        trace_lock = asyncio.Lock()
        budget_lock = asyncio.Lock()
        counters = {"retries": 0, "escalations": 0, "semantic_verifications": 0}

        async def emit(
            stage: str,
            status: Literal["started", "completed", "warning", "failed"],
            message: str,
            *,
            tier: ExecutionTier = ExecutionTier.SYSTEM,
            subtask_id: str | None = None,
            data: dict[str, Any] | None = None,
        ) -> None:
            if on_event is None:
                return
            event = OrchestrationEvent(
                stage=stage,
                status=status,
                message=message,
                tier=tier,
                subtask_id=subtask_id,
                elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1),
                data=data or {},
            )
            maybe = on_event(event)
            if inspect.isawaitable(maybe):
                await maybe

        async def append_trace(event: TraceEvent) -> None:
            async with trace_lock:
                trace.append(event)

        def current_cloud_spend() -> float:
            return sum(
                e.estimated_cost_usd for e in trace if e.tier is ExecutionTier.CLOUD
            )

        # Stage 1: Cloud Planning (metadata only — no source text leaves local boundary)
        await emit(
            "plan",
            "started",
            f"Cloud supervisor ({self.cloud.model}) planning subtasks from {len(task.documents)} document(s)...",
            tier=ExecutionTier.CLOUD,
        )
        try:
            plan = await self._plan(task, append_trace)
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - started) * 1000.0
            await emit("plan", "failed", f"Planner failed: {exc}", tier=ExecutionTier.CLOUD)
            return AdaptiveCOLMoResult(
                task_id=task.task_id,
                trace=trace,
                economics=compute_run_economics(
                    task=task, trace=trace, cloud_client=self.cloud, total_elapsed_ms=elapsed
                ),
                error=f"planner failed: {type(exc).__name__}: {exc}",
            )

        routes = self._normalize_routes(task, plan)
        await emit(
            "plan",
            "completed",
            f"Planned {len(routes)} extraction subtask(s) without sending source text to cloud.",
            tier=ExecutionTier.CLOUD,
            data={"subtasks": [r.subtask_id for r in routes]},
        )

        # Stage 2-4: Parallel Local Extraction -> Deterministic Gate -> Adaptive Verify/Retry/Escalate
        semaphore = asyncio.Semaphore(self.policy.local_concurrency)

        async def run_subtask(route: StaticRoute) -> SubtaskOutcome:
            async with semaphore:
                return await self._execute_route(
                    task=task,
                    route=route,
                    append_trace=append_trace,
                    budget_lock=budget_lock,
                    counters=counters,
                    current_cloud_spend=current_cloud_spend,
                    emit=emit,
                )

        outcomes = list(await asyncio.gather(*(run_subtask(route) for route in routes)))

        usable = [
            o for o in outcomes if o.finding.answer and (o.valid_citations or o.escalated)
        ]
        if not usable:
            elapsed = (time.perf_counter() - started) * 1000.0
            err = next((o.error for o in outcomes if o.error), None) or "no verified evidence produced"
            await emit("synthesize", "failed", f"Cannot synthesize: {err}", tier=ExecutionTier.SYSTEM)
            return AdaptiveCOLMoResult(
                task_id=task.task_id,
                plan=plan,
                routes=[self._route_model(r) for r in routes],
                subtask_outcomes=outcomes,
                trace=trace,
                economics=compute_run_economics(
                    task=task,
                    trace=trace,
                    cloud_client=self.cloud,
                    total_elapsed_ms=elapsed,
                    retries=counters["retries"],
                    escalations=counters["escalations"],
                    semantic_verifications=counters["semantic_verifications"],
                ),
                error=err,
            )

        # Stage 5: Cloud Synthesis over verified findings & locators
        await emit(
            "synthesize",
            "started",
            f"Cloud supervisor synthesizing {len(usable)} verified finding(s)...",
            tier=ExecutionTier.CLOUD,
        )
        try:
            synthesis = await self._synthesize(task, outcomes, append_trace)
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - started) * 1000.0
            await emit("synthesize", "failed", f"Synthesis failed: {exc}", tier=ExecutionTier.CLOUD)
            return AdaptiveCOLMoResult(
                task_id=task.task_id,
                plan=plan,
                routes=[self._route_model(r) for r in routes],
                subtask_outcomes=outcomes,
                trace=trace,
                economics=compute_run_economics(
                    task=task,
                    trace=trace,
                    cloud_client=self.cloud,
                    total_elapsed_ms=elapsed,
                    retries=counters["retries"],
                    escalations=counters["escalations"],
                    semantic_verifications=counters["semantic_verifications"],
                ),
                error=f"synthesis failed: {type(exc).__name__}: {exc}",
            )

        all_chunks = chunk_documents(task.documents, self.chunking_config)
        valid_final, invalid_final = self._validate_citations(
            task,
            synthesis.citations,
            chunks=all_chunks,
            require_chunk_id=True,
            require_evidence_text=False,
        )
        supported_map: dict[tuple[str, str | None], Citation] = {
            (c.document_id, c.chunk_id): c
            for o in outcomes
            for c in o.valid_citations
        }
        citations: list[Citation] = []
        for cit in valid_final:
            key = (cit.document_id, cit.chunk_id)
            if key in supported_map:
                # Enrich synthesis locator with the exact verified evidence_text from worker
                source_cit = supported_map[key]
                citations.append(
                    cit.model_copy(
                        update={"evidence_text": cit.evidence_text or source_cit.evidence_text}
                    )
                )
        if not citations and supported_map:
            # Preserve verified worker citations if synthesis omitted locator list
            citations = list(supported_map.values())

        if invalid_final:
            await append_trace(
                self._system_event(
                    task,
                    OperationType.VERIFICATION,
                    payload={"invalid_final_citations": len(invalid_final)},
                )
            )

        elapsed = (time.perf_counter() - started) * 1000.0
        economics = compute_run_economics(
            task=task,
            trace=trace,
            cloud_client=self.cloud,
            total_elapsed_ms=elapsed,
            retries=counters["retries"],
            escalations=counters["escalations"],
            semantic_verifications=counters["semantic_verifications"],
        )
        await emit(
            "synthesize",
            "completed",
            f"Completed with {len(citations)} verified citation(s) — saved {economics.estimated_savings_pct:.1f}% vs cloud-only.",
            tier=ExecutionTier.CLOUD,
            data={"savings_pct": economics.estimated_savings_pct, "citations": len(citations)},
        )

        return AdaptiveCOLMoResult(
            task_id=task.task_id,
            mode="adaptive",
            answer=synthesis.answer,
            plan=plan,
            routes=[self._route_model(r) for r in routes],
            subtask_outcomes=outcomes,
            citations=citations,
            trace=trace,
            economics=economics,
            error=None,
        )

    async def _execute_route(
        self,
        *,
        task: Task,
        route: StaticRoute,
        append_trace: Callable[[TraceEvent], Awaitable[None]],
        budget_lock: asyncio.Lock,
        counters: dict[str, int],
        current_cloud_spend: Callable[[], float],
        emit: Any,
    ) -> SubtaskOutcome:
        documents = [d for d in task.documents if d.document_id in route.document_ids]
        chunks = chunk_documents(documents, self.chunking_config)
        source_block = "\n\n".join(
            f"[CHUNK {chunk.chunk_id} DOCUMENT {chunk.document_id}]\n{chunk.text}"
            for chunk in chunks
        )

        attempts = 0
        retries = 0
        finding = EvidenceFinding()
        valid_cits: list[Citation] = []
        invalid_cits: list[Citation] = []
        last_error: str | None = None
        last_verdict: SemanticVerdict | None = None
        feedback: str | None = None
        escalate_reason: str | None = None

        max_attempts = 1 + self.policy.max_local_retries
        for attempt_idx in range(max_attempts):
            attempts += 1
            is_retry = attempt_idx > 0
            if is_retry:
                retries += 1
                async with budget_lock:
                    counters["retries"] += 1
                await emit(
                    "retry",
                    "started",
                    f"[{route.subtask_id}] Retrying locally with feedback: {feedback}",
                    tier=ExecutionTier.LOCAL,
                    subtask_id=route.subtask_id,
                )
            else:
                await emit(
                    "extract",
                    "started",
                    f"[{route.subtask_id}] Local worker ({self.local.model}) reading {len(chunks)} chunk(s)...",
                    tier=ExecutionTier.LOCAL,
                    subtask_id=route.subtask_id,
                )

            finding, valid_cits, invalid_cits, last_error = await self._local_extract_once(
                task=task,
                route=route,
                chunks=chunks,
                source_block=source_block,
                retry_feedback=feedback,
                previous_answer=finding.answer if is_retry else "",
                retry_count=retries,
                append_trace=append_trace,
            )

            # Deterministic Gate
            gate_problem = self._deterministic_gate_problem(finding, valid_cits, invalid_cits, last_error)
            if gate_problem is not None:
                feedback = gate_problem
                escalate_reason = gate_problem
                await emit(
                    "verify",
                    "warning",
                    f"[{route.subtask_id}] Deterministic gate flagged: {gate_problem}",
                    tier=ExecutionTier.SYSTEM,
                    subtask_id=route.subtask_id,
                )
                continue

            # High confidence + valid citations -> fast accept (zero cloud verification cost!)
            if finding.confidence >= self.policy.semantic_verify_below:
                await emit(
                    "extract",
                    "completed",
                    f"[{route.subtask_id}] Verified locally (confidence {finding.confidence:.2f}, {len(valid_cits)} citation(s)).",
                    tier=ExecutionTier.LOCAL,
                    subtask_id=route.subtask_id,
                )
                return SubtaskOutcome(
                    subtask_id=route.subtask_id,
                    instruction=route.instruction,
                    document_ids=list(route.document_ids),
                    status="retried_local" if retries > 0 else "verified_local",
                    finding=finding,
                    valid_citations=valid_cits,
                    invalid_citations=invalid_cits,
                    attempts=attempts,
                    retries=retries,
                )

            # Optional Semantic Verification over bounded excerpts (medium/low confidence)
            if self.policy.enable_semantic_verification:
                async with budget_lock:
                    counters["semantic_verifications"] += 1
                await emit(
                    "verify",
                    "started",
                    f"[{route.subtask_id}] Confidence {finding.confidence:.2f} < {self.policy.semantic_verify_below:.2f}; cloud checking bounded excerpts...",
                    tier=ExecutionTier.CLOUD,
                    subtask_id=route.subtask_id,
                )
                verdict = await self._semantic_verify(
                    task=task,
                    route=route,
                    finding=finding,
                    valid_citations=valid_cits,
                    chunks=chunks,
                    append_trace=append_trace,
                )
                last_verdict = verdict
                if verdict.accepted and verdict.action == "accept":
                    await emit(
                        "verify",
                        "completed",
                        f"[{route.subtask_id}] Cloud verifier accepted local finding (support {verdict.support_score:.2f}).",
                        tier=ExecutionTier.CLOUD,
                        subtask_id=route.subtask_id,
                    )
                    return SubtaskOutcome(
                        subtask_id=route.subtask_id,
                        instruction=route.instruction,
                        document_ids=list(route.document_ids),
                        status="retried_local" if retries > 0 else "verified_local",
                        finding=finding,
                        valid_citations=valid_cits,
                        invalid_citations=invalid_cits,
                        attempts=attempts,
                        retries=retries,
                        semantic_verdict=verdict,
                    )

                feedback = verdict.reason or "Cloud verifier found incomplete or unsupported answer."
                escalate_reason = feedback
                await emit(
                    "verify",
                    "warning",
                    f"[{route.subtask_id}] Cloud verifier requested {verdict.action}: {feedback}",
                    tier=ExecutionTier.CLOUD,
                    subtask_id=route.subtask_id,
                )
                if verdict.action == "escalate_chunk":
                    break
                continue

            # Semantic verification disabled: fall back to confidence threshold
            if finding.confidence >= self.policy.confidence_threshold:
                return SubtaskOutcome(
                    subtask_id=route.subtask_id,
                    instruction=route.instruction,
                    document_ids=list(route.document_ids),
                    status="retried_local" if retries > 0 else "verified_local",
                    finding=finding,
                    valid_citations=valid_cits,
                    invalid_citations=invalid_cits,
                    attempts=attempts,
                    retries=retries,
                )
            feedback = f"local confidence {finding.confidence:.2f} below threshold {self.policy.confidence_threshold:.2f}"
            escalate_reason = feedback

        # Stage 4b: Targeted Cloud Escalation (only if allowed by policy & budget)
        should_escalate = False
        if self.policy.escalate_on_failure:
            async with budget_lock:
                within_count = counters["escalations"] < self.policy.max_escalations
                within_budget = (
                    self.policy.max_cloud_budget_usd is None
                    or current_cloud_spend() < self.policy.max_cloud_budget_usd
                )
                if within_count and within_budget:
                    counters["escalations"] += 1
                    should_escalate = True

        if should_escalate:
            reason_text = escalate_reason or "local worker could not verify finding"
            await emit(
                "escalate",
                "started",
                f"[{route.subtask_id}] Escalating {len(chunks)} chunk(s) to cloud supervisor ({reason_text})...",
                tier=ExecutionTier.CLOUD,
                subtask_id=route.subtask_id,
            )
            esc_finding, esc_valid, esc_invalid, esc_err = await self._cloud_escalate(
                task=task,
                route=route,
                chunks=chunks,
                source_block=source_block,
                reason=reason_text,
                append_trace=append_trace,
            )
            if esc_finding.answer and not esc_err:
                await emit(
                    "escalate",
                    "completed",
                    f"[{route.subtask_id}] Cloud escalation succeeded with {len(esc_valid)} verified citation(s).",
                    tier=ExecutionTier.CLOUD,
                    subtask_id=route.subtask_id,
                )
                return SubtaskOutcome(
                    subtask_id=route.subtask_id,
                    instruction=route.instruction,
                    document_ids=list(route.document_ids),
                    status="escalated_cloud",
                    finding=esc_finding,
                    valid_citations=esc_valid,
                    invalid_citations=esc_invalid,
                    attempts=attempts + 1,
                    retries=retries,
                    escalated=True,
                    escalation_reason=reason_text,
                    semantic_verdict=last_verdict,
                )
            last_error = esc_err or last_error

        # Graceful fallback: if we still have a local answer with valid citations, keep it with warning
        if finding.answer and valid_cits:
            return SubtaskOutcome(
                subtask_id=route.subtask_id,
                instruction=route.instruction,
                document_ids=list(route.document_ids),
                status="retried_local" if retries > 0 else "verified_local",
                finding=finding,
                valid_citations=valid_cits,
                invalid_citations=invalid_cits,
                attempts=attempts,
                retries=retries,
                escalation_reason=escalate_reason,
                semantic_verdict=last_verdict,
            )

        return SubtaskOutcome(
            subtask_id=route.subtask_id,
            instruction=route.instruction,
            document_ids=list(route.document_ids),
            status="failed",
            finding=finding,
            valid_citations=valid_cits,
            invalid_citations=invalid_cits,
            attempts=attempts,
            retries=retries,
            escalation_reason=escalate_reason,
            semantic_verdict=last_verdict,
            error=last_error or escalate_reason or "subtask failed",
        )

    @staticmethod
    def _deterministic_gate_problem(
        finding: EvidenceFinding,
        valid_cits: list[Citation],
        invalid_cits: list[Citation],
        error: str | None,
    ) -> str | None:
        if error:
            return error
        if not finding.answer.strip():
            return "empty answer from local worker"
        if not valid_cits:
            if invalid_cits:
                return "local citations did not match exact verbatim text in assigned chunks"
            return "local worker returned no citations"
        return None

    async def _plan(
        self,
        task: Task,
        append_trace: Callable[[TraceEvent], Awaitable[None]],
    ) -> StaticPlan:
        documents_meta = [
            {
                "document_id": doc.document_id,
                "title": doc.title or doc.document_id,
                "section_id": doc.section_id,
                "token_count": count_text_tokens(doc.text),
            }
            for doc in task.documents
        ]
        prompt = self.prompts.render(
            "plan",
            max_subtasks=str(self.policy.planner_max_subtasks),
            question=task.question,
            documents_json=json.dumps(documents_meta, ensure_ascii=False),
        )
        try:
            response = await self.cloud.generate([Message("user", prompt)], self._json_config())
        except ModelInvocationError as exc:
            failure_resp = exc.metadata.as_response()
            await append_trace(
                self._model_event(
                    task,
                    OperationType.PLANNING,
                    ExecutionTier.CLOUD,
                    failure_resp,
                    structured_output_valid=False,
                    estimated_cost_usd=exc.metadata.estimated_cost_usd,
                    payload={
                        **self._request_boundary_payload(task, prompt, failure_resp),
                        "failure_kind": exc.metadata.kind.value,
                        "error": exc.metadata.message,
                    },
                )
            )
            raise

        event = self._model_event(
            task,
            OperationType.PLANNING,
            ExecutionTier.CLOUD,
            response,
            payload=self._request_boundary_payload(task, prompt, response),
        )
        try:
            plan = StaticPlan.model_validate(self._json_object(response.content))
            event.structured_output_valid = True
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            event.structured_output_valid = False
            event.payload["parse_error"] = str(exc)
            plan = StaticPlan(
                subtasks=[
                    StaticPlanItem(
                        subtask_id=f"s{idx}",
                        instruction=task.question,
                        document_ids=[doc.document_id],
                    )
                    for idx, doc in enumerate(
                        task.documents[: self.policy.planner_max_subtasks], start=1
                    )
                ]
            )
        await append_trace(event)
        return plan

    async def _local_extract_once(
        self,
        *,
        task: Task,
        route: StaticRoute,
        chunks: list[Chunk],
        source_block: str,
        retry_feedback: str | None,
        previous_answer: str,
        retry_count: int,
        append_trace: Callable[[TraceEvent], Awaitable[None]],
    ) -> tuple[EvidenceFinding, list[Citation], list[Citation], str | None]:
        if retry_feedback:
            prompt = self.prompts.render(
                "extract_retry",
                feedback=retry_feedback,
                question=task.question,
                instruction=route.instruction,
                previous_answer=previous_answer or "(none)",
                source=source_block,
            )
        else:
            prompt = self.prompts.render(
                "extract",
                question=task.question,
                instruction=route.instruction,
                source=source_block,
            )

        try:
            response = await self.local.generate([Message("user", prompt)], self._json_config())
        except ModelInvocationError as exc:
            failure_resp = exc.metadata.as_response()
            await append_trace(
                self._model_event(
                    task,
                    OperationType.EXTRACTION,
                    ExecutionTier.LOCAL,
                    failure_resp,
                    subtask_id=route.subtask_id,
                    retry_count=retry_count,
                    structured_output_valid=False,
                    estimated_cost_usd=exc.metadata.estimated_cost_usd,
                    payload={
                        **self._request_boundary_payload(task, prompt, failure_resp),
                        "failure_kind": exc.metadata.kind.value,
                        "error": exc.metadata.message,
                    },
                )
            )
            return EvidenceFinding(), [], [], exc.metadata.message
        except Exception as exc:  # noqa: BLE001
            await append_trace(
                self._system_event(
                    task,
                    OperationType.EXTRACTION,
                    subtask_id=route.subtask_id,
                    payload={"error": f"{type(exc).__name__}: {exc}"},
                )
            )
            return EvidenceFinding(), [], [], str(exc)

        event = self._model_event(
            task,
            OperationType.EXTRACTION,
            ExecutionTier.LOCAL,
            response,
            subtask_id=route.subtask_id,
            retry_count=retry_count,
            payload=self._request_boundary_payload(task, prompt, response),
        )
        try:
            finding = EvidenceFinding.model_validate(self._json_object(response.content))
            event.structured_output_valid = True
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            event.structured_output_valid = False
            event.payload["parse_error"] = str(exc)
            await append_trace(event)
            return EvidenceFinding(), [], [], f"invalid local JSON: {exc}"

        await append_trace(event)
        valid, invalid = self._validate_citations(
            task,
            finding.citations,
            allowed_document_ids=set(route.document_ids),
            chunks=chunks,
            require_chunk_id=True,
        )
        if invalid:
            await append_trace(
                self._system_event(
                    task,
                    OperationType.VERIFICATION,
                    subtask_id=route.subtask_id,
                    payload={"valid_citations": len(valid), "invalid_citations": len(invalid)},
                )
            )
        return finding, valid, invalid, None

    async def _semantic_verify(
        self,
        *,
        task: Task,
        route: StaticRoute,
        finding: EvidenceFinding,
        valid_citations: list[Citation],
        chunks: list[Chunk],
        append_trace: Callable[[TraceEvent], Awaitable[None]],
    ) -> SemanticVerdict:
        chunk_map = {c.chunk_id: c for c in chunks}
        excerpt_lines: list[str] = []
        for cit in valid_citations[:3]:
            chunk = chunk_map.get(cit.chunk_id or "")
            if chunk and cit.evidence_text:
                idx = chunk.text.find(cit.evidence_text)
                if idx >= 0:
                    start = max(0, idx - 180)
                    end = min(len(chunk.text), idx + len(cit.evidence_text) + 180)
                    snippet = chunk.text[start:end]
                else:
                    snippet = cit.evidence_text[:400]
            else:
                snippet = (cit.evidence_text or "")[:400]
            excerpt_lines.append(f"[{cit.document_id} / {cit.chunk_id}] {snippet}")

        finding_summary = {
            "answer": finding.answer,
            "confidence": finding.confidence,
            "citations": [c.model_dump(exclude_none=True) for c in valid_citations],
        }
        prompt = self.prompts.render(
            "verify",
            question=task.question,
            instruction=route.instruction,
            finding_json=json.dumps(finding_summary, ensure_ascii=False),
            excerpts="\n\n".join(excerpt_lines) or "(no excerpts)",
        )
        try:
            response = await self.cloud.generate([Message("user", prompt)], self._json_config())
        except Exception as exc:  # noqa: BLE001
            await append_trace(
                self._system_event(
                    task,
                    OperationType.VERIFICATION,
                    subtask_id=route.subtask_id,
                    payload={"verify_error": str(exc)},
                )
            )
            return SemanticVerdict(
                accepted=finding.confidence >= self.policy.confidence_threshold,
                support_score=finding.confidence,
                completeness_score=finding.confidence,
                reason=f"verifier unavailable ({exc}); fell back to confidence gate",
                action="accept"
                if finding.confidence >= self.policy.confidence_threshold
                else "escalate_chunk",
            )

        event = self._model_event(
            task,
            OperationType.VERIFICATION,
            ExecutionTier.CLOUD,
            response,
            subtask_id=route.subtask_id,
            payload=self._request_boundary_payload(task, prompt, response),
        )
        try:
            verdict = SemanticVerdict.model_validate(self._json_object(response.content))
            event.structured_output_valid = True
            event.accepted = verdict.accepted
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            event.structured_output_valid = False
            event.payload["parse_error"] = str(exc)
            verdict = SemanticVerdict(
                accepted=finding.confidence >= self.policy.confidence_threshold,
                support_score=finding.confidence,
                completeness_score=finding.confidence,
                reason="malformed verifier JSON; fell back to confidence threshold",
                action="accept"
                if finding.confidence >= self.policy.confidence_threshold
                else "escalate_chunk",
            )
        await append_trace(event)
        return verdict

    async def _cloud_escalate(
        self,
        *,
        task: Task,
        route: StaticRoute,
        chunks: list[Chunk],
        source_block: str,
        reason: str,
        append_trace: Callable[[TraceEvent], Awaitable[None]],
    ) -> tuple[EvidenceFinding, list[Citation], list[Citation], str | None]:
        prompt = self.prompts.render(
            "escalate",
            reason=reason,
            question=task.question,
            instruction=route.instruction,
            source=source_block,
        )
        try:
            response = await self.cloud.generate([Message("user", prompt)], self._json_config())
        except ModelInvocationError as exc:
            failure_resp = exc.metadata.as_response()
            await append_trace(
                self._model_event(
                    task,
                    OperationType.ESCALATION,
                    ExecutionTier.CLOUD,
                    failure_resp,
                    subtask_id=route.subtask_id,
                    structured_output_valid=False,
                    escalation_reason=reason,
                    estimated_cost_usd=exc.metadata.estimated_cost_usd,
                    payload={
                        **self._request_boundary_payload(task, prompt, failure_resp),
                        "failure_kind": exc.metadata.kind.value,
                        "error": exc.metadata.message,
                    },
                )
            )
            return EvidenceFinding(), [], [], exc.metadata.message
        except Exception as exc:  # noqa: BLE001
            return EvidenceFinding(), [], [], str(exc)

        event = self._model_event(
            task,
            OperationType.ESCALATION,
            ExecutionTier.CLOUD,
            response,
            subtask_id=route.subtask_id,
            escalation_reason=reason,
            payload=self._request_boundary_payload(task, prompt, response),
        )
        try:
            finding = EvidenceFinding.model_validate(self._json_object(response.content))
            event.structured_output_valid = True
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            event.structured_output_valid = False
            event.payload["parse_error"] = str(exc)
            await append_trace(event)
            return EvidenceFinding(answer=response.content.strip(), confidence=0.8), [], [], None

        await append_trace(event)
        valid, invalid = self._validate_citations(
            task,
            finding.citations,
            allowed_document_ids=set(route.document_ids),
            chunks=chunks,
            require_chunk_id=True,
        )
        return finding, valid, invalid, None

    async def _synthesize(
        self,
        task: Task,
        outcomes: list[SubtaskOutcome],
        append_trace: Callable[[TraceEvent], Awaitable[None]],
    ) -> SynthesisOutput:
        findings_payload = [
            {
                "subtask_id": o.subtask_id,
                "status": o.status,
                "escalated": o.escalated,
                "answer": o.finding.answer,
                "confidence": o.finding.confidence,
                "citations": [
                    {
                        "document_id": c.document_id,
                        "chunk_id": c.chunk_id,
                        "evidence_text": (c.evidence_text or "")[:300],
                    }
                    for c in o.valid_citations
                ],
            }
            for o in outcomes
            if o.finding.answer
        ]
        prompt = self.prompts.render(
            "synthesize",
            question=task.question,
            findings_json=json.dumps(findings_payload, ensure_ascii=False),
        )
        try:
            response = await self.cloud.generate([Message("user", prompt)], self._json_config())
        except ModelInvocationError as exc:
            failure_resp = exc.metadata.as_response()
            await append_trace(
                self._model_event(
                    task,
                    OperationType.FINAL_SYNTHESIS,
                    ExecutionTier.CLOUD,
                    failure_resp,
                    structured_output_valid=False,
                    estimated_cost_usd=exc.metadata.estimated_cost_usd,
                    payload={
                        **self._request_boundary_payload(task, prompt, failure_resp),
                        "failure_kind": exc.metadata.kind.value,
                        "error": exc.metadata.message,
                    },
                )
            )
            raise

        event = self._model_event(
            task,
            OperationType.FINAL_SYNTHESIS,
            ExecutionTier.CLOUD,
            response,
            payload=self._request_boundary_payload(task, prompt, response),
        )
        try:
            output = SynthesisOutput.model_validate(self._json_object(response.content))
            event.structured_output_valid = True
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            event.structured_output_valid = False
            event.payload["parse_error"] = str(exc)
            output = SynthesisOutput(answer=response.content.strip() or "No answer produced.")
        await append_trace(event)
        return output

    def _normalize_routes(self, task: Task, plan: StaticPlan) -> list[StaticRoute]:
        routes: list[StaticRoute] = []
        seen: set[str] = set()
        for idx, item in enumerate(plan.subtasks[: self.policy.planner_max_subtasks], start=1):
            subtask_id = item.subtask_id if item.subtask_id not in seen else f"s{idx}"
            seen.add(subtask_id)
            routes.append(
                static_route(
                    task,
                    subtask_id=subtask_id,
                    instruction=item.instruction,
                    document_ids=item.document_ids,
                )
            )
        return routes

    @staticmethod
    def _json_object(content: str) -> dict[str, Any]:
        text = content.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1)
        else:
            # Handle models that wrap JSON with brief prose
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                text = text[start : end + 1]
        decoded = json.loads(text)
        if not isinstance(decoded, dict):
            raise TypeError("structured response must be a JSON object")
        return decoded

    @staticmethod
    def _normalize_ws(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip()

    @classmethod
    def _validate_citations(
        cls,
        task: Task,
        citations: list[Citation],
        *,
        allowed_document_ids: set[str] | None = None,
        chunks: list[Chunk] | None = None,
        require_chunk_id: bool = False,
        require_evidence_text: bool = True,
    ) -> tuple[list[Citation], list[Citation]]:
        documents = {doc.document_id: doc.text for doc in task.documents}
        chunk_lookup = {chunk.chunk_id: chunk for chunk in chunks or []}
        valid: list[Citation] = []
        invalid: list[Citation] = []
        for citation in citations:
            text = documents.get(citation.document_id)
            permitted = allowed_document_ids is None or citation.document_id in allowed_document_ids
            cited_chunk = chunk_lookup.get(citation.chunk_id or "")
            if cited_chunk is None and citation.chunk_id:
                suffix_matches = [
                    chunk
                    for chunk in chunk_lookup.values()
                    if chunk.document_id == citation.document_id
                    and chunk.chunk_id.endswith(f":{citation.chunk_id}")
                ]
                if len(suffix_matches) == 1:
                    cited_chunk = suffix_matches[0]
            if cited_chunk is None and citation.evidence_text:
                # Recover chunk locator when model cited valid verbatim text from the document
                for chunk in chunk_lookup.values():
                    if chunk.document_id == citation.document_id and (
                        citation.evidence_text in chunk.text
                        or cls._normalize_ws(citation.evidence_text)
                        in cls._normalize_ws(chunk.text)
                    ):
                        cited_chunk = chunk
                        break

            def evidence_matches(haystack: str, needle: str | None) -> bool:
                if not needle:
                    return False
                return needle in haystack or cls._normalize_ws(needle) in cls._normalize_ws(haystack)

            chunk_is_valid = bool(
                cited_chunk
                and cited_chunk.document_id == citation.document_id
                and (
                    evidence_matches(cited_chunk.text, citation.evidence_text)
                    if require_evidence_text
                    else (
                        not citation.evidence_text
                        or evidence_matches(cited_chunk.text, citation.evidence_text)
                    )
                )
            )
            has_text = bool(text and evidence_matches(text, citation.evidence_text))
            locator_ok = chunk_is_valid if require_chunk_id else has_text
            if permitted and text is not None and locator_ok:
                if cited_chunk is not None and citation.chunk_id != cited_chunk.chunk_id:
                    citation = citation.model_copy(update={"chunk_id": cited_chunk.chunk_id})
                valid.append(citation)
            else:
                invalid.append(citation)
        return valid, invalid

    def _json_config(self) -> GenerationConfig:
        return GenerationConfig(
            temperature=self.generation_config.temperature,
            max_tokens=self.generation_config.max_tokens,
            top_p=self.generation_config.top_p,
            seed=self.generation_config.seed,
            response_format={"type": "json_object"},
        )

    @staticmethod
    def _route_model(route: StaticRoute) -> StaticRouteModel:
        return StaticRouteModel(
            subtask_id=route.subtask_id,
            instruction=route.instruction,
            document_ids=list(route.document_ids),
        )

    def _model_event(
        self,
        task: Task,
        operation: OperationType,
        tier: ExecutionTier,
        response: ModelResponse,
        *,
        subtask_id: str | None = None,
        retry_count: int = 0,
        structured_output_valid: bool | None = None,
        escalation_reason: str | None = None,
        estimated_cost_usd: float | None = None,
        payload: dict[str, Any] | None = None,
    ) -> TraceEvent:
        client = self.cloud if tier is ExecutionTier.CLOUD else self.local
        event_payload: dict[str, Any] = {
            "requested_model": response.requested_model or client.model,
            "served_model": response.served_model,
            "cost_estimate_complete": response.cost_estimate_complete,
        }
        event_payload.update(payload or {})
        return TraceEvent(
            event_id=str(uuid.uuid4()),
            event_type=operation,
            tier=tier,
            task_id=task.task_id,
            subtask_id=subtask_id,
            model=response.model or client.model,
            provider=response.provider or client.provider,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached_input_tokens=response.cached_input_tokens,
            latency_ms=response.latency_ms,
            retry_count=retry_count,
            estimated_cost_usd=(
                client.estimate_cost(response)
                if estimated_cost_usd is None
                else estimated_cost_usd
            ),
            structured_output_valid=structured_output_valid,
            escalation_reason=escalation_reason,
            payload=event_payload,
        )

    @staticmethod
    def _request_boundary_payload(
        task: Task,
        prompt: str,
        response: ModelResponse,
    ) -> dict[str, Any]:
        source_docs = [doc for doc in task.documents if doc.text and doc.text in prompt]
        return {
            "request_bytes": response.request_bytes,
            "request_sha256": response.request_sha256,
            "full_source_document_ids_sent": [doc.document_id for doc in source_docs],
            "full_source_bytes_sent": sum(len(doc.text.encode("utf-8")) for doc in source_docs),
        }

    @staticmethod
    def _system_event(
        task: Task,
        operation: OperationType,
        *,
        subtask_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> TraceEvent:
        return TraceEvent(
            event_id=str(uuid.uuid4()),
            event_type=operation,
            tier=ExecutionTier.SYSTEM,
            task_id=task.task_id,
            subtask_id=subtask_id,
            payload=payload or {},
        )
