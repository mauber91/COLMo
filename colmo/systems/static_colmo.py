"""Typed Phase 2 static cloud/local delegation system.

Cloud calls receive task metadata and local findings only.  Source documents
are supplied exclusively to the local evidence extractor.  This boundary is
intentional and makes the static baseline easy to audit before learned routing
is introduced in a later phase.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from pydantic import Field, ValidationError

from colmo.config import ChunkingConfig, ChunkingStrategy
from colmo.data.chunking import chunk_documents
from colmo.harness.adapters.base import (
    GenerationConfig,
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


class StaticPlanItem(SchemaModel):
    """A single local evidence-extraction instruction proposed by the cloud."""

    subtask_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    document_ids: list[str] = Field(default_factory=list)


class StaticPlan(SchemaModel):
    """Structured planner output, normalized before it is executed."""

    subtasks: list[StaticPlanItem] = Field(min_length=1)


class EvidenceFinding(SchemaModel):
    """One source-grounded finding returned by the local evidence model."""

    answer: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    citations: list[Citation] = Field(default_factory=list)


class LocalEvidenceResult(SchemaModel):
    """Validated result of one local static-route job."""

    subtask_id: str = Field(min_length=1)
    finding: EvidenceFinding
    valid_citations: list[Citation] = Field(default_factory=list)
    invalid_citations: list[Citation] = Field(default_factory=list)
    raw_response: str = ""
    error: str | None = None


class SynthesisOutput(SchemaModel):
    """Structured cloud answer using citations returned by local workers."""

    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)


class StaticCOLMoResult(SchemaModel):
    """Complete typed artifact for one static-delegation task execution."""

    task_id: str
    answer: str = ""
    plan: StaticPlan | None = None
    routes: list[StaticRouteModel] = Field(default_factory=list)
    local_results: list[LocalEvidenceResult] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    error: str | None = None


class StaticRouteModel(SchemaModel):
    """Serializable counterpart of :class:`colmo.routing.static.StaticRoute`."""

    subtask_id: str
    instruction: str
    document_ids: list[str]


class StaticCOLMoSystem:
    """Static Phase 2 system with cloud planning/synthesis and local reading.

    ``run`` is async because it uses the provider-neutral ``ModelClient``
    protocol directly.  It works with deterministic mocks and OpenAI-compatible
    adapters such as ``LocalAdapter`` without any sync adapter shims.
    """

    name = "static-colmo-v1"

    def __init__(
        self,
        cloud: ModelClient,
        local: ModelClient,
        *,
        generation_config: GenerationConfig | None = None,
        chunking_config: ChunkingConfig | None = None,
        prompts: PromptLoader | None = None,
        planner_max_subtasks: int = 4,
    ) -> None:
        if planner_max_subtasks < 1:
            raise ValueError("planner_max_subtasks must be at least 1")
        self.cloud = cloud
        self.local = local
        self.generation_config = generation_config or GenerationConfig(temperature=0.0)
        self.chunking_config = chunking_config or ChunkingConfig(
            strategy=ChunkingStrategy.SECTION
        )
        self.prompts = prompts or PromptLoader(version="phase2-v1")
        self.planner_max_subtasks = planner_max_subtasks

    async def run(self, task: Task) -> StaticCOLMoResult:
        """Execute a task and preserve every model-stage trace event."""

        started = time.perf_counter()
        trace: list[TraceEvent] = []
        try:
            plan, _planner_response = await self._plan(task, trace)
        except Exception as exc:  # noqa: BLE001 - provider errors become typed result artifacts
            return StaticCOLMoResult(
                task_id=task.task_id,
                trace=trace,
                error=f"planner failed: {type(exc).__name__}: {exc}",
            )

        routes = self._normalize_routes(task, plan)
        local_results: list[LocalEvidenceResult] = []
        for route in routes:
            local_results.append(await self._extract(task, route, trace))

        if not any(
            result.finding.answer and result.valid_citations and not result.error
            for result in local_results
        ):
            extraction_error = next(
                (result.error for result in local_results if result.error),
                None,
            )
            return StaticCOLMoResult(
                task_id=task.task_id,
                plan=plan,
                routes=[self._route_model(route) for route in routes],
                local_results=local_results,
                trace=trace,
                error=(
                    f"local extraction failed: {extraction_error}"
                    if extraction_error
                    else "no valid source-cited local evidence"
                ),
            )

        try:
            synthesis, _ = await self._synthesize(task, local_results, trace)
        except Exception as exc:  # noqa: BLE001 - provider errors become typed result artifacts
            return StaticCOLMoResult(
                task_id=task.task_id,
                plan=plan,
                routes=[self._route_model(route) for route in routes],
                local_results=local_results,
                trace=trace,
                error=f"synthesis failed: {type(exc).__name__}: {exc}",
            )

        valid_final, invalid_final = self._validate_citations(
            task,
            synthesis.citations,
            chunks=chunk_documents(task.documents, self.chunking_config),
            require_chunk_id=True,
            require_evidence_text=False,
        )
        # A synthesis citation must have appeared in locally validated evidence;
        # this prevents the cloud from inventing a source locator.
        supported_locators = {
            (citation.document_id, citation.chunk_id)
            for result in local_results
            for citation in result.valid_citations
        }
        citations = [
            citation
            for citation in valid_final
            if (citation.document_id, citation.chunk_id) in supported_locators
        ]
        if invalid_final or len(citations) != len(valid_final):
            trace.append(
                self._system_event(
                    task,
                    OperationType.VERIFICATION,
                    payload={
                        "invalid_final_citations": len(invalid_final),
                        "unsupported_final_citations": len(valid_final) - len(citations),
                    },
                )
            )
        next(
            event for event in reversed(trace) if event.event_type is OperationType.FINAL_SYNTHESIS
        ).payload["total_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return StaticCOLMoResult(
            task_id=task.task_id,
            answer=synthesis.answer,
            plan=plan,
            routes=[self._route_model(route) for route in routes],
            local_results=local_results,
            citations=citations,
            trace=trace,
            error=None if citations else "synthesis produced no supported citations",
        )

    async def _plan(self, task: Task, trace: list[TraceEvent]) -> tuple[StaticPlan, ModelResponse]:
        documents = [
            {
                "document_id": document.document_id,
                "title": document.title,
                "section_id": document.section_id,
            }
            for document in task.documents
        ]
        prompt = self.prompts.render(
            "plan",
            max_subtasks=str(self.planner_max_subtasks),
            question=task.question,
            documents_json=json.dumps(documents, ensure_ascii=False),
        )
        try:
            response = await self.cloud.generate(
                [Message("user", prompt)], self._json_config()
            )
        except ModelInvocationError as exc:
            failure_response = exc.metadata.as_response()
            trace.append(
                self._model_event(
                    task,
                    OperationType.PLANNING,
                    ExecutionTier.CLOUD,
                    failure_response,
                    structured_output_valid=False,
                    estimated_cost_usd=exc.metadata.estimated_cost_usd,
                    payload={
                        **self._request_boundary_payload(task, prompt, failure_response),
                        "failure_kind": exc.metadata.kind.value,
                        "error": exc.metadata.message,
                        "cost_estimate_complete": exc.metadata.cost_estimate_complete,
                    },
                )
            )
            raise
        trace.append(
            self._model_event(
                task,
                OperationType.PLANNING,
                ExecutionTier.CLOUD,
                response,
                structured_output_valid=None,
                payload=self._request_boundary_payload(task, prompt, response),
            )
        )
        try:
            plan = StaticPlan.model_validate(self._json_object(response.content))
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            # A deterministic fallback preserves static execution even when a
            # provider ignores JSON mode.
            plan = StaticPlan(subtasks=[StaticPlanItem(subtask_id="s1", instruction=task.question)])
            trace[-1].structured_output_valid = False
            trace[-1].payload["parse_error"] = str(exc)
        else:
            trace[-1].structured_output_valid = True
        return plan, response

    def _normalize_routes(self, task: Task, plan: StaticPlan) -> list[StaticRoute]:
        routes: list[StaticRoute] = []
        seen: set[str] = set()
        for index, item in enumerate(plan.subtasks[: self.planner_max_subtasks], start=1):
            subtask_id = item.subtask_id if item.subtask_id not in seen else f"s{index}"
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

    async def _extract(
        self, task: Task, route: StaticRoute, trace: list[TraceEvent]
    ) -> LocalEvidenceResult:
        documents = [
            document for document in task.documents if document.document_id in route.document_ids
        ]
        chunks = chunk_documents(documents, self.chunking_config)
        source = "\n\n".join(
            f"[CHUNK {chunk.chunk_id} DOCUMENT {chunk.document_id}]\n{chunk.text}"
            for chunk in chunks
        )
        prompt = self.prompts.render(
            "extract",
            question=task.question,
            instruction=route.instruction,
            source=source,
        )
        try:
            response = await self.local.generate([Message("user", prompt)], self._json_config())
        except ModelInvocationError as exc:
            failure_response = exc.metadata.as_response()
            trace.append(
                self._model_event(
                    task,
                    OperationType.EXTRACTION,
                    ExecutionTier.LOCAL,
                    failure_response,
                    subtask_id=route.subtask_id,
                    structured_output_valid=False,
                    estimated_cost_usd=exc.metadata.estimated_cost_usd,
                    payload={
                        **self._request_boundary_payload(task, prompt, failure_response),
                        "failure_kind": exc.metadata.kind.value,
                        "error": exc.metadata.message,
                        "cost_estimate_complete": exc.metadata.cost_estimate_complete,
                    },
                )
            )
            return LocalEvidenceResult(
                subtask_id=route.subtask_id,
                finding=EvidenceFinding(),
                error=exc.metadata.message,
            )
        except Exception as exc:  # noqa: BLE001 - deterministic failures remain artifacts
            trace.append(
                self._system_event(
                    task,
                    OperationType.EXTRACTION,
                    subtask_id=route.subtask_id,
                    payload={"error": f"{type(exc).__name__}: {exc}"},
                )
            )
            return LocalEvidenceResult(
                subtask_id=route.subtask_id, finding=EvidenceFinding(), error=str(exc)
            )
        event = self._model_event(
            task,
            OperationType.EXTRACTION,
            ExecutionTier.LOCAL,
            response,
            subtask_id=route.subtask_id,
            structured_output_valid=None,
            payload=self._request_boundary_payload(task, prompt, response),
        )
        trace.append(event)
        try:
            finding = EvidenceFinding.model_validate(self._json_object(response.content))
            event.structured_output_valid = True
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            event.structured_output_valid = False
            event.payload["parse_error"] = str(exc)
            return LocalEvidenceResult(
                subtask_id=route.subtask_id,
                finding=EvidenceFinding(),
                raw_response=response.content,
                error=f"invalid local structured output: {exc}",
            )
        valid, invalid = self._validate_citations(
            task,
            finding.citations,
            allowed_document_ids=set(route.document_ids),
            chunks=chunks,
            require_chunk_id=True,
        )
        if invalid:
            trace.append(
                self._system_event(
                    task,
                    OperationType.VERIFICATION,
                    subtask_id=route.subtask_id,
                    payload={"valid_citations": len(valid), "invalid_citations": len(invalid)},
                )
            )
        return LocalEvidenceResult(
            subtask_id=route.subtask_id,
            finding=finding,
            valid_citations=valid,
            invalid_citations=invalid,
            raw_response=response.content,
        )

    async def _synthesize(
        self, task: Task, results: list[LocalEvidenceResult], trace: list[TraceEvent]
    ) -> tuple[SynthesisOutput, ModelResponse]:
        findings = [
            {
                "subtask_id": result.subtask_id,
                "answer": result.finding.answer,
                "confidence": result.finding.confidence,
                "citations": [
                    {"document_id": citation.document_id, "chunk_id": citation.chunk_id}
                    for citation in result.valid_citations
                ],
            }
            for result in results
        ]
        prompt = self.prompts.render(
            "synthesize",
            question=task.question,
            findings_json=json.dumps(findings, ensure_ascii=False),
        )
        try:
            response = await self.cloud.generate(
                [Message("user", prompt)], self._json_config()
            )
        except ModelInvocationError as exc:
            failure_response = exc.metadata.as_response()
            trace.append(
                self._model_event(
                    task,
                    OperationType.FINAL_SYNTHESIS,
                    ExecutionTier.CLOUD,
                    failure_response,
                    structured_output_valid=False,
                    estimated_cost_usd=exc.metadata.estimated_cost_usd,
                    payload={
                        **self._request_boundary_payload(task, prompt, failure_response),
                        "failure_kind": exc.metadata.kind.value,
                        "error": exc.metadata.message,
                        "cost_estimate_complete": exc.metadata.cost_estimate_complete,
                    },
                )
            )
            raise
        event = self._model_event(
            task,
            OperationType.FINAL_SYNTHESIS,
            ExecutionTier.CLOUD,
            response,
            structured_output_valid=None,
            payload=self._request_boundary_payload(task, prompt, response),
        )
        trace.append(event)
        try:
            output = SynthesisOutput.model_validate(self._json_object(response.content))
            event.structured_output_valid = True
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            event.structured_output_valid = False
            event.payload["parse_error"] = str(exc)
            # Preserve a usable output while making the invalid contract visible.
            output = SynthesisOutput(answer=response.content.strip() or "No answer produced.")
        return output, response

    @staticmethod
    def _json_object(content: str) -> dict[str, Any]:
        """Decode a JSON object, tolerating a Markdown fenced response."""
        text = content.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1)
        decoded = json.loads(text)
        if not isinstance(decoded, dict):
            raise TypeError("structured response must be a JSON object")
        return decoded

    @staticmethod
    def _validate_citations(
        task: Task,
        citations: list[Citation],
        *,
        allowed_document_ids: set[str] | None = None,
        chunks: list[Chunk] | None = None,
        require_chunk_id: bool = False,
        require_evidence_text: bool = True,
    ) -> tuple[list[Citation], list[Citation]]:
        documents = {document.document_id: document.text for document in task.documents}
        chunk_lookup = {chunk.chunk_id: chunk for chunk in chunks or []}
        valid: list[Citation] = []
        invalid: list[Citation] = []
        for citation in citations:
            text = documents.get(citation.document_id)
            permitted = allowed_document_ids is None or citation.document_id in allowed_document_ids
            has_exact_text = bool(citation.evidence_text and citation.evidence_text in (text or ""))
            has_valid_offsets = bool(
                text is not None
                and citation.start_char is not None
                and citation.end_char is not None
                and citation.end_char <= len(text)
            )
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
            chunk_is_valid = bool(
                cited_chunk
                and cited_chunk.document_id == citation.document_id
                and (
                    (citation.evidence_text and citation.evidence_text in cited_chunk.text)
                    if require_evidence_text
                    else (not citation.evidence_text or citation.evidence_text in cited_chunk.text)
                )
            )
            locator_is_valid = (
                chunk_is_valid if require_chunk_id else (has_exact_text or has_valid_offsets)
            )
            if permitted and text is not None and locator_is_valid:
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
        structured_output_valid: bool | None = None,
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
            estimated_cost_usd=(
                client.estimate_cost(response)
                if estimated_cost_usd is None
                else estimated_cost_usd
            ),
            structured_output_valid=structured_output_valid,
            payload=event_payload,
        )

    @staticmethod
    def _request_boundary_payload(
        task: Task,
        prompt: str,
        response: ModelResponse,
    ) -> dict[str, Any]:
        """Record an auditable fingerprint without persisting sensitive prompt text."""
        source_documents = [
            document for document in task.documents if document.text and document.text in prompt
        ]
        return {
            "request_bytes": response.request_bytes,
            "request_sha256": response.request_sha256,
            "full_source_document_ids_sent": [
                document.document_id for document in source_documents
            ],
            "full_source_bytes_sent": sum(
                len(document.text.encode("utf-8")) for document in source_documents
            ),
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
