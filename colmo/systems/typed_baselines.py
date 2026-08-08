"""Normalized async cloud-only and local-only Phase 2 baselines."""

from __future__ import annotations

import json
import uuid

from pydantic import Field, ValidationError

from colmo.harness.adapters.base import GenerationConfig, Message, ModelClient, ModelResponse
from colmo.schemas import Citation, ExecutionTier, OperationType, SchemaModel, Task, TraceEvent


class BaselineOutput(SchemaModel):
    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)


class TypedBaselineResult(SchemaModel):
    task_id: str
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    raw_response: str = ""
    error: str | None = None


class TypedBaselineSystem:
    """Run one model over the full normalized task using a shared prompt."""

    def __init__(
        self,
        client: ModelClient,
        *,
        name: str,
        tier: ExecutionTier,
        generation_config: GenerationConfig | None = None,
    ) -> None:
        self.client = client
        self.name = name
        self.tier = tier
        self.generation_config = generation_config or GenerationConfig(temperature=0.0)

    async def run(self, task: Task) -> TypedBaselineResult:
        documents = "\n\n".join(
            f"[DOCUMENT {document.document_id}]\n{document.text}" for document in task.documents
        )
        prompt = (
            "Return JSON only. Answer the question using only the supplied source. "
            "When possible, cite exact evidence_text copied from a source document. "
            'Schema: {"answer":"...","citations":[{"document_id":"...","evidence_text":"..."}]}\n'
            f"Question: {task.question}\nSource:\n{documents}"
        )
        try:
            response = await self.client.generate(
                [Message("user", prompt)],
                GenerationConfig(
                    temperature=self.generation_config.temperature,
                    max_tokens=self.generation_config.max_tokens,
                    response_format={"type": "json_object"},
                ),
            )
        except Exception as exc:  # noqa: BLE001 - provider failures belong in the task artifact.
            return TypedBaselineResult(task_id=task.task_id, error=f"{type(exc).__name__}: {exc}")

        event = self._event(task, response)
        try:
            decoded = json.loads(response.content)
            if not isinstance(decoded, dict):
                raise TypeError("baseline response must be a JSON object")
            output = BaselineOutput.model_validate(decoded)
            event.structured_output_valid = True
        except (json.JSONDecodeError, TypeError, ValidationError, ValueError) as exc:
            event.structured_output_valid = False
            event.payload["parse_error"] = str(exc)
            return TypedBaselineResult(
                task_id=task.task_id,
                answer=response.content.strip(),
                trace=[event],
                raw_response=response.content,
                error=f"invalid structured output: {exc}",
            )
        valid_citations = [
            citation
            for citation in output.citations
            if any(
                citation.document_id == document.document_id
                and bool(citation.evidence_text)
                and bool(citation.evidence_text and citation.evidence_text in document.text)
                for document in task.documents
            )
        ]
        return TypedBaselineResult(
            task_id=task.task_id,
            answer=output.answer,
            citations=valid_citations,
            trace=[event],
            raw_response=response.content,
        )

    def _event(self, task: Task, response: ModelResponse) -> TraceEvent:
        estimator = getattr(self.client, "estimate_cost", None)
        cost = float(estimator(response)) if callable(estimator) else 0.0
        return TraceEvent(
            event_id=str(uuid.uuid4()),
            event_type=OperationType.FINAL_SYNTHESIS,
            tier=self.tier,
            task_id=task.task_id,
            model=response.model or getattr(self.client, "model", None),
            provider="openai-compatible" if self.tier is ExecutionTier.LOCAL else "deterministic",
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached_input_tokens=response.cached_input_tokens,
            estimated_cost_usd=cost,
            latency_ms=response.latency_ms,
        )


def cloud_only_typed(client: ModelClient, generation_config: GenerationConfig | None = None) -> TypedBaselineSystem:
    return TypedBaselineSystem(
        client,
        name="cloud-only",
        tier=ExecutionTier.CLOUD,
        generation_config=generation_config,
    )


def local_only_typed(client: ModelClient, generation_config: GenerationConfig | None = None) -> TypedBaselineSystem:
    return TypedBaselineSystem(
        client,
        name="local-only",
        tier=ExecutionTier.LOCAL,
        generation_config=generation_config,
    )
