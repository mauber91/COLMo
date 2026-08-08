"""Provider-neutral, serializable domain contracts for COLMo experiments.

These models deliberately have no dependency on the current harness so they can
be adopted incrementally by loaders, systems, and reporting code.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SchemaModel(BaseModel):
    """Strict base model with stable JSON helpers for JSONL artifacts."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    def to_json(self) -> str:
        return self.model_dump_json(exclude_none=True)

    @classmethod
    def from_json(cls, value: str) -> Self:
        return cls.model_validate_json(value)


class TaskSplit(StrEnum):
    DEVELOPMENT = "development"
    VALIDATION = "validation"
    TEST = "test"


class OperationType(StrEnum):
    PLANNING = "planning"
    SEARCH = "search"
    READING = "reading"
    EXTRACTION = "extraction"
    SUMMARIZATION = "summarization"
    CLASSIFICATION = "classification"
    CONTRADICTION_DETECTION = "contradiction_detection"
    CANDIDATE_ANSWER = "candidate_answer"
    VERIFICATION = "verification"
    ESCALATION = "escalation"
    FINAL_SYNTHESIS = "final_synthesis"


class ExecutionTier(StrEnum):
    CLOUD = "cloud"
    LOCAL = "local"
    SYSTEM = "system"


class EscalationAction(StrEnum):
    RETRY_LOCAL = "retry_local"
    ESCALATE_CHUNK = "escalate_chunk"
    ESCALATE_SECTION = "escalate_section"
    ESCALATE_SUBQUESTION = "escalate_subquestion"
    ESCALATE_CONFLICT = "escalate_conflict"
    ESCALATE_FULL_TASK = "escalate_full_task"


class Document(SchemaModel):
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    title: str | None = None
    section_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceSpan(SchemaModel):
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    chunk_id: str | None = None
    section_id: str | None = None
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def offsets_are_complete_and_ordered(self) -> EvidenceSpan:
        if (self.start_char is None) != (self.end_char is None):
            raise ValueError("start_char and end_char must be supplied together")
        if self.start_char is not None and self.end_char is not None and self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class Chunk(SchemaModel):
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    section_id: str | None = None
    start_token: int | None = Field(default=None, ge=0)
    end_token: int | None = Field(default=None, ge=0)
    token_count: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def token_range_is_valid(self) -> Chunk:
        if (self.start_token is None) != (self.end_token is None):
            raise ValueError("start_token and end_token must be supplied together")
        if self.start_token is not None and self.end_token is not None and self.end_token < self.start_token:
            raise ValueError("end_token must not precede start_token")
        return self


class Citation(SchemaModel):
    document_id: str = Field(min_length=1)
    chunk_id: str | None = None
    evidence_text: str | None = None
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def citation_has_locator(self) -> Citation:
        if not (self.chunk_id or self.evidence_text or self.start_char is not None):
            raise ValueError("citation requires a chunk, evidence text, or character range")
        if (self.start_char is None) != (self.end_char is None):
            raise ValueError("citation character offsets must be supplied together")
        if self.start_char is not None and self.end_char is not None and self.end_char <= self.start_char:
            raise ValueError("citation end_char must be greater than start_char")
        return self


class Task(SchemaModel):
    task_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    documents: list[Document] = Field(min_length=1)
    reference_answer: str | list[str] | None = None
    evidence: list[EvidenceSpan] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("reference_answer")
    @classmethod
    def answers_are_nonempty(cls, answer: str | list[str] | None) -> str | list[str] | None:
        if isinstance(answer, str) and not answer.strip():
            raise ValueError("reference_answer cannot be blank")
        if isinstance(answer, list) and (not answer or any(not item.strip() for item in answer)):
            raise ValueError("reference_answer list must contain non-blank answers")
        return answer

    @model_validator(mode="after")
    def identifiers_are_consistent(self) -> Task:
        ids = [document.document_id for document in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError("document_id values must be unique within a task")
        known_documents = set(ids)
        for span in self.evidence or []:
            if span.document_id not in known_documents:
                raise ValueError(f"evidence refers to unknown document {span.document_id!r}")
        return self


class DelegatedTask(SchemaModel):
    subtask_id: str = Field(min_length=1)
    task_type: OperationType
    question: str = Field(min_length=1)
    chunk_ids: list[str] = Field(default_factory=list)
    required_output: dict[str, Any] = Field(default_factory=dict)
    parent_task_id: str | None = None


class LocalWorkerResult(SchemaModel):
    subtask_id: str = Field(min_length=1)
    relevant: bool
    summary: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    structured_output_valid: bool = True

    @model_validator(mode="after")
    def evidence_is_cited(self) -> LocalWorkerResult:
        if self.evidence and not self.citations:
            raise ValueError("local evidence must include at least one citation")
        return self


class VerificationResult(SchemaModel):
    accepted: bool
    support_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    contradiction_detected: bool = False
    missing_information: list[str] = Field(default_factory=list)
    escalation_action: EscalationAction | None = None


class TraceEvent(SchemaModel):
    event_id: str = Field(min_length=1)
    event_type: OperationType
    tier: ExecutionTier
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    parent_event_id: str | None = None
    task_id: str | None = None
    subtask_id: str | None = None
    model: str | None = None
    provider: str | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    structured_output_valid: bool | None = None
    accepted: bool | None = None
    escalation_reason: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class RunRecord(SchemaModel):
    run_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    system_name: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    model_versions: dict[str, str] = Field(default_factory=dict)
    prompts_version: str = Field(min_length=1)
    router_version: str = Field(min_length=1)
    chunking_config: dict[str, Any] = Field(default_factory=dict)
    generation_config: dict[str, Any] = Field(default_factory=dict)
    events: list[TraceEvent] = Field(default_factory=list)
    final_answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    quality_metrics: dict[str, float] = Field(default_factory=dict)
    usage_metrics: dict[str, float] = Field(default_factory=dict)
    cost_metrics: dict[str, float] = Field(default_factory=dict)
    latency_metrics: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
