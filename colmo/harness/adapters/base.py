from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


@dataclass
class Message:
    role: str
    content: str


class GenerationConfig(BaseModel):
    """Provider-neutral generation settings used by asynchronous clients."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = None
    response_format: dict[str, Any] | None = None


@dataclass
class LLMResponse:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    requested_model: str = ""
    served_model: str | None = None
    provider: str = ""
    request_bytes: int = 0
    request_sha256: str = ""
    cost_estimate_complete: bool = True
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# Keep the original name for the synchronous harness while exposing the name
# used by the typed model-client interface in the experiment specification.
ModelResponse = LLMResponse


class InvocationFailureKind(StrEnum):
    """Stable transport-level failure kinds emitted by model adapters."""

    TIMEOUT = "timeout"
    CONNECTION = "connection"
    HTTP_STATUS = "http_status"
    INVALID_RESPONSE = "invalid_response"
    OTHER = "other"


@dataclass(frozen=True)
class InvocationFailureMetadata:
    """Serializable facts retained when a live model invocation fails."""

    kind: InvocationFailureKind
    message: str
    requested_model: str
    served_model: str | None
    provider: str
    latency_ms: float
    estimated_cost_usd: float
    cost_estimate_complete: bool
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    request_bytes: int
    request_sha256: str

    def as_response(self) -> ModelResponse:
        """Represent incurred usage as a response-shaped accounting record."""
        return ModelResponse(
            content="",
            latency_ms=self.latency_ms,
            model=self.served_model or self.requested_model,
            requested_model=self.requested_model,
            served_model=self.served_model,
            provider=self.provider,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_input_tokens=self.cached_input_tokens,
            request_bytes=self.request_bytes,
            request_sha256=self.request_sha256,
            cost_estimate_complete=self.cost_estimate_complete,
        )


class ModelInvocationError(RuntimeError):
    """A live invocation failed after its exact request body was prepared."""

    def __init__(self, metadata: InvocationFailureMetadata) -> None:
        super().__init__(metadata.message)
        self.metadata = metadata


@runtime_checkable
class ModelClient(Protocol):
    """Asynchronous execution interface shared by cloud and local adapters."""

    model: str
    provider: str

    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> ModelResponse:
        ...

    def estimate_cost(self, response: ModelResponse) -> float:
        ...


@runtime_checkable
class SynchronousModelClient(Protocol):
    """Legacy synchronous adapter interface used by the Phase 1 systems."""

    model: str

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        cache_namespace: str = "",
    ) -> LLMResponse: ...

    def build_payload(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def serialize_payload(self, payload: dict[str, Any]) -> bytes: ...

    def estimate_cost(self, response: LLMResponse) -> float: ...
