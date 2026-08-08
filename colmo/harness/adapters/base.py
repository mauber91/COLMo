from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class GenerationConfig:
    """Provider-neutral generation settings used by asynchronous clients."""

    temperature: float = 0.0
    max_tokens: int | None = None
    response_format: dict[str, Any] | None = None


@dataclass
class LLMResponse:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# Keep the original name for the synchronous harness while exposing the name
# used by the typed model-client interface in the experiment specification.
ModelResponse = LLMResponse


@runtime_checkable
class ModelClient(Protocol):
    """Minimal asynchronous interface shared by cloud and local adapters."""

    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
    ) -> ModelResponse:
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
