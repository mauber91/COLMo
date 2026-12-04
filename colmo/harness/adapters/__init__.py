"""LLM client adapters for cloud and local endpoints."""

from colmo.harness.adapters.anthropic import AnthropicAdapter
from colmo.harness.adapters.base import (
    GenerationConfig,
    InvocationFailureKind,
    InvocationFailureMetadata,
    LLMResponse,
    Message,
    ModelClient,
    ModelInvocationError,
    ModelResponse,
)
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.demo import DemoLocalWorkerAdapter, DemoSupervisorAdapter
from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.adapters.mock import DeterministicMockAdapter

__all__ = [
    "AnthropicAdapter",
    "CloudAdapter",
    "DemoLocalWorkerAdapter",
    "DemoSupervisorAdapter",
    "DeterministicMockAdapter",
    "GenerationConfig",
    "InvocationFailureKind",
    "InvocationFailureMetadata",
    "LLMResponse",
    "LocalAdapter",
    "Message",
    "ModelClient",
    "ModelInvocationError",
    "ModelResponse",
]
