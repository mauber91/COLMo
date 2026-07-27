"""LLM client adapters for cloud and local endpoints."""

from colmo.harness.adapters.base import (
    GenerationConfig,
    LLMResponse,
    Message,
    ModelClient,
    ModelResponse,
)
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.adapters.mock import DeterministicMockAdapter

__all__ = [
    "CloudAdapter",
    "DeterministicMockAdapter",
    "GenerationConfig",
    "LLMResponse",
    "LocalAdapter",
    "Message",
    "ModelClient",
    "ModelResponse",
]
