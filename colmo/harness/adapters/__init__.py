"""LLM client adapters for cloud and local endpoints."""

from colmo.harness.adapters.base import LLMResponse, Message
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.local import LocalAdapter

__all__ = ["CloudAdapter", "LocalAdapter", "LLMResponse", "Message"]
