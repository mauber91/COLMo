"""Provider catalog, local runtime auto-discovery, and client assembly."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from colmo.harness.adapters.anthropic import AnthropicAdapter
from colmo.harness.adapters.base import ModelClient
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.demo import DemoLocalWorkerAdapter, DemoSupervisorAdapter
from colmo.harness.adapters.local import LocalAdapter
from colmo.product.config import CloudEndpointConfig, HarnessConfig, LocalEndpointConfig


class CloudModelPreset(BaseModel):
    id: str
    provider: str
    label: str
    api_key_env: str
    base_url: str | None = None
    input_cost_per_1m: float
    output_cost_per_1m: float
    cached_input_cost_per_1m: float | None = None


class LocalRuntimePreset(BaseModel):
    runtime: str
    label: str
    base_url: str
    default_model: str
    notes: str


class LocalRuntimeProbe(BaseModel):
    runtime: str
    label: str
    base_url: str
    reachable: bool
    latency_ms: float | None = None
    models: list[str] = Field(default_factory=list)
    error: str | None = None


class CloudCredentialStatus(BaseModel):
    provider: str
    api_key_env: str
    configured: bool


CLOUD_MODEL_PRESETS: list[CloudModelPreset] = [
    CloudModelPreset(
        id="demo/claude-sonnet-4",
        provider="demo",
        label="Interactive Demo Supervisor (Offline, zero cost)",
        api_key_env="ANTHROPIC_API_KEY",
        input_cost_per_1m=3.0,
        output_cost_per_1m=15.0,
        cached_input_cost_per_1m=0.3,
    ),
    CloudModelPreset(
        id="claude-sonnet-4-20250514",
        provider="anthropic",
        label="Anthropic Claude Sonnet 4",
        api_key_env="ANTHROPIC_API_KEY",
        input_cost_per_1m=3.0,
        output_cost_per_1m=15.0,
        cached_input_cost_per_1m=0.3,
    ),
    CloudModelPreset(
        id="claude-opus-4-20250514",
        provider="anthropic",
        label="Anthropic Claude Opus 4",
        api_key_env="ANTHROPIC_API_KEY",
        input_cost_per_1m=15.0,
        output_cost_per_1m=75.0,
        cached_input_cost_per_1m=1.5,
    ),
    CloudModelPreset(
        id="gpt-4.1",
        provider="openai",
        label="OpenAI GPT-4.1",
        api_key_env="OPENAI_API_KEY",
        input_cost_per_1m=2.0,
        output_cost_per_1m=8.0,
        cached_input_cost_per_1m=0.5,
    ),
    CloudModelPreset(
        id="gpt-4o",
        provider="openai",
        label="OpenAI GPT-4o",
        api_key_env="OPENAI_API_KEY",
        input_cost_per_1m=2.5,
        output_cost_per_1m=10.0,
        cached_input_cost_per_1m=1.25,
    ),
    CloudModelPreset(
        id="o4-mini",
        provider="openai",
        label="OpenAI o4-mini",
        api_key_env="OPENAI_API_KEY",
        input_cost_per_1m=1.1,
        output_cost_per_1m=4.4,
        cached_input_cost_per_1m=0.275,
    ),
    CloudModelPreset(
        id="anthropic/claude-sonnet-4",
        provider="openai_compatible",
        label="OpenRouter (Custom OpenAI-Compatible SOTA)",
        api_key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        input_cost_per_1m=3.0,
        output_cost_per_1m=15.0,
        cached_input_cost_per_1m=0.3,
    ),
]

LOCAL_RUNTIME_PRESETS: list[LocalRuntimePreset] = [
    LocalRuntimePreset(
        runtime="ollama",
        label="Ollama",
        base_url="http://localhost:11434/v1",
        default_model="qwen2.5:7b",
        notes="Local macOS / Linux runner (`ollama serve`)",
    ),
    LocalRuntimePreset(
        runtime="lmstudio",
        label="LM Studio",
        base_url="http://localhost:1234/v1",
        default_model="qwen2.5-7b-instruct",
        notes="LM Studio OpenAI-compatible local server",
    ),
    LocalRuntimePreset(
        runtime="vllm",
        label="vLLM",
        base_url="http://localhost:8000/v1",
        default_model="Qwen/Qwen2.5-7B-Instruct",
        notes="High-throughput local GPU inference server",
    ),
    LocalRuntimePreset(
        runtime="mlx",
        label="MLX / llama.cpp",
        base_url="http://localhost:8080/v1",
        default_model="mlx-community/Qwen2.5-7B-Instruct-4bit",
        notes="Apple Silicon MLX-LM or llama-server",
    ),
]


def get_provider_catalog() -> dict[str, Any]:
    return {
        "cloud_presets": [p.model_dump() for p in CLOUD_MODEL_PRESETS],
        "local_presets": [p.model_dump() for p in LOCAL_RUNTIME_PRESETS],
        "cloud_credentials": [s.model_dump() for s in check_cloud_credentials()],
    }


def check_cloud_credentials() -> list[CloudCredentialStatus]:
    checks = [
        ("openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("openai_compatible", "OPENROUTER_API_KEY"),
    ]
    return [
        CloudCredentialStatus(
            provider=provider,
            api_key_env=env_name,
            configured=bool(os.environ.get(env_name, "").strip()),
        )
        for provider, env_name in checks
    ]


async def _probe_one_endpoint(
    runtime: str,
    label: str,
    base_url: str,
    timeout_seconds: float = 1.5,
) -> LocalRuntimeProbe:
    url = f"{base_url.rstrip('/')}/models"
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            payload = resp.json()
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        data = payload.get("data", []) if isinstance(payload, dict) else []
        models = [
            str(item["id"])
            for item in data
            if isinstance(item, dict) and item.get("id")
        ]
        return LocalRuntimeProbe(
            runtime=runtime,
            label=label,
            base_url=base_url,
            reachable=True,
            latency_ms=latency_ms,
            models=models,
        )
    except Exception as exc:  # noqa: BLE001
        return LocalRuntimeProbe(
            runtime=runtime,
            label=label,
            base_url=base_url,
            reachable=False,
            error=type(exc).__name__,
        )


async def probe_local_runtimes(
    *,
    extra_base_url: str | None = None,
    timeout_seconds: float = 1.5,
) -> list[LocalRuntimeProbe]:
    """Concurrently probe standard local OpenAI-compatible model servers."""
    targets: list[tuple[str, str, str]] = [
        (preset.runtime, preset.label, preset.base_url) for preset in LOCAL_RUNTIME_PRESETS
    ]
    if extra_base_url and all(
        extra_base_url.rstrip("/") != url.rstrip("/") for _, _, url in targets
    ):
        targets.append(("custom", "Configured Local Endpoint", extra_base_url))

    probes = await asyncio.gather(
        *(
            _probe_one_endpoint(runtime, label, url, timeout_seconds=timeout_seconds)
            for runtime, label, url in targets
        )
    )
    return list(probes)


def build_cloud_client(cfg: CloudEndpointConfig) -> ModelClient:
    """Instantiate the configured SOTA cloud supervisor adapter."""
    if cfg.provider == "demo":
        return DemoSupervisorAdapter(
            model=cfg.model,
            input_cost_per_1m=cfg.input_cost_per_1m,
            output_cost_per_1m=cfg.output_cost_per_1m,
        )
    if cfg.provider == "anthropic":
        return AnthropicAdapter(
            model=cfg.model,
            api_key_env=cfg.api_key_env or "ANTHROPIC_API_KEY",
            base_url=cfg.base_url or "https://api.anthropic.com",
            input_cost_per_1m=cfg.input_cost_per_1m,
            output_cost_per_1m=cfg.output_cost_per_1m,
            cached_input_cost_per_1m=cfg.cached_input_cost_per_1m,
            max_tokens=cfg.max_tokens,
            timeout_seconds=cfg.timeout_seconds,
        )
    return CloudAdapter(
        model=cfg.model,
        api_key_env=cfg.api_key_env or "OPENAI_API_KEY",
        base_url=cfg.base_url,
        input_cost_per_1m=cfg.input_cost_per_1m,
        output_cost_per_1m=cfg.output_cost_per_1m,
        cached_input_cost_per_1m=cfg.cached_input_cost_per_1m,
        max_tokens=cfg.max_tokens,
        timeout_seconds=cfg.timeout_seconds,
        provider=cfg.provider,
    )


def build_local_client(cfg: LocalEndpointConfig) -> ModelClient:
    """Instantiate the configured local small-model worker adapter."""
    if cfg.provider == "demo":
        return DemoLocalWorkerAdapter(
            model=cfg.model,
            gpu_hour_cost=cfg.gpu_hour_cost,
        )
    return LocalAdapter(
        model=cfg.model,
        base_url=cfg.base_url,
        api_key_env=cfg.api_key_env or "LOCAL_API_KEY",
        max_tokens=cfg.max_tokens,
        timeout_seconds=cfg.timeout_seconds,
        gpu_hour_cost=cfg.gpu_hour_cost,
        provider=cfg.provider,
    )


def build_clients_from_config(config: HarnessConfig) -> tuple[ModelClient, ModelClient]:
    """Build (cloud_supervisor, local_worker) from a HarnessConfig."""
    return build_cloud_client(config.cloud), build_local_client(config.local)
