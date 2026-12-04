"""User-facing configuration for the COLMo cloud-to-local orchestration harness."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from colmo.config import ChunkingConfig, ChunkingStrategy
from colmo.systems.adaptive_colmo import AdaptivePolicy

DEFAULT_HOME_DIR = Path.home() / ".colmo"
DEFAULT_CONFIG_PATH = DEFAULT_HOME_DIR / "config.yaml"
DEFAULT_DB_PATH = DEFAULT_HOME_DIR / "colmo.db"


class CloudEndpointConfig(BaseModel):
    """Configuration for the SOTA cloud supervisor model."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    provider: Literal["demo", "openai", "anthropic", "openai_compatible"] = "demo"
    model: str = Field(default="demo/claude-sonnet-4", min_length=1)
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    input_cost_per_1m: float = Field(default=3.0, ge=0.0)
    output_cost_per_1m: float = Field(default=15.0, ge=0.0)
    cached_input_cost_per_1m: float | None = Field(default=0.3, ge=0.0)
    max_tokens: int = Field(default=2048, gt=0)
    timeout_seconds: float = Field(default=120.0, gt=0.0)


class LocalEndpointConfig(BaseModel):
    """Configuration for the local small-model worker endpoint."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    provider: Literal["demo", "openai_compatible"] = "demo"
    runtime: Literal["demo", "ollama", "lmstudio", "vllm", "mlx", "custom"] = "demo"
    model: str = Field(default="demo/qwen3-4b-local", min_length=1)
    base_url: str = "http://localhost:11434/v1"
    api_key_env: str = "LOCAL_API_KEY"
    gpu_hour_cost: float = Field(default=0.50, ge=0.0)
    max_tokens: int = Field(default=1536, gt=0)
    timeout_seconds: float = Field(default=180.0, gt=0.0)


class HarnessConfig(BaseModel):
    """Top-level local-first COLMo product configuration."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    version: Literal["1"] = "1"
    default_mode: Literal["adaptive", "static", "local_only", "cloud_only"] = "adaptive"
    cloud: CloudEndpointConfig = Field(default_factory=CloudEndpointConfig)
    local: LocalEndpointConfig = Field(default_factory=LocalEndpointConfig)
    policy: AdaptivePolicy = Field(default_factory=AdaptivePolicy)
    chunking: ChunkingConfig = Field(
        default_factory=lambda: ChunkingConfig(
            strategy=ChunkingStrategy.FIXED_TOKEN,
            chunk_size_tokens=1500,
            overlap_tokens=150,
        )
    )
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    db_path: str = Field(default_factory=lambda: str(DEFAULT_DB_PATH))


def resolve_config_path(explicit: str | Path | None = None) -> Path:
    """Locate the active COLMo config file (explicit > env > ./colmo.yaml > ~/.colmo/config.yaml)."""
    if explicit is not None:
        return Path(explicit).expanduser()
    env_path = os.environ.get("COLMO_CONFIG")
    if env_path:
        return Path(env_path).expanduser()
    local_candidate = Path.cwd() / "colmo.yaml"
    if local_candidate.exists():
        return local_candidate
    return DEFAULT_CONFIG_PATH


def demo_harness_config(*, db_path: str | Path | None = None) -> HarnessConfig:
    """Return a zero-setup interactive demo configuration."""
    return HarnessConfig(
        cloud=CloudEndpointConfig(
            provider="demo",
            model="demo/claude-sonnet-4",
            api_key_env="ANTHROPIC_API_KEY",
            input_cost_per_1m=3.0,
            output_cost_per_1m=15.0,
            cached_input_cost_per_1m=0.3,
        ),
        local=LocalEndpointConfig(
            provider="demo",
            runtime="demo",
            model="demo/qwen3-4b-local",
            base_url="http://localhost:11434/v1",
            gpu_hour_cost=0.50,
        ),
        db_path=str(db_path) if db_path is not None else str(DEFAULT_DB_PATH),
    )


def load_harness_config(path: str | Path | None = None) -> HarnessConfig:
    """Load HarnessConfig from YAML, falling back to interactive demo config if absent."""
    target = resolve_config_path(path)
    if not target.exists():
        if path is not None:
            raise FileNotFoundError(f"COLMo config not found: {target}")
        return demo_harness_config()
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"COLMo config at {target} must be a YAML mapping")
    return HarnessConfig.model_validate(raw)


def save_harness_config(config: HarnessConfig, path: str | Path | None = None) -> Path:
    """Persist HarnessConfig cleanly to YAML."""
    target = Path(path).expanduser() if path is not None else DEFAULT_CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = yaml.safe_dump(
        config.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
    )
    target.write_text(rendered, encoding="utf-8")
    return target
