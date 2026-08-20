"""Validated configuration models and YAML loading for reproducible runs."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from colmo.harness.adapters.base import GenerationConfig


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ModelProvider(StrEnum):
    OPENAI = "openai"
    OPENAI_COMPATIBLE = "openai_compatible"
    DETERMINISTIC = "deterministic"
    MOCK = "mock"


class ChunkingStrategy(StrEnum):
    FIXED_TOKEN = "fixed_token"
    SECTION = "section"
    SEMANTIC = "semantic"


class ModelConfig(ConfigModel):
    name: str | None = None
    provider: ModelProvider = ModelProvider.OPENAI_COMPATIBLE
    model: str = Field(min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    input_cost_per_1m: float | None = Field(default=None, ge=0.0)
    output_cost_per_1m: float | None = Field(default=None, ge=0.0)
    cached_input_cost_per_1m: float | None = Field(default=None, ge=0.0)
    pricing_method: str | None = None
    gpu_hour_cost: float | None = Field(default=None, ge=0.0)
    pricing_key: str | None = None
    model_revision: str | None = None
    serving_engine: str | None = None
    quantization: str | None = None
    context_window_tokens: int | None = Field(default=None, gt=0)
    hardware: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


class ChunkingConfig(ConfigModel):
    strategy: ChunkingStrategy = ChunkingStrategy.FIXED_TOKEN
    chunk_size_tokens: int = Field(default=1500, gt=0)
    overlap_tokens: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def overlap_is_smaller_than_chunk(self) -> ChunkingConfig:
        if self.overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("overlap_tokens must be less than chunk_size_tokens")
        return self


class DatasetConfig(ConfigModel):
    dataset: str = "qasper"
    dataset_version: str = "unspecified"
    preprocessing_version: str = "unspecified"
    split_manifest: str | None = None
    domain_b_path: str | None = None
    pilot_size: int | None = Field(default=None, gt=0)
    full_size: int | None = Field(default=None, gt=0)
    canary_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class ExperimentConfig(ConfigModel):
    experiment_id: str = "colmo"
    seed: int = 42
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    # Legacy top-level fields remain accepted so existing YAML keeps working.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_retries: int = Field(default=2, ge=0)
    max_spot_checks: int = Field(default=0, ge=0)
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    prompt_version: str = Field(default="v1", min_length=1)
    router_version: str = Field(default="static-v1", min_length=1)
    cache_path: str | None = None
    log_dir: str = "results/logs"
    trials: int = Field(default=1, gt=0)
    max_task_budget_usd: float | None = Field(default=None, ge=0.0)
    deterministic_timestamp: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def inherit_legacy_generation_values(cls, value: Any) -> Any:
        """Map legacy experiment fields into the typed generation submodel."""
        if not isinstance(value, dict):
            return value
        result = dict(value)
        existing_generation = result.get("generation")
        if isinstance(existing_generation, GenerationConfig):
            # Assignment validation supplies the already-validated nested model;
            # replacing it with a dict would corrupt unrelated assignments.
            return result
        generation = dict(existing_generation or {})
        if result.get("temperature") is not None:
            generation.setdefault("temperature", result["temperature"])
        if result.get("max_tokens") is not None:
            generation.setdefault("max_tokens", result["max_tokens"])
        if result.get("seed") is not None:
            generation.setdefault("seed", result["seed"])
        result["generation"] = generation
        return result


class AppConfig(ConfigModel):
    cloud: ModelConfig
    local: ModelConfig
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    data: DatasetConfig = Field(default_factory=DatasetConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    cloud_mini: ModelConfig | None = None
    local_ablations: list[ModelConfig] = Field(default_factory=list)
    config_version: Literal["1"] = "1"


def load_app_config(path: str | Path) -> AppConfig:
    """Load and validate a YAML configuration file.

    Empty documents and non-mapping YAML are rejected explicitly to make
    configuration failures actionable before an experiment begins.
    """

    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError("configuration must be a YAML mapping")
    return AppConfig.model_validate(data)
