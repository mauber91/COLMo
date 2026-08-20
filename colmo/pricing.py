"""Transparent token and GPU-runtime pricing models for experiment accounting."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PricingMethod(StrEnum):
    TOKEN = "token"
    GPU_RUNTIME = "gpu_runtime"


class PricingModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ModelPricing(PricingModel):
    pricing_method: PricingMethod
    input_per_million_tokens: float | None = Field(default=None, ge=0.0)
    output_per_million_tokens: float | None = Field(default=None, ge=0.0)
    cached_input_per_million_tokens: float | None = Field(default=None, ge=0.0)
    gpu_hour_cost: float | None = Field(default=None, ge=0.0)
    electricity_per_gpu_hour: float | None = Field(default=None, ge=0.0)
    amortized_hardware_per_gpu_hour: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def required_rates_match_method(self) -> ModelPricing:
        if self.pricing_method is PricingMethod.TOKEN:
            if self.input_per_million_tokens is None or self.output_per_million_tokens is None:
                raise ValueError("token pricing requires input and output token rates")
        elif self.gpu_hour_cost is None and self.electricity_per_gpu_hour is None and self.amortized_hardware_per_gpu_hour is None:
            raise ValueError("gpu runtime pricing requires at least one hourly cost component")
        return self

    def token_cost(
        self, *, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0
    ) -> float:
        if self.pricing_method is not PricingMethod.TOKEN:
            raise ValueError("token_cost is only valid for token-priced models")
        if min(input_tokens, output_tokens, cached_input_tokens) < 0:
            raise ValueError("token counts cannot be negative")
        if cached_input_tokens > input_tokens:
            raise ValueError("cached_input_tokens cannot exceed input_tokens")
        non_cached_input = input_tokens - cached_input_tokens
        cached_rate = (
            self.cached_input_per_million_tokens
            if self.cached_input_per_million_tokens is not None
            else self.input_per_million_tokens or 0.0
        )
        return (
            non_cached_input * (self.input_per_million_tokens or 0.0)
            + cached_input_tokens * cached_rate
            + output_tokens * (self.output_per_million_tokens or 0.0)
        ) / 1_000_000

    def runtime_cost(self, runtime_seconds: float) -> float:
        if self.pricing_method is not PricingMethod.GPU_RUNTIME:
            raise ValueError("runtime_cost is only valid for GPU-runtime-priced models")
        if runtime_seconds < 0:
            raise ValueError("runtime_seconds cannot be negative")
        hourly_rate = sum(
            value or 0.0
            for value in (
                self.gpu_hour_cost,
                self.electricity_per_gpu_hour,
                self.amortized_hardware_per_gpu_hour,
            )
        )
        return runtime_seconds / 3600 * hourly_rate


class PricingRegistry(PricingModel):
    pricing_version: str = Field(min_length=1)
    evaluation_date: str = Field(min_length=1)
    models: dict[str, ModelPricing] = Field(min_length=1)

    def cost_for_tokens(
        self, model_key: str, *, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0
    ) -> float:
        return self._get(model_key).token_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
        )

    def cost_for_runtime(self, model_key: str, runtime_seconds: float) -> float:
        return self._get(model_key).runtime_cost(runtime_seconds)

    def _get(self, model_key: str) -> ModelPricing:
        try:
            return self.models[model_key]
        except KeyError as error:
            raise KeyError(f"unknown pricing key {model_key!r}") from error


def load_pricing_registry(path: str | Path) -> PricingRegistry:
    """Load a versioned pricing scenario from YAML."""
    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError("pricing registry must be a YAML mapping")
    return PricingRegistry.model_validate(data)
