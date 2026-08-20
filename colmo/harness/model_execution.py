"""Configuration-driven construction for the cloud supervisor and local worker."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlparse

from colmo.config import AppConfig, ModelConfig, ModelProvider
from colmo.harness.adapters.base import LLMResponse, ModelClient
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.local import LocalAdapter
from colmo.pricing import ModelPricing, PricingMethod, PricingRegistry


class ModelRole(StrEnum):
    """Stable roles used by the current cloud/local orchestration policy."""

    SUPERVISOR = "supervisor"
    WORKER = "worker"


class ModelConfigurationError(ValueError):
    """A configured model cannot be assembled without changing run semantics."""


@dataclass(frozen=True)
class ModelExecution:
    """The configured model clients required by the current orchestration policy."""

    supervisor: ModelClient
    worker: ModelClient


def build_model_execution(
    config: AppConfig,
    pricing: PricingRegistry,
    *,
    overrides: Mapping[ModelRole, ModelClient] | None = None,
    dry_run: bool = False,
) -> ModelExecution:
    """Build both model roles before inference, failing on inconsistent configuration.

    Deterministic and mock behavior is workflow-specific, so callers must supply
    those offline adapters explicitly. The configured role and provider select
    the current network adapter; pricing comes from the referenced scenario.
    """

    _validate_truthful_execution(config, dry_run=dry_run)
    supplied = dict(overrides or {})
    supervisor = _build_client(
        role=ModelRole.SUPERVISOR,
        model_config=config.cloud,
        pricing=_pricing_for(config.cloud, pricing, default_key="cloud_supervisor"),
        default_max_tokens=config.experiment.generation.max_tokens,
        timeout_seconds=config.experiment.timeout_seconds,
        override=supplied.pop(ModelRole.SUPERVISOR, None),
        dry_run=dry_run,
    )
    worker = _build_client(
        role=ModelRole.WORKER,
        model_config=config.local,
        pricing=_pricing_for(config.local, pricing, default_key="local_worker"),
        default_max_tokens=config.experiment.generation.max_tokens,
        timeout_seconds=config.experiment.timeout_seconds,
        override=supplied.pop(ModelRole.WORKER, None),
        dry_run=dry_run,
    )
    if supplied:
        names = ", ".join(
            sorted(role.value if isinstance(role, ModelRole) else str(role) for role in supplied)
        )
        raise ModelConfigurationError(f"unused model overrides: {names}")
    return ModelExecution(supervisor=supervisor, worker=worker)


def _validate_truthful_execution(config: AppConfig, *, dry_run: bool) -> None:
    live_roles = [
        role.value
        for role, model_config in (
            (ModelRole.SUPERVISOR, config.cloud),
            (ModelRole.WORKER, config.local),
        )
        if model_config.provider
        in {ModelProvider.OPENAI, ModelProvider.OPENAI_COMPATIBLE}
    ]
    if not live_roles:
        return

    roles = ", ".join(live_roles)
    if dry_run:
        raise ModelConfigurationError(
            "dry_run cannot be used with configured live providers "
            f"({roles}); configure deterministic/mock providers with explicit overrides"
        )
    if config.experiment.cache_path:
        raise ModelConfigurationError(
            "response cache cannot be used with configured live providers "
            f"({roles}); cached replay is not live evidence"
        )


def _pricing_for(
    config: ModelConfig,
    registry: PricingRegistry,
    *,
    default_key: str,
) -> ModelPricing:
    key = config.pricing_key or default_key
    try:
        return registry.models[key]
    except KeyError as exc:
        raise ModelConfigurationError(f"unknown pricing key {key!r}") from exc


def _build_client(
    *,
    role: ModelRole,
    model_config: ModelConfig,
    pricing: ModelPricing,
    default_max_tokens: int | None,
    timeout_seconds: float,
    override: ModelClient | None,
    dry_run: bool,
) -> ModelClient:
    provider = model_config.provider
    _validate_inline_pricing(model_config, pricing, role)
    if provider in {ModelProvider.DETERMINISTIC, ModelProvider.MOCK}:
        if override is None:
            raise ModelConfigurationError(
                f"{provider.value} provider for {role.value} requires an explicit offline adapter"
            )
        if not isinstance(override, ModelClient):
            raise ModelConfigurationError(
                f"override for {role.value} does not satisfy the model interface"
            )
        if override.model != model_config.model:
            raise ModelConfigurationError(
                f"override for {role.value} requested model {override.model!r}; "
                f"configuration requires {model_config.model!r}"
            )
        if override.provider != provider.value:
            raise ModelConfigurationError(
                f"override for {role.value} reports provider {override.provider!r}; "
                f"configuration requires {provider.value!r}"
            )
        return _validated_pricing(override, pricing, role)

    if override is not None:
        raise ModelConfigurationError(
            f"live {provider.value} provider for {role.value} cannot be replaced by an override"
        )

    max_tokens = model_config.max_tokens or default_max_tokens
    if role is ModelRole.SUPERVISOR:
        if pricing.pricing_method is not PricingMethod.TOKEN:
            raise ModelConfigurationError("cloud supervisor requires token pricing")
        if provider is ModelProvider.OPENAI_COMPATIBLE and not model_config.base_url:
            raise ModelConfigurationError(
                "openai_compatible supervisor requires an explicit base_url"
            )
        if (
            provider is ModelProvider.OPENAI
            and model_config.base_url is not None
            and model_config.base_url.rstrip("/") != "https://api.openai.com/v1"
        ):
            raise ModelConfigurationError(
                "provider=openai cannot use a custom base_url; use openai_compatible"
            )
        if model_config.base_url:
            _validate_http_url(model_config.base_url, "cloud supervisor")
        api_key_env = model_config.api_key_env or "OPENAI_API_KEY"
        if provider is ModelProvider.OPENAI and not dry_run and not os.environ.get(api_key_env):
            raise ModelConfigurationError(
                f"openai supervisor credential environment variable {api_key_env!r} is unset"
            )
        return _validated_pricing(
            CloudAdapter(
                model=model_config.model,
                api_key_env=api_key_env,
                base_url=model_config.base_url,
                input_cost_per_1m=pricing.input_per_million_tokens or 0.0,
                output_cost_per_1m=pricing.output_per_million_tokens or 0.0,
                cached_input_cost_per_1m=pricing.cached_input_per_million_tokens,
                dry_run=dry_run,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                extra_body=model_config.extra_body,
                provider=provider.value,
            ),
            pricing,
            role,
        )

    if provider is not ModelProvider.OPENAI_COMPATIBLE:
        raise ModelConfigurationError(
            "local worker currently requires provider=openai_compatible"
        )
    if not model_config.base_url:
        raise ModelConfigurationError("local worker requires an explicit base_url")
    _validate_http_url(model_config.base_url, "local worker")
    if pricing.pricing_method is not PricingMethod.GPU_RUNTIME:
        raise ModelConfigurationError("local worker requires GPU-runtime pricing")
    hourly_cost = sum(
        value or 0.0
        for value in (
            pricing.gpu_hour_cost,
            pricing.electricity_per_gpu_hour,
            pricing.amortized_hardware_per_gpu_hour,
        )
    )
    return _validated_pricing(
        LocalAdapter(
            model=model_config.model,
            base_url=model_config.base_url,
            api_key_env=model_config.api_key_env or "LOCAL_API_KEY",
            dry_run=dry_run,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            gpu_hour_cost=hourly_cost,
            extra_body=model_config.extra_body,
            provider=provider.value,
        ),
        pricing,
        role,
    )


def _validated_pricing(
    client: ModelClient,
    pricing: ModelPricing,
    role: ModelRole,
) -> ModelClient:
    if pricing.pricing_method is PricingMethod.TOKEN:
        probe = LLMResponse(
            content="",
            input_tokens=1_000_000,
            output_tokens=250_000,
            cached_input_tokens=200_000,
        )
        expected = pricing.token_cost(
            input_tokens=probe.input_tokens,
            output_tokens=probe.output_tokens,
            cached_input_tokens=probe.cached_input_tokens,
        )
    else:
        probe = LLMResponse(content="", latency_ms=3_600_000)
        expected = pricing.runtime_cost(3_600.0)
    actual = client.estimate_cost(probe)
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ModelConfigurationError(
            f"{role.value} adapter pricing disagrees with the configured pricing scenario: "
            f"adapter={actual}, configured={expected}"
        )
    return client


def _validate_inline_pricing(
    config: ModelConfig,
    pricing: ModelPricing,
    role: ModelRole,
) -> None:
    comparisons = {
        "input_cost_per_1m": (config.input_cost_per_1m, pricing.input_per_million_tokens),
        "output_cost_per_1m": (config.output_cost_per_1m, pricing.output_per_million_tokens),
        "cached_input_cost_per_1m": (
            config.cached_input_cost_per_1m,
            pricing.cached_input_per_million_tokens,
        ),
        "gpu_hour_cost": (config.gpu_hour_cost, pricing.gpu_hour_cost),
    }
    if config.pricing_method is not None and config.pricing_method != pricing.pricing_method.value:
        raise ModelConfigurationError(
            f"{role.value} inline pricing_method={config.pricing_method!r} disagrees with "
            f"pricing scenario {pricing.pricing_method.value!r}"
        )
    for name, (inline, configured) in comparisons.items():
        if inline is None:
            continue
        if configured is None or not math.isclose(
            inline,
            configured,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ModelConfigurationError(
                f"{role.value} inline {name}={inline} disagrees with "
                f"pricing scenario value {configured}"
            )


def _validate_http_url(value: str, label: str) -> None:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ModelConfigurationError(
            f"{label} base_url must be an absolute HTTP(S) URL"
        )
