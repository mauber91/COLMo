from __future__ import annotations

from pathlib import Path

from colmo.config import AppConfig, ModelConfig, load_app_config
from colmo.harness.accounting import AccountingLogger
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.cache import ResponseCache
from colmo.harness.prompts import PromptLoader
from colmo.systems.base import BaseSystem
from colmo.systems.baselines.cloud_mini_workers import CloudMiniWorkersSystem
from colmo.systems.baselines.cloud_only import CloudOnlySystem, LocalOnlySystem
from colmo.systems.baselines.minions_style import ColmoNoVerifierSystem, MinionsStyleSystem
from colmo.systems.baselines.naive_preprocess import NaivePreprocessSystem
from colmo.systems.colmo_v0 import COLMoV0System


def load_config(path: str | Path) -> AppConfig:
    """Compatibility name for the validated configuration loader."""
    return load_app_config(path)


def _cloud_adapter(
    config: ModelConfig,
    *,
    cache: ResponseCache | None,
    dry_run: bool,
    default_max_tokens: int | None,
    timeout_seconds: float,
) -> CloudAdapter:
    return CloudAdapter(
        model=config.model,
        api_key_env=config.api_key_env or "OPENAI_API_KEY",
        base_url=config.base_url,
        input_cost_per_1m=config.input_cost_per_1m or 0.0,
        output_cost_per_1m=config.output_cost_per_1m or 0.0,
        cached_input_cost_per_1m=config.cached_input_cost_per_1m,
        cache=cache,
        dry_run=dry_run,
        max_tokens=config.max_tokens or default_max_tokens,
        timeout_seconds=timeout_seconds,
        extra_body=config.extra_body,
    )


def build_adapters(
    config: AppConfig, dry_run: bool = False
) -> tuple[CloudAdapter, LocalAdapter, CloudAdapter]:
    exp = config.experiment
    cache = ResponseCache(exp.cache_path) if exp.cache_path else None
    default_max_tokens = exp.generation.max_tokens
    timeout_seconds = exp.timeout_seconds

    cloud = _cloud_adapter(
        config.cloud,
        cache=cache,
        dry_run=dry_run,
        default_max_tokens=default_max_tokens,
        timeout_seconds=timeout_seconds,
    )

    local = LocalAdapter(
        model=config.local.model,
        base_url=config.local.base_url
        or "http://127.0.0.1:8000/v1",
        api_key_env=config.local.api_key_env or "LOCAL_API_KEY",
        cache=cache,
        dry_run=dry_run,
        max_tokens=config.local.max_tokens or default_max_tokens,
        timeout_seconds=timeout_seconds,
        gpu_hour_cost=config.local.gpu_hour_cost or 0.0,
        extra_body=config.local.extra_body,
    )

    cloud_mini = _cloud_adapter(
        config.cloud_mini or config.cloud,
        cache=cache,
        dry_run=dry_run,
        default_max_tokens=default_max_tokens,
        timeout_seconds=timeout_seconds,
    )

    return cloud, local, cloud_mini


def build_systems(config: AppConfig, dry_run: bool = False) -> dict[str, BaseSystem]:
    exp = config.experiment
    cloud, local, cloud_mini = build_adapters(config, dry_run=dry_run)
    logger = AccountingLogger(exp.log_dir)
    prompts = PromptLoader(version=exp.prompt_version)
    common = (cloud, local, prompts, logger, exp.generation.temperature)

    return {
        "cloud-only": CloudOnlySystem(*common),
        "local-only": LocalOnlySystem(*common),
        "naive-preprocess": NaivePreprocessSystem(*common),
        "cloud-mini-workers": CloudMiniWorkersSystem(
            cloud,
            local,
            cloud_mini,
            prompts,
            logger,
            exp.generation.temperature,
        ),
        "minions-style": MinionsStyleSystem(*common, max_retries=exp.max_retries),
        "colmo-v0": COLMoV0System(*common, max_retries=exp.max_retries),
        "colmo-no-verifier": ColmoNoVerifierSystem(
            *common, max_retries=exp.max_retries
        ),
    }
