from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from colmo.harness.accounting import AccountingLogger
from colmo.harness.adapters.cloud import CloudAdapter
from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.cache import ResponseCache
from colmo.harness.prompts import PromptLoader
from colmo.systems.baselines.cloud_mini_workers import CloudMiniWorkersSystem
from colmo.systems.baselines.cloud_only import CloudOnlySystem, LocalOnlySystem
from colmo.systems.baselines.minions_style import ColmoNoVerifierSystem, MinionsStyleSystem
from colmo.systems.baselines.naive_preprocess import NaivePreprocessSystem
from colmo.systems.colmo_v0 import COLMoV0System


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def build_adapters(config: dict[str, Any], dry_run: bool = False):
    exp = config["experiment"]
    cache = ResponseCache(exp["cache_path"]) if exp.get("cache_path") else None
    default_max_tokens = exp.get("max_tokens")
    timeout_seconds = exp.get("timeout_seconds", 120)

    cloud_cfg = config["cloud"]
    cloud = CloudAdapter(
        model=cloud_cfg["model"],
        api_key_env=cloud_cfg.get("api_key_env", "OPENAI_API_KEY"),
        base_url=cloud_cfg.get("base_url"),
        input_cost_per_1m=cloud_cfg.get("input_cost_per_1m", 0),
        output_cost_per_1m=cloud_cfg.get("output_cost_per_1m", 0),
        cached_input_cost_per_1m=cloud_cfg.get("cached_input_cost_per_1m"),
        cache=cache,
        dry_run=dry_run,
        max_tokens=cloud_cfg.get("max_tokens", default_max_tokens),
        timeout_seconds=timeout_seconds,
        extra_body=cloud_cfg.get("extra_body"),
    )

    local_cfg = config["local"]
    local = LocalAdapter(
        model=local_cfg["model"],
        base_url=local_cfg["base_url"],
        api_key_env=local_cfg.get("api_key_env", "LOCAL_API_KEY"),
        cache=cache,
        dry_run=dry_run,
        max_tokens=local_cfg.get("max_tokens", default_max_tokens),
        timeout_seconds=timeout_seconds,
        gpu_hour_cost=local_cfg.get("gpu_hour_cost", 0.0),
        extra_body=local_cfg.get("extra_body"),
    )

    mini_cfg = config.get("cloud_mini", cloud_cfg)
    cloud_mini = CloudAdapter(
        model=mini_cfg["model"],
        api_key_env=mini_cfg.get("api_key_env", "OPENAI_API_KEY"),
        base_url=mini_cfg.get("base_url"),
        input_cost_per_1m=mini_cfg.get("input_cost_per_1m", 0),
        output_cost_per_1m=mini_cfg.get("output_cost_per_1m", 0),
        cached_input_cost_per_1m=mini_cfg.get("cached_input_cost_per_1m"),
        cache=cache,
        dry_run=dry_run,
        max_tokens=mini_cfg.get("max_tokens", default_max_tokens),
        timeout_seconds=timeout_seconds,
        extra_body=mini_cfg.get("extra_body"),
    )

    return cloud, local, cloud_mini


def build_systems(config: dict[str, Any], dry_run: bool = False) -> dict:
    exp = config["experiment"]
    cloud, local, cloud_mini = build_adapters(config, dry_run=dry_run)
    logger = AccountingLogger(exp["log_dir"])
    prompts = PromptLoader(version=exp.get("prompt_version", "v1"))
    temp = exp.get("temperature", 0.0)
    max_retries = exp.get("max_retries", 2)

    common = {
        "cloud": cloud,
        "local": local,
        "prompts": prompts,
        "logger": logger,
        "temperature": temp,
    }

    return {
        "cloud-only": CloudOnlySystem(**common),
        "local-only": LocalOnlySystem(**common),
        "naive-preprocess": NaivePreprocessSystem(**common),
        "cloud-mini-workers": CloudMiniWorkersSystem(**common, cloud_mini=cloud_mini),
        "minions-style": MinionsStyleSystem(**common, max_retries=max_retries),
        "colmo-v0": COLMoV0System(**common, max_retries=max_retries),
        "colmo-no-verifier": ColmoNoVerifierSystem(**common, max_retries=max_retries),
    }
