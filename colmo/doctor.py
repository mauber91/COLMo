"""Preflight checks for experiment inputs and OpenAI-compatible endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import httpx
from pydantic import Field

from colmo.config import AppConfig, load_app_config
from colmo.harness.prompts import PromptLoader
from colmo.pricing import load_pricing_registry
from colmo.schemas import SchemaModel

PROMPTS_BY_VERSION = {
    "v1": ["cloud_only", "decompose", "delegate", "redact", "synthesize", "verify"],
    "phase2-v1": ["plan", "extract", "synthesize"],
}


class Diagnostic(SchemaModel):
    name: str = Field(min_length=1)
    passed: bool
    detail: str


def _file_check(name: str, path: str | Path | None) -> Diagnostic:
    if path is None:
        return Diagnostic(name=name, passed=False, detail="path is not configured")
    resolved = Path(path)
    return Diagnostic(
        name=name,
        passed=resolved.is_file(),
        detail=str(resolved),
    )


def _endpoint_check(
    config: AppConfig,
    *,
    client: httpx.Client | None = None,
) -> Diagnostic:
    if not config.local.base_url:
        return Diagnostic(
            name="local endpoint",
            passed=False,
            detail="local.base_url is not configured",
        )
    owns_client = client is None
    client = client or httpx.Client(timeout=config.experiment.timeout_seconds)
    try:
        response = client.get(f"{config.local.base_url.rstrip('/')}/models")
        response.raise_for_status()
        payload = cast(dict[str, Any], response.json())
        raw_models = payload.get("data", [])
        model_ids = sorted(
            str(item["id"])
            for item in raw_models
            if isinstance(item, dict) and item.get("id")
        )
        configured = config.local.model in model_ids
        return Diagnostic(
            name="local endpoint",
            passed=configured,
            detail=(
                f"configured model {config.local.model!r}; served: {', '.join(model_ids)}"
            ),
        )
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        return Diagnostic(
            name="local endpoint",
            passed=False,
            detail=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if owns_client:
            client.close()


def run_diagnostics(
    config_path: str | Path,
    pricing_path: str | Path,
    *,
    online: bool = False,
    client: httpx.Client | None = None,
) -> list[Diagnostic]:
    """Validate run inputs before spending model tokens or GPU time."""
    config = load_app_config(config_path)
    pricing = load_pricing_registry(pricing_path)
    checks = [
        _file_check("dataset", config.data.domain_b_path),
        _file_check("pricing", pricing_path),
    ]
    if config.data.split_manifest:
        checks.append(_file_check("split manifest", config.data.split_manifest))
    prompt_names = PROMPTS_BY_VERSION.get(config.experiment.prompt_version)
    if prompt_names is None:
        checks.append(
            Diagnostic(
                name="prompt bundle",
                passed=False,
                detail=f"unknown prompt version {config.experiment.prompt_version!r}",
            )
        )
    else:
        loader = PromptLoader(config.experiment.prompt_version)
        checks.append(
            Diagnostic(
                name="prompt bundle",
                passed=True,
                detail=loader.bundle_sha256(prompt_names),
            )
        )
    pricing_keys = set(pricing.models)
    required_pricing = {
        config.cloud.pricing_key or "cloud_supervisor",
        config.local.pricing_key or "local_worker",
    }
    checks.append(
        Diagnostic(
            name="pricing keys",
            passed=required_pricing <= pricing_keys,
            detail=f"required: {', '.join(sorted(required_pricing))}",
        )
    )
    if online:
        checks.append(_endpoint_check(config, client=client))
    return checks
