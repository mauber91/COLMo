"""Phase 2 static-COLMo GX10 smoke experiment."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from colmo.config import load_app_config
from colmo.evaluation_phase2 import evaluate_phase2, render_phase2_report
from colmo.harness.adapters.base import GenerationConfig
from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.adapters.static_supervisor import StaticSupervisorMockAdapter
from colmo.metrics import multi_gold_exact_match, multi_gold_token_f1
from colmo.phase1 import load_fixture
from colmo.pricing import load_pricing_registry
from colmo.schemas import ExecutionTier, RunRecord, Task, TraceEvent
from colmo.systems.static_colmo import StaticCOLMoResult, StaticCOLMoSystem
from colmo.systems.typed_baselines import (
    TypedBaselineResult,
    cloud_only_typed,
    local_only_typed,
)


def _gold_answers(task: Task) -> list[str]:
    if isinstance(task.reference_answer, list):
        return task.reference_answer
    return [task.reference_answer] if task.reference_answer else []


def _cloud_responses(tasks: list[Task]) -> dict[str, str]:
    """Build an explicit deterministic ceiling; never used by static synthesis."""
    responses: dict[str, str] = {}
    for task in tasks:
        golds = _gold_answers(task)
        citations = []
        if task.evidence:
            span = task.evidence[0]
            citations = [{"document_id": span.document_id, "evidence_text": span.text}]
        responses[task.question] = json.dumps(
            {"answer": golds[0] if golds else "No answer", "citations": citations}
        )
    return responses


def _usage(trace: list[TraceEvent]) -> dict[str, float]:
    cloud = [event for event in trace if event.tier is ExecutionTier.CLOUD]
    local = [event for event in trace if event.tier is ExecutionTier.LOCAL]
    return {
        "cloud_input_tokens": sum(event.input_tokens for event in cloud),
        "cloud_output_tokens": sum(event.output_tokens for event in cloud),
        "cloud_cached_input_tokens": sum(event.cached_input_tokens for event in cloud),
        "local_input_tokens": sum(event.input_tokens for event in local),
        "local_output_tokens": sum(event.output_tokens for event in local),
        "cloud_cost_usd": sum(event.estimated_cost_usd for event in cloud),
        "local_cost_usd": sum(event.estimated_cost_usd for event in local),
        "total_cost_usd": sum(event.estimated_cost_usd for event in trace),
        "latency_ms": sum(event.latency_ms for event in trace),
    }


def _row(
    system: str,
    task: Task,
    result: TypedBaselineResult | StaticCOLMoResult,
) -> dict[str, Any]:
    usage = _usage(result.trace)
    golds = _gold_answers(task)
    failed = bool(result.error)
    f1 = 0.0 if failed else multi_gold_token_f1(result.answer, golds)
    em = 0.0 if failed else multi_gold_exact_match(result.answer, golds)
    if isinstance(result, StaticCOLMoResult):
        citation_count = sum(len(item.finding.citations) for item in result.local_results)
        valid_citations = sum(len(item.valid_citations) for item in result.local_results)
        claim_count = sum(bool(item.finding.answer) for item in result.local_results)
        supported_claims = sum(
            bool(item.finding.answer and item.valid_citations) for item in result.local_results
        )
        total_subtasks = len(result.routes)
        delegated_subtasks = len(result.routes)
    else:
        citation_count = len(result.citations)
        valid_citations = len(result.citations)
        claim_count = int(bool(result.answer))
        supported_claims = int(bool(result.answer and result.citations))
        total_subtasks = 1
        delegated_subtasks = 0
    return {
        "system": system,
        "task_id": task.task_id,
        "answer": result.answer,
        "reference_answers": golds,
        "f1": f1,
        "em": em,
        **usage,
        "citation_count": citation_count,
        "valid_citations": valid_citations,
        "claim_count": claim_count,
        "supported_claims": supported_claims,
        "total_subtasks": total_subtasks,
        "delegated_subtasks": delegated_subtasks,
        "error": result.error,
    }


def _run_record(
    config: Any,
    row: dict[str, Any],
    result: TypedBaselineResult | StaticCOLMoResult,
) -> RunRecord:
    models = {
        event.tier.value: event.model
        for event in result.trace
        if event.model and event.tier in {ExecutionTier.CLOUD, ExecutionTier.LOCAL}
    }
    return RunRecord(
        run_id=f"{config.experiment.experiment_id}:{row['system']}:{row['task_id']}",
        experiment_id=config.experiment.experiment_id,
        system_name=row["system"],
        task_id=row["task_id"],
        dataset_version=config.data.dataset_version,
        model_versions=models,
        prompts_version=config.experiment.prompt_version,
        router_version=config.experiment.router_version,
        chunking_config=config.chunking.model_dump(mode="json"),
        generation_config=config.experiment.generation.model_dump(mode="json"),
        events=result.trace,
        final_answer=result.answer,
        citations=result.citations,
        quality_metrics={"f1": row["f1"], "exact_match": row["em"]},
        usage_metrics={
            key: row[key]
            for key in (
                "cloud_input_tokens",
                "cloud_output_tokens",
                "cloud_cached_input_tokens",
                "local_input_tokens",
                "local_output_tokens",
            )
        },
        cost_metrics={
            key: row[key] for key in ("cloud_cost_usd", "local_cost_usd", "total_cost_usd")
        },
        latency_metrics={"model_latency_ms": row["latency_ms"]},
        error=result.error,
    )


async def run_phase2_smoke_async(
    *,
    config_path: str | Path = "configs/experiments/phase2-gx10-smoke.yaml",
    pricing_path: str | Path = "configs/pricing/phase1.yaml",
    output_dir: str | Path = "experiments/phase2-gx10-smoke",
    report_path: str | Path = "reports/phase2_gx10_smoke.md",
) -> dict[str, Any]:
    config_path = Path(config_path)
    pricing_path = Path(pricing_path)
    config = load_app_config(config_path)
    pricing = load_pricing_registry(pricing_path)
    if not config.data.domain_b_path or not config.local.base_url:
        raise ValueError("Phase 2 smoke config requires a task path and local base URL")
    tasks = load_fixture(config.data.domain_b_path)
    cloud_pricing = pricing.models[config.cloud.pricing_key or "cloud_supervisor"]
    local_pricing = pricing.models[config.local.pricing_key or "local_worker"]
    cloud = StaticSupervisorMockAdapter(
        config.cloud.model,
        responses=_cloud_responses(tasks),
        input_cost_per_1m=cloud_pricing.input_per_million_tokens or 0.0,
        output_cost_per_1m=cloud_pricing.output_per_million_tokens or 0.0,
        latency_ms=25.0,
        role="cloud",
    )
    local_hourly_cost = sum(
        value or 0.0
        for value in (
            local_pricing.gpu_hour_cost,
            local_pricing.electricity_per_gpu_hour,
            local_pricing.amortized_hardware_per_gpu_hour,
        )
    )
    local = LocalAdapter(
        model=config.local.model,
        base_url=config.local.base_url,
        api_key_env=config.local.api_key_env or "LOCAL_API_KEY",
        max_tokens=config.local.max_tokens or config.experiment.generation.max_tokens,
        timeout_seconds=config.experiment.timeout_seconds,
        gpu_hour_cost=local_hourly_cost,
        extra_body=config.local.extra_body,
    )
    generation = GenerationConfig(
        temperature=config.experiment.generation.temperature,
        max_tokens=config.experiment.generation.max_tokens,
        response_format={"type": "json_object"},
    )
    systems = (
        ("cloud-only", cloud_only_typed(cloud, generation)),
        ("local-only", local_only_typed(local, generation)),
        (
            "static-colmo",
            StaticCOLMoSystem(
                cloud,
                local,
                generation_config=generation,
                chunking_config=config.chunking,
            ),
        ),
    )

    rows: list[dict[str, Any]] = []
    records: list[RunRecord] = []
    raw_results: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in systems}
    for system_name, system in systems:
        for task in tasks:
            result = await system.run(task)
            row = _row(system_name, task, result)
            rows.append(row)
            records.append(_run_record(config, row, result))
            raw_results[system_name].append(result.model_dump(mode="json", exclude_none=True))

    summaries = evaluate_phase2(rows)
    served_local_models = sorted(
        {
            event.model
            for record in records
            for event in record.events
            if event.tier is ExecutionTier.LOCAL and event.model
        }
    )
    artifact = {
        "experiment_id": config.experiment.experiment_id,
        "data_source": "deterministic cloud supervisor + real GX10 local worker",
        "fixture_sha256": hashlib.sha256(Path(config.data.domain_b_path).read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "pricing_sha256": hashlib.sha256(pricing_path.read_bytes()).hexdigest(),
        "requested_local_model": config.local.model,
        "served_local_models": served_local_models,
        "local_endpoint": config.local.base_url,
        "systems": summaries,
        "per_task": rows,
        "raw_results": raw_results,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (output_dir / "per_task.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    (output_dir / "run_records.jsonl").write_text(
        "".join(record.to_json() + "\n" for record in records)
    )
    report = render_phase2_report(
        summaries,
        source_label="deterministic-cloud + real GX10 qwen36-ultimate smoke data",
    )
    report += (
        "\n## Runtime identity\n\n"
        f"- Requested local alias: `{config.local.model}`\n"
        f"- Served model identity: `{', '.join(served_local_models) or 'not reported'}`\n"
        f"- Fixture SHA-256: `{artifact['fixture_sha256']}`\n"
        f"- Config SHA-256: `{artifact['config_sha256']}`\n"
    )
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report)
    return artifact


def run_phase2_smoke(**kwargs: Any) -> dict[str, Any]:
    return asyncio.run(run_phase2_smoke_async(**kwargs))
