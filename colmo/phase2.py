"""Phase 2 paired experiment for a configured local OpenAI-compatible endpoint."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from colmo.config import AppConfig, load_app_config
from colmo.evaluation_phase2 import evaluate_phase2, render_phase2_report
from colmo.harness.adapters.base import GenerationConfig
from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.adapters.static_supervisor import StaticSupervisorMockAdapter
from colmo.harness.prompts import PromptLoader
from colmo.metrics import multi_gold_exact_match, multi_gold_token_f1
from colmo.phase1 import load_fixture
from colmo.pricing import load_pricing_registry
from colmo.reproducibility import build_run_manifest, write_run_manifest
from colmo.schemas import ExecutionTier, RunRecord, SchemaModel, Task, TraceEvent
from colmo.statistics import cost_sensitivity, paired_cluster_bootstrap
from colmo.systems.static_colmo import StaticCOLMoResult, StaticCOLMoSystem
from colmo.systems.typed_baselines import (
    TypedBaselineResult,
    cloud_only_typed,
    local_only_typed,
)


class Phase2Checkpoint(SchemaModel):
    """One completed system/task cell, sufficient to resume and reaggregate."""

    experiment_id: str
    config_sha256: str
    fixture_sha256: str
    system: str
    task_id: str
    row: dict[str, Any]
    record: RunRecord
    raw_result: dict[str, Any]


def _load_checkpoints(
    path: Path,
    *,
    experiment_id: str,
    config_sha256: str,
    fixture_sha256: str,
) -> dict[tuple[str, str], Phase2Checkpoint]:
    completed: dict[tuple[str, str], Phase2Checkpoint] = {}
    if not path.is_file():
        return completed
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            item = Phase2Checkpoint.from_json(line)
        except ValueError as exc:
            raise ValueError(f"invalid checkpoint line {line_number}: {exc}") from exc
        if (
            item.experiment_id != experiment_id
            or item.config_sha256 != config_sha256
            or item.fixture_sha256 != fixture_sha256
        ):
            raise ValueError("checkpoint provenance does not match the requested experiment")
        key = (item.system, item.task_id)
        if key in completed:
            raise ValueError(f"duplicate checkpoint cell: {key!r}")
        completed[key] = item
    return completed


def _append_checkpoint(path: Path, item: Phase2Checkpoint) -> None:
    """Commit one model result before starting the next expensive call."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(item.to_json() + "\n")
        handle.flush()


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
        "cloud_latency_ms": sum(event.latency_ms for event in cloud),
        "local_latency_ms": sum(event.latency_ms for event in local),
        "latency_ms": sum(event.latency_ms for event in trace),
    }


def _failure_type(error: str | None) -> str | None:
    """Map provider-specific error text into a stable audit taxonomy."""
    if not error:
        return None
    lowered = error.lower()
    if "timeout" in lowered:
        return "timeout"
    if "planner" in lowered:
        return "planner"
    if "synthesis" in lowered:
        return "synthesis"
    if "structured output" in lowered or "json" in lowered:
        return "structured_output"
    if "citation" in lowered or "source-cited" in lowered:
        return "citation_validation"
    if any(value in lowered for value in ("connect", "http", "api", "provider")):
        return "provider"
    return "other"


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
        "document_id": str(
            task.metadata.get("document_id")
            or (task.documents[0].document_id if len(task.documents) == 1 else task.task_id)
        ),
        "document_ids": [document.document_id for document in task.documents],
        "document_chars": sum(len(document.text) for document in task.documents),
        "answer_types": task.metadata.get("answer_types", []),
        "unanswerable": bool(task.metadata.get("unanswerable", False)),
        "gold_evidence_spans": len(task.evidence or []),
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
        "failure_type": _failure_type(result.error),
    }


def _run_record(
    config: AppConfig,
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
    resume: bool = False,
) -> dict[str, Any]:
    config_path = Path(config_path)
    pricing_path = Path(pricing_path)
    config = load_app_config(config_path)
    pricing = load_pricing_registry(pricing_path)
    if not config.data.domain_b_path or not config.local.base_url:
        raise ValueError("Phase 2 smoke config requires a task path and local base URL")
    tasks = load_fixture(config.data.domain_b_path)
    if config.data.pilot_size is not None and len(tasks) != config.data.pilot_size:
        raise ValueError(
            f"configured pilot_size={config.data.pilot_size}, but dataset contains {len(tasks)} tasks"
        )
    fixture_sha256 = hashlib.sha256(Path(config.data.domain_b_path).read_bytes()).hexdigest()
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    pricing_sha256 = hashlib.sha256(pricing_path.read_bytes()).hexdigest()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoints.jsonl"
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
    prompts = PromptLoader(config.experiment.prompt_version)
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
                prompts=prompts,
            ),
        ),
    )

    if resume:
        completed = _load_checkpoints(
            checkpoint_path,
            experiment_id=config.experiment.experiment_id,
            config_sha256=config_sha256,
            fixture_sha256=fixture_sha256,
        )
    else:
        checkpoint_path.write_text("", encoding="utf-8")
        completed = {}
    expected_keys = {
        (system_name, task.task_id)
        for system_name, _ in systems
        for task in tasks
    }
    unexpected_keys = set(completed).difference(expected_keys)
    if unexpected_keys:
        raise ValueError(f"checkpoint contains unexpected cells: {sorted(unexpected_keys)[:3]}")
    for system_name, system in systems:
        for task in tasks:
            key = (system_name, task.task_id)
            if key in completed:
                continue
            result = await system.run(task)
            row = _row(system_name, task, result)
            checkpoint = Phase2Checkpoint(
                experiment_id=config.experiment.experiment_id,
                config_sha256=config_sha256,
                fixture_sha256=fixture_sha256,
                system=system_name,
                task_id=task.task_id,
                row=row,
                record=_run_record(config, row, result),
                raw_result=result.model_dump(mode="json", exclude_none=True),
            )
            _append_checkpoint(checkpoint_path, checkpoint)
            completed[key] = checkpoint

    ordered = [
        completed[(system_name, task.task_id)]
        for system_name, _ in systems
        for task in tasks
    ]
    rows = [item.row for item in ordered]
    records = [item.record for item in ordered]
    raw_results: dict[str, list[dict[str, Any]]] = {
        system_name: [item.raw_result for item in ordered if item.system == system_name]
        for system_name, _ in systems
    }

    summaries = evaluate_phase2(rows)
    uncertainty = paired_cluster_bootstrap(rows, seed=config.experiment.seed)
    sensitivity = cost_sensitivity(rows)
    failure_audit = Counter(
        f"{row['system']}:{row['failure_type']}"
        for row in rows
        if row["failure_type"] is not None
    )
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
        "data_source": "deterministic cloud ceiling + real local worker",
        "dataset": config.data.dataset,
        "dataset_version": config.data.dataset_version,
        "preprocessing_version": config.data.preprocessing_version,
        "prompt_version": config.experiment.prompt_version,
        "router_version": config.experiment.router_version,
        "fixture_sha256": fixture_sha256,
        "config_sha256": config_sha256,
        "pricing_sha256": pricing_sha256,
        "resumed_from_checkpoint": resume,
        "requested_local_model": config.local.model,
        "served_local_models": served_local_models,
        "local_endpoint": config.local.base_url,
        "systems": summaries,
        "analysis": {
            "paired_cluster_bootstrap": uncertainty,
            "cost_sensitivity": sensitivity,
            "failure_audit": dict(sorted(failure_audit.items())),
        },
        "per_task": rows,
        "raw_results": raw_results,
    }
    (output_dir / "results.json").write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (output_dir / "per_task.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    (output_dir / "run_records.jsonl").write_text(
        "".join(record.to_json() + "\n" for record in records)
    )
    is_qasper = config.data.dataset.lower() == "qasper"
    report = render_phase2_report(
        summaries,
        source_label=(
            f"QASPER {config.data.dataset_version}; deterministic cloud ceiling + "
            f"real local {config.local.model}"
            if is_qasper
            else f"deterministic-cloud + real-local {config.local.model} smoke data"
        ),
        title=(
            "QASPER development diagnostic"
            if is_qasper
            else "Phase 2 paired pilot report"
        ),
        scope_note=(
            "This exploratory development diagnostic measures the local worker and static "
            "orchestration path against a gold-backed deterministic cloud ceiling. It is not a "
            "live-cloud comparison or a hypothesis test."
            if is_qasper
            else "This is a connectivity and harness smoke result, not a model-quality claim or "
            "a final QASPER result."
        ),
        advance_note=(
            "Do not promote these numbers to a main result until the frozen live-cloud matrix, "
            "second domain, and manual failure audit are complete."
            if is_qasper
            else "Advance beyond smoke testing only after frozen, paired validation tasks and "
            "failure audits are recorded."
        ),
        uncertainty=uncertainty,
        sensitivity=sensitivity,
        failure_audit=failure_audit,
    )
    report += (
        "\n## Runtime identity\n\n"
        f"- Requested local alias: `{config.local.model}`\n"
        f"- Served model identity: `{', '.join(served_local_models) or 'not reported'}`\n"
        f"- Fixture SHA-256: `{artifact['fixture_sha256']}`\n"
        f"- Config SHA-256: `{artifact['config_sha256']}`\n"
        f"- Prompt version: `{config.experiment.prompt_version}`\n"
        f"- Router version: `{config.experiment.router_version}`\n"
    )
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    manifest = build_run_manifest(
        config=config,
        config_path=config_path,
        pricing_path=pricing_path,
        dataset_path=Path(config.data.domain_b_path),
        command=(
            "uv run colmo phase2-run "
            f"--config {config_path} --output-dir {output_dir} --report {report_path}"
            + (" --resume" if resume else "")
        ),
        selected_systems=[name for name, _ in systems],
        prompt_names=["plan", "extract", "synthesize"],
        served_model_identities={
            "cloud": [config.cloud.model],
            "local": served_local_models or [config.local.model],
        },
    )
    write_run_manifest(manifest, output_dir / "manifest.json")
    return artifact


def run_phase2_smoke(**kwargs: Any) -> dict[str, Any]:
    return asyncio.run(run_phase2_smoke_async(**kwargs))
