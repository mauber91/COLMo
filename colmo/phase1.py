"""Reproducible five-task Phase 1 baseline experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from colmo.config import load_app_config
from colmo.data.canary import DocExample, chunk_document
from colmo.evaluation import render_baseline_report, summarize_baselines
from colmo.harness.accounting import AccountingLogger
from colmo.harness.adapters.mock import DeterministicMockAdapter
from colmo.harness.prompts import PromptLoader
from colmo.metrics import multi_gold_exact_match, multi_gold_token_f1
from colmo.pricing import PricingMethod, load_pricing_registry
from colmo.reproducibility import build_run_manifest, write_run_manifest
from colmo.schemas import ExecutionTier, OperationType, RunRecord, Task, TraceEvent
from colmo.systems.baselines.cloud_only import CloudOnlySystem, LocalOnlySystem

CLOUD_ANSWERS = {
    "What baseline model was used in the study?": "BERT-large",
    "How much F1 improvement was reported?": "4.2 points",
    "What hardware was used for experiments?": "NVIDIA A100 80GB GPUs",
    "What was the p-value threshold for significance?": "p < 0.01",
    "What inference latency was measured?": "45ms per batch of 32",
}

# Two deliberate misses make the deterministic comparison exercise quality
# retention and cost-per-success rather than yielding a vacuous tie.
LOCAL_ANSWERS = {
    **CLOUD_ANSWERS,
    "How much F1 improvement was reported?": "3.8 points",
    "What inference latency was measured?": "120ms",
}


def load_fixture(path: str | Path) -> list[Task]:
    """Load the fixed JSONL fixture in deterministic task-id order."""
    tasks = [Task.model_validate_json(line) for line in Path(path).read_text().splitlines() if line]
    tasks.sort(key=lambda task: task.task_id)
    if len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("fixture contains duplicate task IDs")
    return tasks


def _legacy_example(task: Task, chunk_size: int, overlap: int) -> DocExample:
    """Bridge normalized tasks into the current baseline runner."""
    document = "\n\n".join(
        f"# {source.title}\n{source.text}" if source.title else source.text
        for source in task.documents
    )
    golds = (
        task.reference_answer
        if isinstance(task.reference_answer, list)
        else [task.reference_answer] if task.reference_answer else []
    )
    return DocExample(
        id=task.task_id,
        question=task.question,
        document=document,
        gold_answer=golds[0] if golds else "",
        gold_answers=golds,
        document_id=task.documents[0].document_id,
        chunks=chunk_document(document, chunk_size=chunk_size, overlap=overlap),
    )


def run_phase1_demo(
    *,
    config_path: str | Path = "configs/experiments/phase1-five-task.yaml",
    pricing_path: str | Path = "configs/pricing/phase1.yaml",
    output_dir: str | Path = "experiments/phase1-five-task",
    report_path: str | Path = "reports/phase1_baseline_comparison.md",
) -> dict[str, Any]:
    """Run cloud-only and local-only scripted baselines and persist paired artifacts."""
    config_path = Path(config_path)
    pricing_path = Path(pricing_path)
    config = load_app_config(config_path)
    pricing = load_pricing_registry(pricing_path)
    if not config.data.domain_b_path:
        raise ValueError("Phase 1 config must define data.domain_b_path")
    fixture_path = Path(config.data.domain_b_path)
    tasks = load_fixture(fixture_path)
    expected_tasks = config.data.pilot_size or 5
    if len(tasks) != expected_tasks:
        raise ValueError(f"expected {expected_tasks} fixture tasks, found {len(tasks)}")

    cloud_pricing = pricing.models[config.cloud.pricing_key or "cloud_supervisor"]
    local_pricing = pricing.models[config.local.pricing_key or "local_worker"]
    if cloud_pricing.pricing_method is not PricingMethod.TOKEN:
        raise ValueError("cloud mock requires token pricing")
    if local_pricing.pricing_method is not PricingMethod.GPU_RUNTIME:
        raise ValueError("local mock requires GPU-runtime pricing")

    cloud = DeterministicMockAdapter(
        model=config.cloud.model,
        responses=CLOUD_ANSWERS,
        input_cost_per_1m=cloud_pricing.input_per_million_tokens or 0.0,
        output_cost_per_1m=cloud_pricing.output_per_million_tokens or 0.0,
        latency_ms=120.0,
        role="cloud",
    )
    local = DeterministicMockAdapter(
        model=config.local.model,
        responses=LOCAL_ANSWERS,
        latency_ms=80.0,
        role="local",
        gpu_hour_cost=sum(
            value or 0.0
            for value in (
                local_pricing.gpu_hour_cost,
                local_pricing.electricity_per_gpu_hour,
                local_pricing.amortized_hardware_per_gpu_hour,
            )
        ),
    )

    output_dir = Path(output_dir)
    trace_dir = output_dir / "traces"
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    # Accounting is append-only in production; a fixed demo run replaces its
    # own known artifacts so repeated invocations remain exactly five tasks.
    for trace_artifact in (trace_dir / "calls.jsonl", trace_dir / "runs.jsonl"):
        trace_artifact.unlink(missing_ok=True)
    if config.experiment.deterministic_timestamp is None:
        raise ValueError("Phase 1 config must define experiment.deterministic_timestamp")
    fixed_timestamp = config.experiment.deterministic_timestamp.timestamp()
    # Phase 1 is a byte-reproducible scripted experiment. Injecting its clock
    # keeps append-only accounting records stable without changing production
    # log timestamps.
    logger = AccountingLogger(trace_dir, clock=lambda: fixed_timestamp)
    prompts = PromptLoader(version=config.experiment.prompt_version)
    systems = [
        CloudOnlySystem(
            cloud,
            local,
            prompts,
            logger,
            config.experiment.generation.temperature,
        ),
        LocalOnlySystem(
            cloud,
            local,
            prompts,
            logger,
            config.experiment.generation.temperature,
        ),
    ]

    rows: list[dict[str, Any]] = []
    for system in systems:
        for task in tasks:
            example = _legacy_example(
                task,
                chunk_size=config.chunking.chunk_size_tokens,
                overlap=config.chunking.overlap_tokens,
            )
            before_calls = len(cloud.calls) + len(local.calls)
            result = system.run(example)
            call_count = len(cloud.calls) + len(local.calls) - before_calls
            golds = example.gold_answers
            rows.append(
                {
                    "system": system.name,
                    "task_id": task.task_id,
                    "answer": result.answer,
                    "reference_answers": golds,
                    "f1": multi_gold_token_f1(result.answer, golds),
                    "em": multi_gold_exact_match(result.answer, golds),
                    "cloud_input_tokens": result.cloud_input_tokens,
                    "cloud_output_tokens": result.cloud_output_tokens,
                    "cloud_cached_input_tokens": result.cloud_cached_input_tokens,
                    "local_input_tokens": result.local_input_tokens,
                    "local_output_tokens": result.local_output_tokens,
                    "cloud_cost_usd": result.cloud_cost_usd,
                    "local_cost_usd": result.local_cost_usd,
                    "total_cost_usd": result.cost_usd,
                    "nominal_latency_ms": call_count
                    * (cloud.latency_ms if system.name == "cloud-only" else local.latency_ms),
                    "error": result.error or None,
                }
            )

    summaries = summarize_baselines(rows)
    fixture_hash = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    pricing_hash = hashlib.sha256(pricing_path.read_bytes()).hexdigest()
    artifact = {
        "experiment_id": config.experiment.experiment_id,
        "dataset_version": config.data.dataset_version,
        "preprocessing_version": config.data.preprocessing_version,
        "fixture_sha256": fixture_hash,
        "config_sha256": config_hash,
        "pricing_sha256": pricing_hash,
        "pricing_version": pricing.pricing_version,
        "prompt_version": config.experiment.prompt_version,
        "systems": summaries,
        "per_task": rows,
    }
    (output_dir / "results.json").write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (output_dir / "per_task.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    run_records: list[RunRecord] = []
    for row in rows:
        tier = ExecutionTier.CLOUD if row["system"] == "cloud-only" else ExecutionTier.LOCAL
        model = config.cloud.model if tier is ExecutionTier.CLOUD else config.local.model
        input_tokens = (
            row["cloud_input_tokens"] if tier is ExecutionTier.CLOUD else row["local_input_tokens"]
        )
        output_tokens = (
            row["cloud_output_tokens"] if tier is ExecutionTier.CLOUD else row["local_output_tokens"]
        )
        event = TraceEvent(
            event_id=f"{row['system']}:{row['task_id']}:answer",
            event_type=OperationType.FINAL_SYNTHESIS,
            tier=tier,
            timestamp=config.experiment.deterministic_timestamp,
            task_id=row["task_id"],
            model=model,
            provider="mock",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=row["total_cost_usd"],
            latency_ms=row["nominal_latency_ms"],
            structured_output_valid=True,
            accepted=row["em"] == 1.0,
            payload={"scripted": True},
        )
        run_records.append(
            RunRecord(
                run_id=f"phase1-five-task:{row['system']}:{row['task_id']}",
                experiment_id=config.experiment.experiment_id,
                system_name=row["system"],
                task_id=row["task_id"],
                dataset_version=config.data.dataset_version,
                model_versions={tier.value: model},
                prompts_version=config.experiment.prompt_version,
                router_version=config.experiment.router_version,
                chunking_config=config.chunking.model_dump(mode="json"),
                generation_config=config.experiment.generation.model_dump(mode="json"),
                events=[event],
                final_answer=row["answer"],
                quality_metrics={"f1": row["f1"], "exact_match": row["em"]},
                usage_metrics={
                    "cloud_input_tokens": row["cloud_input_tokens"],
                    "cloud_output_tokens": row["cloud_output_tokens"],
                    "cloud_cached_input_tokens": row["cloud_cached_input_tokens"],
                    "local_input_tokens": row["local_input_tokens"],
                    "local_output_tokens": row["local_output_tokens"],
                },
                cost_metrics={
                    "cloud_cost_usd": row["cloud_cost_usd"],
                    "local_cost_usd": row["local_cost_usd"],
                    "total_cost_usd": row["total_cost_usd"],
                },
                latency_metrics={"nominal_latency_ms": row["nominal_latency_ms"]},
                error=row["error"],
            )
        )
    (output_dir / "run_records.jsonl").write_text(
        "".join(record.to_json() + "\n" for record in run_records)
    )

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = render_baseline_report(
        summaries,
        task_count=len(tasks),
        fixture_sha256=fixture_hash,
        config_sha256=config_hash,
        pricing_sha256=pricing_hash,
        pricing_version=pricing.pricing_version,
        command="uv run colmo phase1-demo",
    )
    report_path.write_text(report, encoding="utf-8")
    manifest = build_run_manifest(
        config=config,
        config_path=config_path,
        pricing_path=pricing_path,
        dataset_path=fixture_path,
        command="uv run colmo phase1-demo",
        selected_systems=[system.name for system in systems],
        prompt_names=["cloud_only"],
        served_model_identities={
            "cloud": [config.cloud.model],
            "local": [config.local.model],
        },
    )
    write_run_manifest(manifest, output_dir / "manifest.json")
    return artifact
