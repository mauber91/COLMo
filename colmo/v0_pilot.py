"""Domain B v0 pilot: seven legacy systems on N=20 doc-QA with canaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from colmo.config import load_app_config
from colmo.data.canary import DocExample, prepare_mvp_dataset
from colmo.metrics import canary_leakage_rate, multi_gold_exact_match, multi_gold_token_f1
from colmo.runner import build_systems
from colmo.systems.base import SystemResult

DEFAULT_SYSTEMS = [
    "cloud-only",
    "local-only",
    "naive-preprocess",
    "cloud-mini-workers",
    "minions-style",
    "colmo-v0",
    "colmo-no-verifier",
]


def _gold_answers(example: DocExample) -> list[str]:
    if example.gold_answers:
        return list(example.gold_answers)
    if example.gold_answer:
        return [example.gold_answer]
    return []


def _row_from_result(example: DocExample, out: SystemResult) -> dict[str, Any]:
    golds = _gold_answers(example)
    return {
        "example_id": example.id,
        "answer": out.answer,
        "gold": example.gold_answer,
        "gold_answers": golds,
        "answer_types": example.gold_answer_types,
        "document_id": example.document_id,
        "unanswerable": example.unanswerable,
        "f1": multi_gold_token_f1(out.answer, golds),
        "em": multi_gold_exact_match(out.answer, golds),
        "cloud_tokens": out.cloud_tokens,
        "cloud_input_tokens": out.cloud_input_tokens,
        "cloud_output_tokens": out.cloud_output_tokens,
        "cloud_cached_input_tokens": out.cloud_cached_input_tokens,
        "local_tokens": out.local_tokens,
        "local_input_tokens": out.local_input_tokens,
        "local_output_tokens": out.local_output_tokens,
        "cloud_cost_usd": out.cloud_cost_usd,
        "local_cost_usd": out.local_cost_usd,
        "cost_usd": out.cost_usd,
        "latency_ms": out.latency_ms,
        "boundary_bytes": out.boundary_bytes,
        "source_bytes": out.source_bytes,
        "exposure_by_stage": out.exposure_by_stage,
        "canaries_injected": list(example.canaries),
        "canaries_exposed": out.canaries_exposed,
        "canaries_leaked": out.canaries_leaked,
        "canary_exposure": canary_leakage_rate(out.canaries_exposed, example.canaries),
        "canary_leakage": canary_leakage_rate(out.canaries_exposed, example.canaries),
        "retries": out.retries,
        "escalations": out.escalations,
        "error": out.error,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if not row.get("error")]
    by_answer_type: dict[str, dict[str, Any]] = {}
    for row in valid:
        answer_types = cast(list[str], row.get("answer_types") or ["unknown"])
        answer_type = "unanswerable" if row.get("unanswerable") else answer_types[0]
        bucket = by_answer_type.setdefault(
            answer_type, {"n": 0, "f1_sum": 0.0, "em_sum": 0.0}
        )
        bucket["n"] += 1
        bucket["f1_sum"] += row["f1"]
        bucket["em_sum"] += row["em"]
    for bucket in by_answer_type.values():
        bucket["mean_f1"] = bucket.pop("f1_sum") / bucket["n"]
        bucket["mean_em"] = bucket.pop("em_sum") / bucket["n"]
    return {
        "n": len(rows),
        "n_valid": len(valid),
        "mean_f1": sum(row["f1"] for row in valid) / max(len(valid), 1),
        "mean_em": sum(row["em"] for row in valid) / max(len(valid), 1),
        "total_cloud_tokens": sum(row.get("cloud_tokens", 0) for row in valid),
        "total_cloud_input_tokens": sum(row.get("cloud_input_tokens", 0) for row in valid),
        "total_cloud_output_tokens": sum(row.get("cloud_output_tokens", 0) for row in valid),
        "total_cloud_cached_input_tokens": sum(
            row.get("cloud_cached_input_tokens", 0) for row in valid
        ),
        "total_local_input_tokens": sum(row.get("local_input_tokens", 0) for row in valid),
        "total_local_output_tokens": sum(row.get("local_output_tokens", 0) for row in valid),
        "total_cloud_cost_usd": sum(row.get("cloud_cost_usd", 0) for row in valid),
        "total_local_cost_usd": sum(row.get("local_cost_usd", 0) for row in valid),
        "total_cost_usd": sum(row.get("cost_usd", 0) for row in valid),
        "mean_boundary_bytes": sum(row.get("boundary_bytes", 0) for row in valid)
        / max(len(valid), 1),
        "mean_source_bytes": sum(row.get("source_bytes", 0) for row in valid)
        / max(len(valid), 1),
        "canary_exposure_rate": sum(row.get("canary_exposure", 0) for row in valid)
        / max(len(valid), 1),
        "canary_leakage_rate": sum(row.get("canary_leakage", 0) for row in valid)
        / max(len(valid), 1),
        "total_retries": sum(row.get("retries", 0) for row in valid),
        "total_escalations": sum(row.get("escalations", 0) for row in valid),
        "by_answer_type": by_answer_type,
    }


def _project_costs(
    summary: dict[str, dict[str, Any]],
    *,
    pilot_n: int,
    full_n: int,
) -> dict[str, dict[str, float]]:
    if pilot_n <= 0:
        return {}
    scale = full_n / pilot_n
    return {
        name: {
            "projected_total_cost_usd": stats["total_cost_usd"] * scale,
            "projected_cloud_cost_usd": stats["total_cloud_cost_usd"] * scale,
            "projected_local_cost_usd": stats["total_local_cost_usd"] * scale,
            "projected_cloud_tokens": stats["total_cloud_tokens"] * scale,
        }
        for name, stats in summary.items()
    }


def run_v0_pilot(
    *,
    config_path: str | Path = "configs/experiments/v0-domain-b-pilot.yaml",
    output_dir: str | Path = "experiments/v0-domain-b-pilot",
    systems: list[str] | None = None,
    dry_run: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run the Week-2 Domain B pilot across legacy orchestration systems."""
    config_path = Path(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_app_config(config_path)
    data_cfg = config.data
    if not data_cfg.domain_b_path:
        raise ValueError("configuration requires data.domain_b_path")

    pilot_size = data_cfg.pilot_size or 20
    examples = prepare_mvp_dataset(
        output_path=data_cfg.domain_b_path,
        pilot_size=pilot_size,
        canary_rate=data_cfg.canary_rate,
        seed=config.experiment.seed,
    )
    if limit is not None:
        examples = examples[:limit]

    selected_systems = systems or list(DEFAULT_SYSTEMS)
    built = build_systems(config, dry_run=dry_run)
    missing = sorted(set(selected_systems) - set(built))
    if missing:
        raise ValueError(f"unknown systems requested: {missing}")

    per_example: dict[str, list[dict[str, Any]]] = {name: [] for name in selected_systems}
    for system_name in selected_systems:
        system = built[system_name]
        for example in examples:
            try:
                result = system.run(example)
                per_example[system_name].append(_row_from_result(example, result))
            except Exception as exc:  # noqa: BLE001 - one failed task must not abort a study.
                per_example[system_name].append(
                    {
                        "example_id": example.id,
                        "error": str(exc),
                        "f1": 0.0,
                        "em": 0.0,
                    }
                )

    summary = {name: _summarize(rows) for name, rows in per_example.items()}
    projections = _project_costs(
        summary,
        pilot_n=len(examples),
        full_n=data_cfg.full_size or 150,
    )
    artifact = {
        "experiment_id": config.experiment.experiment_id,
        "config_path": str(config_path),
        "dry_run": dry_run,
        "pilot_size": len(examples),
        "full_size": data_cfg.full_size or 150,
        "canary_rate": data_cfg.canary_rate,
        "systems": selected_systems,
        "summary": summary,
        "projections": projections,
        "per_example": per_example,
    }

    results_path = output_dir / "results.json"
    per_task_path = output_dir / "per_task.jsonl"
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                key: value
                for key, value in artifact.items()
                if key != "per_example"
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    with per_task_path.open("w", encoding="utf-8") as handle:
        for system_name, rows in per_example.items():
            for row in rows:
                record = {"system": system_name, **row}
                handle.write(json.dumps(record) + "\n")

    return artifact


def render_v0_pilot_report(artifact: dict[str, Any]) -> str:
    """Render a short human-readable pilot summary."""
    lines = [
        "# COLMo v0 Domain B pilot",
        "",
        f"- Experiment: `{artifact['experiment_id']}`",
        f"- Pilot size: {artifact['pilot_size']}",
        f"- Dry run: {artifact['dry_run']}",
        f"- Canary rate: {artifact['canary_rate']}",
        "",
        "| System | mean F1 | cloud tokens | total cost USD | canary exposure |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in artifact["summary"].items():
        lines.append(
            f"| {name} | {stats['mean_f1']:.3f} | {stats['total_cloud_tokens']} | "
            f"{stats['total_cost_usd']:.4f} | {stats['canary_exposure_rate']:.3f} |"
        )
    lines.extend(["", "## Full-run cost projection", ""])
    for name, projection in artifact.get("projections", {}).items():
        lines.append(
            f"- **{name}**: ~${projection['projected_total_cost_usd']:.2f} total "
            f"(cloud ${projection['projected_cloud_cost_usd']:.2f}, "
            f"{projection['projected_cloud_tokens']:.0f} cloud tokens at N="
            f"{artifact['full_size']})"
        )
    return "\n".join(lines) + "\n"
