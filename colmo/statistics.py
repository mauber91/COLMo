"""Paired uncertainty and local-compute price sensitivity for COLMo runs.

The experimental unit for document QA is a source document, not an individual
question.  Resampling document clusters preserves within-paper correlation when
multiple questions from the same paper appear in a later, larger evaluation.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean
from typing import Any


def _percentile(values: Sequence[float], probability: float) -> float:
    """Return a linearly interpolated percentile without a NumPy dependency."""
    if not values:
        raise ValueError("cannot take a percentile of an empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _paired_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    candidate: str,
    baseline: str,
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    indexed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row["system"]), str(row["task_id"]))
        if key in indexed:
            raise ValueError(f"duplicate analysis row: {key!r}")
        indexed[key] = row
    candidate_ids = {task_id for system, task_id in indexed if system == candidate}
    baseline_ids = {task_id for system, task_id in indexed if system == baseline}
    if not candidate_ids or candidate_ids != baseline_ids:
        raise ValueError("candidate and baseline must contain identical non-empty task sets")
    return [
        (indexed[(candidate, task_id)], indexed[(baseline, task_id)])
        for task_id in sorted(candidate_ids)
    ]


def paired_cluster_bootstrap(
    rows: Iterable[Mapping[str, Any]],
    *,
    candidate: str = "static-colmo",
    baseline: str = "cloud-only",
    samples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate paired 95% CIs by resampling source-document clusters.

    Failures stay in the input with the zero quality and incurred costs recorded
    by the runner.  Positive deltas mean the candidate is larger than baseline;
    therefore lower cost/token/latency deltas are favorable while higher F1 is
    favorable.
    """
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    pairs = _paired_rows(rows, candidate=candidate, baseline=baseline)
    costs_complete = all(
        int(row.get("incomplete_cost_events", 0)) == 0
        for pair in pairs
        for row in pair
    )
    clusters: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    for candidate_row, baseline_row in pairs:
        candidate_document = str(candidate_row.get("document_id") or candidate_row["task_id"])
        baseline_document = str(baseline_row.get("document_id") or baseline_row["task_id"])
        if candidate_document != baseline_document:
            raise ValueError("paired rows disagree on document_id")
        clusters[candidate_document].append((candidate_row, baseline_row))
    cluster_ids = sorted(clusters)
    rng = random.Random(seed)
    metric_fields = {
        "f1_delta": "f1",
        "cloud_token_delta": "cloud_tokens",
        "latency_delta_ms": "latency_ms",
    }
    if costs_complete:
        metric_fields["cost_delta_usd"] = "total_cost_usd"

    def values_for(
        selected: Sequence[str], field: str
    ) -> tuple[list[float], list[float]]:
        candidate_values: list[float] = []
        baseline_values: list[float] = []
        for cluster_id in selected:
            for candidate_row, baseline_row in clusters[cluster_id]:
                if field == "cloud_tokens":
                    candidate_value = float(candidate_row["cloud_input_tokens"]) + float(
                        candidate_row["cloud_output_tokens"]
                    )
                    baseline_value = float(baseline_row["cloud_input_tokens"]) + float(
                        baseline_row["cloud_output_tokens"]
                    )
                else:
                    candidate_value = float(candidate_row[field])
                    baseline_value = float(baseline_row[field])
                candidate_values.append(candidate_value)
                baseline_values.append(baseline_value)
        return candidate_values, baseline_values

    estimates: dict[str, dict[str, float | None]] = {}
    bootstrap_values: dict[str, list[float]] = {name: [] for name in metric_fields}
    bootstrap_values["quality_retention"] = []
    for _ in range(samples):
        selected = [rng.choice(cluster_ids) for _ in cluster_ids]
        for name, field in metric_fields.items():
            candidate_values, baseline_values = values_for(selected, field)
            bootstrap_values[name].append(mean(candidate_values) - mean(baseline_values))
        candidate_f1, baseline_f1 = values_for(selected, "f1")
        baseline_mean = mean(baseline_f1)
        if baseline_mean > 0.0:
            bootstrap_values["quality_retention"].append(mean(candidate_f1) / baseline_mean)

    observed_ids = cluster_ids
    for name, field in metric_fields.items():
        candidate_values, baseline_values = values_for(observed_ids, field)
        values = bootstrap_values[name]
        estimates[name] = {
            "estimate": mean(candidate_values) - mean(baseline_values),
            "ci95_low": _percentile(values, 0.025),
            "ci95_high": _percentile(values, 0.975),
        }
    candidate_f1, baseline_f1 = values_for(observed_ids, "f1")
    observed_baseline_f1 = mean(baseline_f1)
    retention_values = bootstrap_values["quality_retention"]
    estimates["quality_retention"] = {
        "estimate": mean(candidate_f1) / observed_baseline_f1
        if observed_baseline_f1 > 0.0
        else None,
        "ci95_low": _percentile(retention_values, 0.025) if retention_values else None,
        "ci95_high": _percentile(retention_values, 0.975) if retention_values else None,
    }
    if not costs_complete:
        estimates["cost_delta_usd"] = {
            "estimate": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    return {
        "method": "paired document-cluster percentile bootstrap",
        "candidate": candidate,
        "baseline": baseline,
        "tasks": len(pairs),
        "clusters": len(cluster_ids),
        "samples": samples,
        "seed": seed,
        "cost_estimate_complete": costs_complete,
        "estimates": estimates,
    }


def cost_sensitivity(
    rows: Iterable[Mapping[str, Any]],
    *,
    rates_usd_per_gpu_hour: Sequence[float] = (0.0, 0.25, 0.75, 1.5, 3.0),
    baseline: str = "cloud-only",
    candidate: str = "static-colmo",
) -> dict[str, Any]:
    """Reprice measured local runtime and report the candidate break-even rate."""
    collected = list(rows)
    if any(rate < 0.0 for rate in rates_usd_per_gpu_hour):
        raise ValueError("GPU-hour rates cannot be negative")
    systems = sorted({str(row["system"]) for row in collected})
    if baseline not in systems or candidate not in systems:
        raise ValueError("cost sensitivity requires candidate and baseline rows")
    components: dict[str, dict[str, float]] = {}
    for system in systems:
        selected = [row for row in collected if str(row["system"]) == system]
        components[system] = {
            "cloud_cost_usd": sum(float(row.get("cloud_cost_usd", 0.0)) for row in selected),
            "local_runtime_hours": sum(
                float(row.get("local_latency_ms", 0.0)) for row in selected
            )
            / 3_600_000.0,
        }
    costs_complete = all(
        int(row.get("incomplete_cost_events", 0)) == 0
        for row in collected
        if str(row["system"]) in {baseline, candidate}
    )
    if not costs_complete:
        return {
            "method": "measured runtime repriced at fixed GPU-hour scenarios",
            "baseline": baseline,
            "candidate": candidate,
            "components": components,
            "cost_estimate_complete": False,
            "scenarios": [],
            "candidate_break_even_gpu_hour_usd": None,
            "break_even_feasible_at_nonnegative_rate": False,
        }
    scenarios: list[dict[str, Any]] = []
    for rate in rates_usd_per_gpu_hour:
        totals = {
            system: item["cloud_cost_usd"] + item["local_runtime_hours"] * rate
            for system, item in components.items()
        }
        baseline_cost = totals[baseline]
        candidate_cost = totals[candidate]
        scenarios.append(
            {
                "gpu_hour_rate_usd": rate,
                "system_total_cost_usd": totals,
                "candidate_cost_reduction": (
                    (baseline_cost - candidate_cost) / baseline_cost
                    if baseline_cost > 0.0
                    else None
                ),
            }
        )
    candidate_runtime = components[candidate]["local_runtime_hours"]
    break_even = (
        (
            components[baseline]["cloud_cost_usd"]
            - components[candidate]["cloud_cost_usd"]
        )
        / candidate_runtime
        if candidate_runtime > 0.0
        else None
    )
    return {
        "method": "measured runtime repriced at fixed GPU-hour scenarios",
        "baseline": baseline,
        "candidate": candidate,
        "components": components,
        "cost_estimate_complete": True,
        "scenarios": scenarios,
        "candidate_break_even_gpu_hour_usd": break_even,
        "break_even_feasible_at_nonnegative_rate": break_even is not None and break_even >= 0.0,
    }
