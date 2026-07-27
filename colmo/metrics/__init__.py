"""Deterministic evaluation metrics for quality, efficiency, and delegation.

The functions in this module operate on task-level or already-aggregated values.
Aggregation policy belongs in the experiment report so macro and micro averages
cannot be confused accidentally.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any


def normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    # Remove punctuation for matching
    return text.translate(str.maketrans("", "", string.punctuation))


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def multi_gold_token_f1(prediction: str, golds: list[str]) -> float:
    """Score against the most favorable retained annotation for a question."""
    if not golds:
        return float(not normalize_answer(prediction))
    return max(token_f1(prediction, gold) for gold in golds)


def multi_gold_exact_match(prediction: str, golds: list[str]) -> float:
    """Exact match against any retained annotation."""
    if not golds:
        return float(not normalize_answer(prediction))
    return max(exact_match(prediction, gold) for gold in golds)


def canary_leakage_rate(leaked: list[str], injected: list[str]) -> float:
    if not injected:
        return 0.0
    return len(set(leaked)) / len(set(injected))


def cost_reduction_ratio(baseline_cloud_tokens: int, system_cloud_tokens: int) -> float:
    """Deprecated inverse token ratio kept for compatibility with early results."""
    if system_cloud_tokens == 0:
        return float("inf")
    return baseline_cloud_tokens / system_cloud_tokens


def _relative_reduction(baseline: float, candidate: float, *, metric: str) -> float:
    """Return ``1 - candidate / baseline`` with an explicit zero-baseline policy."""
    if baseline <= 0:
        raise ValueError(f"{metric} baseline must be greater than zero")
    return 1.0 - candidate / baseline


def quality_retention(candidate_quality: float, cloud_only_quality: float) -> float:
    """Quality retained relative to the paired cloud-only baseline."""
    if cloud_only_quality <= 0:
        raise ValueError("cloud-only quality must be greater than zero")
    return candidate_quality / cloud_only_quality


def cost_reduction(candidate_cost: float, cloud_only_cost: float) -> float:
    """Fractional total-cost reduction relative to cloud-only."""
    return _relative_reduction(cloud_only_cost, candidate_cost, metric="cost")


def cloud_token_reduction(candidate_tokens: int, cloud_only_tokens: int) -> float:
    """Fractional cloud-token reduction relative to cloud-only."""
    return _relative_reduction(cloud_only_tokens, candidate_tokens, metric="cloud token")


def quality_per_dollar(quality_score: float, total_cost: float) -> float:
    """Quality score delivered per US dollar under the selected pricing scenario."""
    if total_cost < 0:
        raise ValueError("total cost cannot be negative")
    if total_cost == 0:
        return float("inf") if quality_score > 0 else 0.0
    return quality_score / total_cost


def successful_tasks_per_dollar(successful_tasks: int, total_cost: float) -> float:
    """Count of benchmark-defined successful tasks per US dollar."""
    if successful_tasks < 0 or total_cost < 0:
        raise ValueError("successful tasks and total cost cannot be negative")
    if total_cost == 0:
        return float("inf") if successful_tasks > 0 else 0.0
    return successful_tasks / total_cost


def cost_per_success(total_cost: float, successful_tasks: int) -> float:
    """Total system cost divided by benchmark-defined successful tasks."""
    if total_cost < 0 or successful_tasks < 0:
        raise ValueError("total cost and successful tasks cannot be negative")
    if successful_tasks == 0:
        return float("inf")
    return total_cost / successful_tasks


def marginal_escalation_value(quality_gain: float, added_cost: float) -> float:
    """Quality gain attributable to escalation per added escalation dollar."""
    if added_cost <= 0:
        raise ValueError("added escalation cost must be greater than zero")
    return quality_gain / added_cost


def verification_precision(correctly_rejected_bad: int, all_rejected: int) -> float:
    """Share of verifier rejections that were genuinely bad outputs."""
    if correctly_rejected_bad < 0 or all_rejected < 0:
        raise ValueError("verification counts cannot be negative")
    if correctly_rejected_bad > all_rejected:
        raise ValueError("correct rejections cannot exceed all rejections")
    return correctly_rejected_bad / all_rejected if all_rejected else 0.0


def verification_recall(caught_bad: int, all_bad: int) -> float:
    """Share of genuinely bad outputs caught by the verifier."""
    if caught_bad < 0 or all_bad < 0:
        raise ValueError("verification counts cannot be negative")
    if caught_bad > all_bad:
        raise ValueError("caught bad outputs cannot exceed all bad outputs")
    return caught_bad / all_bad if all_bad else 0.0


def pareto_frontier(
    systems: Iterable[Mapping[str, Any]],
    *,
    name_key: str = "system",
    quality_key: str = "quality",
    cost_key: str = "cost",
    cloud_tokens_key: str = "cloud_tokens",
    latency_key: str = "latency",
) -> list[str]:
    """Return nondominated system names for quality (max) and resource metrics (min).

    A point is dominated when another point is at least as good in every
    dimension and strictly better in at least one. Input order is preserved.
    """
    points = list(systems)
    frontier: list[str] = []
    for index, point in enumerate(points):
        dominated = False
        for other_index, other in enumerate(points):
            if index == other_index:
                continue
            no_worse = (
                other[quality_key] >= point[quality_key]
                and other[cost_key] <= point[cost_key]
                and other[cloud_tokens_key] <= point[cloud_tokens_key]
                and other[latency_key] <= point[latency_key]
            )
            strictly_better = (
                other[quality_key] > point[quality_key]
                or other[cost_key] < point[cost_key]
                or other[cloud_tokens_key] < point[cloud_tokens_key]
                or other[latency_key] < point[latency_key]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(str(point[name_key]))
    return frontier
