"""Evaluation metrics for quality, cost, and privacy."""

from __future__ import annotations

import re
import string
from collections import Counter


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
    if system_cloud_tokens == 0:
        return float("inf")
    return baseline_cloud_tokens / system_cloud_tokens
