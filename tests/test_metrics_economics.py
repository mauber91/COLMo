import math

import pytest

from colmo.metrics import (
    cloud_token_reduction,
    cost_per_success,
    cost_reduction,
    marginal_escalation_value,
    pareto_frontier,
    quality_per_dollar,
    quality_retention,
    successful_tasks_per_dollar,
    verification_precision,
    verification_recall,
)


def test_required_efficiency_formulas():
    assert quality_retention(0.9, 1.0) == pytest.approx(0.9)
    assert cost_reduction(3.0, 10.0) == pytest.approx(0.7)
    assert cloud_token_reduction(250, 1000) == pytest.approx(0.75)
    assert quality_per_dollar(0.8, 0.4) == pytest.approx(2.0)
    assert successful_tasks_per_dollar(8, 4.0) == pytest.approx(2.0)
    assert cost_per_success(4.0, 8) == pytest.approx(0.5)
    assert marginal_escalation_value(0.1, 0.02) == pytest.approx(5.0)


def test_zero_denominators_are_explicit():
    with pytest.raises(ValueError):
        cost_reduction(0.0, 0.0)
    with pytest.raises(ValueError):
        cloud_token_reduction(0, 0)
    with pytest.raises(ValueError):
        quality_retention(0.0, 0.0)
    assert math.isinf(quality_per_dollar(1.0, 0.0))
    assert math.isinf(cost_per_success(1.0, 0))


def test_verification_metrics_validate_counts():
    assert verification_precision(3, 4) == pytest.approx(0.75)
    assert verification_recall(3, 5) == pytest.approx(0.6)
    assert verification_precision(0, 0) == 0.0
    with pytest.raises(ValueError):
        verification_recall(2, 1)


def test_pareto_frontier_respects_all_four_dimensions():
    points = [
        {"system": "balanced", "quality": 0.9, "cost": 2.0, "cloud_tokens": 20, "latency": 2},
        {"system": "dominated", "quality": 0.8, "cost": 3.0, "cloud_tokens": 30, "latency": 3},
        {"system": "quality", "quality": 1.0, "cost": 4.0, "cloud_tokens": 40, "latency": 1},
    ]
    assert pareto_frontier(points) == ["balanced", "quality"]
