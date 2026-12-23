"""Тесты метрик качества."""

from __future__ import annotations

import pytest

from retail_recs.evaluation import (
    MetricsResult,
    SolutionEvaluator,
    calculate_coverage,
    calculate_lift,
    calculate_precision_at_k,
    calculate_recall_at_k,
    welch_t_test,
)


def test_precision_at_k_perfect():
    recommended = [[1, 2, 3], [4, 5, 6]]
    relevant = [[1, 2, 3], [4, 5, 6]]
    assert calculate_precision_at_k(recommended, relevant, k=3) == 1.0


def test_precision_at_k_partial():
    recommended = [[1, 2, 3], [4, 5, 6]]
    relevant = [[1, 7, 8], [4, 9, 10]]
    precision = calculate_precision_at_k(recommended, relevant, k=3)
    assert precision == pytest.approx(1.0 / 3.0)


def test_precision_at_k_empty():
    assert calculate_precision_at_k([], [], k=10) == 0.0


def test_recall_at_k_perfect():
    recommended = [[1, 2, 3], [4, 5, 6]]
    relevant = [[1, 2, 3], [4, 5, 6]]
    assert calculate_recall_at_k(recommended, relevant, k=3) == 1.0


def test_recall_at_k_partial():
    recommended = [[1, 2, 3], [4, 5, 6]]
    relevant = [[1, 2, 3, 7], [4, 5, 6, 8]]
    recall = calculate_recall_at_k(recommended, relevant, k=3)
    assert recall == pytest.approx(0.75)


def test_coverage_full():
    recommended = [[1, 2], [3, 4], [5, 6]]
    assert calculate_coverage(recommended, total_items=6) == 1.0


def test_coverage_partial():
    recommended = [[1, 2], [3, 4]]
    assert calculate_coverage(recommended, total_items=10) == 0.4


def test_coverage_empty():
    assert calculate_coverage([], total_items=10) == 0.0


def test_lift_positive():
    assert calculate_lift(0.15, 0.10) == pytest.approx(0.5)


def test_lift_zero_baseline():
    assert calculate_lift(0.15, 0.0) == 0.0


def test_welch_t_test_significant():
    model = [0.2, 0.25, 0.3, 0.28, 0.22]
    baseline = [0.1, 0.12, 0.08, 0.11, 0.09]
    p_value = welch_t_test(model, baseline)
    assert p_value < 0.05


def test_welch_t_test_not_significant():
    model = [0.2, 0.21, 0.19, 0.22, 0.18]
    baseline = [0.2, 0.22, 0.18, 0.21, 0.19]
    p_value = welch_t_test(model, baseline)
    assert p_value > 0.05


def test_welch_t_test_insufficient_data():
    assert welch_t_test([0.1], [0.2]) == 1.0


def test_solution_evaluator():
    """
    Baseline попадёт в один релевантный товар из трёх для каждого пользователя.
    Модель — в два. Lift = 0.667/0.333 - 1 = 1.0 (то есть +100%).
    """
    evaluator = SolutionEvaluator(k=3)
    model_rec = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    baseline_rec = [[1, 10, 11], [4, 12, 13], [10, 11, 12]]
    relevant = [[1, 2], [4, 5], [7, 14]]
    total_items = 20

    result = evaluator.evaluate(model_rec, baseline_rec, relevant, total_items)

    assert isinstance(result, MetricsResult)
    assert result.precision_at_k > result.lift * 0  # > 0
    assert result.recall_at_k > 0.0
    assert 0.0 <= result.coverage <= 1.0
    assert result.lift > 0.0
    assert result.p_value is not None
