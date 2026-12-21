from retail_recs.evaluation import SolutionEvaluator


def test_calculate_lift():
    """Тест: расчет относительного прироста (Lift) корректен."""
    evaluator = SolutionEvaluator(
        baseline_metrics={"precision_at_10": 0.0022},
        cf_metrics={"precision_at_10": 0.0035},
        n_users=100,
    )

    lift = evaluator.calculate_lift()

    expected_lift = ((0.0035 - 0.0022) / 0.0022) * 100
    assert (
        abs(lift - expected_lift) < 0.01
    ), f"Lift должен быть ~{expected_lift:.2f}%, получено {lift:.2f}%"


def test_statistical_significance():
    """Тест: статистический тест возвращает корректную структуру."""
    evaluator = SolutionEvaluator(
        baseline_metrics={"precision_at_10": 0.0022},
        cf_metrics={"precision_at_10": 0.0035},
        n_users=100,
    )

    result = evaluator.statistical_significance_test()

    assert "t_statistic" in result
    assert "p_value" in result
    assert "is_significant" in result
    assert isinstance(result["p_value"], float)
