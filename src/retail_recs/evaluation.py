"""Метрики качества рекомендательной системы."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

PURCHASE_ACTION = "transaction"


@dataclass
class MetricsResult:
    """Результаты оценки модели."""

    precision_at_k: float
    recall_at_k: float
    coverage: float
    lift: float
    p_value: float | None = None


def calculate_precision_at_k(
    recommended: list[list[int]],
    relevant: list[list[int]],
    k: int = 10,
) -> float:
    """
    Precision@K: доля релевантных товаров в топ-K рекомендациях.

    Аргументы:
        recommended: список списков рекомендованных товаров для каждого пользователя
        relevant: список списков релевантных товаров (покупки в тесте)
        k: порог отсечения

    Возвращает:
        Среднее значение Precision@K по всем пользователям.
    """
    if not recommended or not relevant:
        return 0.0

    precisions = []
    for rec, rel in zip(recommended, relevant, strict=True):
        rec_k = rec[:k]
        if not rec_k:
            continue
        hits = len(set(rec_k) & set(rel))
        precisions.append(hits / len(rec_k))

    return float(np.mean(precisions)) if precisions else 0.0


def calculate_recall_at_k(
    recommended: list[list[int]],
    relevant: list[list[int]],
    k: int = 10,
) -> float:
    """
    Recall@K: доля релевантных товаров, попавших в топ-K.

    Возвращает:
        Среднее значение Recall@K по всем пользователям.
    """
    if not recommended or not relevant:
        return 0.0

    recalls = []
    for rec, rel in zip(recommended, relevant, strict=True):
        rec_k = rec[:k]
        if not rel:
            continue
        hits = len(set(rec_k) & set(rel))
        recalls.append(hits / len(rel))

    return float(np.mean(recalls)) if recalls else 0.0


def calculate_coverage(
    recommended: list[list[int]],
    total_items: int,
) -> float:
    """
    Coverage: доля каталога, которую модель способна рекомендовать.

    Аргументы:
        recommended: список списков рекомендованных товаров
        total_items: общее число товаров в каталоге

    Возвращает:
        Долю уникальных рекомендованных товаров от общего каталога.
    """
    if total_items == 0:
        return 0.0

    all_recommended = set()
    for rec in recommended:
        all_recommended.update(rec)

    return len(all_recommended) / total_items


def calculate_lift(
    model_precision: float,
    baseline_precision: float,
) -> float:
    """
    Lift: во сколько раз модель лучше baseline.

    Аргументы:
        model_precision: Precision@K модели
        baseline_precision: Precision@K baseline

    Возвращает:
        Относительное улучшение (model / baseline - 1).
    """
    if baseline_precision == 0.0:
        return 0.0

    return (model_precision / baseline_precision) - 1.0


def welch_t_test(
    model_scores: list[float],
    baseline_scores: list[float],
) -> float:
    """
    Welch's t-test для проверки статистической значимости разницы.

    Аргументы:
        model_scores: Precision@K для каждого пользователя (модель)
        baseline_scores: Precision@K для каждого пользователя (baseline)

    Возвращает:
        p-value. Если p < 0.05, разница значима.
    """
    if len(model_scores) < 2 or len(baseline_scores) < 2:
        return 1.0

    t_stat, p_value = stats.ttest_ind(
        model_scores,
        baseline_scores,
        equal_var=False,
    )
    return float(p_value)


class SolutionEvaluator:
    """Оценка качества рекомендательной системы."""

    def __init__(self, k: int = 10) -> None:
        self.k = k

    def evaluate(
        self,
        model_recommended: list[list[int]],
        baseline_recommended: list[list[int]],
        relevant: list[list[int]],
        total_items: int,
    ) -> MetricsResult:
        """
        Рассчитать все метрики и проверить значимость.

        Аргументы:
            model_recommended: рекомендации модели
            baseline_recommended: рекомендации baseline
            relevant: релевантные товары (покупки в тесте)
            total_items: размер каталога

        Возвращает:
            MetricsResult со всеми метриками.
        """
        precision_model = calculate_precision_at_k(model_recommended, relevant, self.k)
        precision_baseline = calculate_precision_at_k(baseline_recommended, relevant, self.k)
        recall_model = calculate_recall_at_k(model_recommended, relevant, self.k)
        coverage = calculate_coverage(model_recommended, total_items)
        lift = calculate_lift(precision_model, precision_baseline)

        # Welch's t-test: считаем Precision@K для каждого пользователя отдельно
        model_scores = []
        baseline_scores = []
        for rec_m, rec_b, rel in zip(
            model_recommended, baseline_recommended, relevant, strict=True
        ):
            rec_m_k = rec_m[: self.k]
            rec_b_k = rec_b[: self.k]
            if not rel:
                continue
            score_m = len(set(rec_m_k) & set(rel)) / len(rec_m_k) if rec_m_k else 0.0
            score_b = len(set(rec_b_k) & set(rel)) / len(rec_b_k) if rec_b_k else 0.0
            model_scores.append(score_m)
            baseline_scores.append(score_b)

        p_value = welch_t_test(model_scores, baseline_scores) if len(model_scores) >= 2 else None

        logger.info(
            "Precision@%d: model=%.4f, baseline=%.4f, lift=%.2f, p=%.4f",
            self.k,
            precision_model,
            precision_baseline,
            lift,
            p_value or 1.0,
        )

        return MetricsResult(
            precision_at_k=precision_model,
            recall_at_k=recall_model,
            coverage=coverage,
            lift=lift,
            p_value=p_value,
        )
