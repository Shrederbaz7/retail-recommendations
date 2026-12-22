"""Временное разбиение выборки без утечки данных."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MIN_TRAIN_EVENTS = 1


def temporal_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Делит историю каждого пользователя по времени.

    Последние test_size событий пользователя уходят в тест.
    Глобальный сплит по одной дате дал бы утечку: у активных пользователей
    в обучение попали бы будущие события, а новые пользователи исчезли бы.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size должен быть в интервале (0, 1)")

    ordered = df.sort_values(["user_id", "timestamp"], kind="mergesort")
    sizes = ordered.groupby("user_id", sort=False)["item_id"].transform("size")
    ranks = ordered.groupby("user_id", sort=False).cumcount()

    # np.floor, а не метод .floor(): у числового Series метода floor нет,
    # он есть только у datetime-объектов и округляет время до частоты.
    cut = np.floor(sizes * (1.0 - test_size)).clip(lower=MIN_TRAIN_EVENTS)
    is_train = ranks < cut

    train_df = ordered[is_train].reset_index(drop=True)
    test_df = ordered[~is_train].reset_index(drop=True)

    if len(train_df) + len(test_df) != len(df):
        raise RuntimeError("Сплит потерял строки: сумма частей не равна объёму")

    logger.info(
        "Сплит: train %d, test %d, пользователей в тесте %d",
        len(train_df),
        len(test_df),
        test_df["user_id"].nunique(),
    )
    return train_df, test_df
