"""Тесты временного сплита без утечки данных."""

from __future__ import annotations

import pandas as pd
import pytest

from retail_recs.splitting import temporal_split


@pytest.fixture
def multi_user_df():
    """Два пользователя с разной длиной истории."""
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 2, 2, 2],
            "item_id": [10, 20, 30, 40, 10, 20, 30],
            "action": ["view"] * 7,
            "timestamp": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-04",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                ]
            ),
            "weight": [1.0] * 7,
        }
    )


def test_split_preserves_total_length(multi_user_df):
    train, test = temporal_split(multi_user_df, test_size=0.2)
    assert len(train) + len(test) == len(multi_user_df)


def test_split_no_leakage_per_user(multi_user_df):
    """Для каждого пользователя все train-события раньше test-событий."""
    train, test = temporal_split(multi_user_df, test_size=0.2)
    for uid in multi_user_df["user_id"].unique():
        t_train = train[train["user_id"] == uid]["timestamp"].max()
        t_test = test[test["user_id"] == uid]["timestamp"].min()
        assert t_train <= t_test, f"Утечка у пользователя {uid}"


def test_split_respects_test_size(multi_user_df):
    train, test = temporal_split(multi_user_df, test_size=0.2)
    ratio = len(test) / len(multi_user_df)
    assert 0.15 < ratio < 0.35


def test_split_invalid_test_size(multi_user_df):
    with pytest.raises(ValueError):
        temporal_split(multi_user_df, test_size=0.0)
    with pytest.raises(ValueError):
        temporal_split(multi_user_df, test_size=1.0)


def test_split_single_event_user():
    """Пользователь с 1 событием: всё в train, test пуст для него."""
    df = pd.DataFrame(
        {
            "user_id": [1, 2, 2],
            "item_id": [10, 20, 30],
            "action": ["view", "view", "view"],
            "timestamp": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
            "weight": [1.0, 1.0, 1.0],
        }
    )
    train, test = temporal_split(df, test_size=0.2)
    assert 1 in train["user_id"].values
    assert 1 not in test["user_id"].values


def test_split_deterministic(multi_user_df):
    """Повторный вызов даёт тот же результат."""
    t1, e1 = temporal_split(multi_user_df, 0.2)
    t2, e2 = temporal_split(multi_user_df, 0.2)
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(e1, e2)
