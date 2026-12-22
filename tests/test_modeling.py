"""Тесты моделей рекомендаций."""

from __future__ import annotations

import pandas as pd
import pytest

from retail_recs.modeling import (
    ItemItemCF,
    RecommendationBaseline,
    UserUserCF,
    build_interaction_data,
)


@pytest.fixture
def sample_df():
    """Минимальный датасет: 3 пользователя, 4 товара, 2 действия."""
    return pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3, 3],
            "item_id": [10, 20, 10, 30, 20, 30],
            "action": ["view", "transaction", "transaction", "view", "transaction", "view"],
            "timestamp": pd.to_datetime(["2025-01-01"] * 6),
            "weight": [1.0, 5.0, 5.0, 1.0, 5.0, 1.0],
        }
    )


def test_build_interaction_data_shape(sample_df):
    data = build_interaction_data(sample_df)
    assert data.matrix.shape == (3, 3)
    assert data.matrix.nnz == 6
    assert len(data.user_ids) == 3
    assert len(data.item_ids) == 3


def test_build_interaction_data_sums_duplicates():
    df = pd.DataFrame(
        {
            "user_id": [1, 1],
            "item_id": [10, 10],
            "action": ["view", "view"],
            "timestamp": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "weight": [1.0, 1.0],
        }
    )
    data = build_interaction_data(df)
    assert data.matrix[0, 0] == 2.0


def test_baseline_fit_ranks_by_purchases(sample_df):
    baseline = RecommendationBaseline().fit(sample_df)
    top = baseline.recommend(user_id=0, k=2)
    assert 20 in top
    assert 10 in top


def test_baseline_exclude_seen(sample_df):
    baseline = RecommendationBaseline().fit(sample_df)
    top = baseline.recommend(user_id=0, k=2, exclude={10})
    assert 10 not in top


def test_baseline_raises_before_fit():
    baseline = RecommendationBaseline()
    with pytest.raises(RuntimeError):
        baseline.recommend(user_id=0)


def test_item_cf_fit_and_recommend(sample_df):
    model = ItemItemCF(neighbors=2).fit(sample_df)
    items = model.recommend(user_id=1, k=2)
    assert len(items) <= 2
    assert 10 not in items


def test_item_cf_unknown_user_returns_empty(sample_df):
    model = ItemItemCF().fit(sample_df)
    assert model.recommend(user_id=999, k=5) == []


def test_item_cf_raises_before_fit():
    model = ItemItemCF()
    with pytest.raises(RuntimeError):
        model.recommend(user_id=1)


def test_user_cf_fit_and_recommend(sample_df):
    model = UserUserCF(neighbors=2).fit(sample_df)
    items = model.recommend(user_id=1, k=2)
    assert len(items) <= 2


def test_user_cf_excludes_seen(sample_df):
    model = UserUserCF(neighbors=2).fit(sample_df)
    items = model.recommend(user_id=1, k=5)
    assert 10 not in items
    assert 20 not in items
