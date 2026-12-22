"""Тесты сервисного слоя с моками модели."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from retail_recs.modeling import ItemItemCF, RecommendationBaseline
from retail_recs.service import ModelState, load_state, popular_items, recommend_items


@pytest.fixture
def fake_state():
    """Состояние с заглушками моделей."""
    model = MagicMock(spec=ItemItemCF)
    model.recommend.return_value = [10, 20, 30, 40, 50]

    baseline = MagicMock(spec=RecommendationBaseline)
    baseline.recommend.return_value = [99, 88, 77, 66, 55]

    return ModelState(model=model, baseline=baseline, source="fake")


def test_recommend_items_basic(fake_state):
    items, fallback = recommend_items(fake_state, user_id=1, limit=3, offset=0)
    assert len(items) == 3
    assert items == [10, 20, 30]
    assert fallback is False


def test_recommend_items_pagination(fake_state):
    page1, _ = recommend_items(fake_state, user_id=1, limit=2, offset=0)
    page2, _ = recommend_items(fake_state, user_id=1, limit=2, offset=2)
    assert page1 != page2
    assert set(page1) & set(page2) == set()


def test_recommend_items_fallback(fake_state):
    """Модель вернула меньше, чем нужно — добиваемся популярным."""
    fake_state.model.recommend.return_value = [10]
    items, fallback = recommend_items(fake_state, user_id=1, limit=3, offset=0)
    assert fallback is True
    assert 10 in items
    assert 99 in items


def test_recommend_items_invalid_limit(fake_state):
    with pytest.raises(ValueError):
        recommend_items(fake_state, user_id=1, limit=0, offset=0)


def test_recommend_items_invalid_offset(fake_state):
    with pytest.raises(ValueError):
        recommend_items(fake_state, user_id=1, limit=5, offset=-1)


def test_popular_items_basic(fake_state):
    items = popular_items(fake_state, limit=3, offset=0)
    assert len(items) == 3
    assert items == [99, 88, 77]


def test_popular_items_pagination(fake_state):
    page1 = popular_items(fake_state, limit=2, offset=0)
    page2 = popular_items(fake_state, limit=2, offset=2)
    assert page1 != page2


@patch("retail_recs.service.train_and_save")
@patch("retail_recs.service.joblib.load")
def test_load_state_trains_when_missing(mock_load, mock_train, tmp_path):
    """Если артефакта нет — вызывается train_and_save."""
    mock_load.return_value = {"model": MagicMock(), "baseline": MagicMock()}
    load_state(artifacts_dir=tmp_path)
    mock_train.assert_called_once()


@patch("retail_recs.service.joblib.load")
def test_load_state_loads_existing(mock_load, tmp_path):
    """Если артефакт есть — train_and_save не вызывается."""
    (tmp_path / "model.joblib").write_bytes(b"fake")
    mock_load.return_value = {"model": MagicMock(), "baseline": MagicMock()}
    state = load_state(artifacts_dir=tmp_path)
    assert state.source == str(tmp_path / "model.joblib")
