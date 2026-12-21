import pandas as pd
import pytest

from retail_recs.modeling import ItemItemCF, RecommendationBaseline


@pytest.fixture
def train_data():
    """Фикстура: обучающая выборка для тестирования моделей."""
    data = {
        "user_id": [1, 1, 2, 2, 3, 3, 4, 4],
        "product_id": [101, 102, 101, 103, 102, 104, 103, 104],
        "timestamp": pd.date_range("2024-01-01", periods=8),
        "action_type": ["view", "purchase", "view", "cart", "purchase", "view", "purchase", "view"],
        "amount": [0, 1500, 0, 0, 2000, 0, 1800, 0],
        "category": [
            "electronics",
            "electronics",
            "electronics",
            "clothing",
            "clothing",
            "electronics",
            "clothing",
            "electronics",
        ],
    }
    return pd.DataFrame(data)


def test_baseline_fit(train_data):
    """Тест: Baseline-модель корректно ранжирует товары по популярности."""
    model = RecommendationBaseline()
    model.fit_popularity_model(train_data)

    assert len(model.top_items) > 0, "Список топ-товаров пуст"
    # Товар 102 имеет 2 покупки в фикстуре, поэтому он должен быть в топе
    assert 102 in model.top_items[:3], "Товар 102 должен быть в топ-3"


def test_item_cf_build_matrix(train_data):
    """Тест: Item-Item CF строит матрицу взаимодействий."""
    model = ItemItemCF()
    model.build_matrix(train_data)

    assert model.user_item_matrix is not None, "Матрица не построена"
    assert model.item_similarity is not None, "Матрица сходства не рассчитана"
    assert model.item_similarity.shape[0] == 4, "Должно быть 4 уникальных товара"


def test_item_cf_recommend(train_data):
    """Тест: Item-Item CF генерирует рекомендации для существующего пользователя."""
    model = ItemItemCF()
    model.build_matrix(train_data)

    recommendations = model.recommend(user_id=1, train_df=train_data, k=2)

    assert len(recommendations) <= 2, "Не должно быть больше k рекомендаций"
    assert (
        101 not in recommendations
    ), "Не должен рекомендовать товар, с которым уже взаимодействовал"
