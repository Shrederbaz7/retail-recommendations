import numpy as np
import pandas as pd
import pytest

from retail_recs.data_preparation import DataPreparator


@pytest.fixture
def sample_data():
    """Фикстура: создание тестового DataFrame с пропусками."""
    data = {
        "user_id": [1, 1, 2, 2, 3],
        "product_id": [101, 102, 101, 103, 104],
        "timestamp": pd.date_range("2024-01-01", periods=5),
        "action_type": ["view", "purchase", "view", "cart", "purchase"],
        "amount": [0, 1500, 0, 0, np.nan],
        "category": ["electronics", "electronics", "clothing", "clothing", None],
    }
    return pd.DataFrame(data)


def test_handle_missing_values(sample_data):
    """Тест: обработка пропусков заполняет NaN значения."""
    preparator = DataPreparator()
    preparator.df = sample_data.copy()

    result = preparator.handle_missing_values()

    assert result["amount"].isna().sum() == 0, "Пропуски в amount не устранены"
    assert result["category"].isna().sum() == 0, "Пропуски в category не устранены"


def test_generate_user_features(sample_data):
    """Тест: генерация признаков пользователей возвращает корректную структуру."""
    preparator = DataPreparator()
    preparator.df = sample_data.copy()
    preparator.handle_missing_values()

    user_features = preparator.generate_user_features()

    assert "user_id" in user_features.columns
    assert "total_actions" in user_features.columns
    assert len(user_features) == 3, "Должно быть 3 уникальных пользователя"


def test_format_data_types(sample_data):
    """Тест: форматирование типов данных оптимизирует память."""
    preparator = DataPreparator()
    preparator.df = sample_data.copy()

    result = preparator.format_data_types()

    assert result["user_id"].dtype == np.int32
    assert result["category"].dtype.name == "category"
