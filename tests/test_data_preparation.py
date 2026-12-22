"""Тесты подготовки данных Retail Rocket."""

from __future__ import annotations

import pandas as pd
import pytest

from retail_recs.data_preparation import DataPreparator


@pytest.fixture
def sample_parquet(tmp_path):
    """Создаёт минимальный Parquet с четырьмя колонками схемы."""
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3],
            "item_id": [10, 20, 10, 30, 20],
            "action": ["view", "transaction", "view", "addtocart", "view"],
            "timestamp": pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-01", "2025-01-03", "2025-01-01"]
            ),
            "transactionid": [None, 99, None, None, None],
        }
    )
    path = tmp_path / "events.parquet"
    df.to_parquet(path, index=False)
    return tmp_path


@pytest.fixture
def items_parquet(tmp_path):
    """Справочник товаров с одной категорией на товар."""
    df = pd.DataFrame({"item_id": [10, 20, 30], "category_id": [1, 2, 3]})
    path = tmp_path / "items.parquet"
    df.to_parquet(path, index=False)
    return tmp_path


def test_load_data_reads_parquet(sample_parquet):
    prep = DataPreparator(sample_parquet)
    df = prep.load_data()
    assert len(df) == 5
    assert set(df.columns) >= {"user_id", "item_id", "action", "timestamp"}


def test_load_data_raises_on_missing(tmp_path):
    prep = DataPreparator(tmp_path)
    with pytest.raises(FileNotFoundError):
        prep.load_data()


def test_load_data_validates_schema(tmp_path):
    bad = pd.DataFrame({"foo": [1, 2], "bar": [3, 4]})
    bad.to_parquet(tmp_path / "events.parquet", index=False)
    prep = DataPreparator(tmp_path)
    with pytest.raises(ValueError, match="нет колонок"):
        prep.load_data()


def test_handle_missing_drops_extra_columns(sample_parquet):
    prep = DataPreparator(sample_parquet)
    prep.load_data()
    df = prep.handle_missing_values()
    assert "transactionid" not in df.columns


def test_handle_missing_joins_category(sample_parquet, items_parquet):
    prep = DataPreparator(sample_parquet)
    prep.items = pd.read_parquet(items_parquet / "items.parquet")
    prep.load_data()
    df = prep.handle_missing_values()
    assert "category_id" in df.columns
    assert df["category_id"].dtype == "int32"


def test_handle_missing_fills_unknown_category(sample_parquet):
    """Товар без записи в справочнике получает категорию 0."""
    prep = DataPreparator(sample_parquet)
    prep.items = pd.DataFrame({"item_id": [999], "category_id": [7]})
    prep.load_data()
    df = prep.handle_missing_values()
    unknown = df[df["item_id"] == 30]["category_id"].iloc[0]
    assert unknown == 0


def test_format_data_types_adds_weight(sample_parquet):
    prep = DataPreparator(sample_parquet)
    prep.load_data()
    prep.handle_missing_values()
    df = prep.format_data_types()
    assert "weight" in df.columns
    assert df["weight"].dtype == "float32"
    assert df.loc[df["action"] == "transaction", "weight"].iloc[0] == 5.0
    assert df.loc[df["action"] == "view", "weight"].iloc[0] == 1.0


def test_format_data_types_rejects_unknown_action(sample_parquet):
    prep = DataPreparator(sample_parquet)
    prep.load_data()
    prep.handle_missing_values()
    prep.events.loc[0, "action"] = "click"
    with pytest.raises(ValueError, match="неизвестные типы"):
        prep.format_data_types()


def test_format_data_types_without_load_raises():
    prep = DataPreparator()
    with pytest.raises(RuntimeError):
        prep.format_data_types()
