"""Подготовка данных Retail Rocket (этап 3 CRISP-DM)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
REQUIRED_COLUMNS = ("user_id", "item_id", "action", "timestamp")
EVENT_WEIGHTS: dict[str, float] = {"view": 1.0, "addtocart": 2.0, "transaction": 5.0}
UNKNOWN_CATEGORY = 0


class DataPreparator:
    """Читает подготовленный Parquet и приводит его к схеме модели."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.events: pd.DataFrame | None = None
        self.items: pd.DataFrame | None = None
        self.tree: pd.DataFrame | None = None

    def load_data(self) -> pd.DataFrame:
        events_path = self.data_dir / "events.parquet"
        if not events_path.exists():
            raise FileNotFoundError(f"Нет {events_path}. Скачайте из Kaggle Output.")
        self.events = pd.read_parquet(events_path)
        missing = set(REQUIRED_COLUMNS) - set(self.events.columns)
        if missing:
            raise ValueError(f"В events.parquet нет колонок: {sorted(missing)}")
        items_path = self.data_dir / "items.parquet"
        if items_path.exists():
            self.items = pd.read_parquet(items_path).drop_duplicates("item_id")
        tree_path = self.data_dir / "category_tree.parquet"
        if tree_path.exists():
            self.tree = pd.read_parquet(tree_path)
        logger.info("Загружено событий: %d", len(self.events))
        return self.events

    def handle_missing_values(self) -> pd.DataFrame:
        if self.events is None:
            raise RuntimeError("Сначала вызовите load_data()")
        df = self.events
        extra = sorted(set(df.columns) - set(REQUIRED_COLUMNS))
        if extra:
            df = df.drop(columns=extra)
            logger.info("Удалены служебные колонки: %s", extra)
        before = len(df)
        df = df.dropna(subset=["user_id", "item_id"])
        logger.info("Удалено строк без ID: %d", before - len(df))
        if self.items is not None:
            df = df.merge(self.items[["item_id", "category_id"]], on="item_id", how="left")
            n_missing = int(df["category_id"].isna().sum())
            df["category_id"] = df["category_id"].fillna(UNKNOWN_CATEGORY).astype("int32")
            logger.info("Событий без категории: %d", n_missing)
        self.events = df
        return df

    def format_data_types(self) -> pd.DataFrame:
        if self.events is None:
            raise RuntimeError("Сначала вызовите load_data()")
        df = self.events.copy()
        df["user_id"] = df["user_id"].astype("int32")
        df["item_id"] = df["item_id"].astype("int32")
        df["action"] = df["action"].astype("category")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["weight"] = df["action"].map(EVENT_WEIGHTS).astype("float32")
        if df["weight"].isna().any():
            raise ValueError("Обнаружены неизвестные типы событий")
        logger.info("Готово: %d строк, %d колонок", len(df), df.shape[1])
        return df
