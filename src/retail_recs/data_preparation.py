"""Модуль подготовки данных: очистка, генерация признаков, форматирование (этап CRISP-DM)."""

import logging
from datetime import datetime

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreparator:
    """Класс для подготовки данных: очистка, генерация признаков, интеграция и форматирование."""

    def __init__(self, data_path: str | None = None):
        self.data_path = data_path
        self.df: pd.DataFrame = None
        self.user_features: pd.DataFrame = None
        self.product_features: pd.DataFrame = None

    def load_data(self) -> pd.DataFrame:
        """Загрузка данных из файла или генерация синтетических данных."""
        if self.data_path:
            self.df = pd.read_csv(self.data_path)
        else:
            np.random.seed(42)
            n_samples = 10000
            user_ids = np.random.randint(1, 1001, n_samples)
            product_ids = np.random.randint(1, 501, n_samples)
            timestamps = [
                datetime.now() - pd.Timedelta(days=np.random.randint(0, 90))
                for _ in range(n_samples)
            ]
            action_types = np.random.choice(
                ["view", "cart", "purchase"], n_samples, p=[0.6, 0.25, 0.15]
            )
            amounts = np.where(
                action_types == "purchase",
                np.random.uniform(500, 15000, n_samples),
                0,
            )
            categories = np.random.choice(
                ["electronics", "clothing", "home", "sports", "books"], n_samples
            )
            self.df = pd.DataFrame(
                {
                    "user_id": user_ids,
                    "product_id": product_ids,
                    "timestamp": timestamps,
                    "action_type": action_types,
                    "amount": amounts,
                    "category": categories,
                }
            )
            self.df.loc[self.df.sample(frac=0.02).index, "amount"] = np.nan
            self.df.loc[self.df.sample(frac=0.01).index, "category"] = np.nan
        return self.df

    def handle_missing_values(self) -> pd.DataFrame:
        """Обработка пропущенных значений: медиана для amount, мода для category."""
        purchase_mask = self.df["action_type"] == "purchase"
        median_amount = self.df.loc[purchase_mask, "amount"].median()
        self.df.loc[purchase_mask & self.df["amount"].isna(), "amount"] = median_amount

        # Прямое присваивание вместо inplace=True для совместимости с pandas 3.0
        self.df["amount"] = self.df["amount"].fillna(0.0)
        mode_category = self.df["category"].mode()[0]
        self.df["category"] = self.df["category"].fillna(mode_category)
        return self.df

    def handle_outliers(self) -> pd.DataFrame:
        """Обработка выбросов: Winsorization для amount только для покупок."""
        purchase_mask = self.df["action_type"] == "purchase"
        purchases = self.df.loc[purchase_mask, "amount"]

        # Ручное исправление N806: переменные в нижнем регистре (snake_case)
        q1 = purchases.quantile(0.25)
        q3 = purchases.quantile(0.75)
        iqr = q3 - q1
        upper_bound = q3 + 1.5 * iqr

        self.df.loc[purchase_mask & (self.df["amount"] > upper_bound), "amount"] = upper_bound
        return self.df

    def generate_user_features(self) -> pd.DataFrame:
        """Генерация агрегированных признаков для пользователей."""
        user_features = (
            self.df.groupby("user_id")
            .agg(
                {
                    "product_id": "count",
                    "amount": ["sum", "mean"],
                    "action_type": lambda x: (x == "purchase").sum(),
                    "category": lambda x: x.mode()[0] if len(x.mode()) > 0 else "unknown",
                }
            )
            .reset_index()
        )
        user_features.columns = [
            "user_id",
            "total_actions",
            "total_spent",
            "avg_spent",
            "purchase_count",
            "favorite_category",
        ]
        user_features["purchase_rate"] = (
            user_features["purchase_count"] / user_features["total_actions"]
        )
        self.user_features = user_features
        return user_features

    def generate_product_features(self) -> pd.DataFrame:
        """Генерация агрегированных признаков для товаров."""
        product_features = (
            self.df.groupby("product_id")
            .agg(
                {
                    "user_id": "count",
                    "amount": ["sum", "mean"],
                    "action_type": lambda x: (x == "purchase").sum(),
                    "category": lambda x: x.mode()[0] if len(x.mode()) > 0 else "unknown",
                }
            )
            .reset_index()
        )
        product_features.columns = [
            "product_id",
            "total_views",
            "total_revenue",
            "avg_price",
            "purchase_count",
            "category",
        ]
        product_features["conversion_rate"] = (
            product_features["purchase_count"] / product_features["total_views"]
        )
        self.product_features = product_features
        return product_features

    def format_data_types(self) -> pd.DataFrame:
        """Форматирование типов данных для оптимизации памяти."""
        self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])
        self.df["user_id"] = self.df["user_id"].astype("int32")
        self.df["product_id"] = self.df["product_id"].astype("int32")
        self.df["amount"] = self.df["amount"].astype("float32")
        self.df["category"] = self.df["category"].astype("category")
        self.df["action_type"] = self.df["action_type"].astype("category")
        return self.df

    def save_data(self, output_dir: str = "data") -> None:
        """Сохранение данных в Parquet или CSV (fallback)."""
        import os

        os.makedirs(output_dir, exist_ok=True)
        try:
            self.df.to_parquet(f"{output_dir}/transactions.parquet", index=False)
            self.user_features.to_parquet(f"{output_dir}/user_features.parquet", index=False)
            self.product_features.to_parquet(f"{output_dir}/product_features.parquet", index=False)
            logger.info(f"Данные сохранены в Parquet: {output_dir}/")
        except ImportError:
            logger.warning("Библиотеки pyarrow/fastparquet отсутствуют. Сохранение в CSV.")
            self.df.to_csv(f"{output_dir}/transactions.csv", index=False)
            self.user_features.to_csv(f"{output_dir}/user_features.csv", index=False)
            self.product_features.to_csv(f"{output_dir}/product_features.csv", index=False)
            logger.info(f"Данные сохранены в CSV: {output_dir}/")
