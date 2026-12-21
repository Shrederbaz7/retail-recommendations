"""Модуль моделирования: Baseline и Item-Item CF (этап CRISP-DM)."""

import logging
from typing import cast

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendationBaseline:
    """Базовая модель рекомендаций по популярности товаров."""

    def __init__(self) -> None:
        self.top_items: list[int] = []

    def fit_popularity_model(self, train_df: pd.DataFrame) -> None:
        """Ранжирование товаров по количеству покупок в обучающей выборке."""
        purchase_df = train_df[train_df["action_type"] == "purchase"]
        item_counts = purchase_df["product_id"].value_counts().reset_index()
        item_counts.columns = ["product_id", "popularity_score"]
        self.top_items = cast(list[int], item_counts["product_id"].tolist())


class ItemItemCF:
    """Предметно-предметная коллаборативная фильтрация."""

    def __init__(self) -> None:
        self.item_similarity: np.ndarray | None = None
        self.user_item_matrix: pd.DataFrame | None = None
        self.item_mapping: dict[int, int] = {}
        self.reverse_item_mapping: dict[int, int] = {}

    def build_matrix(self, df: pd.DataFrame) -> None:
        """Построение взвешенной матрицы взаимодействий и расчет косинусного сходства."""
        weights = {"view": 1, "cart": 2, "purchase": 5}
        df = df.copy()
        df["weight"] = df["action_type"].map(weights).fillna(1)
        pivot = df.groupby(["user_id", "product_id"])["weight"].sum().reset_index()
        self.user_item_matrix = pivot.pivot(
            index="user_id", columns="product_id", values="weight"
        ).fillna(0)
        self.item_mapping = {i: int(col) for i, col in enumerate(self.user_item_matrix.columns)}
        self.reverse_item_mapping = {int(col): i for i, col in self.item_mapping.items()}
        sparse_matrix = csr_matrix(self.user_item_matrix.values)
        self.item_similarity = cosine_similarity(sparse_matrix.T)

    def recommend(self, user_id: int, train_df: pd.DataFrame, k: int = 10) -> list[int]:
        """Генерация топ-K рекомендаций для конкретного пользователя."""
        if self.user_item_matrix is None or user_id not in self.user_item_matrix.index:
            return self._get_popular_items(train_df, k)

        user_vector = self.user_item_matrix.loc[user_id].values
        user_items = set(self.user_item_matrix.columns[user_vector > 0])

        # Явное приведение типа для устранения ошибки mypy об отсутствии stubs у sklearn/scipy
        similarity_matrix = cast(np.ndarray, self.item_similarity)
        scores = user_vector @ similarity_matrix
        recommended_indices = np.argsort(scores)[::-1]

        recommendations: list[int] = []
        for idx in recommended_indices:
            item_id = self.item_mapping[int(idx)]
            if item_id not in user_items:
                recommendations.append(item_id)
                if len(recommendations) >= k:
                    break

        return recommendations if recommendations else self._get_popular_items(train_df, k)

    def _get_popular_items(self, df: pd.DataFrame, k: int) -> list[int]:
        """Fallback: топ-K популярных товаров."""
        return cast(
            list[int],
            df[df["action_type"] == "purchase"]["product_id"].value_counts().index[:k].tolist(),
        )
