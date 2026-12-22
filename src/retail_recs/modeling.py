"""Модели рекомендаций на разреженных матрицах (этап CRISP-DM)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)

TOPK_ITEM_NEIGHBORS = 100
TOPK_USER_NEIGHBORS = 50
SIM_BLOCK_ROWS = 512
PURCHASE_ACTION = "transaction"


@dataclass
class InteractionData:
    """Разреженная матрица взаимодействий и словари индексов."""

    matrix: csr_matrix
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_index: dict[int, int]
    item_index: dict[int, int]


def build_interaction_data(df: pd.DataFrame) -> InteractionData:
    """Собирает матрицу пользователь-товар из весов событий."""
    user_ids = np.sort(df["user_id"].unique()).astype(np.int64)
    item_ids = np.sort(df["item_id"].unique()).astype(np.int64)
    user_index = {int(u): i for i, u in enumerate(user_ids)}
    item_index = {int(v): i for i, v in enumerate(item_ids)}

    rows = np.searchsorted(user_ids, df["user_id"].to_numpy())
    cols = np.searchsorted(item_ids, df["item_id"].to_numpy())
    values = df["weight"].to_numpy(dtype=np.float32)

    matrix = coo_matrix(
        (values, (rows, cols)),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float32,
    ).tocsr()
    matrix.sum_duplicates()

    logger.info(
        "Матрица %s, ненулевых %d, плотность %.5f%%",
        matrix.shape,
        matrix.nnz,
        100.0 * matrix.nnz / (matrix.shape[0] * matrix.shape[1]),
    )
    return InteractionData(matrix, user_ids, item_ids, user_index, item_index)


def topk_similarity(
    x: csr_matrix,
    k: int,
    block_rows: int = SIM_BLOCK_ROWS,
) -> csr_matrix:
    """
    Косинусное сходство с сохранением только k сильнейших соседей.

    Блочный расчёт: полная плотная матрица для 36k товаров заняла бы
    более 5 ГБ, поэтому произведение считается полосами по block_rows.
    """
    n = x.shape[0]
    if n < 2:
        return csr_matrix((n, n), dtype=np.float32)

    xn = normalize(x.astype(np.float32), axis=1)
    xt = xn.T.tocsr()
    kk = min(k, n - 1)

    rows_all: list[np.ndarray] = []
    cols_all: list[np.ndarray] = []
    vals_all: list[np.ndarray] = []

    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        dense = (xn[start:stop] @ xt).toarray()
        dense[np.arange(stop - start), np.arange(start, stop)] = 0.0

        idx = np.argpartition(-dense, kk - 1, axis=1)[:, :kk]
        vals = np.take_along_axis(dense, idx, axis=1)
        mask = vals > 0.0

        rows_all.append(np.repeat(np.arange(start, stop), kk)[mask.ravel()])
        cols_all.append(idx.ravel()[mask.ravel()])
        vals_all.append(vals.ravel()[mask.ravel()])
        del dense

    sim = coo_matrix(
        (
            np.concatenate(vals_all),
            (np.concatenate(rows_all), np.concatenate(cols_all)),
        ),
        shape=(n, n),
        dtype=np.float32,
    ).tocsr()
    logger.info("Сходство %s, ненулевых %d", sim.shape, sim.nnz)
    return sim


def _top_k_items(
    scores: np.ndarray,
    seen: np.ndarray,
    k: int,
    item_ids: np.ndarray,
) -> list[int]:
    """Возвращает k товаров с наибольшим скором, исключая просмотренные."""
    scores = scores.copy()
    scores[seen] = -np.inf
    positive = int(np.isfinite(scores).sum())
    if positive == 0:
        return []
    take = min(k, positive)
    idx = np.argpartition(-scores, take - 1)[:take]
    idx = idx[np.argsort(-scores[idx])]
    return [int(item_ids[i]) for i in idx]


class RecommendationBaseline:
    """Популярность по покупкам: одинаковая выдача для всех."""

    def __init__(self) -> None:
        self.ranked_items: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> RecommendationBaseline:
        purchases = df[df["action"].astype(str) == PURCHASE_ACTION]
        counts = purchases.groupby("item_id").size().sort_values(ascending=False)
        self.ranked_items = counts.index.to_numpy(dtype=np.int64)
        logger.info("Baseline: %d товаров с покупками", len(self.ranked_items))
        return self

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude: set[int] | None = None,
    ) -> list[int]:
        if self.ranked_items is None:
            raise RuntimeError("Модель не обучена: вызовите fit()")
        blocked = exclude or set()
        out = [int(i) for i in self.ranked_items if int(i) not in blocked]
        return out[:k]


class _SparseCF:
    """Общая логика хранения данных и проверки обученности."""

    def __init__(self, neighbors: int, block_rows: int = SIM_BLOCK_ROWS) -> None:
        self.neighbors = neighbors
        self.block_rows = block_rows
        self.data: InteractionData | None = None
        self.sim: csr_matrix | None = None

    def _ready(self) -> tuple[InteractionData, csr_matrix]:
        if self.data is None or self.sim is None:
            raise RuntimeError("Модель не обучена: вызовите fit()")
        return self.data, self.sim


class ItemItemCF(_SparseCF):
    """Коллаборативная фильтрация по сходству товаров."""

    def __init__(
        self,
        neighbors: int = TOPK_ITEM_NEIGHBORS,
        block_rows: int = SIM_BLOCK_ROWS,
    ) -> None:
        super().__init__(neighbors, block_rows)

    def fit(self, df: pd.DataFrame) -> ItemItemCF:
        self.data = build_interaction_data(df)
        self.sim = topk_similarity(
            self.data.matrix.T.tocsr(),
            self.neighbors,
            self.block_rows,
        )
        return self

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        data, sim = self._ready()
        idx = data.user_index.get(int(user_id))
        if idx is None:
            return []
        row = data.matrix[idx]
        scores = (row @ sim).toarray().ravel()
        return _top_k_items(scores, row.indices, k, data.item_ids)


class UserUserCF(_SparseCF):
    """Коллаборативная фильтрация по сходству пользователей."""

    def __init__(
        self,
        neighbors: int = TOPK_USER_NEIGHBORS,
        block_rows: int = SIM_BLOCK_ROWS,
    ) -> None:
        super().__init__(neighbors, block_rows)

    def fit(self, df: pd.DataFrame) -> UserUserCF:
        self.data = build_interaction_data(df)
        self.sim = topk_similarity(
            self.data.matrix,
            self.neighbors,
            self.block_rows,
        )
        return self

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        data, sim = self._ready()
        idx = data.user_index.get(int(user_id))
        if idx is None:
            return []
        row = data.matrix[idx]
        scores = (sim[idx] @ data.matrix).toarray().ravel()
        return _top_k_items(scores, row.indices, k, data.item_ids)
