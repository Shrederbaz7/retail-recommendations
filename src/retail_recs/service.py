"""Сервисный слой: загрузка модели и выдача рекомендаций."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib

from retail_recs.config import settings
from retail_recs.modeling import ItemItemCF, RecommendationBaseline
from retail_recs.train import train_and_save

logger = logging.getLogger(__name__)

MODEL_FILENAME = "model.joblib"
COLD_START_USER_ID = 0


@dataclass
class ModelState:
    """Обученные модели и источник их загрузки."""

    model: ItemItemCF
    baseline: RecommendationBaseline
    source: str


def load_state(artifacts_dir: Path | None = None) -> ModelState:
    """
    Загружает артефакт, при отсутствии обучает заново.

    Данные закоммичены в репозиторий, поэтому обучение возможно в любом
    окружении. Это делает контейнер работоспособным без внешних файлов.
    """
    directory = artifacts_dir if artifacts_dir is not None else settings.artifacts_dir
    path = directory / MODEL_FILENAME

    if not path.exists():
        logger.warning("Артефакт %s отсутствует, запускается обучение", path)
        train_and_save()

    payload = joblib.load(path)
    logger.info("Модель загружена из %s", path)
    return ModelState(
        model=payload["model"],
        baseline=payload["baseline"],
        source=str(path),
    )


def recommend_items(
    state: ModelState,
    user_id: int,
    limit: int,
    offset: int = 0,
) -> tuple[list[int], bool]:
    """
    Возвращает страницу рекомендаций и признак холодного старта.

    Второй элемент кортежа равен True, если персональных сигналов
    не хватило и выдача добита популярностью.
    """
    if limit < 1 or offset < 0:
        raise ValueError("limit должен быть >= 1, offset >= 0")

    needed = limit + offset
    items = state.model.recommend(user_id, needed)
    used_fallback = len(items) < needed

    if used_fallback:
        missing = needed - len(items)
        items = items + state.baseline.recommend(
            COLD_START_USER_ID,
            missing,
            exclude=set(items),
        )

    return items[offset : offset + limit], used_fallback


def popular_items(state: ModelState, limit: int, offset: int = 0) -> list[int]:
    """Возвращает страницу глобального топа по покупкам."""
    if limit < 1 or offset < 0:
        raise ValueError("limit должен быть >= 1, offset >= 0")
    ranked = state.baseline.recommend(COLD_START_USER_ID, limit + offset)
    return ranked[offset : offset + limit]
