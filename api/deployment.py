"""HTTP-слой рекомендательного сервиса (этап CRISP-DM)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from retail_recs.service import load_state, popular_items, recommend_items

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 10
MAX_LIMIT = 100
MIN_LIMIT = 1
MIN_OFFSET = 0


class AppState:
    """Хранилище загруженной модели, доступное через request.app.state."""

    def __init__(self) -> None:
        self.model_state = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Загружает модель один раз при старте приложения."""
    app.state.model = load_state()
    logger.info("Модель загружена в приложение")
    yield
    logger.info("Приложение остановлено")


app = FastAPI(
    title="Retail Recommendation API",
    version="1.0.0",
    description="Item-Item Collaborative Filtering на Retail Rocket",
    lifespan=lifespan,
)


class HealthResponse(BaseModel):
    status: str
    service: str


class RecommendResponse(BaseModel):
    user_id: int
    items: list[int]
    is_fallback: bool
    total: int


class PopularResponse(BaseModel):
    items: list[int]
    total: int


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Проверка работоспособности сервиса."""
    return HealthResponse(status="healthy", service="recommendation_api")


@app.get(
    "/api/v1/recommend",
    response_model=RecommendResponse,
    tags=["recommendations"],
)
def recommend(
    user_id: Annotated[int, Query(ge=0, description="Идентификатор пользователя")],
    limit: Annotated[int, Query(ge=MIN_LIMIT, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=MIN_OFFSET)] = MIN_OFFSET,
) -> RecommendResponse:
    """
    Персональные рекомендации для пользователя.

    Если персональных сигналов недостаточно, выдача добивается
    глобальным топом, а поле is_fallback становится True.
    """
    state = app.state.model
    items, is_fallback = recommend_items(state, user_id, limit, offset)
    return RecommendResponse(
        user_id=user_id,
        items=items,
        is_fallback=is_fallback,
        total=len(items),
    )


@app.get(
    "/api/v1/popular",
    response_model=PopularResponse,
    tags=["recommendations"],
)
def popular(
    limit: Annotated[int, Query(ge=MIN_LIMIT, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=MIN_OFFSET)] = MIN_OFFSET,
) -> PopularResponse:
    """Глобальный топ товаров по покупкам."""
    state = app.state.model
    items = popular_items(state, limit, offset)
    return PopularResponse(items=items, total=len(items))


@app.exception_handler(ValueError)
def handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(RuntimeError)
def handle_runtime_error(request: Request, exc: RuntimeError) -> JSONResponse:
    logger.error("Внутренняя ошибка сервиса: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )
