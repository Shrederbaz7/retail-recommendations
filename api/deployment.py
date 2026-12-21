"""API-сервис для отдачи рекомендаций."""

import logging

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retail_recs import DataPreparator, ItemItemCF

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Retail Recommendation API",
    version="1.0.0",
    description="Item-Item Collaborative Filtering поверх синтетических транзакций.",
)

_model: ItemItemCF | None = None
_train_df: pd.DataFrame | None = None


class RecommendationRequest(BaseModel):
    """Модель запроса на получение рекомендаций."""

    user_id: int = Field(..., ge=0, description="Идентификатор покупателя")
    k: int = Field(10, ge=1, le=50, description="Длина выдачи")


class RecommendationResponse(BaseModel):
    """Модель ответа API с рекомендациями."""

    user_id: int
    recommended_items: list[int]
    status: str


def get_model() -> tuple[ItemItemCF, pd.DataFrame]:
    """Ленивая инициализация: модель строится при первом обращении к API."""
    global _model, _train_df
    model = _model
    train_df = _train_df
    if model is None or train_df is None:
        logger.info("Инициализация модели рекомендаций")
        preparator = DataPreparator()
        preparator.load_data()
        preparator.handle_missing_values()
        df = preparator.format_data_types()
        model = ItemItemCF()
        model.build_matrix(df)
        train_df = df
        _model = model
        _train_df = df
        logger.info("Модель готова: %d товаров", len(model.item_mapping))
    return model, train_df


@app.get("/")
def root() -> dict[str, str]:
    """Краткая информация о сервисе."""
    return {
        "service": "recommendation_api",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Эндпоинт для проверки работоспособности сервиса."""
    return {"status": "healthy", "service": "recommendation_api"}


@app.post("/recommend", response_model=RecommendationResponse)
def get_recommendations(req: RecommendationRequest) -> RecommendationResponse:
    """Генерация топ-K рекомендаций методом Item-Item CF."""
    try:
        model, train_df = get_model()
        items = model.recommend(req.user_id, train_df, k=req.k)
        logger.info("Выдача для %s: %d позиций", req.user_id, len(items))
        return RecommendationResponse(
            user_id=req.user_id,
            recommended_items=items,
            status="success",
        )
    except Exception as e:
        logger.error("Ошибка генерации рекомендаций: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error") from e
