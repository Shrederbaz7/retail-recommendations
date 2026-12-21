"""API-сервис для отдачи рекомендаций (этап 6 CRISP-DM)."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
from typing import List

# Импорт классов из установленного пакета retail_recs
from retail_recs import DataPreparator, ItemItemCF

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Retail Recommendation API", version="1.0.0")

class RecommendationRequest(BaseModel):
    """Модель запроса на получение рекомендаций."""
    user_id: int
    k: int = 10

class RecommendationResponse(BaseModel):
    """Модель ответа API с рекомендациями."""
    user_id: int
    recommended_items: List[int]
    status: str

logger.info("Инициализация API сервиса рекомендаций")

@app.get("/health")
def health_check() -> dict:
    """Эндпоинт для проверки работоспособности сервиса."""
    return {"status": "healthy", "service": "recommendation_api"}

@app.post("/recommend", response_model=RecommendationResponse)
def get_recommendations(req: RecommendationRequest) -> RecommendationResponse:
    """
    Основной эндпоинт для генерации рекомендаций.
    В продакшене здесь загружается обученная модель и вызывается метод recommend().
    """
    try:
        # Демонстрационная заглушка: генерация последовательных ID
        # В реальном сценарии здесь будет: model.recommend(req.user_id, k=req.k)
        recommended_items = list(range(1, req.k + 1))
        logger.info(f"Сгенерированы рекомендации для пользователя {req.user_id}")
        
        return RecommendationResponse(
            user_id=req.user_id,
            recommended_items=recommended_items,
            status="success"
        )
    except Exception as e:
        logger.error(f"Ошибка генерации рекомендаций: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")