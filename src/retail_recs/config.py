"""Конфигурация проекта через переменные окружения."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки путей, сплита и гиперпараметров моделей."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")

    test_size: float = Field(default=0.2, gt=0.0, lt=1.0, description="Доля тестовой выборки")
    random_seed: int = 42
    top_k_recommendations: int = 10

    item_neighbors: int = 100
    user_neighbors: int = 50
    sim_block_rows: int = 512

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
