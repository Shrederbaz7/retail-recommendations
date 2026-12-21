from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    
    data_dir: Path = Path("data")
    transactions_file: str = "transactions.csv"

    
    test_size: float = 0.2
    random_seed: int = 42
    top_k_recommendations: int = 10

    
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
