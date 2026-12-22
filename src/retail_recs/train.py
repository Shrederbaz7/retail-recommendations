"""Обучение модели и сохранение артефакта (этап CRISP-DM)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib

from retail_recs.config import settings
from retail_recs.data_preparation import DataPreparator
from retail_recs.modeling import ItemItemCF, RecommendationBaseline
from retail_recs.splitting import temporal_split

logger = logging.getLogger(__name__)

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"
TEST_FILENAME = "test.parquet"
JOBLIB_COMPRESS = 3


def train_and_save() -> Path:
    """Готовит данные, обучает модели, пишет артефакт и метаданные."""
    preparator = DataPreparator(settings.data_dir)
    preparator.load_data()
    preparator.handle_missing_values()
    df = preparator.format_data_types()

    train_df, test_df = temporal_split(df, settings.test_size)

    started = time.perf_counter()
    model = ItemItemCF(
        neighbors=settings.item_neighbors,
        block_rows=settings.sim_block_rows,
    ).fit(train_df)
    baseline = RecommendationBaseline().fit(train_df)
    fit_seconds = round(time.perf_counter() - started, 2)

    artifacts = settings.artifacts_dir
    artifacts.mkdir(parents=True, exist_ok=True)

    artifact_path = artifacts / MODEL_FILENAME
    joblib.dump(
        {"model": model, "baseline": baseline},
        artifact_path,
        compress=JOBLIB_COMPRESS,
    )
    test_df.to_parquet(artifacts / TEST_FILENAME, index=False)

    metadata = {
        "events_total": int(len(df)),
        "events_train": int(len(train_df)),
        "events_test": int(len(test_df)),
        "users_train": int(train_df["user_id"].nunique()),
        "items_train": int(train_df["item_id"].nunique()),
        "users_test": int(test_df["user_id"].nunique()),
        "test_size": settings.test_size,
        "item_neighbors": settings.item_neighbors,
        "sim_nnz": int(model.sim.nnz) if model.sim is not None else 0,
        "fit_seconds": fit_seconds,
        "artifact_bytes": int(artifact_path.stat().st_size),
    }
    (artifacts / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info(
        "Обучено за %.2f с, артефакт %.2f МБ",
        fit_seconds,
        artifact_path.stat().st_size / 1_048_576,
    )
    return artifact_path


def main() -> None:
    """Точка входа для python -m retail_recs.train."""
    logging.basicConfig(
        level=settings.log_level,
        format="%(levelname)s %(name)s: %(message)s",
    )
    path = train_and_save()
    logger.info("Артефакт сохранён: %s", path)


if __name__ == "__main__":
    main()
