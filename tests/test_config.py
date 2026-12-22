"""Тесты загрузки конфигурации."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from retail_recs.config import Settings


def test_default_settings():
    settings = Settings()
    assert settings.data_dir == Path("data")
    assert settings.artifacts_dir == Path("artifacts")
    assert 0.0 < settings.test_size < 1.0
    assert settings.item_neighbors > 0
    assert settings.api_host == "127.0.0.1"
    assert 0 < settings.api_port < 65536


def test_settings_from_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATA_DIR=./custom_data\n" "TEST_SIZE=0.3\n" "API_PORT=9000\n",
        encoding="utf-8",
    )
    settings = Settings()
    assert settings.data_dir == Path("./custom_data")
    assert settings.test_size == pytest.approx(0.3)
    assert settings.api_port == 9000


def test_settings_ignores_unknown_env(monkeypatch):
    monkeypatch.setenv("UNKNOWN_VAR_XYZ", "value")
    settings = Settings()
    assert not hasattr(settings, "UNKNOWN_VAR_XYZ")


def test_settings_test_size_bounds():
    with pytest.raises(ValidationError):
        Settings(test_size=0.0)
    with pytest.raises(ValidationError):
        Settings(test_size=1.5)


def test_settings_log_level_default():
    settings = Settings()
    assert settings.log_level in ("DEBUG", "INFO", "WARNING", "ERROR")
