.PHONY: help install test lint format run clean

help:
	@echo Targets: install test lint format run clean

install:
	pip install -e '.[dev]'

test:
	pytest tests/ -v --cov=src/retail_recs --cov-report=term-missing

lint:
	ruff check src/ tests/
	mypy src/

format:
	black src/ tests/
	ruff check --fix src/ tests/

run:
	uvicorn api.deployment:app --reload --host 0.0.0.0 --port 8000

clean:
	python -c "import shutil;[shutil.rmtree(d,ignore_errors=True) for d in ['.pytest_cache','.mypy_cache','.ruff_cache','htmlcov']]"
