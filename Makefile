.PHONY: help install train test lint format run clean

help:
	@echo Targets: install train test lint format run clean

install:
	pip install -e '.[dev]'

train:
	python -m retail_recs.train

test:
	pytest tests/ -v --cov=src/retail_recs --cov-report=term-missing

lint:
	ruff check src/ tests/ api/ docs/
	mypy src/

format:
	black src/ tests/ api/ docs/
	ruff check --fix src/ tests/ api/ docs/

run:
	uvicorn api.deployment:app --reload --host 127.0.0.1 --port 8000

clean:
	python -c "import shutil;[shutil.rmtree(d,ignore_errors=True) for d in ['.pytest_cache','.mypy_cache','.ruff_cache','htmlcov']]"
