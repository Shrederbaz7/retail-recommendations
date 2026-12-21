FROM python:3.11-slim

WORKDIR /app


COPY pyproject.toml .
COPY src/ ./src/
COPY api/ ./api/


RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .


ENV PYTHONPATH=/app


EXPOSE 8000


CMD ["uvicorn", "api.deployment:app", "--host", "0.0.0.0", "--port", "8000"]
