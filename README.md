# Retail Recommendation System (CRISP-DM)

> **Живое демо:** [shrederbaz7.github.io/retail-recommendations](https://shrederbaz7.github.io/retail-recommendations/)
> Тёмная браузерная консоль: hero с числом Precision@10, bar-chart bake-off из 7 моделей, живой Item-Item CF с пересчётом в браузере, API-секция с curl-командами, drawer методологии.

Персонализированная рекомендательная система для ритейла по методологии CRISP-DM. Полный цикл ML-продукта: от бизнес-анализа до контейнеризированного FastAPI с CI/CD. На реальных данных Retail Rocket (781 523 события, k-core 5).

## Оглавление

1. [Ключевые факты](#ключевые-факты)
2. [Бизнес-контекст](#бизнес-контекст)
3. [Архитектура](#архитектура)
4. [Стек](#стек)
5. [Результаты bake-off](#результаты-bake-off)
6. [Структура проекта](#структура-проекта)
7. [Запуск](#запуск)
8. [Качество кода](#качество-кода)
9. [Документация](#документация)

## Ключевые факты

| Показатель | Значение |
|---|---|
| Событий | 781 523 |
| Пользователей | 65 969 |
| Товаров | 36 065 |
| Покупок в train | 9 966 |
| Плотность матрицы | 0.01725% |
| Cold-start | 74.3% |
| Eval-пользователей | 4 269 (seed 42) |
| Методов в bake-off | 7 |
| Победитель | Popularity (Precision@10 = 0.004123) |
| Тестов | 53 passed |
| Покрытие кода | 91% |

## Бизнес-контекст

| Параметр | Значение |
|---|---|
| Задача | Рост конверсии воронки и среднего чека через персональные рекомендации |
| Целевая метрика ML | Precision@10 на отложенных покупках |
| Целевые KPI | конверсия +15%, средний чек +10%, повторные покупки +20% |
| Команда | 1 Data Analyst, 1 ML Engineer, 1 Backend Developer |

## Архитектура

Пайплайн следует 6 этапам CRISP-DM:

```
1. Бизнес-анализ (KPI, воронка)
   ↓
2. Анализ данных (EDA, качество, temporal-паттерны)
   ↓
3. Подготовка (k-core, временной сплит 80/20, импутация)
   ↓
4. Моделирование (7 методов: popularity, RRF, CF, SVD, debiased)
   ↓
5. Оценка (Precision@10, lift, win-rate, Welch t-test)
   ↓
6. Внедрение (FastAPI + Docker + GitHub Actions)
   ↓
Витрина: браузерная консоль на GitHub Pages
```

## Стек

| Слой | Инструменты |
|---|---|
| Данные | pandas, numpy, scipy, pyarrow |
| ML | scikit-learn (cosine similarity, CSR-матрицы) |
| API | FastAPI, Uvicorn, Pydantic |
| Качество | ruff, black, mypy strict, pytest-cov, pre-commit |
| Инфраструктура | Docker, Docker Compose, GitHub Actions, Make |
| Витрина | Vanilla JS, GitHub Pages (без зависимостей и сборки) |

## Результаты bake-off

Временной сплит 80/20 внутри каждого пользователя. Метрики считаются на отложенных покупках, без утечки данных. Пре-регистрированный допуск: lift > 0 и win-rate > 0.5 против popularity baseline.

| Метод | Precision@10 | Lift vs baseline |
|---|---|---|
| **popularity (baseline)** | **0.004123** | **—** |
| rrf (session + pop) | 0.003350 | −19% |
| co-purchase + fallback | 0.003092 | −25% |
| session item2item | 0.001476 | −64% |
| косинусный Item-Item CF | 0.000609 | −85% |
| латентные факторы (SVD) | 0.000586 | −86% |
| co-purchase CF | 0.000445 | −89% |
| debiased CF | 0.000211 | −95% |

**Вывод:** ни один персонализированный метод не прошёл допуск. Popularity — precision-оптимум на этом датасете. Причины: 9 966 покупок в train, cold-start 74.3%, плотность 0.01725%. Консоль показывает оба ранжира и честно помечает, где персонализация уступает.

Формулы, веса воронки, временные паттерны и структурные ограничения — в drawer методологии на сайте и в `docs/metrics_methodology.md`.

## Структура проекта

```text
retail-recommendations/
├── .github/workflows/ci.yml          # матрица Python 3.11 + 3.12
├── api/
│   ├── __init__.py
│   └── deployment.py                 # FastAPI /api/v1
├── docs/
│   ├── .nojekyll
│   ├── demo_data.json                # 500 товаров, 200 пользователей, соседи
│   ├── data_governance.md            # CRISP-DM риски, объёмы, затраты
│   ├── experiments.md                # bake-off + temporal статистика
│   ├── index.html                    # консоль (тёмная, Pages)
│   ├── metrics_methodology.md        # формулы, веса, ограничения
│   └── img/
│       ├── eda_actions.png
│       ├── eda_daily.png
│       ├── eda_funnel.png
│       ├── eda_user_activity.png
│       └── temporal_time_to_purchase.png
├── src/retail_recs/
│   ├── __init__.py
│   ├── config.py                     # настройки через pydantic-settings
│   ├── data_preparation.py           # k-core, фильтрация
│   ├── evaluation.py                 # Precision@10, lift, win-rate
│   ├── modeling.py                   # 7 методов рекомендаций
│   ├── service.py                    # Item-Item CF сервис
│   ├── splitting.py                  # временной сплит 80/20
│   └── train.py                      # обучение и сохранение модели
├── tests/                            # 53 теста, 91% покрытие
│   ├── test_config.py
│   ├── test_data_preparation.py
│   ├── test_evaluation.py
│   ├── test_modeling.py
│   ├── test_service.py
│   └── test_splitting.py
├── .dockerignore
├── .env.example
├── .gitattributes                    # нормализация переносов строк (LF)
├── .gitignore
├── .pre-commit-config.yaml
├── CHANGELOG.md
├── Dockerfile                        # multi-stage build
├── LICENSE                           # MIT
├── Makefile
├── README.md
├── docker-compose.yml
└── pyproject.toml
```

## Запуск

### Локально (разработка)

```bash
git clone https://github.com/Shrederbaz7/retail-recommendations.git
cd retail-recommendations
make install      # pip install -e ".[dev]"
make test         # pytest + coverage (53 теста, 91%)
make lint         # ruff + black + mypy
make run          # uvicorn api.deployment:app --reload
```

API на `http://127.0.0.1:8000/docs`.

### Docker (продакшен)

```bash
docker-compose up --build -d
curl http://localhost:8000/api/v1/health
docker-compose down
```

### Браузерная консоль локально

```bash
python -m http.server 8080 --directory docs
# открыть http://127.0.0.1:8080/
```

### Эндпоинты API

```bash
GET  /api/v1/health          # статус сервиса
GET  /api/v1/popular?k=10    # precision-оптимум (popularity)
POST /api/v1/recommend       # {"user_id": 42, "k": 10} — персональный CF
GET  /docs                   # Swagger UI
```

## Качество кода

| Инструмент | Проверка | Результат |
|---|---|---|
| ruff | линтинг, сортировка импортов, безопасность | 0 ошибок |
| black | форматирование | все файлы |
| mypy strict | статическая типизация | 10 файлов, 0 ошибок |
| pytest-cov | модульные тесты + покрытие | 53 passed, 91% |
| GitHub Actions | матрица Python 3.11 + 3.12 | блок-гейт при покрытии < 60% |
| pre-commit | trailing whitespace, YAML, large files | все проверки |

Все проверки запускаются локально через `make lint` и `make test`, а также автоматически в CI при каждом push и pull request.

## Документация

| Документ | Назначение |
|---|---|
| `docs/experiments.md` | Полный отчёт bake-off + temporal-паттерны |
| `docs/metrics_methodology.md` | Формулы, веса воронки, ограничения |
| `docs/data_governance.md` | Источники данных, риски CRISP-DM, объёмы и затраты |
| `CHANGELOG.md` | История изменений в формате Keep a Changelog |
| `.env.example` | Шаблон переменных окружения |

---

**Автор:** Elena Pchelnikova · **Лицензия:** MIT · **Дата:** 2026-12-24
