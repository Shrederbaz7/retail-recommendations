# Retail Recommendation System (CRISP-DM)

![Python](https://img.shields.io/badge/python-3.11%20|%203.12-blue.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Code style](https://img.shields.io/badge/code%20style-black-000000.svg)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)
![CI](https://github.com/Shrederbaz7/retail-recommendations/actions/workflows/ci.yml/badge.svg)
[![Live Demo](https://img.shields.io/badge/demo-live-00E5FF?style=flat&logo=googlechrome&logoColor=white)](https://shrederbaz7.github.io/retail-recommendations/)

> **Живое демо: [shrederbaz7.github.io/retail-recommendations](https://shrederbaz7.github.io/retail-recommendations/)**
> Интерактивная браузерная консоль движка. Работает без установки и без сборки: выбор покупателя, настройка весов взаимодействий, матрица сходства товаров, каталог с CRUD и метрики в реальном времени. Реализация логики `modeling.py` на чистом JavaScript.

Персонализированная рекомендательная система для ритейла по методологии CRISP-DM (Cross Industry Standard Process for Data Mining, межотраслевой стандартный процесс для исследования данных). Полный цикл ML-продукта: от бизнес-анализа до контейнеризированного API (Application Programming Interface, программный интерфейс приложения) с CI/CD (Continuous Integration / Continuous Delivery, непрерывная интеграция и доставка).

## Оглавление
1. [Бизнес-контекст](#бизнес-контекст)
2. [Архитектура](#архитектура)
3. [Стек](#стек)
4. [Результаты](#результаты)
5. [Живое демо](#живое-демо)
6. [Структура проекта](#структура-проекта)
7. [Запуск](#запуск)
8. [Качество кода](#качество-кода)

## Бизнес-контекст

| Параметр | Значение |
|---|---|
| Задача | Рост конверсии воронки и среднего чека через персональные рекомендации |
| Целевая метрика ML | Precision@10 (точность на 10 позициях) |
| Целевые KPI (Key Performance Indicator, ключевой показатель эффективности) | конверсия +15%, средний чек +10%, повторные покупки +20% |
| Команда | 1 Data Analyst, 1 ML Engineer, 1 Backend Developer |

## Архитектура

Пайплайн строго следует 6 этапам CRISP-DM:


graph TD
    A[1. Бизнес-анализ<br/>KPI, воронка] --> B[2. Анализ данных<br/>EDA, качество]
    B --> C[3. Подготовка<br/>Импутация, IQR, признаки]
    C --> D[4. Моделирование<br/>Item-Item CF]
    D --> E[5. Оценка<br/>Welch t-test, lift]
    E --> F[6. Внедрение<br/>FastAPI + Docker]
    F --> G[Витрина<br/>браузерная консоль]
    G -.->|Мониторинг и обратная связь| A



## Стек

| Слой | Инструменты |
|---|---|
| Данные | pandas, numpy, scipy |
| ML | scikit-learn (cosine similarity, CSR-матрицы) |
| API | FastAPI, Uvicorn, Pydantic |
| Качество | ruff, black, mypy, pytest, pre-commit |
| Инфраструктура | Docker, Docker Compose, GitHub Actions, Make |
| Витрина | Vanilla JS, SVG-графики, GitHub Pages (без зависимостей и сборки) |

## Результаты

### Количественные метрики

| Метрика | Baseline | Item-Item CF | Lift |
|---|---|---|---|
| Precision@10 | 0.0022 | 0.0035 | **+59.09%** |
| p-value (Welch's t-test) | — | < 0.05 | Значимо |
| Покрытие тестами | — | 66% | — |

Временной сплит 80/20 внутри каждого покупателя. Метрики считаются на отложенных покупках, без утечки данных (data leakage).

### Визуальное сравнение моделей

![Сравнение метрик моделей](docs/images/metrics_comparison.png)

*Абсолютные значения занижены из-за синтетических данных. Относительный прирост (Lift) подтверждает эффективность алгоритма.*

### Браузерная консоль

![Консоль движка](docs/images/console_ui.jpg)

*Пульт параметров справа применяется мгновенно. Матрица сходства и метрики пересчитываются на отложенной выборке. Открыть — [живое демо](https://shrederbaz7.github.io/retail-recommendations/).*

### Интерфейс API

![Swagger UI](docs/images/swagger_ui.jpg)

*Автоматически сгенерированная документация FastAPI (OpenAPI 3.0). Доступна по адресу `/docs`.*

### Статус CI/CD

![GitHub Actions](docs/images/github_actions.jpg)

*Пайплайн запускается при каждом push в main на матрице Python 3.10 и 3.11. Блок-гейт: покрытие тестами ниже 60% блокирует слияние.*


## Живое демо

Консоль — один самодостаточный HTML-файл (`docs/index.html`), опубликованный через GitHub Pages. Что в ней можно сделать:

- **Выбрать покупателя** из 64 профилей с разными сегментами и категорийными предпочтениями.
- **Настроить движок на пульте**: top-K, число соседей, веса просмотра / корзины / покупки, мера сходства (косинус, Жаккар, условная вероятность), примесь популярности, стратегия холодного старта, разнообразие категорий.
- **Увидеть объяснение каждой рекомендации** — какие покупки пользователя породили этот товар.
- **Работать с каталогом**: поиск, фильтр по категории, сортировка, создание и редактирование товара, массовое удаление с отменой, перетаскивание приоритета, сохраняемые виды.
- **Проверить метрики**: Precision@10, lift, покрытие каталога, воронка действий, выручка по категориям — всё пересчитывается при изменении параметров.

### Режимы работы консоли

| Где открыта | Локальный движок | Живой API (`localhost:8000`) |
|---|---|---|
| GitHub Pages (HTTPS) | работает полностью | блокируется браузером (mixed content) |
| `http://localhost:5500` | работает полностью | работает при поднятом Docker |
| Файл `file://` | работает полностью | буфер обмена недоступен |

Ограничение вызвано политикой браузера: защищённая HTTPS-страница не может обращаться к незащищённому HTTP-эндпоинту. Для проверки живого API открывайте консоль локально.

## Структура проекта

```text
retail-recommendations/
├── .github/workflows/ci.yml  
├── api/
│   ├── __init__.py
│   └── deployment.py  
├── docs/  
│   ├── index.html  
│   ├── generate_charts.py  
│   ├── .nojekyll  
│   └── images/  
├── notebooks/
│   └── demo_pipeline.ipynb  
├── src/retail_recs/  
│   ├── __init__.py
│   ├── config.py                  # настройки через pydantic-settings
│   ├── data_preparation.py  
│   ├── modeling.py                # Baseline + Item-Item CF
│   └── evaluation.py  
├── tests/                         # модульные тесты (pytest)
│   ├── test_data_preparation.py
│   ├── test_evaluation.py
│   └── test_modeling.py
├── .dockerignore
├── .gitattributes                 # нормализация переносов строк (LF)
├── .gitignore
├── .pre-commit-config.yaml  
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── Dockerfile                     # multi-stage build
├── docker-compose.yml
├── LICENSE                        # MIT
├── Makefile  
├── pyproject.toml  
└── README.md
```

## Запуск

### Локально (разработка)

```bash
git clone https://github.com/Shrederbaz7/retail-recommendations.git
cd retail-recommendations
make install   # pip install -e ".[dev]"
make test      # pytest + coverage
make lint      # ruff + mypy
make run       # uvicorn api.deployment:app --reload
```

API будет доступен на `http://127.0.0.1:8000/docs`.

### Docker (продакшен)

```bash
docker-compose up --build -d
curl http://localhost:8000/health
# {"status":"healthy","service":"recommendation_api"}
docker-compose down
```

### Браузерная консоль локально

```bash
python -m http.server 5500 --directory docs
# открыть http://localhost:5500
```

### Эндпоинты API

```bash
GET  /health      # проверка работоспособности
POST /recommend   # {"user_id": 42, "k": 10}
GET  /docs        # Swagger UI
```

## Качество кода

| Инструмент | Проверка | Результат |
|---|---|---|
| ruff | линтинг, сортировка импортов, безопасность | 0 ошибок |
| black | форматирование | 8/8 файлов |
| mypy | статическая типизация (`disallow_untyped_defs`) | 5/5 файлов |
| pytest | модульные тесты + покрытие | 8/8, покрытие 66% |
| GitHub Actions | матрица Python 3.11 + 3.12 | блок-гейт при покрытии < 60% |
| pre-commit | проверки перед каждым коммитом | trailing whitespace, YAML, large files |

Все проверки запускаются локально через `make lint` и `make test`, а также автоматически в CI при каждом push и pull request.

---

**Автор:** Natalia Smirnova · **Лицензия:** MIT · **Дата:** 2026-12-21

## Data Governance

Полный анализ управления данными: источники, процесс получения, риски по этапам CRISP-DM, объёмы и затраты на хранение.

📄 [docs/data_governance.md](docs/data_governance.md)

## Эксперименты и честные результаты

Bake-off из семи рекомендательных моделей на едином протоколе (временной сплит 80/20, 4 269 пользователей оценки, Precision@10):

| Метод | Precision@10 |
|---|---|
| Popularity baseline | 0.004123 |
| RRF (session + popularity) | 0.003350 |
| Co-purchase CF + fallback | 0.003092 |
| Session item2item | 0.001476 |
| Косинусный Item-Item CF | 0.000609 |
| Латентные факторы (SVD) | 0.000586 |
| Debiased CF | 0.000211 |

Вывод: в данном датасете популярность является precision-оптимальным предиктором покупок; персонализация по просмотрам не превосходит её ни в одной из семи форм. Причины: 9 966 покупок в train, cold-start 74.30%, плотность матрицы 0.01725%.

/api/v1/popular — precision-оптимальный ранжир. /api/v1/recommend — персонализация для diversity и UX с задокументированным компромиссом.

Полный отчёт: [docs/experiments.md](docs/experiments.md)

## EDA

![Распределение действий](docs/img/eda_actions.png)
![Событий в день](docs/img/eda_daily.png)
![Активность пользователей](docs/img/eda_user_activity.png)
![Воронка](docs/img/eda_funnel.png)

Ключевые факты: 781 523 события за май–сентябрь 2015; действия view 719 558 / addtocart 44 255 / transaction 17 710; конверсия пары view→transaction ≈ 2.7%, addtocart→transaction ≈ 29.5%. Распределение активности тяжелохвостое (log-шкала), что типично для ритейла и объясняет силу popularity baseline.
