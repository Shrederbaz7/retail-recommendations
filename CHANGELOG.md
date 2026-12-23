# Changelog

Формат: Keep a Changelog. Версионирование: SemVer.

## [0.1.0] - 2026-12-24

### Added
- Реальный пайплайн Retail Rocket: k-core фильтрация (порог 5), 781 523 события, 65 969 пользователей, 36 065 товаров.
- Модели: Item-Item CF, User-User CF, popularity baseline; сервисный слой; версионированный API `/api/v1`.
- Временной сплит 80/20 внутри пользователя с защитой от утечки.
- Bake-off семи моделей на едином протоколе; отчёт `docs/experiments.md`.
- Data Governance: `docs/data_governance.md` (источники, риски по CRISP-DM, объёмы и затраты).
- Браузерная консоль на реальных данных: `docs/index.html` + `docs/demo_data.json`.
- Тесты: 41 passed, покрытие 90%.

### Changed
- Синтетический генератор заменён чтением реальных Parquet.
- README: метрики обновлены на реальные цифры bake-off.

### Fixed
- Баг протокола оценки: тестовые покупки исключались из кандидатов, обнуляя Precision.
- `.gitignore`: добавлены исключения для `data/*.parquet` (реальные) и `docs/demo_data.json`.

### Removed
- Синтетические Parquet (`transactions`, `user_features`, `product_features`).
- JS-генератор синтетики в консоли (`mulberry32`).
