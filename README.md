# Прогнозирование цены продажи подержанных мотоциклов

Код подготовлен по ТЗ для курсовой работы по дисциплине «Алгоритмы и модели машинного обучения».

Источник данных: Kaggle dataset [`nehalbirla/motorcycle-dataset`](https://www.kaggle.com/datasets/nehalbirla/motorcycle-dataset). Набор содержит сведения о подержанных мотоциклах: модель, год, цену продажи, тип продавца, владельца, пробег и цену в салоне.

Важно: в датасете нет даты фактической продажи. Для выполнения части ТЗ про временные ряды код агрегирует данные по году выпуска мотоцикла и прогнозирует медианную цену продажи по годовым периодам. Это допущение вынесено в код и должно быть описано в пояснительной записке как ограничение исходных данных.

## Что реализовано

- загрузка датасета с Kaggle через `kagglehub`;
- очистка и подготовка признаков;
- визуальный анализ динамики целевого признака;
- корреляционный анализ;
- проверка стационарности ADF для исходного и разностного ряда;
- приведение ряда к стационарному виду через разности;
- rolling-origin validation для горизонтов `1, 3, 6, 9, 12, 24`;
- ML-модели: Ridge, Elastic Net, KNN, Random Forest, Gradient Boosting, MLP;
- основной direct-прогноз цены на уровне отдельных объявлений с rolling-разбиением по годам;
- экономически интерпретируемая baseline-модель уценки от `ex_showroom_price`;
- эконометрические модели: ARIMA и экспоненциальное сглаживание ETS;
- подбор гиперпараметров ML-моделей через `GridSearchCV` с `TimeSeriesSplit`;
- сравнение RMSE, MAE, MAPE по горизонтам;
- графики прогнозов и важности факторных признаков;
- отдельная модель цены по строкам датасета для интерпретации факторов.

## Запуск

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.main
```

Если автоматическая загрузка Kaggle недоступна, скачайте датасет вручную со страницы Kaggle и положите CSV-файл в:

```text
data/raw/BIKE DETAILS.csv
```

После запуска результаты появятся в:

- `data/processed/clean_motorcycles.csv`;
- `data/processed/annual_motorcycle_prices.csv`;
- `reports/metrics_by_horizon.csv`;
- `reports/listing_level_metrics_by_horizon.csv`;
- `reports/annual_ml_metrics_by_horizon.csv`;
- `reports/econometric_metrics_by_horizon.csv`;
- `reports/predictions_by_horizon.csv`;
- `reports/stationarity_tests.csv`;
- `data/processed/stationary_target_series.csv`;
- `reports/feature_dictionary.csv`;
- `reports/modeling_assumptions.csv`;
- `reports/outlier_report.csv`;
- `reports/tz_compliance_checklist.csv`;
- `reports/annual_feature_correlation_matrix.csv`;
- `reports/feature_importance.csv`;
- `reports/figures/*.png`;
- `models/individual_price_random_forest.joblib`.

Во время выполнения скрипт печатает подробные логи с временем, текущим этапом, горизонтом прогнозирования, номером rolling-окна и обучаемой моделью. Это сделано специально, чтобы при тяжелых расчетах в PowerShell было видно, что процесс продолжает работать.

## Полезные команды

Запуск с пользовательским CSV:

```powershell
python -m src.main --data-path "C:\path\to\BIKE DETAILS.csv"
```

Запуск с другими горизонтами прогнозирования:

```powershell
python -m src.main --horizons 1,2,3,6,12
```

Запуск без параллельных joblib-процессов, если на Windows остаются зависшие worker-процессы после остановки:

```powershell
python -m src.main --n-jobs 1
```

Принудительно заново скачать датасет:

```powershell
python -m src.main --force-download
```
