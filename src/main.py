from __future__ import annotations

import argparse
import shutil
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.api import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_SLUG = "nehalbirla/motorcycle-dataset"
RAW_DATASET_NAME = "BIKE DETAILS.csv"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET = "selling_price"
TIME_TARGET = "median_selling_price"
RANDOM_STATE = 42


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


@dataclass(frozen=True)
class ForecastConfig:
    horizons: tuple[int, ...] = (1, 3, 6, 9, 12, 24)
    min_train_size: int = 8
    max_lag: int = 6
    n_jobs: int = 1


def ensure_directories() -> None:
    for directory in [RAW_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR, MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def normalize_column_name(name: str) -> str:
    return (
        name.strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("__", "_")
    )


def download_dataset(force: bool = False) -> Path:
    target_path = RAW_DIR / RAW_DATASET_NAME
    if target_path.exists() and not force:
        return target_path

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "Package kagglehub is not installed. Install requirements or manually "
            f"place {RAW_DATASET_NAME!r} into {RAW_DIR}."
        ) from exc

    log(f"Downloading Kaggle dataset: {DATASET_SLUG}")
    dataset_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
    csv_candidates = sorted(dataset_dir.glob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"No CSV files were found in downloaded dataset: {dataset_dir}")

    source_csv = next((path for path in csv_candidates if path.name == RAW_DATASET_NAME), csv_candidates[0])
    shutil.copy2(source_csv, target_path)
    return target_path


def resolve_data_path(data_path: str | None, force_download: bool) -> Path:
    if data_path:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Data file does not exist: {path}")
        return path
    return download_dataset(force=force_download)


def load_and_clean_data(path: Path) -> pd.DataFrame:
    log(f"Loading source data: {path}")
    df = pd.read_csv(path)
    df.columns = [normalize_column_name(column) for column in df.columns]

    aliases = {
        "selling_price": TARGET,
        "sellingprice": TARGET,
        "selling": TARGET,
        "km_driven": "km_driven",
        "kms_driven": "km_driven",
        "ex_showroom_price": "ex_showroom_price",
        "ex_showroom": "ex_showroom_price",
        "seller_type": "seller_type",
    }
    df = df.rename(columns={column: aliases.get(column, column) for column in df.columns})

    required = {"name", "year", TARGET, "km_driven"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    for column in ["year", TARGET, "km_driven", "ex_showroom_price"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    text_columns = [column for column in ["name", "seller_type", "owner"] if column in df.columns]
    for column in text_columns:
        df[column] = df[column].astype(str).str.strip()

    df = df.dropna(subset=["year", TARGET, "km_driven"])
    df = df[(df[TARGET] > 0) & (df["km_driven"] >= 0)]
    df["year"] = df["year"].astype(int)

    if "ex_showroom_price" in df.columns:
        df.loc[df["ex_showroom_price"] <= 0, "ex_showroom_price"] = np.nan
    else:
        df["ex_showroom_price"] = np.nan

    latest_year = int(df["year"].max())
    df["age_at_dataset_end"] = latest_year + 1 - df["year"]
    df["brand"] = df["name"].str.split().str[0].str.lower()
    df["model_family"] = (
        df["name"]
        .str.lower()
        .str.split()
        .apply(lambda tokens: " ".join(tokens[:2]) if isinstance(tokens, list) else "unknown")
    )
    df["log_selling_price"] = np.log1p(df[TARGET])
    df["log_km_driven"] = np.log1p(df["km_driven"])
    df["price_to_showroom_ratio"] = df[TARGET] / df["ex_showroom_price"]
    df.loc[~np.isfinite(df["price_to_showroom_ratio"]), "price_to_showroom_ratio"] = np.nan
    if "owner" in df.columns:
        df["is_first_owner"] = df["owner"].map(owner_is_first)
    if "seller_type" in df.columns:
        df["is_individual_seller"] = df["seller_type"].map(seller_is_individual)

    cleaned = df.sort_values(["year", "name"]).reset_index(drop=True)
    log(f"Data cleaning finished: {len(cleaned)} rows, {cleaned.shape[1]} columns")
    return cleaned


def owner_is_first(value: object) -> float:
    text = str(value).lower()
    return float("first" in text or "1" in text)


def seller_is_individual(value: object) -> float:
    return float("individual" in str(value).lower())


def build_annual_time_series(df: pd.DataFrame) -> pd.DataFrame:
    log("Building annual time series from listing-level data")
    work = df.copy()
    if "owner" not in work.columns:
        work["owner"] = "unknown"
    if "seller_type" not in work.columns:
        work["seller_type"] = "unknown"

    work["is_first_owner"] = work["owner"].map(owner_is_first)
    work["is_individual_seller"] = work["seller_type"].map(seller_is_individual)

    annual = (
        work.groupby("year")
        .agg(
            median_selling_price=(TARGET, "median"),
            mean_selling_price=(TARGET, "mean"),
            listings_count=(TARGET, "size"),
            median_km_driven=("km_driven", "median"),
            median_ex_showroom_price=("ex_showroom_price", "median"),
            first_owner_share=("is_first_owner", "mean"),
            individual_seller_share=("is_individual_seller", "mean"),
            unique_models=("model_family", "nunique"),
        )
        .sort_index()
    )

    full_years = pd.RangeIndex(annual.index.min(), annual.index.max() + 1, name="year")
    annual = annual.reindex(full_years)
    annual["listings_count"] = annual["listings_count"].fillna(0)
    annual["unique_models"] = annual["unique_models"].fillna(0)
    annual = annual.interpolate(method="linear", limit_direction="both")
    annual.index = pd.to_datetime(annual.index.astype(str), format="%Y")
    annual.index.name = "period"
    annual["calendar_year"] = annual.index.year
    log(f"Annual series built: {len(annual)} periods ({annual.index.min().year}-{annual.index.max().year})")
    return annual


def adf_test(series: pd.Series, label: str) -> dict[str, float | str]:
    clean = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 5 or clean.nunique() < 2:
        return {"series": label, "adf_statistic": np.nan, "p_value": np.nan, "used_lag": np.nan, "n_obs": len(clean)}
    result = adfuller(clean, autolag="AIC")
    return {
        "series": label,
        "adf_statistic": float(result[0]),
        "p_value": float(result[1]),
        "used_lag": int(result[2]),
        "n_obs": int(result[3]),
    }


def run_stationarity_analysis(annual: pd.DataFrame) -> pd.DataFrame:
    log("Running ADF stationarity tests")
    target = annual[TIME_TARGET]
    log_target = np.log1p(target)
    transformed_candidates = {
        "level": target,
        "first_difference": target.diff(),
        "second_difference": target.diff().diff(),
        "growth_rate": target.pct_change(),
        "log_level": log_target,
        "log_first_difference": log_target.diff(),
        "log_second_difference": log_target.diff().diff(),
    }
    tests = pd.DataFrame(
        [adf_test(series, label) for label, series in transformed_candidates.items()]
    )
    valid_tests = tests.dropna(subset=["p_value"])
    if not valid_tests.empty:
        best_label = str(valid_tests.sort_values("p_value").iloc[0]["series"])
        stationary_series = transformed_candidates[best_label].dropna().rename("stationary_candidate")
        stationary_series.to_csv(PROCESSED_DIR / "stationary_target_series.csv")
        log(f"Best stationarity transformation: {best_label}")
    tests.to_csv(REPORTS_DIR / "stationarity_tests.csv", index=False)
    return tests


def save_eda_figures(df: pd.DataFrame, annual: pd.DataFrame) -> None:
    log("Saving EDA figures and correlation matrix")
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(11, 5))
    annual[TIME_TARGET].plot(ax=ax, marker="o")
    ax.set_title("Median used motorcycle selling price by year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Median selling price")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_dynamics.png", dpi=180)
    plt.close(fig)

    factor_columns = [
        "median_km_driven",
        "median_ex_showroom_price",
        "listings_count",
        "first_owner_share",
        "individual_seller_share",
        "unique_models",
    ]
    factor_columns = [column for column in factor_columns if column in annual.columns]
    if factor_columns:
        n_rows = int(np.ceil(len(factor_columns) / 2))
        fig, axes = plt.subplots(n_rows, 2, figsize=(13, 3.5 * n_rows), sharex=True)
        axes = np.asarray(axes).reshape(-1)
        for ax, column in zip(axes, factor_columns):
            annual[column].plot(ax=ax, marker="o")
            ax.set_title(column)
            ax.set_xlabel("Year")
        for ax in axes[len(factor_columns):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "factor_dynamics.png", dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    annual[TIME_TARGET].plot(ax=axes[0], marker="o", title="Level")
    annual[TIME_TARGET].diff().plot(ax=axes[1], marker="o", title="First difference")
    axes[1].set_xlabel("Year")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "stationarity_transform.png", dpi=180)
    plt.close(fig)

    lags = min(12, max(1, len(annual) // 2 - 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(annual[TIME_TARGET].dropna(), lags=lags, ax=axes[0])
    plot_pacf(annual[TIME_TARGET].dropna(), lags=lags, ax=axes[1], method="ywm")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "acf_pacf_target.png", dpi=180)
    plt.close(fig)

    numeric_columns = [
        TARGET,
        "year",
        "km_driven",
        "ex_showroom_price",
        "age_at_dataset_end",
        "log_km_driven",
    ]
    numeric_columns = [column for column in numeric_columns if column in df.columns]
    corr = df[numeric_columns].corr(numeric_only=True)
    corr.to_csv(REPORTS_DIR / "correlation_matrix.csv")

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_matrix.png", dpi=180)
    plt.close(fig)

    annual_corr_columns = [TIME_TARGET] + factor_columns
    annual_corr_columns = [column for column in annual_corr_columns if column in annual.columns]
    if len(annual_corr_columns) > 1:
        annual_corr = annual[annual_corr_columns].corr(numeric_only=True)
        annual_corr.to_csv(REPORTS_DIR / "annual_feature_correlation_matrix.csv")
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(annual_corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
        ax.set_title("Annual target and factor correlation matrix")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "annual_feature_correlation_matrix.png", dpi=180)
        plt.close(fig)

    save_outlier_report(df)
    log(f"EDA figures saved to: {FIGURES_DIR}")


def save_outlier_report(df: pd.DataFrame) -> None:
    numeric_columns = [
        TARGET,
        "km_driven",
        "ex_showroom_price",
        "price_to_showroom_ratio",
    ]
    numeric_columns = [column for column in numeric_columns if column in df.columns]
    rows = []
    for column in numeric_columns:
        series = df[column].replace([np.inf, -np.inf], np.nan).dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]
        rows.append(
            {
                "feature": column,
                "n": int(series.shape[0]),
                "q1": q1,
                "median": float(series.median()),
                "q3": q3,
                "iqr_lower_bound": float(lower),
                "iqr_upper_bound": float(upper),
                "outlier_count": int(outliers.shape[0]),
                "outlier_share": float(outliers.shape[0] / series.shape[0]),
            }
        )
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "outlier_report.csv", index=False)


def save_project_documentation_artifacts(df: pd.DataFrame, annual: pd.DataFrame, config: ForecastConfig) -> None:
    feature_rows = [
        {"feature": TARGET, "role": "target", "description": "Selling price of a used motorcycle."},
        {"feature": "year", "role": "time/factor", "description": "Motorcycle production year; used as annual period proxy."},
        {"feature": "km_driven", "role": "factor", "description": "Mileage of the motorcycle."},
        {"feature": "ex_showroom_price", "role": "factor", "description": "Original showroom price when available."},
        {"feature": "age_at_dataset_end", "role": "engineered_factor", "description": "Approximate age calculated from the latest year in the dataset."},
        {"feature": "brand", "role": "engineered_factor", "description": "First token of motorcycle name."},
        {"feature": "model_family", "role": "engineered_factor", "description": "First two tokens of motorcycle name."},
        {"feature": "seller_type", "role": "factor", "description": "Seller category."},
        {"feature": "owner", "role": "factor", "description": "Ownership history category."},
        {"feature": "log_km_driven", "role": "engineered_factor", "description": "Log-transformed mileage."},
        {"feature": "price_to_showroom_ratio", "role": "engineered_factor", "description": "Observed selling price divided by showroom price."},
        {"feature": TIME_TARGET, "role": "time_series_target", "description": "Annual median selling price used for time-series models."},
        {"feature": "price_lag_1...price_lag_n", "role": "lag_factor", "description": "Lagged annual target values for ML forecasting."},
        {"feature": "price_roll_mean_n", "role": "rolling_factor", "description": "Rolling mean of previous annual target values."},
        {"feature": "price_roll_std_n", "role": "rolling_factor", "description": "Rolling standard deviation of previous annual target values."},
    ]
    pd.DataFrame(feature_rows).to_csv(REPORTS_DIR / "feature_dictionary.csv", index=False)

    assumptions = pd.DataFrame(
        [
            {
                "topic": "time_index",
                "assumption": (
                    "The Kaggle dataset has no actual sale date. The production year is used as "
                    "the available period proxy for rolling validation and annual time-series aggregation."
                ),
            },
            {
                "topic": "forecast_horizons",
                "assumption": f"Forecast horizons are interpreted as year-based periods: {config.horizons}.",
            },
            {
                "topic": "stationarity",
                "assumption": (
                    "Several transformations are tested with the Augmented Dickey-Fuller test; "
                    "the best candidate is saved for reporting."
                ),
            },
            {
                "topic": "model_comparison",
                "assumption": "All models are compared with RMSE, MAE, and MAPE by horizon.",
            },
        ]
    )
    assumptions.to_csv(REPORTS_DIR / "modeling_assumptions.csv", index=False)

    compliance_rows = [
        {"requirement": "Kaggle dataset", "artifact": f"{DATASET_SLUG}; data/raw/{RAW_DATASET_NAME}", "status": "implemented"},
        {"requirement": "Python implementation", "artifact": "src/main.py", "status": "implemented"},
        {"requirement": "At least 4 ML methods", "artifact": "Ridge, Elastic Net, KNN, Random Forest, Gradient Boosting, MLP", "status": "implemented"},
        {"requirement": "At least 2 econometric methods", "artifact": "ARIMA, ETS", "status": "implemented"},
        {"requirement": "Stationarity analysis", "artifact": "reports/stationarity_tests.csv", "status": "implemented"},
        {"requirement": "Stationary transformation", "artifact": "data/processed/stationary_target_series.csv", "status": "implemented"},
        {"requirement": "Horizons 1,3,6,9,12,24", "artifact": "reports/metrics_by_horizon.csv", "status": "implemented"},
        {"requirement": "RMSE, MAE, MAPE", "artifact": "reports/metrics_by_horizon.csv", "status": "implemented"},
        {"requirement": "Rolling-window validation", "artifact": "evaluate_listing_level_forecasts; evaluate_ml_forecasts; evaluate_econometric_forecasts", "status": "implemented"},
        {"requirement": "Target dynamics diagram", "artifact": "reports/figures/target_dynamics.png", "status": "implemented"},
        {"requirement": "Factor dynamics diagrams", "artifact": "reports/figures/factor_dynamics.png", "status": "implemented"},
        {"requirement": "Correlograms", "artifact": "reports/figures/acf_pacf_target.png; reports/figures/*correlation_matrix.png", "status": "implemented"},
        {"requirement": "Forecast diagram", "artifact": "reports/figures/forecast_horizon_*.png", "status": "implemented"},
        {"requirement": "Feature importance", "artifact": "reports/feature_importance.csv; reports/figures/feature_importance.png", "status": "implemented"},
        {"requirement": "Outlier analysis", "artifact": "reports/outlier_report.csv", "status": "implemented"},
        {"requirement": "Feature identification", "artifact": "reports/feature_dictionary.csv", "status": "implemented"},
        {"requirement": "Assumptions and limitations", "artifact": "reports/modeling_assumptions.csv", "status": "implemented"},
    ]
    pd.DataFrame(compliance_rows).to_csv(REPORTS_DIR / "tz_compliance_checklist.csv", index=False)


def make_supervised_frame(annual: pd.DataFrame, horizon: int, max_lag: int) -> tuple[pd.DataFrame, pd.Series]:
    frame = annual.copy()
    for lag in range(1, max_lag + 1):
        frame[f"price_lag_{lag}"] = frame[TIME_TARGET].shift(lag)

    for window in [3, 5]:
        shifted = frame[TIME_TARGET].shift(1)
        frame[f"price_roll_mean_{window}"] = shifted.rolling(window=window, min_periods=2).mean()
        frame[f"price_roll_std_{window}"] = shifted.rolling(window=window, min_periods=2).std()

    frame["price_growth_1"] = frame[TIME_TARGET].pct_change()
    frame["price_diff_1"] = frame[TIME_TARGET].diff()
    frame["trend"] = np.arange(len(frame), dtype=float)
    frame["target_horizon"] = frame[TIME_TARGET].shift(-horizon)

    excluded = {TIME_TARGET, "mean_selling_price", "target_horizon"}
    feature_columns = [column for column in frame.columns if column not in excluded]
    dataset = frame[feature_columns + ["target_horizon"]].replace([np.inf, -np.inf], np.nan).dropna()
    return dataset[feature_columns], dataset["target_horizon"]


def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    y_true_arr = np.asarray(list(y_true), dtype=float)
    y_pred_arr = np.asarray(list(y_pred), dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    denom = np.maximum(np.abs(y_true_arr), 1e-8)
    mape = float(np.mean(np.abs((y_true_arr - y_pred_arr) / denom)) * 100)
    return {"rmse": rmse, "mae": mae, "mape": mape}


def make_scaled_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def ml_model_grids(train_size: int) -> dict[str, tuple[Pipeline, dict[str, list[object]]]]:
    max_neighbors = max(1, min(3, train_size // 4))
    neighbors = sorted({value for value in [1, 2, 3, 5] if value <= max_neighbors})
    if not neighbors:
        neighbors = [1]

    return {
        "ridge": (
            make_scaled_pipeline(Ridge(random_state=RANDOM_STATE)),
            {"model__alpha": [0.1, 1.0, 10.0, 50.0]},
        ),
        "elastic_net": (
            make_scaled_pipeline(ElasticNet(random_state=RANDOM_STATE, max_iter=20_000)),
            {"model__alpha": [0.001, 0.01, 0.1, 1.0], "model__l1_ratio": [0.2, 0.5, 0.8]},
        ),
        "knn": (
            make_scaled_pipeline(KNeighborsRegressor()),
            {"model__n_neighbors": neighbors, "model__weights": ["uniform", "distance"]},
        ),
        "random_forest": (
            make_scaled_pipeline(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)),
            {"model__n_estimators": [100, 200], "model__max_depth": [2, 4, None]},
        ),
        "gradient_boosting": (
            make_scaled_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE)),
            {"model__n_estimators": [60, 120], "model__learning_rate": [0.03, 0.08], "model__max_depth": [2, 3]},
        ),
        "mlp": (
            make_scaled_pipeline(
                MLPRegressor(
                    random_state=RANDOM_STATE,
                    solver="lbfgs",
                    max_iter=1_000,
                    early_stopping=False,
                )
            ),
            {"model__hidden_layer_sizes": [(8,), (16,), (16, 8)], "model__alpha": [0.0001, 0.01]},
        ),
    }


def fit_best_estimator(
    name: str,
    pipeline: Pipeline,
    grid: dict[str, list[object]],
    X: pd.DataFrame,
    y: pd.Series,
    n_jobs: int = 1,
) -> Pipeline:
    def fit_default() -> Pipeline:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pipeline.fit(X, y)

    if len(X) < 6:
        return fit_default()

    n_splits = min(3, max(2, len(X) // 4))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    search = GridSearchCV(
        pipeline,
        grid,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        n_jobs=n_jobs,
        error_score=np.nan,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            log(f"Grid search: {name}, samples={len(X)}, cv_splits={n_splits}")
            search.fit(X, y)
        except ValueError as exc:
            log(f"Grid search failed for {name}; fitting default estimator. Reason: {short_error(exc)}")
            return fit_default()

    if np.isnan(search.best_score_):
        log(f"Grid search failed for {name}; fitting default estimator.")
        return fit_default()
    log(f"Grid search done: {name}, best_score={search.best_score_:.4f}")
    return search.best_estimator_


def short_error(exc: BaseException) -> str:
    message = str(exc).strip().splitlines()
    return message[0] if message else exc.__class__.__name__


def evaluate_ml_forecasts(annual: pd.DataFrame, config: ForecastConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("Starting machine-learning rolling forecasts")
    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []

    for horizon in config.horizons:
        log(f"ML horizon={horizon}: preparing supervised frame")
        effective_max_lag = min(config.max_lag, max(1, len(annual) - horizon - config.min_train_size - 2))
        X, y = make_supervised_frame(annual, horizon=horizon, max_lag=effective_max_lag)
        effective_min_train_size = min(config.min_train_size, max(3, len(X) // 2))
        if len(X) <= effective_min_train_size + 1:
            log(f"Skipping ML horizon={horizon}: not enough supervised observations ({len(X)}).")
            continue

        total_origins = len(X) - effective_min_train_size
        log(
            f"ML horizon={horizon}: observations={len(X)}, max_lag={effective_max_lag}, "
            f"initial_train={effective_min_train_size}, rolling_origins={total_origins}"
        )
        origin_index = X.index
        per_model_predictions: dict[str, list[float]] = {name: [] for name in ml_model_grids(config.min_train_size)}
        per_model_actuals: dict[str, list[float]] = {name: [] for name in ml_model_grids(config.min_train_size)}

        for test_pos in range(effective_min_train_size, len(X)):
            origin_no = test_pos - effective_min_train_size + 1
            X_train, y_train = X.iloc[:test_pos], y.iloc[:test_pos]
            X_test, y_test = X.iloc[[test_pos]], y.iloc[test_pos]
            y_train_model = np.log1p(y_train)
            models = ml_model_grids(len(X_train))
            log(
                f"ML horizon={horizon}: origin {origin_no}/{total_origins}, "
                f"period={origin_index[test_pos].date()}, train_size={len(X_train)}"
            )

            for model_name, (pipeline, grid) in models.items():
                try:
                    log(f"ML horizon={horizon}: fitting {model_name}")
                    estimator = fit_best_estimator(model_name, pipeline, grid, X_train, y_train_model, n_jobs=config.n_jobs)
                    prediction = float(np.expm1(estimator.predict(X_test)[0]))
                    prediction = max(prediction, 1.0)
                    log(f"ML horizon={horizon}: {model_name} prediction={prediction:.2f}")
                except Exception as exc:
                    log(
                        f"Model {model_name} failed at horizon={horizon}, "
                        f"origin={origin_index[test_pos].date()}: {short_error(exc)}"
                    )
                    continue

                per_model_predictions.setdefault(model_name, []).append(prediction)
                per_model_actuals.setdefault(model_name, []).append(float(y_test))
                prediction_rows.append(
                    {
                        "model_family": "machine_learning",
                        "model": model_name,
                        "horizon": horizon,
                        "origin_period": origin_index[test_pos],
                        "target_period": origin_index[test_pos] + pd.DateOffset(years=horizon),
                        "y_true": float(y_test),
                        "y_pred": prediction,
                    }
                )

        for model_name, preds in per_model_predictions.items():
            actuals = per_model_actuals.get(model_name, [])
            if preds and actuals:
                row = {
                    "model_family": "machine_learning",
                    "model": model_name,
                    "horizon": horizon,
                    "n_predictions": len(preds),
                }
                row.update(regression_metrics(actuals, preds))
                metric_rows.append(row)
        log(f"ML horizon={horizon}: finished")

    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def make_listing_preprocessor(feature_columns: list[str], X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = [column for column in feature_columns if pd.api.types.is_numeric_dtype(X[column])]
    categorical_features = [column for column in feature_columns if column not in numeric_features]

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", encoder)]),
                categorical_features,
            ),
        ]
    )


def make_listing_model(model_name: str, train_size: int, feature_columns: list[str], X: pd.DataFrame) -> Pipeline:
    max_neighbors = max(1, min(7, train_size // 3))
    model_specs = {
        "ridge": Ridge(alpha=10.0, random_state=RANDOM_STATE),
        "elastic_net": ElasticNet(alpha=0.01, l1_ratio=0.2, random_state=RANDOM_STATE, max_iter=20_000),
        "knn": KNeighborsRegressor(n_neighbors=max_neighbors, weights="distance"),
        "random_forest": RandomForestRegressor(
            n_estimators=350,
            max_depth=None,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
        "mlp": MLPRegressor(
            hidden_layer_sizes=(32, 16),
            alpha=0.01,
            solver="lbfgs",
            max_iter=1_500,
            random_state=RANDOM_STATE,
            early_stopping=False,
        ),
    }
    return Pipeline(
        steps=[
            ("preprocessor", make_listing_preprocessor(feature_columns, X)),
            ("model", model_specs[model_name]),
        ]
    )


def listing_feature_columns(df: pd.DataFrame) -> list[str]:
    candidates = [
        "year",
        "km_driven",
        "log_km_driven",
        "ex_showroom_price",
        "age_at_dataset_end",
        "name",
        "brand",
        "model_family",
        "seller_type",
        "owner",
    ]
    return [column for column in candidates if column in df.columns]


def predict_depreciation_ratio(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    train = train_df.dropna(subset=["ex_showroom_price"]).copy()
    train = train[train["ex_showroom_price"] > 0]
    if train.empty:
        return np.repeat(float(train_df[TARGET].median()), len(test_df))

    train["depreciation_ratio"] = (train[TARGET] / train["ex_showroom_price"]).clip(0.03, 1.5)
    global_ratio = float(train["depreciation_ratio"].median())
    group_maps = []
    for group_columns in [["name", "owner"], ["model_family", "owner"], ["brand", "owner"], ["model_family"], ["brand"]]:
        if all(column in train.columns for column in group_columns):
            group_maps.append((group_columns, train.groupby(group_columns)["depreciation_ratio"].median()))

    predictions = []
    fallback_price = float(train_df[TARGET].median())
    for _, row in test_df.iterrows():
        showroom_price = row.get("ex_showroom_price", np.nan)
        if pd.isna(showroom_price) or showroom_price <= 0:
            predictions.append(fallback_price)
            continue

        ratio = global_ratio
        for group_columns, mapping in group_maps:
            key_values = tuple(row[column] for column in group_columns)
            key = key_values[0] if len(key_values) == 1 else key_values
            if key in mapping.index:
                ratio = float(mapping.loc[key])
                break
        predictions.append(float(showroom_price) * ratio)

    return np.maximum(np.asarray(predictions, dtype=float), 1.0)


def listing_model_family(model_name: str) -> str:
    if model_name == "depreciation_ratio":
        return "feature_engineered"
    return "listing_level_ml"


def evaluate_listing_level_forecasts(
    df: pd.DataFrame,
    config: ForecastConfig,
    min_train_records: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("Starting listing-level direct rolling forecasts")
    feature_columns = listing_feature_columns(df)
    model_names = ["depreciation_ratio", "ridge", "elastic_net", "knn", "random_forest", "gradient_boosting"]
    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []

    min_year = int(df["year"].min())
    max_year = int(df["year"].max())
    indexed_df = df.copy()
    indexed_df["record_id"] = indexed_df.index

    for horizon in config.horizons:
        log(f"Listing-level horizon={horizon}: preparing rolling yearly splits")
        per_model_predictions: dict[str, list[float]] = {name: [] for name in model_names}
        per_model_actuals: dict[str, list[float]] = {name: [] for name in model_names}

        origin_years = list(range(min_year + config.min_train_size - 1, max_year - horizon + 1))
        valid_origins = []
        for origin_year in origin_years:
            train_df = indexed_df[indexed_df["year"] <= origin_year]
            test_df = indexed_df[indexed_df["year"] == origin_year + horizon]
            if len(train_df) >= min_train_records and not test_df.empty:
                valid_origins.append(origin_year)

        if not valid_origins:
            log(f"Skipping listing-level horizon={horizon}: no valid rolling splits")
            continue

        for origin_no, origin_year in enumerate(valid_origins, start=1):
            train_df = indexed_df[indexed_df["year"] <= origin_year]
            test_df = indexed_df[indexed_df["year"] == origin_year + horizon]
            X_train = train_df[feature_columns]
            y_train_log = np.log1p(train_df[TARGET])
            X_test = test_df[feature_columns]
            y_test = test_df[TARGET]
            log(
                f"Listing-level horizon={horizon}: origin {origin_no}/{len(valid_origins)}, "
                f"train<= {origin_year}, test_year={origin_year + horizon}, "
                f"train_size={len(train_df)}, test_size={len(test_df)}"
            )

            for model_name in model_names:
                try:
                    if model_name == "depreciation_ratio":
                        log(f"Listing-level horizon={horizon}: fitting depreciation_ratio")
                        predictions = predict_depreciation_ratio(train_df, test_df)
                    else:
                        log(f"Listing-level horizon={horizon}: fitting {model_name}")
                        model = make_listing_model(model_name, len(train_df), feature_columns, X_train)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            model.fit(X_train, y_train_log)
                        predictions = np.expm1(model.predict(X_test))
                        predictions = np.maximum(predictions, 1.0)
                    log(
                        f"Listing-level horizon={horizon}: {model_name} "
                        f"median_prediction={float(np.median(predictions)):.2f}"
                    )
                except Exception as exc:
                    log(
                        f"Listing-level model {model_name} failed at horizon={horizon}, "
                        f"origin={origin_year}: {short_error(exc)}"
                    )
                    continue

                per_model_predictions[model_name].extend(predictions.tolist())
                per_model_actuals[model_name].extend(y_test.tolist())
                for record_id, actual, prediction in zip(test_df["record_id"], y_test, predictions):
                    prediction_rows.append(
                        {
                            "model_family": listing_model_family(model_name),
                            "model": model_name,
                            "horizon": horizon,
                            "origin_period": pd.Timestamp(year=origin_year, month=1, day=1),
                            "target_period": pd.Timestamp(year=origin_year + horizon, month=1, day=1),
                            "record_id": int(record_id),
                            "y_true": float(actual),
                            "y_pred": float(prediction),
                        }
                    )

        for model_name, preds in per_model_predictions.items():
            actuals = per_model_actuals[model_name]
            if preds and actuals:
                row = {
                    "model_family": listing_model_family(model_name),
                    "model": model_name,
                    "horizon": horizon,
                    "n_predictions": len(preds),
                }
                row.update(regression_metrics(actuals, preds))
                metric_rows.append(row)
        log(f"Listing-level horizon={horizon}: finished")

    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def arima_forecast(train: pd.Series, horizon: int) -> float:
    candidate_orders = [(1, 1, 1), (1, 1, 0), (0, 1, 1)]
    for order in candidate_orders:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                log(f"ARIMA trying order={order}, samples={len(train)}, horizon={horizon}")
                result = ARIMA(train, order=order, enforce_stationarity=False, enforce_invertibility=False).fit(
                    cov_type="none",
                    method_kwargs={"maxiter": 50},
                )
            return float(np.asarray(result.forecast(steps=horizon))[-1])
        except Exception:
            log(f"ARIMA order={order} failed; trying next order")
            continue
    log("ARIMA fallback: using last observed value")
    return float(train.iloc[-1])


def ets_forecast(train: pd.Series, horizon: int) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            log(f"ETS trying damped trend, samples={len(train)}, horizon={horizon}")
            model = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal=None).fit(optimized=True)
        return float(np.asarray(model.forecast(horizon))[-1])
    except Exception:
        try:
            log("ETS damped trend failed; trying simple exponential smoothing")
            model = SimpleExpSmoothing(train).fit(optimized=True)
            return float(np.asarray(model.forecast(horizon))[-1])
        except Exception:
            log("ETS fallback: using last observed value")
            return float(train.iloc[-1])


def evaluate_econometric_forecasts(annual: pd.DataFrame, config: ForecastConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("Starting econometric rolling forecasts")
    y = annual[TIME_TARGET].astype(float)
    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    forecast_functions = {
        "arima": arima_forecast,
        "ets": ets_forecast,
    }

    for horizon in config.horizons:
        per_model_predictions: dict[str, list[float]] = {name: [] for name in forecast_functions}
        per_model_actuals: dict[str, list[float]] = {name: [] for name in forecast_functions}

        max_origin_exclusive = len(y) - horizon + 1
        effective_min_train_size = min(config.min_train_size, max(3, max_origin_exclusive // 2))
        if max_origin_exclusive <= effective_min_train_size:
            log(f"Skipping econometric horizon={horizon}: not enough observations.")
            continue

        total_origins = max_origin_exclusive - effective_min_train_size
        log(
            f"Econometric horizon={horizon}: initial_train={effective_min_train_size}, "
            f"rolling_origins={total_origins}"
        )
        for origin_pos in range(effective_min_train_size, max_origin_exclusive):
            origin_no = origin_pos - effective_min_train_size + 1
            train = y.iloc[:origin_pos]
            actual = float(y.iloc[origin_pos + horizon - 1])
            origin_period = y.index[origin_pos - 1]
            target_period = y.index[origin_pos + horizon - 1]
            log(
                f"Econometric horizon={horizon}: origin {origin_no}/{total_origins}, "
                f"period={origin_period.date()}, train_size={len(train)}"
            )

            for model_name, forecast_function in forecast_functions.items():
                log(f"Econometric horizon={horizon}: fitting {model_name}")
                prediction = forecast_function(train, horizon)
                log(f"Econometric horizon={horizon}: {model_name} prediction={prediction:.2f}")
                per_model_predictions[model_name].append(prediction)
                per_model_actuals[model_name].append(actual)
                prediction_rows.append(
                    {
                        "model_family": "econometric",
                        "model": model_name,
                        "horizon": horizon,
                        "origin_period": origin_period,
                        "target_period": target_period,
                        "y_true": actual,
                        "y_pred": prediction,
                    }
                )

        for model_name, preds in per_model_predictions.items():
            actuals = per_model_actuals[model_name]
            if preds:
                row = {
                    "model_family": "econometric",
                    "model": model_name,
                    "horizon": horizon,
                    "n_predictions": len(preds),
                }
                row.update(regression_metrics(actuals, preds))
                metric_rows.append(row)
        log(f"Econometric horizon={horizon}: finished")

    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def train_individual_price_model(df: pd.DataFrame) -> None:
    log("Training listing-level Random Forest model for feature importance")
    feature_columns = listing_feature_columns(df)
    X = df[feature_columns]
    y = df[TARGET]

    numeric_features = [column for column in feature_columns if pd.api.types.is_numeric_dtype(X[column])]
    categorical_features = [column for column in feature_columns if column not in numeric_features]

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", encoder)]), categorical_features),
        ]
    )
    base_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=500,
                    max_depth=None,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )
    model = TransformedTargetRegressor(regressor=base_model, func=np.log1p, inverse_func=np.expm1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    log(f"Listing-level model: train_size={len(X_train)}, test_size={len(X_test)}")
    model.fit(X_train, y_train)
    log("Listing-level model fitted; calculating test metrics")
    predictions = model.predict(X_test)
    metric_row = regression_metrics(y_test, predictions)
    pd.DataFrame([{**{"model": "individual_random_forest", "n_test": len(y_test)}, **metric_row}]).to_csv(
        REPORTS_DIR / "individual_price_model_metrics.csv",
        index=False,
    )

    log("Calculating permutation feature importance")
    importance = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_percentage_error",
        n_jobs=1,
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance_mean": importance.importances_mean,
                "importance_std": importance.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=importance_df.head(12), x="importance_mean", y="feature", ax=ax, color="#4C78A8")
    ax.set_title("Permutation feature importance for listing-level price model")
    ax.set_xlabel("Increase in MAPE after permutation")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=180)
    plt.close(fig)

    joblib.dump(model, MODELS_DIR / "individual_price_random_forest.joblib")
    log(f"Listing-level model saved to: {MODELS_DIR / 'individual_price_random_forest.joblib'}")


def save_forecast_figures(predictions: pd.DataFrame) -> None:
    if predictions.empty:
        return

    log("Saving forecast comparison figures")
    metric_rows = []
    for (family, model, horizon), group in predictions.groupby(["model_family", "model", "horizon"]):
        metric_rows.append(
            {
                "model_family": family,
                "model": model,
                "horizon": horizon,
                **regression_metrics(group["y_true"], group["y_pred"]),
            }
        )
    metrics = pd.DataFrame(metric_rows)

    for horizon in sorted(predictions["horizon"].unique()):
        horizon_predictions = predictions[predictions["horizon"] == horizon].copy()
        best_models = (
            metrics[metrics["horizon"] == horizon]
            .sort_values("mape")
            .head(4)[["model_family", "model"]]
            .itertuples(index=False, name=None)
        )
        best_keys = set(best_models)
        horizon_predictions = horizon_predictions[
            horizon_predictions[["model_family", "model"]].apply(tuple, axis=1).isin(best_keys)
        ]
        if horizon_predictions.empty:
            continue

        plot_data = (
            horizon_predictions.groupby(["model_family", "model", "target_period"], as_index=False)
            .agg(y_true=("y_true", "median"), y_pred=("y_pred", "median"))
            .sort_values("target_period")
        )

        fig, ax = plt.subplots(figsize=(12, 5))
        actual = plot_data.drop_duplicates("target_period").sort_values("target_period")
        ax.plot(actual["target_period"], actual["y_true"], label="actual", color="black", linewidth=2)
        for (family, model), group in plot_data.groupby(["model_family", "model"]):
            group = group.sort_values("target_period")
            ax.plot(group["target_period"], group["y_pred"], marker="o", linewidth=1.5, label=f"{family}:{model}")
        ax.set_title(f"Forecast comparison, horizon={horizon}")
        ax.set_xlabel("Target period")
        ax.set_ylabel("Median selling price")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"forecast_horizon_{horizon}.png", dpi=180)
        plt.close(fig)
    log(f"Forecast figures saved to: {FIGURES_DIR}")


def run_pipeline(args: argparse.Namespace) -> None:
    log("Pipeline started")
    ensure_directories()
    data_path = resolve_data_path(args.data_path, args.force_download)
    config = ForecastConfig(
        horizons=tuple(int(value.strip()) for value in args.horizons.split(",") if value.strip()),
        min_train_size=args.min_train_size,
        max_lag=args.max_lag,
        n_jobs=args.n_jobs,
    )

    df = load_and_clean_data(data_path)
    annual = build_annual_time_series(df)

    df.to_csv(PROCESSED_DIR / "clean_motorcycles.csv", index=False)
    annual.to_csv(PROCESSED_DIR / "annual_motorcycle_prices.csv")

    log(f"Rows after cleaning: {len(df)}")
    log(f"Annual time-series periods: {len(annual)} ({annual.index.min().year}-{annual.index.max().year})")

    stationarity = run_stationarity_analysis(annual)
    log("Stationarity tests:")
    print(stationarity.to_string(index=False), flush=True)

    save_project_documentation_artifacts(df, annual, config)
    save_eda_figures(df, annual)
    train_individual_price_model(df)

    listing_metrics, listing_predictions = evaluate_listing_level_forecasts(df, config)
    ml_metrics, ml_predictions = evaluate_ml_forecasts(annual, config)
    econ_metrics, econ_predictions = evaluate_econometric_forecasts(annual, config)

    metrics = pd.concat([listing_metrics, ml_metrics, econ_metrics], ignore_index=True)
    predictions = pd.concat([listing_predictions, ml_predictions, econ_predictions], ignore_index=True)

    if metrics.empty:
        raise RuntimeError(
            "No forecast metrics were produced. Try reducing --min-train-size, --max-lag, "
            "or the list of horizons."
        )

    metrics = metrics.sort_values(["horizon", "mape", "rmse"]).reset_index(drop=True)
    metrics.to_csv(REPORTS_DIR / "metrics_by_horizon.csv", index=False)
    predictions.to_csv(REPORTS_DIR / "predictions_by_horizon.csv", index=False)
    if not listing_metrics.empty:
        listing_metrics.sort_values(["horizon", "mape", "rmse"]).to_csv(
            REPORTS_DIR / "listing_level_metrics_by_horizon.csv",
            index=False,
        )
    if not ml_metrics.empty:
        ml_metrics.sort_values(["horizon", "mape", "rmse"]).to_csv(
            REPORTS_DIR / "annual_ml_metrics_by_horizon.csv",
            index=False,
        )
    if not econ_metrics.empty:
        econ_metrics.sort_values(["horizon", "mape", "rmse"]).to_csv(
            REPORTS_DIR / "econometric_metrics_by_horizon.csv",
            index=False,
        )

    save_forecast_figures(predictions)

    best = metrics.groupby("horizon").head(1)[["horizon", "model_family", "model", "rmse", "mae", "mape"]]
    log("Best models by horizon:")
    print(best.to_string(index=False), flush=True)
    log(f"Reports saved to: {REPORTS_DIR}")
    log("Pipeline finished")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Used motorcycle price forecasting pipeline.")
    parser.add_argument("--data-path", default=None, help="Path to BIKE DETAILS.csv. If omitted, Kaggle download is used.")
    parser.add_argument("--force-download", action="store_true", help="Download Kaggle dataset even if raw CSV already exists.")
    parser.add_argument("--horizons", default="1,3,6,9,12,24", help="Comma-separated forecast horizons.")
    parser.add_argument("--min-train-size", type=int, default=8, help="Initial expanding-window train size.")
    parser.add_argument("--max-lag", type=int, default=6, help="Maximum target lag used by ML forecasting models.")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel jobs for inner grid search. Keep 1 on small datasets.")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
