"""Train the tabular price baseline without touching the external hold-out set.

The visual branch is deliberately not fitted on listing prices here.  It is
combined with the selected tabular model later and evaluated only on separately
collected external listings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.price_features import MODEL_CATEGORICAL_COLUMNS, MODEL_FEATURE_COLUMNS, MODEL_NUMERIC_COLUMNS, to_model_feature_row


RAW_DATASET_PATH = ROOT_DIR / "data" / "raw" / "used_cars_hf.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
BASELINE_MODEL_PATH = ARTIFACTS_DIR / "models" / "price" / "baseline_price_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics" / "price" / "price_metrics.json"
COMPARISON_PATH = ARTIFACTS_DIR / "metrics" / "price" / "price_model_comparison.csv"
FEATURE_IMPORTANCE_PATH = ARTIFACTS_DIR / "metrics" / "price" / "feature_importance.csv"
FEATURE_IMPORTANCE_PLOT_PATH = ARTIFACTS_DIR / "figures" / "price" / "feature_importance.png"
ACTUAL_VS_PREDICTED_PLOT_PATH = ARTIFACTS_DIR / "figures" / "price" / "actual_vs_predicted.png"

RANDOM_STATE = 42
OUTER_TEST_SIZE = 0.20
CALIBRATION_SHARE_OF_TRAIN = 0.20
CV_FOLDS = 5
INTERVAL_COVERAGE = 0.95
SEARCH_JOBS = 4

TARGET_SEGMENTS = {
    ("Kia", "Rio"): (2017, 2020),
    ("Hyundai", "Solaris"): (2017, 2020),
    ("Toyota", "Camry"): (2014, 2018),
}

# The source does not contain a stable vehicle identifier such as a VIN.  A
# deterministic business key is therefore used only to remove records that
# are exact repeats of the same published listing attributes.  Near-duplicates
# (for example, a changed price for the same car) are deliberately retained:
# without an identifier they cannot be removed reliably.
DEDUPLICATION_COLUMNS = (
    "mark",
    "model",
    "year",
    "mileage",
    "price",
    "region",
    "owners",
    "gear_type",
    "engine",
    "transmission",
    "displacement",
    "body_type_type",
    "complectation",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение базовой модели по реальным ценам объявлений.")
    parser.add_argument("--source", type=Path, default=RAW_DATASET_PATH, help="CSV с реальными объявлениями.")
    parser.add_argument("--max-rows", type=int, default=None, help="Ограничить набор только для быстрого прогона.")
    return parser.parse_args()


def _target_mask(frame: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=frame.index)
    for (brand, model), (year_min, year_max) in TARGET_SEGMENTS.items():
        mask |= (
            frame["mark"].astype(str).str.casefold().eq(brand.casefold())
            & frame["model"].astype(str).str.casefold().eq(model.casefold())
            & frame["year"].between(year_min, year_max)
        )
    return mask


def load_real_listings(source_path: Path, max_rows: int | None = None) -> pd.DataFrame:
    if not source_path.is_file():
        raise FileNotFoundError(f"Не найден набор реальных объявлений: {source_path}")
    raw = pd.read_csv(
        source_path,
        usecols=lambda column: column in {
            "owners", "year", "price", "region", "mileage", "mark", "model", "complectation",
            "gear_type", "engine", "transmission", "displacement", "body_type_type",
        },
    )
    raw = raw.loc[_target_mask(raw)].copy()
    for column in ("price", "year", "mileage", "owners"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.loc[
        raw["price"].between(200_000, 12_000_000)
        & raw["year"].between(2014, 2020)
        & raw["mileage"].between(0, 500_000)
    ].copy()
    rows_before_deduplication = int(len(raw))
    raw = raw.drop_duplicates(subset=list(DEDUPLICATION_COLUMNS), keep="first").copy()
    duplicate_rows_removed = rows_before_deduplication - int(len(raw))
    records = [to_model_feature_row(row) | {"price": float(row["price"])} for row in raw.to_dict("records")]
    prepared = pd.DataFrame.from_records(records)
    prepared[MODEL_NUMERIC_COLUMNS] = prepared[MODEL_NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    prepared = prepared.dropna(subset=["price", "year", "mileage"])
    if max_rows:
        prepared = prepared.sample(n=min(max_rows, len(prepared)), random_state=RANDOM_STATE)
    if len(prepared) < 500:
        raise ValueError("После фильтрации осталось меньше 500 объявлений; обучение недопустимо.")
    prepared = prepared.reset_index(drop=True)
    prepared.attrs["preparation"] = {
        "rows_before_deduplication": rows_before_deduplication,
        "duplicate_rows_removed": duplicate_rows_removed,
        "deduplication_key": list(DEDUPLICATION_COLUMNS),
        "deduplication_note": (
            "Exact repeats are removed by the published-listing business key; "
            "near-duplicates cannot be resolved without a stable vehicle identifier."
        ),
    }
    return prepared


def segment_labels(frame: pd.DataFrame) -> pd.Series:
    return frame[["brand", "model"]].astype(str).agg("|".join, axis=1)


def build_preprocessor() -> ColumnTransformer:
    # Gradient Boosting requires a dense matrix; at this scale it also keeps a
    # single identical feature transformation for all four compared regressors.
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=4, sparse_output=False)),
                    ]
                ),
                MODEL_CATEGORICAL_COLUMNS,
            ),
            ("numeric", Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]), MODEL_NUMERIC_COLUMNS),
        ],
        sparse_threshold=0,
    )


def candidate_specs() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    return {
        "Ridge": (Ridge(), {"regressor__alpha": [1.0, 10.0, 30.0, 75.0]}),
        "RandomForest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "regressor__n_estimators": [180, 280],
                "regressor__min_samples_leaf": [1, 3],
                "regressor__max_features": [0.7, 1.0],
            },
        ),
        "ExtraTrees": (
            ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "regressor__n_estimators": [180, 280],
                "regressor__min_samples_leaf": [1, 3],
                "regressor__max_features": [0.7, 1.0],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "regressor__n_estimators": [150, 250],
                "regressor__learning_rate": [0.03, 0.06],
                "regressor__max_depth": [2, 3],
                "regressor__min_samples_leaf": [2, 4],
            },
        ),
    }


def build_pipeline(regressor: Any) -> Pipeline:
    return Pipeline(steps=[("preprocessor", build_preprocessor()), ("regressor", regressor)])


def evaluate_model(model: Pipeline, x_data: pd.DataFrame, y_data: pd.Series) -> tuple[dict[str, float], np.ndarray]:
    predictions = np.asarray(model.predict(x_data), dtype=float)
    return (
        {
            "mae": float(mean_absolute_error(y_data, predictions)),
            "rmse": float(root_mean_squared_error(y_data, predictions)),
            "mape": float(mean_absolute_percentage_error(y_data, predictions)),
            "r2": float(r2_score(y_data, predictions)),
        },
        predictions,
    )


def conformal_half_width(y_calibration: pd.Series, calibration_predictions: np.ndarray) -> float:
    residuals = np.abs(y_calibration.to_numpy(dtype=float) - calibration_predictions)
    # Finite-sample split-conformal quantile. `higher` prevents undercoverage
    # caused by rounding the quantile index down.
    level = min(1.0, np.ceil((len(residuals) + 1) * INTERVAL_COVERAGE) / len(residuals))
    return float(np.quantile(residuals, level, method="higher"))


def export_feature_importance(model: Pipeline) -> None:
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    feature_names = [str(name).replace("categorical__", "").replace("numeric__", "") for name in preprocessor.get_feature_names_out()]
    if hasattr(regressor, "feature_importances_"):
        importance = np.asarray(regressor.feature_importances_)
        kind = "tree_feature_importance"
    else:
        importance = np.abs(np.asarray(regressor.coef_).ravel())
        kind = "absolute_coefficient"
    frame = pd.DataFrame({"feature": feature_names, "importance": importance, "kind": kind}).sort_values("importance", ascending=False)
    frame.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    top = frame.head(20).sort_values("importance")
    figure, axis = plt.subplots(figsize=(11, 7))
    axis.barh(top["feature"], top["importance"], color="#bc5132")
    axis.set_title("Вклад признаков выбранной базовой модели")
    axis.set_xlabel(kind.replace("_", " "))
    figure.tight_layout()
    figure.savefig(FEATURE_IMPORTANCE_PLOT_PATH, dpi=180)
    plt.close(figure)


def export_actual_vs_predicted(y_test: pd.Series, predictions: np.ndarray) -> None:
    low = float(min(y_test.min(), predictions.min()))
    high = float(max(y_test.max(), predictions.max()))
    figure, axis = plt.subplots(figsize=(8, 8))
    axis.scatter(y_test, predictions, alpha=0.42, color="#bc5132", label="Базовая модель")
    axis.plot([low, high], [low, high], linestyle="--", color="#334155", label="Идеальное совпадение")
    axis.set_title("Фактическая и прогнозная цена на неизменяемом тесте")
    axis.set_xlabel("Фактическая цена, ₽")
    axis.set_ylabel("Прогноз, ₽")
    axis.legend()
    figure.tight_layout()
    figure.savefig(ACTUAL_VS_PREDICTED_PLOT_PATH, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    for directory in (BASELINE_MODEL_PATH.parent, METRICS_PATH.parent, FEATURE_IMPORTANCE_PLOT_PATH.parent):
        directory.mkdir(parents=True, exist_ok=True)

    dataset = load_real_listings(args.source, args.max_rows)
    preparation = dict(dataset.attrs.get("preparation", {}))
    x_all = dataset[MODEL_FEATURE_COLUMNS]
    y_all = dataset["price"]
    labels_all = segment_labels(dataset)
    x_outer_train, x_frozen_test, y_outer_train, y_frozen_test, labels_outer_train, _ = train_test_split(
        x_all, y_all, labels_all, test_size=OUTER_TEST_SIZE, random_state=RANDOM_STATE, stratify=labels_all
    )
    x_selection, x_calibration, y_selection, y_calibration, labels_selection, _ = train_test_split(
        x_outer_train,
        y_outer_train,
        labels_outer_train,
        test_size=CALIBRATION_SHARE_OF_TRAIN,
        random_state=RANDOM_STATE,
        stratify=labels_outer_train,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_splits = list(cv.split(x_selection, labels_selection))
    comparison: list[dict[str, Any]] = []
    fitted: dict[str, GridSearchCV] = {}
    for name, (regressor, parameter_grid) in candidate_specs().items():
        search = GridSearchCV(
            estimator=build_pipeline(regressor),
            param_grid=parameter_grid,
            scoring="neg_mean_absolute_error",
            cv=cv_splits,
            n_jobs=SEARCH_JOBS,
            refit=True,
            return_train_score=False,
        )
        search.fit(x_selection, y_selection)
        best_index = int(search.best_index_)
        comparison.append(
            {
                "model": name,
                "cv_mae_mean": float(-search.best_score_),
                "cv_mae_std": float(search.cv_results_["std_test_score"][best_index]),
                "best_parameters": search.best_params_,
                "parameter_combinations": int(len(search.cv_results_["params"])),
            }
        )
        fitted[name] = search

    comparison_frame = pd.DataFrame(comparison).sort_values("cv_mae_mean", ignore_index=True)
    comparison_frame.to_csv(COMPARISON_PATH, index=False)
    selected_name = str(comparison_frame.iloc[0]["model"])
    selected_model = fitted[selected_name].best_estimator_
    calibration_metrics, calibration_predictions = evaluate_model(selected_model, x_calibration, y_calibration)
    interval_half_width = conformal_half_width(y_calibration, calibration_predictions)
    frozen_metrics, frozen_predictions = evaluate_model(selected_model, x_frozen_test, y_frozen_test)
    frozen_interval_coverage = float(
        (np.abs(y_frozen_test.to_numpy(dtype=float) - frozen_predictions) <= interval_half_width).mean()
    )

    metadata = {
        "dataset_type": "real_listings_baseline",
        "source": "https://huggingface.co/datasets/imbalet/used_cars",
        "license": "MIT",
        "target": "published_price_rub",
        "scope": "Kia Rio 2017–2020; Hyundai Solaris 2017–2020; Toyota Camry 2014–2018",
        "selected_model": selected_name,
        "selection_metric": "5-fold CV MAE on selection partition",
        "random_state": RANDOM_STATE,
        "prediction_interval": {
            "method": "split-conformal absolute residual interval",
            "coverage": INTERVAL_COVERAGE,
            "half_width_rub": interval_half_width,
            "calibration_cases": int(len(y_calibration)),
            "frozen_test_coverage_percent": round(frozen_interval_coverage * 100, 2),
            "note": "The interval is calculated from absolute residuals on a separate calibration partition.",
        },
    }
    joblib.dump({"model": selected_model, "features": MODEL_FEATURE_COLUMNS, "metadata": metadata}, BASELINE_MODEL_PATH)
    export_feature_importance(selected_model)
    export_actual_vs_predicted(y_frozen_test, frozen_predictions)

    metrics = {
        "dataset": {
            "type": "real_listings",
            "source": metadata["source"],
            "license": metadata["license"],
            "target": metadata["target"],
            "rows_after_scope_filter": int(len(dataset)),
            "features": MODEL_FEATURE_COLUMNS,
            "scope": metadata["scope"],
            "random_state": RANDOM_STATE,
            "deduplication": preparation,
        },
        "protocol": {
            "outer_frozen_test": {"share": OUTER_TEST_SIZE, "cases": int(len(y_frozen_test)), "stratification": "brand and model"},
            "selection_partition": {
                "cases": int(len(y_selection)),
                "cross_validation": f"{CV_FOLDS}-fold stratified by brand and model",
                "search_workers": SEARCH_JOBS,
            },
            "calibration_partition": {"share_of_outer_train": CALIBRATION_SHARE_OF_TRAIN, "cases": int(len(y_calibration))},
            "selection_rule": "The candidate with the minimum mean CV MAE is selected before the frozen test is observed.",
        },
        "candidate_models": comparison_frame.to_dict(orient="records"),
        "selected_baseline_model": {
            "name": selected_name,
            "calibration_metrics": calibration_metrics,
            "frozen_test_metrics": frozen_metrics,
        },
        "prediction_interval": metadata["prediction_interval"],
        "functional_validation": {"status": "pending", "planned_cases": 30},
        "limitations": [
            "Published listing price is an asking price, not a completed transaction price.",
            "The monetary forecast uses structured vehicle characteristics; image analysis is reported separately.",
            "Only exterior condition visible in submitted photos is considered.",
        ],
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
