"""Compare the trained price model with a transparent price-only baseline.

The script uses an external set of real listings that was excluded from price
model training.  Unlike the discarded photo-price heuristic, the comparator
does not use detections: it is a hierarchical median for brand, model and year.
This makes the measured effect of the structured price model explicit and
reproducible.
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
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.price_features import MODEL_FEATURE_COLUMNS, to_model_feature_row
from ml.train_price_model import (
    CALIBRATION_SHARE_OF_TRAIN,
    OUTER_TEST_SIZE,
    RANDOM_STATE,
    load_real_listings,
    segment_labels,
)


DEFAULT_MANIFEST = ROOT_DIR / "data" / "manifests" / "external_validation_manifest.csv"
DEFAULT_MODEL = ROOT_DIR / "artifacts" / "models" / "price" / "baseline_price_model.joblib"
DEFAULT_RESULTS = ROOT_DIR / "artifacts" / "metrics" / "external_validation" / "price_model_vs_median.csv"
DEFAULT_SUMMARY = ROOT_DIR / "artifacts" / "metrics" / "external_validation" / "price_model_vs_median.json"
DEFAULT_FIGURE = ROOT_DIR / "artifacts" / "figures" / "external_validation" / "price_model_vs_median_mae.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Внешняя проверка модели стоимости против прозрачного медианного baseline."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def _selection_partition() -> pd.DataFrame:
    """Recreate only the selection partition used for model choice and fitting."""

    from sklearn.model_selection import train_test_split

    data = load_real_listings(ROOT_DIR / "data" / "raw" / "used_cars_hf.csv")
    labels = segment_labels(data)
    outer_train, _, _, _, outer_labels, _ = train_test_split(
        data,
        data["price"],
        labels,
        test_size=OUTER_TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    selection, _, _, _, _, _ = train_test_split(
        outer_train,
        outer_train["price"],
        outer_labels,
        test_size=CALIBRATION_SHARE_OF_TRAIN,
        random_state=RANDOM_STATE,
        stratify=outer_labels,
    )
    return selection.reset_index(drop=True)


def _hierarchical_median_predictor(selection: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    by_year = selection.groupby(["brand", "model", "year"], as_index=False)["price"].median()
    by_model = selection.groupby(["brand", "model"], as_index=False)["price"].median()
    return by_year, by_model, float(selection["price"].median())


def _predict_median(
    cases: pd.DataFrame,
    by_year: pd.DataFrame,
    by_model: pd.DataFrame,
    global_median: float,
) -> tuple[np.ndarray, list[str]]:
    year_lookup = {
        (str(row.brand), str(row.model), int(row.year)): float(row.price)
        for row in by_year.itertuples(index=False)
    }
    model_lookup = {
        (str(row.brand), str(row.model)): float(row.price)
        for row in by_model.itertuples(index=False)
    }
    predictions: list[float] = []
    levels: list[str] = []
    for row in cases.itertuples(index=False):
        key_year = (str(row.brand), str(row.model), int(row.year))
        key_model = (str(row.brand), str(row.model))
        if key_year in year_lookup:
            predictions.append(year_lookup[key_year])
            levels.append("brand_model_year")
        elif key_model in model_lookup:
            predictions.append(model_lookup[key_model])
            levels.append("brand_model")
        else:
            predictions.append(global_median)
            levels.append("global")
    return np.asarray(predictions, dtype=float), levels


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae_rub": round(float(mean_absolute_error(actual, predicted)), 2),
        "rmse_rub": round(float(root_mean_squared_error(actual, predicted)), 2),
        "mape_percent": round(float(mean_absolute_percentage_error(actual, predicted) * 100), 3),
    }


def _bootstrap_delta(
    model_abs_errors: np.ndarray,
    median_abs_errors: np.ndarray,
    samples: int,
) -> dict[str, float]:
    """Positive delta means that Gradient Boosting has lower MAE."""

    rng = np.random.default_rng(RANDOM_STATE)
    n_cases = len(model_abs_errors)
    sampled_indices = rng.integers(0, n_cases, size=(samples, n_cases))
    deltas = median_abs_errors[sampled_indices].mean(axis=1) - model_abs_errors[sampled_indices].mean(axis=1)
    return {
        "mae_reduction_rub": round(float(median_abs_errors.mean() - model_abs_errors.mean()), 2),
        "bootstrap_ci_95_low_rub": round(float(np.quantile(deltas, 0.025)), 2),
        "bootstrap_ci_95_high_rub": round(float(np.quantile(deltas, 0.975)), 2),
    }


def _predict_price_model(manifest: pd.DataFrame, artifact_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, dict) or "model" not in artifact or "features" not in artifact:
        raise ValueError("Артефакт ценовой модели имеет неподдерживаемый формат.")
    features = list(artifact["features"])
    if features != MODEL_FEATURE_COLUMNS:
        raise ValueError("Набор признаков артефакта не совпадает с текущей спецификацией модели.")
    rows = [to_model_feature_row(record) for record in manifest.to_dict(orient="records")]
    values = artifact["model"].predict(pd.DataFrame(rows, columns=features))
    metadata = artifact.get("metadata", {})
    return np.asarray(values, dtype=float), metadata if isinstance(metadata, dict) else {}


def _by_brand(frame: pd.DataFrame) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for brand, group in frame.groupby("brand", sort=True):
        actual = group["listed_price_rub"].to_numpy(dtype=float)
        model_prediction = group["gradient_boosting_prediction_rub"].to_numpy(dtype=float)
        median_prediction = group["median_baseline_prediction_rub"].to_numpy(dtype=float)
        result.append(
            {
                "brand": str(brand),
                "cases": int(len(group)),
                "gradient_boosting": _metrics(actual, model_prediction),
                "median_baseline": _metrics(actual, median_prediction),
                "mae_reduction_rub": round(
                    float(mean_absolute_error(actual, median_prediction) - mean_absolute_error(actual, model_prediction)), 2
                ),
            }
        )
    return result


def _plot(metrics: dict[str, dict[str, float]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Медианный\nbaseline", "Gradient\nBoosting"]
    values = [metrics["median_baseline"]["mae_rub"], metrics["gradient_boosting"]["mae_rub"]]
    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    bars = axis.bar(labels, values, color=["#7b8794", "#1f6f5f"], width=0.58)
    axis.set_title("Внешняя проверка на 30 реальных объявлениях")
    axis.set_ylabel("Средняя абсолютная ошибка, руб.")
    axis.set_ylim(0, max(values) * 1.22)
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.025,
            f"{value:,.0f}".replace(",", " "),
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    figure.text(
        0.5,
        0.01,
        "Цена объявления использована только как эталон внешней проверки.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(output, dpi=220)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if not args.manifest.is_file():
        raise SystemExit(f"Не найден внешний набор объявлений: {args.manifest}")
    if not args.model.is_file():
        raise SystemExit(f"Не найден артефакт ценовой модели: {args.model}")

    manifest = pd.read_csv(args.manifest)
    required = {"case_id", "brand", "model", "year", "listed_price_rub"}
    missing = required - set(manifest.columns)
    if missing:
        raise SystemExit(f"Во внешнем наборе отсутствуют столбцы: {', '.join(sorted(missing))}")
    manifest["listed_price_rub"] = pd.to_numeric(manifest["listed_price_rub"], errors="coerce")
    manifest = manifest.dropna(subset=["listed_price_rub"]).copy()
    if len(manifest) < 10:
        raise SystemExit("Для внешней проверки требуется не менее 10 объявлений с опубликованной ценой.")

    model_predictions, metadata = _predict_price_model(manifest, args.model)
    selection = _selection_partition()
    by_year, by_model, global_median = _hierarchical_median_predictor(selection)
    median_predictions, median_levels = _predict_median(manifest, by_year, by_model, global_median)

    results = manifest[["case_id", "brand", "model", "year", "listed_price_rub"]].copy()
    results["gradient_boosting_prediction_rub"] = np.rint(model_predictions).astype(int)
    results["median_baseline_prediction_rub"] = np.rint(median_predictions).astype(int)
    results["median_baseline_level"] = median_levels
    results["gradient_boosting_absolute_error_rub"] = (
        results["gradient_boosting_prediction_rub"] - results["listed_price_rub"]
    ).abs()
    results["median_baseline_absolute_error_rub"] = (
        results["median_baseline_prediction_rub"] - results["listed_price_rub"]
    ).abs()

    actual = results["listed_price_rub"].to_numpy(dtype=float)
    model_prediction = results["gradient_boosting_prediction_rub"].to_numpy(dtype=float)
    median_prediction = results["median_baseline_prediction_rub"].to_numpy(dtype=float)
    metrics = {
        "gradient_boosting": _metrics(actual, model_prediction),
        "median_baseline": _metrics(actual, median_prediction),
    }
    bootstrap = _bootstrap_delta(
        results["gradient_boosting_absolute_error_rub"].to_numpy(dtype=float),
        results["median_baseline_absolute_error_rub"].to_numpy(dtype=float),
        args.bootstrap_samples,
    )
    interval = metadata.get("prediction_interval", {})
    if isinstance(interval, dict) and isinstance(interval.get("half_width_rub"), (int, float)):
        half_width = float(interval["half_width_rub"])
        covered = np.abs(actual - model_prediction) <= half_width
        interval_summary: dict[str, Any] = {
            "method": interval.get("method"),
            "nominal_coverage": interval.get("coverage"),
            "half_width_rub": round(half_width, 2),
            "external_coverage_percent": round(float(covered.mean() * 100), 2),
        }
    else:
        interval_summary = {"status": "not_available"}

    provenance = {
        "cases_with_source_url": int(manifest.get("source_url", pd.Series(dtype=object)).fillna("").astype(str).str.strip().ne("").sum()),
        "cases_with_capture_date": int(manifest.get("captured_at", pd.Series(dtype=object)).fillna("").astype(str).str.strip().ne("").sum()),
        "note": (
            "The manifest preserves only source URLs and dates available in the retained user archive; "
            "missing values are not reconstructed from current marketplace pages."
        ),
    }
    summary: dict[str, Any] = {
        "protocol": {
            "external_cases": int(len(results)),
            "data_source": "30 manually collected public listings excluded from price-model training",
            "target": "published asking price in the listing",
            "model": "Gradient Boosting trained on structured vehicle parameters",
            "comparator": "hierarchical median by brand, model and year from the model-selection partition",
            "photos_used_for_price_prediction": False,
            "bootstrap_samples": int(args.bootstrap_samples),
        },
        "metrics": metrics,
        "comparison": bootstrap,
        "by_brand": _by_brand(results),
        "prediction_interval": interval_summary,
        "provenance": provenance,
        "limitations": [
            "The listed price is an asking price and does not prove the price of a completed deal.",
            "The external sample contains 30 listings and supports only a preliminary comparison.",
            "The visual module is not used to adjust the price in this experiment.",
        ],
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.results, index=False)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot(metrics, args.figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Таблица: {args.results}")
    print(f"Сводка: {args.summary}")
    print(f"Рисунок: {args.figure}")


if __name__ == "__main__":
    main()
