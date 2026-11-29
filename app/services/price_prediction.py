from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.config import Settings
from app.services.price_features import to_model_feature_row


BRAND_BASE_PRICE = {
    "toyota": 2_450_000,
    "hyundai": 1_700_000,
    "kia": 1_650_000,
    "lada": 850_000,
    "bmw": 3_800_000,
    "mercedes-benz": 4_100_000,
    "mercedes": 4_100_000,
    "audi": 3_300_000,
    "volkswagen": 1_900_000,
    "nissan": 1_650_000,
    "renault": 1_250_000,
    "skoda": 1_850_000,
    "ford": 1_500_000,
    "mazda": 2_000_000,
}
MODEL_MULTIPLIER = {
    "camry": 1.22,
    "corolla": 0.95,
    "rav4": 1.25,
    "solaris": 0.88,
    "rio": 0.86,
    "granta": 0.82,
    "vesta": 0.91,
    "octavia": 1.08,
    "kodiaq": 1.18,
    "sportage": 1.11,
    "tucson": 1.09,
    "tiguan": 1.12,
    "x5": 1.45,
    "e-class": 1.38,
}
BODY_MULTIPLIER = {
    "sedan": 1.0,
    "hatchback": 0.91,
    "wagon": 0.95,
    "suv": 1.18,
    "crossover": 1.12,
    "coupe": 1.09,
    "pickup": 1.07,
    "minivan": 1.02,
}
ENGINE_MULTIPLIER = {
    "gasoline": 1.0,
    "petrol": 1.0,
    "diesel": 1.03,
    "hybrid": 1.12,
    "electric": 1.22,
}
TRANSMISSION_MULTIPLIER = {
    "automatic": 1.06,
    "manual": 0.95,
    "robot": 1.02,
    "cvt": 1.0,
}
DRIVETRAIN_MULTIPLIER = {
    "fwd": 1.0,
    "front": 1.0,
    "awd": 1.06,
    "4wd": 1.06,
    "rwd": 0.98,
    "rear": 0.98,
}
REGION_MULTIPLIER = {
    "moscow": 1.08,
    "saint petersburg": 1.06,
    "saint-petersburg": 1.06,
    "kazan": 1.02,
    "yekaterinburg": 1.01,
    "novosibirsk": 1.0,
}


@dataclass
class LoadedModelArtifact:
    model: Any
    features: list[str]
    metadata: dict[str, Any]


class PricePredictor:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.price_model = self._load_model(settings.baseline_price_model_path)

    def _load_model(self, path: Path) -> LoadedModelArtifact | None:
        if not path.exists():
            return None
        try:
            artifact = joblib.load(path)
        except Exception:
            return None
        if isinstance(artifact, dict) and "model" in artifact and "features" in artifact:
            metadata = artifact.get("metadata")
            return LoadedModelArtifact(
                model=artifact["model"],
                features=list(artifact["features"]),
                metadata=metadata if isinstance(metadata, dict) else {},
            )
        return None

    def predict(self, request_data: dict[str, Any]) -> dict[str, Any]:
        """Return a preliminary price forecast from structured vehicle data.

        Image analysis is deliberately independent from the monetary forecast:
        the system reports visible findings alongside the price instead of
        applying an uncalibrated discount to it.
        """
        completeness = self._data_completeness(request_data)
        row = self._build_feature_row(request_data)

        if self._has_real_listings_baseline():
            forecast_price = int(self._predict_with_artifact(self.price_model, row))
            model_mode = "real-listings structured forecast"
        else:
            forecast_price = self._predict_rule_based_baseline(request_data)
            model_mode = "rule-based structured forecast"

        price_range = self._statistical_price_range(forecast_price)
        explanation = self._build_explanation(
            forecast_price=forecast_price,
            completeness=completeness,
        )

        return {
            "forecast_price": forecast_price,
            "price_range": price_range,
            "explanation": explanation,
            "data_completeness": round(completeness, 3),
            "price_model_mode": model_mode,
        }

    def _predict_with_artifact(self, artifact: LoadedModelArtifact, row: dict[str, Any]) -> float:
        data_frame = pd.DataFrame([{feature: row.get(feature) for feature in artifact.features}])
        return float(artifact.model.predict(data_frame)[0])

    def _has_real_listings_baseline(self) -> bool:
        return bool(
            self.price_model
            and self.price_model.metadata.get("dataset_type") == "real_listings_baseline"
        )

    def _predict_rule_based_baseline(self, request_data: dict[str, Any]) -> int:
        brand = normalize_text(request_data["brand"])
        model = normalize_text(request_data["model"])
        body_type = normalize_text(request_data["body_type"])
        engine_type = normalize_text(request_data["engine_type"])
        transmission = normalize_text(request_data["transmission"])
        region = normalize_text(request_data["region"])
        drivetrain = normalize_text(request_data.get("drivetrain"))
        age = max(0, 2026 - int(request_data["year"]))
        mileage = int(request_data["mileage"])

        base_price = BRAND_BASE_PRICE.get(brand, 1_700_000)
        base_price *= MODEL_MULTIPLIER.get(model, 1.0)
        base_price *= BODY_MULTIPLIER.get(body_type, 1.0)
        base_price *= ENGINE_MULTIPLIER.get(engine_type, 1.0)
        base_price *= TRANSMISSION_MULTIPLIER.get(transmission, 1.0)
        base_price *= DRIVETRAIN_MULTIPLIER.get(drivetrain, 1.0)
        base_price *= REGION_MULTIPLIER.get(region, 1.0)

        age_factor = max(0.45, 1.0 - age * 0.04)
        mileage_factor = max(0.6, 1.0 - mileage / 1_000 * 0.0021)
        owners_count = max(1, int(request_data.get("owners_count") or 1))
        owners_factor = max(0.82, 1.0 - max(0, owners_count - 1) * 0.035)
        engine_volume = request_data.get("engine_volume")
        engine_volume_factor = 1.0
        if engine_volume:
            engine_volume_factor = min(1.16, max(0.92, 0.86 + float(engine_volume) * 0.08))

        baseline_estimate = base_price * age_factor * mileage_factor * owners_factor * engine_volume_factor
        baseline_estimate = round_to_thousand(baseline_estimate)

        return baseline_estimate

    def _build_feature_row(self, request_data: dict[str, Any]) -> dict[str, Any]:
        return to_model_feature_row(request_data)

    def _statistical_price_range(self, forecast_price: int) -> dict[str, int]:
        """Use the split-conformal calibration residuals, never an arbitrary percent."""
        if not self.price_model:
            raise RuntimeError("Не найдена обученная базовая модель стоимости с калибровкой интервала.")
        interval = self.price_model.metadata.get("prediction_interval")
        if not isinstance(interval, dict) or not isinstance(interval.get("half_width_rub"), (int, float)):
            raise RuntimeError("У модели стоимости отсутствует калиброванный статистический диапазон.")
        half_width = float(interval["half_width_rub"])
        return {
            "min": max(0, round_to_thousand(forecast_price - half_width)),
            "max": round_to_thousand(forecast_price + half_width),
        }

    def _build_explanation(
        self,
        *,
        forecast_price: int,
        completeness: float,
    ) -> list[str]:
        explanations = [
            f"Предварительный прогноз по структурированным параметрам: {forecast_price:,} ₽.".replace(",", " "),
            "Результаты анализа фотографий представлены отдельно и не изменяют прогноз произвольным коэффициентом.",
        ]
        explanations.append(
            "Диапазон цены рассчитан по 95%-му split-conformal интервалу ошибок калибровочной выборки, "
            "а не по фиксированному проценту."
        )
        return explanations

    def _data_completeness(self, request_data: dict[str, Any]) -> float:
        optional_fields = ("engine_volume", "drivetrain", "owners_count", "trim_level")
        filled = sum(1 for field in optional_fields if request_data.get(field) not in (None, "", []))
        return 0.75 + filled / len(optional_fields) * 0.25


def normalize_text(value: str | None) -> str:
    return (value or "").strip().lower()


def round_to_thousand(value: float) -> int:
    return int(round(value / 1000.0) * 1000)
