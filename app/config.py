from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_path(value: str, *, default: Path) -> Path:
    candidate = Path(value) if value else default
    if candidate.is_absolute():
        return candidate
    return BASE_DIR / candidate


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    upload_dir: Path
    result_dir: Path
    data_dir: Path
    db_path: Path
    cardd_dir: Path
    max_upload_size_bytes: int
    min_width: int
    min_height: int
    allowed_extensions: tuple[str, ...]
    detection_confidence_threshold: float
    yolo_model_path: Path
    damage_metrics_path: Path
    baseline_price_model_path: Path
    price_metrics_path: Path


@lru_cache
def get_settings() -> Settings:
    data_dir = _resolve_path(os.getenv("CAR_PRICE_DATA_DIR", "data"), default=BASE_DIR / "data")
    upload_dir = _resolve_path(
        os.getenv("CAR_PRICE_UPLOAD_DIR", "app/static/uploads"),
        default=BASE_DIR / "app" / "static" / "uploads",
    )
    result_dir = _resolve_path(
        os.getenv("CAR_PRICE_RESULT_DIR", "app/static/results"),
        default=BASE_DIR / "app" / "static" / "results",
    )
    db_path = _resolve_path(
        os.getenv("CAR_PRICE_DB_PATH", "data/runtime/assessments.db"),
        default=data_dir / "runtime" / "assessments.db",
    )
    cardd_dir = _resolve_path(
        os.getenv("CAR_PRICE_CARDD_DIR", "CarDD_release/CarDD_release/CarDD_COCO"),
        default=BASE_DIR / "CarDD_release" / "CarDD_release" / "CarDD_COCO",
    )
    return Settings(
        base_dir=BASE_DIR,
        upload_dir=upload_dir,
        result_dir=result_dir,
        data_dir=data_dir,
        db_path=db_path,
        cardd_dir=cardd_dir,
        max_upload_size_bytes=int(os.getenv("CAR_PRICE_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        min_width=int(os.getenv("CAR_PRICE_MIN_WIDTH", "640")),
        min_height=int(os.getenv("CAR_PRICE_MIN_HEIGHT", "480")),
        allowed_extensions=("jpg", "jpeg", "png", "webp"),
        detection_confidence_threshold=float(os.getenv("CAR_PRICE_DETECTION_THRESHOLD", "0.25")),
        yolo_model_path=_resolve_path(
            os.getenv("YOLO_DAMAGE_MODEL_PATH", "artifacts/models/vision/damage_model.pt"),
            default=BASE_DIR / "artifacts" / "models" / "vision" / "damage_model.pt",
        ),
        damage_metrics_path=BASE_DIR / "artifacts" / "metrics" / "vision" / "damage_metrics.json",
        baseline_price_model_path=BASE_DIR / "artifacts" / "models" / "price" / "baseline_price_model.joblib",
        price_metrics_path=BASE_DIR / "artifacts" / "metrics" / "price" / "price_metrics.json",
    )
