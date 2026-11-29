from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ImageInput(BaseModel):
    image_base64: str = Field(..., min_length=20)
    image_name: str = Field(..., min_length=3)


class DamageDetectionRequest(BaseModel):
    """One to four exterior photographs of the same vehicle."""

    images: list[ImageInput] = Field(..., min_length=1, max_length=4)

    model_config = {"extra": "forbid"}


class AssessmentRequest(DamageDetectionRequest):
    brand: str = Field(..., min_length=1, max_length=100)
    model: str = Field(..., min_length=1, max_length=100)
    year: int = Field(..., ge=1980, le=2100)
    mileage: int = Field(..., ge=0, le=2_000_000)
    body_type: str = Field(..., min_length=1, max_length=50)
    engine_type: str = Field(..., min_length=1, max_length=50)
    transmission: str = Field(..., min_length=1, max_length=50)
    region: str = Field(..., min_length=1, max_length=100)
    engine_volume: float | None = Field(default=None, ge=0.5, le=10)
    drivetrain: str | None = Field(default=None, max_length=50)
    owners_count: int | None = Field(default=1, ge=0, le=20)
    trim_level: str | None = Field(default=None, max_length=100)


class DetectedDefect(BaseModel):
    class_name: str = Field(..., alias="class")
    label_ru: str
    confidence: float = Field(..., ge=0, le=1)
    bbox: list[int] = Field(..., min_length=4, max_length=4)
    area_ratio: float = Field(..., ge=0, le=1)
    source: str = Field(default="heuristic")

    model_config = {"populate_by_name": True}


class PriceRange(BaseModel):
    min: int
    max: int


class PhotoAnalysis(BaseModel):
    """Detection result for one submitted view of the vehicle."""

    photo_index: int = Field(..., ge=1)
    image_name: str
    image_path: str
    annotated_image_path: str
    detected_defects: list[DetectedDefect]
    visual_summary: dict[str, Any]
    quality_warnings: list[str]
    detector_mode: str


class AssessmentResult(BaseModel):
    assessment_id: int | None = None
    forecast_price: int
    price_range: PriceRange
    detected_defects: list[DetectedDefect]
    visual_summary: dict[str, Any]
    explanation: list[str]
    created_at: datetime
    detector_mode: str
    detector_warning: str | None = None
    price_model_mode: str
    quality_warnings: list[str]
    photo_results: list[PhotoAnalysis]
    request_snapshot: dict[str, Any]
    data_completeness: float


class DamageDetectionResult(BaseModel):
    detected_defects: list[DetectedDefect]
    visual_summary: dict[str, Any]
    quality_warnings: list[str]
    detector_mode: str
    detector_warning: str | None = None
    photo_results: list[PhotoAnalysis]


class HistoryResponse(BaseModel):
    items: list[AssessmentHistoryItem]


class MetricsResponse(BaseModel):
    price_model: dict[str, Any]
    damage_model: dict[str, Any] | None = None


class AssessmentHistoryItem(BaseModel):
    id: int
    brand: str
    model: str
    year: int
    mileage: int
    forecast_price: int
    photo_count: int = Field(..., ge=1)
    created_at: datetime
