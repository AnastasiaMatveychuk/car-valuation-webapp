from __future__ import annotations

import json
import logging

from fastapi import APIRouter, HTTPException, Request

from app.models.schemas import (
    AssessmentRequest,
    AssessmentResult,
    DamageDetectionRequest,
    DamageDetectionResult,
    HistoryResponse,
    MetricsResponse,
)
from app.services.image_preprocessing import ImageValidationError


router = APIRouter(prefix="/api", tags=["api"])
logger = logging.getLogger(__name__)


@router.post("/predict", response_model=AssessmentResult)
async def predict(request: Request, payload: AssessmentRequest) -> dict:
    try:
        result = request.app.state.assessment_service.run_assessment(payload)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error while creating an assessment")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка обработки запроса.") from exc
    return result


@router.post("/detect-damage", response_model=DamageDetectionResult)
async def detect_damage(request: Request, payload: DamageDetectionRequest) -> dict:
    try:
        return request.app.state.assessment_service.detect_damage(payload)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error while detecting damage")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка обработки запроса.") from exc


@router.get("/history", response_model=HistoryResponse)
async def get_history(request: Request, limit: int = 20) -> dict:
    return {"items": request.app.state.assessment_service.list_history(limit=limit)}


@router.get("/metrics", response_model=MetricsResponse)
async def metrics(request: Request) -> dict:
    settings = request.app.state.settings
    if not settings.price_metrics_path.exists():
        raise HTTPException(status_code=404, detail="Метрики модели стоимости не найдены.")

    try:
        price_metrics = json.loads(settings.price_metrics_path.read_text(encoding="utf-8"))
        damage_metrics = (
            json.loads(settings.damage_metrics_path.read_text(encoding="utf-8"))
            if settings.damage_metrics_path.exists()
            else None
        )
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception("Unable to read model metrics")
        raise HTTPException(status_code=500, detail="Не удалось прочитать метрики моделей.") from exc
    return {"price_model": price_metrics, "damage_model": damage_metrics}


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
