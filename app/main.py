from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.models.database import AssessmentRepository
from app.routes.api import router as api_router
from app.routes.web import router as web_router
from app.services.assessment_service import AssessmentService
from app.services.damage_config import CLASS_LABELS
from app.services.damage_detection import DamageDetector
from app.services.price_prediction import PricePredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.result_dir.mkdir(parents=True, exist_ok=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    repository = AssessmentRepository(settings.db_path)
    repository.init_db()

    detector = DamageDetector(settings)
    predictor = PricePredictor(settings)
    assessment_service = AssessmentService(
        settings=settings,
        repository=repository,
        detector=detector,
        predictor=predictor,
    )

    app.state.settings = settings
    app.state.assessment_service = assessment_service
    app.state.defect_labels = CLASS_LABELS
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title="Car Price Estimator",
        description="Веб-прототип предварительного прогноза стоимости и визуального заключения по фотографиям автомобиля.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.mount("/static", StaticFiles(directory="app/static"), name="static")
    application.include_router(web_router)
    application.include_router(api_router)
    return application


app = create_app()
