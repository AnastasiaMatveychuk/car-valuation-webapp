from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app.models.schemas import AssessmentRequest
from app.services.image_preprocessing import ImageValidationError


router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


REQUEST_FIELD_LABELS = {
    "brand": "Марка",
    "model": "Модель",
    "year": "Год выпуска",
    "mileage": "Пробег, км",
    "body_type": "Тип кузова",
    "engine_type": "Тип двигателя",
    "engine_volume": "Объём двигателя, л",
    "transmission": "Коробка передач",
    "drivetrain": "Привод",
    "region": "Регион",
    "owners_count": "Количество владельцев",
    "trim_level": "Комплектация",
    "photo_count": "Количество фотографий",
}

REQUEST_VALUE_LABELS = {
    "body_type": {
        "sedan": "Седан", "хэтчбек": "Хэтчбек", "hatchback": "Хэтчбек",
        "wagon": "Универсал", "универсал": "Универсал", "suv": "Внедорожник",
        "внедорожник": "Внедорожник", "crossover": "Кроссовер", "кроссовер": "Кроссовер",
        "coupe": "Купе", "купе": "Купе",
    },
    "engine_type": {
        "gasoline": "Бензиновый", "petrol": "Бензиновый", "бензин": "Бензиновый",
        "diesel": "Дизельный", "дизель": "Дизельный", "hybrid": "Гибридный",
        "гибрид": "Гибридный", "electric": "Электрический", "электро": "Электрический",
    },
    "transmission": {
        "automatic": "Автоматическая", "автомат": "Автоматическая", "автоматическая": "Автоматическая",
        "manual": "Механическая", "механика": "Механическая", "механическая": "Механическая",
        "robot": "Роботизированная", "робот": "Роботизированная", "cvt": "Вариатор", "вариатор": "Вариатор",
    },
    "drivetrain": {
        "fwd": "Передний", "передний": "Передний", "awd": "Полный", "4wd": "Полный",
        "полный": "Полный", "rwd": "Задний", "задний": "Задний",
    },
    "region": {
        "moscow": "Москва", "москва": "Москва", "saint petersburg": "Санкт-Петербург",
        "санкт-петербург": "Санкт-Петербург", "санкт петербург": "Санкт-Петербург",
    },
    "trim_level": {
        "base": "Базовая", "comfort": "Комфорт", "prestige": "Престиж",
    },
}


def display_request_value(key: str, value: object) -> object:
    """Return a readable Russian value while keeping API values unchanged."""
    if value in (None, ""):
        return "—"
    normalized = str(value).strip().lower()
    return REQUEST_VALUE_LABELS.get(key, {}).get(normalized, value)


@router.get("/", response_class=HTMLResponse)
async def index(request: Request, focus: str | None = None) -> HTMLResponse:
    screenshot_focus = focus if focus == "assessment-form" else None
    return templates.TemplateResponse(
        name="index.html",
        request=request,
        context={
            "request": request,
            "allowed_extensions": "JPG, JPEG, PNG, WEBP",
            "max_upload_size_mb": 10,
            "screenshot_focus": screenshot_focus,
        },
    )


@router.post("/assessment")
async def create_assessment(request: Request, payload: AssessmentRequest) -> JSONResponse:
    try:
        result = request.app.state.assessment_service.run_assessment(payload)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(
        {
            "assessment_id": result["assessment_id"],
            "result_url": f"/result/{result['assessment_id']}",
            "forecast_price": result["forecast_price"],
        }
    )


@router.get("/result/{assessment_id}", response_class=HTMLResponse)
async def result_page(request: Request, assessment_id: int, focus: str | None = None) -> HTMLResponse:
    assessment = request.app.state.assessment_service.get_assessment(assessment_id)
    if not assessment:
        raise HTTPException(status_code=404, detail="Оценка не найдена.")
    screenshot_focus = focus if focus == "detection" else None
    return templates.TemplateResponse(
        name="result.html",
        request=request,
        context={
            "request": request,
            "assessment": assessment,
            "defect_labels": request.app.state.defect_labels,
            "request_field_labels": REQUEST_FIELD_LABELS,
            "display_request_value": display_request_value,
            "detector_mode_labels": {
                "yolo": "YOLO11n",
                "cardd-annotation": "Аннотация CarDD",
                "heuristic": "Эвристический режим",
                "mixed": "Смешанный режим",
            },
            "price_model_labels": {
                "real-listings structured forecast": "Прогноз по реальным объявлениям",
                "rule-based structured forecast": "Правиловой прогноз по параметрам",
            },
            "screenshot_focus": screenshot_focus,
        },
    )


@router.get("/history", response_class=HTMLResponse)
async def history_page(request: Request) -> HTMLResponse:
    history = request.app.state.assessment_service.list_history(limit=50)
    return templates.TemplateResponse(
        name="history.html",
        request=request,
        context={
            "request": request,
            "history": history,
        },
    )
