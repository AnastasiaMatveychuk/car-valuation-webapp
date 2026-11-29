from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app.models.schemas import AssessmentRequest
from app.services.image_preprocessing import ImageValidationError


router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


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
            "detector_mode_labels": {
                "yolo": "YOLO11n",
                "cardd-annotation": "Аннотация CarDD",
                "heuristic": "Эвристический режим",
                "mixed": "Смешанный режим",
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
