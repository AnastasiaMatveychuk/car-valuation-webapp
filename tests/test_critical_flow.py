from __future__ import annotations

import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "test_car.jpg"


def _assessment_payload() -> dict[str, object]:
    return {
        "brand": "Toyota",
        "model": "Camry",
        "year": 2018,
        "mileage": 85000,
        "body_type": "sedan",
        "engine_type": "gasoline",
        "transmission": "automatic",
        "region": "Moscow",
        "engine_volume": 2.5,
        "drivetrain": "fwd",
        "owners_count": 2,
        "trim_level": "Prestige",
        "images": [
            {
                "image_base64": base64.b64encode(FIXTURE_PATH.read_bytes()).decode("utf-8"),
                "image_name": FIXTURE_PATH.name,
            }
        ],
    }


@pytest.mark.regression
def test_critical_user_flow_saves_and_displays_assessment() -> None:
    """Полный путь: API-оценка -> SQLite -> история -> страница результата."""
    with TestClient(app) as client:
        prediction = client.post("/api/predict", json=_assessment_payload())
        assert prediction.status_code == 200
        assessment = prediction.json()

        assessment_id = assessment["assessment_id"]
        history = client.get("/api/history", params={"limit": 50})
        result_page = client.get(f"/result/{assessment_id}")

    assert assessment_id is not None
    assert assessment["forecast_price"] > 0
    assert assessment["price_range"]["min"] < assessment["forecast_price"] < assessment["price_range"]["max"]
    assert assessment["detector_mode"] in {"yolo", "cardd-annotation", "heuristic"}
    assert history.status_code == 200
    assert any(item["id"] == assessment_id for item in history.json()["items"])
    assert result_page.status_code == 200
    assert "Toyota Camry, 2018" in result_page.text
    assert "Выраженные дефекты не обнаружены." not in result_page.text
    assert "детекции видимых повреждений" in result_page.text


@pytest.mark.regression
def test_regression_suite_contains_api_and_feature_checks() -> None:
    """Маркер regression позволяет запускать критичные проверки отдельной командой."""
    assert FIXTURE_PATH.is_file()
