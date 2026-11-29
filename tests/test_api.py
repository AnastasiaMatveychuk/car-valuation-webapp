import base64
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "test_car.jpg"


def _load_test_image() -> tuple[str, str]:
    image_path = FIXTURE_PATH
    raw_bytes = image_path.read_bytes()
    encoded = base64.b64encode(raw_bytes).decode("utf-8")
    return encoded, image_path.name


def _image_payload() -> dict[str, str]:
    image_base64, image_name = _load_test_image()
    return {"image_base64": image_base64, "image_name": image_name}


def test_home_page_renders() -> None:
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "Цена автомобиля начинается с деталей." in response.text


def test_detect_damage_endpoint_uses_local_fixture() -> None:
    image_base64, image_name = _load_test_image()
    with TestClient(app) as client:
        response = client.post(
            "/api/detect-damage",
            json={"images": [{"image_base64": image_base64, "image_name": image_name}]},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["detector_mode"] == "heuristic"
    assert "visual_summary" in payload
    assert "резервный режим" in payload["detector_warning"]
    assert len(payload["photo_results"]) == 1


def test_predict_endpoint_returns_assessment() -> None:
    image_base64, image_name = _load_test_image()
    payload = {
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
        "images": [{"image_base64": image_base64, "image_name": image_name}],
    }

    with TestClient(app) as client:
        response = client.post("/api/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["forecast_price"] > 0
    assert data["assessment_id"] is not None
    assert data["price_range"]["min"] < data["forecast_price"] < data["price_range"]["max"]
    assert len(data["photo_results"]) == 1
    assert data["photo_results"][0]["photo_index"] == 1


def test_predict_endpoint_aggregates_multiple_views() -> None:
    image_base64, _ = _load_test_image()
    payload = {
        "brand": "Kia",
        "model": "Rio",
        "year": 2019,
        "mileage": 60000,
        "body_type": "sedan",
        "engine_type": "gasoline",
        "transmission": "automatic",
        "region": "Saint Petersburg",
        "images": [
            {"image_base64": image_base64, "image_name": "front.jpg"},
            {"image_base64": image_base64, "image_name": "side.jpg"},
        ],
    }

    with TestClient(app) as client:
        response = client.post("/api/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert len(data["photo_results"]) == 2
    assert [photo["photo_index"] for photo in data["photo_results"]] == [1, 2]
    assert data["visual_summary"]["photo_count"] == 2
    assert data["visual_summary"]["aggregation_rule"] == "per_view_descriptive_summary"


def test_price_forecast_is_not_changed_by_photo_count() -> None:
    image_base64, image_name = _load_test_image()
    base_payload = {
        "brand": "Kia", "model": "Rio", "year": 2019, "mileage": 60_000,
        "body_type": "sedan", "engine_type": "gasoline", "transmission": "automatic",
        "region": "Moscow",
    }
    with TestClient(app) as client:
        one_view = client.post(
            "/api/predict",
            json={**base_payload, "images": [{"image_base64": image_base64, "image_name": image_name}]},
        )
        two_views = client.post(
            "/api/predict",
            json={
                **base_payload,
                "images": [
                    {"image_base64": image_base64, "image_name": "front.jpg"},
                    {"image_base64": image_base64, "image_name": "side.jpg"},
                ],
            },
        )

    assert one_view.status_code == two_views.status_code == 200
    assert one_view.json()["forecast_price"] == two_views.json()["forecast_price"]
    assert one_view.json()["visual_summary"]["photo_count"] == 1
    assert two_views.json()["visual_summary"]["photo_count"] == 2


def test_detect_damage_rejects_non_image_file() -> None:
    encoded = base64.b64encode(b"%PDF-1.7 not an image").decode("utf-8")
    with TestClient(app) as client:
        response = client.post(
            "/api/detect-damage",
            json={"images": [{"image_base64": encoded, "image_name": "report.pdf"}]},
        )

    assert response.status_code == 400


def test_api_rejects_unexpected_extra_field() -> None:
    image_base64, image_name = _load_test_image()
    with TestClient(app) as client:
        response = client.post(
            "/api/predict",
            json={
                "brand": "Kia", "model": "Rio", "year": 2019, "mileage": 60_000,
                "body_type": "sedan", "engine_type": "gasoline", "transmission": "automatic",
                "region": "Moscow", "unexpected_extra_field": False,
                "images": [{"image_base64": image_base64, "image_name": image_name}],
            },
        )
    assert response.status_code == 422


def test_detect_damage_rejects_small_image() -> None:
    buffer = BytesIO()
    Image.new("RGB", (320, 240), color=(30, 40, 50)).save(buffer, format="JPEG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    with TestClient(app) as client:
        response = client.post(
            "/api/detect-damage",
            json={"images": [{"image_base64": encoded, "image_name": "small.jpg"}]},
        )

    assert response.status_code == 400


def test_health_endpoint_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_metrics_endpoint_returns_price_and_damage_metrics() -> None:
    with TestClient(app) as client:
        response = client.get("/api/metrics")

    assert response.status_code == 200
    payload = response.json()
    assert "selected_baseline_model" in payload["price_model"]
    assert payload["price_model"]["dataset"]["type"] == "real_listings"
    assert payload["damage_model"]["status"] in {"not_trained", "evaluated"}
