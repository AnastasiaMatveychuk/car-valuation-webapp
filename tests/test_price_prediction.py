from app.config import get_settings
from app.services.price_prediction import PricePredictor


def test_prediction_returns_reasonable_prices() -> None:
    settings = get_settings()
    predictor = PricePredictor(settings)
    request_data = {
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
    }
    result = predictor.predict(request_data)

    assert result["forecast_price"] > 0
    assert result["price_range"]["min"] < result["forecast_price"] < result["price_range"]["max"]
    assert result["price_model_mode"] in {
        "rule-based structured forecast",
        "real-listings structured forecast",
    }
    assert result["data_completeness"] >= 0.9
    assert any("не изменяют прогноз" in item for item in result["explanation"])
