from __future__ import annotations

from typing import Any


MODEL_CATEGORICAL_COLUMNS = [
    "brand",
    "model",
    "body_type",
    "engine_type",
    "transmission",
    "region",
    "drivetrain",
    "trim_level",
]
MODEL_NUMERIC_COLUMNS = ["year", "mileage", "engine_volume", "owners_count"]
MODEL_FEATURE_COLUMNS = MODEL_CATEGORICAL_COLUMNS + MODEL_NUMERIC_COLUMNS

_BODY_ALIASES = {
    "sedan": "sedan", "седан": "sedan", "hatchback": "hatchback", "хэтчбек": "hatchback",
    "wagon": "wagon", "универсал": "wagon", "suv": "suv", "внедорожник": "suv",
    "crossover": "suv", "кроссовер": "suv", "coupe": "coupe", "купе": "coupe",
}
_ENGINE_ALIASES = {
    "gasoline": "gasoline", "petrol": "gasoline", "бензин": "gasoline",
    "diesel": "diesel", "дизель": "diesel", "hybrid": "hybrid", "гибрид": "hybrid",
    "electric": "electric", "электро": "electric",
}
_TRANSMISSION_ALIASES = {
    "automatic": "automatic", "автоматическая": "automatic", "автомат": "automatic",
    "manual": "manual", "механическая": "manual", "механика": "manual",
    "robot": "robot", "робот": "robot", "cvt": "cvt", "вариатор": "cvt",
}
_DRIVETRAIN_ALIASES = {
    "fwd": "fwd", "front": "fwd", "front_wheel_drive": "fwd", "передний": "fwd",
    "awd": "awd", "4wd": "awd", "all_wheel_drive": "awd", "полный": "awd",
    "rwd": "rwd", "rear": "rwd", "rear_wheel_drive": "rwd", "задний": "rwd",
}


def _text(value: Any, default: str = "unknown") -> str:
    if value is None:
        return default
    normalized = str(value).strip()
    if not normalized or normalized.lower() in {"nan", "none", "null"}:
        return default
    return normalized


def normalize_brand(value: Any) -> str:
    return _text(value).title()


def normalize_model(value: Any) -> str:
    return _text(value).title()


def normalize_body_type(value: Any) -> str:
    raw = _text(value).lower().replace("_", " ")
    for token, normalized in _BODY_ALIASES.items():
        if token in raw:
            return normalized
    return "other"


def normalize_engine_type(value: Any) -> str:
    raw = _text(value).lower().replace("_", " ")
    for token, normalized in _ENGINE_ALIASES.items():
        if token in raw:
            return normalized
    return "other"


def normalize_transmission(value: Any) -> str:
    raw = _text(value).lower().replace("_", " ")
    for token, normalized in _TRANSMISSION_ALIASES.items():
        if token in raw:
            return normalized
    return "other"


def normalize_drivetrain(value: Any) -> str:
    raw = _text(value).lower().replace("_", " ")
    for token, normalized in _DRIVETRAIN_ALIASES.items():
        if token in raw:
            return normalized
    return "other"


def normalize_region(value: Any) -> str:
    raw = _text(value).lower()
    if "моск" in raw or "moscow" in raw:
        return "moscow"
    if "санкт" in raw or "петербург" in raw or "saint" in raw or "petersburg" in raw:
        return "saint_petersburg"
    return "other_region"


def normalize_trim_level(value: Any) -> str:
    return _text(value).lower()


def to_model_feature_row(values: dict[str, Any]) -> dict[str, Any]:
    """Create the same feature representation for training and API requests."""
    raw_displacement = values.get("engine_volume", values.get("displacement"))
    try:
        engine_volume = float(raw_displacement)
    except (TypeError, ValueError):
        engine_volume = None
    if engine_volume is not None and engine_volume > 20:
        engine_volume /= 1000

    return {
        "brand": normalize_brand(values.get("brand", values.get("mark"))),
        "model": normalize_model(values.get("model")),
        "body_type": normalize_body_type(values.get("body_type", values.get("body_type_type"))),
        "engine_type": normalize_engine_type(values.get("engine_type", values.get("engine"))),
        "transmission": normalize_transmission(values.get("transmission")),
        "region": normalize_region(values.get("region")),
        "drivetrain": normalize_drivetrain(values.get("drivetrain", values.get("gear_type"))),
        "trim_level": normalize_trim_level(values.get("trim_level", values.get("complectation"))),
        "year": values.get("year"),
        "mileage": values.get("mileage"),
        "engine_volume": engine_volume,
        "owners_count": values.get("owners_count", values.get("owners")),
    }
