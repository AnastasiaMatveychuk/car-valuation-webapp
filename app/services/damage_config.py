from __future__ import annotations

from typing import Final, TypedDict


class DamageClassSettings(TypedDict):
    label_ru: str
    critical: bool


DAMAGE_CLASS_CONFIG: Final[dict[str, DamageClassSettings]] = {
    "scratch": {
        "label_ru": "Царапина",
        "critical": False,
    },
    "dent": {
        "label_ru": "Вмятина",
        "critical": False,
    },
    "crack": {
        "label_ru": "Трещина",
        "critical": True,
    },
    "glass_shatter": {
        "label_ru": "Разбитое стекло",
        "critical": True,
    },
    "lamp_broken": {
        "label_ru": "Поврежденная фара",
        "critical": True,
    },
    "tire_flat": {
        "label_ru": "Спущенная шина",
        "critical": True,
    },
}

CLASS_LABELS: Final[dict[str, str]] = {
    class_name: settings["label_ru"] for class_name, settings in DAMAGE_CLASS_CONFIG.items()
}
CRITICAL_CLASSES: Final[frozenset[str]] = frozenset(
    class_name for class_name, settings in DAMAGE_CLASS_CONFIG.items() if settings["critical"]
)
CLASS_NAMES: Final[tuple[str, ...]] = tuple(DAMAGE_CLASS_CONFIG)
