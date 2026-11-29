"""Run reproducible negative scenarios for the photo-quality control module.

The expected condition of every generated image is known from the applied
transformation, so the check does not require manual image annotation.  The
script verifies warnings for darkness, overexposure and blur, and validation
rejection for insufficient resolution.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings
from app.services.image_preprocessing import ImageValidationError, detect_quality_warnings, load_and_validate_image


DEFAULT_SOURCE = ROOT_DIR / "tests" / "fixtures" / "test_car.jpg"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "figures" / "quality_scenarios"
DEFAULT_SUMMARY = ROOT_DIR / "artifacts" / "metrics" / "vision" / "photo_quality_scenarios.json"
DEFAULT_TABLE = ROOT_DIR / "artifacts" / "metrics" / "vision" / "photo_quality_scenarios.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Контролируемая проверка негативных сценариев качества фотографий.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    return parser.parse_args()


def _dark(image: Image.Image) -> Image.Image:
    return ImageEnhance.Brightness(image).enhance(0.15)


def _overexposed(image: Image.Image) -> Image.Image:
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    transformed = np.clip(array * 0.15 + 235, 0, 255).astype(np.uint8)
    return Image.fromarray(transformed, mode="RGB")


def _blurred(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=14))


def _small(image: Image.Image) -> Image.Image:
    return image.resize((512, 384), Image.Resampling.LANCZOS)


def _to_payload(image: Image.Image) -> str:
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=92)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _expected_match(expected_fragment: str | None, warnings: list[str], rejected: bool) -> bool:
    if expected_fragment == "rejected":
        return rejected
    if expected_fragment is None:
        return not warnings and not rejected
    return any(expected_fragment in warning.lower() for warning in warnings)


def _scenario_table(source: Image.Image) -> list[tuple[str, str, str | None, Callable[[Image.Image], Image.Image]]]:
    return [
        ("control", "Исходное изображение", None, lambda image: image.copy()),
        ("dark", "Недостаточная яркость", "слишком темным", _dark),
        ("overexposed", "Пересвет", "пересвеченным", _overexposed),
        ("blur", "Сильное размытие", "размытым", _blurred),
        ("small", "Недостаточное разрешение", "rejected", _small),
    ]


def _save_figure(items: list[dict[str, object]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    short_labels = {
        "Исходное изображение": "Контроль\nбез предупреждений",
        "Недостаточная яркость": "Затемнение\nпредупреждение",
        "Пересвет": "Пересвет\nпредупреждение",
        "Сильное размытие": "Размытие\nпредупреждение",
        "Недостаточное разрешение": "512 x 384\nфайл отклонен",
    }
    # The report contains all five scenarios in its numerical protocol.  The
    # figure presents a compact, legible selection for placement on an A4 page.
    selected_titles = {"Исходное изображение", "Недостаточная яркость", "Сильное размытие"}
    selected_items = [item for item in items if str(item["title"]) in selected_titles]
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 4.8))
    for axis, item in zip(axes, selected_items):
        image = item["image"]
        assert isinstance(image, Image.Image)
        axis.imshow(image)
        axis.set_axis_off()
        status = "проверка пройдена" if item["passed"] else "проверка не пройдена"
        axis.set_title(f"{short_labels[str(item['title'])]}\n{status}", fontsize=13, pad=12)
    figure.suptitle("Контролируемые сценарии качества входной фотографии", fontsize=17, y=0.98)
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.75, wspace=0.08)
    figure_path = output_dir / "photo_quality_negative_scenarios.png"
    figure.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return figure_path


def main() -> None:
    args = parse_args()
    if not args.source.is_file():
        raise SystemExit(f"Не найдено исходное изображение: {args.source}")
    source = Image.open(args.source).convert("RGB")
    settings = get_settings()
    items: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    for scenario_id, title, expected, transformation in _scenario_table(source):
        image = transformation(source)
        warnings = detect_quality_warnings(image)
        rejected = False
        validation_message = ""
        try:
            validated = load_and_validate_image(_to_payload(image), f"{scenario_id}.jpg", settings)
            warnings = validated.warnings
        except ImageValidationError as exc:
            rejected = True
            validation_message = str(exc)
        passed = _expected_match(expected, warnings, rejected)
        outcome = validation_message if rejected else ("; ".join(warnings) if warnings else "Без предупреждений")
        items.append({"title": title, "image": image, "passed": passed, "outcome": outcome})
        records.append(
            {
                "scenario": scenario_id,
                "expected_system_reaction": expected or "no_warning",
                "actual_warnings": "; ".join(warnings),
                "rejected": rejected,
                "validation_message": validation_message,
                "passed": passed,
            }
        )

    figure_path = _save_figure(items, args.output_dir)
    table = pd.DataFrame.from_records(records)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.table, index=False)
    summary = {
        "protocol": {
            "type": "controlled negative scenarios",
            "source_image": str(args.source),
            "manual_annotation_required": False,
            "known_conditions": ["normal", "dark", "overexposed", "blurred", "too_small"],
        },
        "scenarios": records,
        "passed_scenarios": int(table["passed"].sum()),
        "total_scenarios": int(len(table)),
        "figure": str(figure_path),
    }
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not bool(table["passed"].all()):
        raise SystemExit("Не все контролируемые негативные сценарии прошли проверку.")


if __name__ == "__main__":
    main()
