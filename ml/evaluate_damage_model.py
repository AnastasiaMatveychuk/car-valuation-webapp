from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_YAML = ROOT_DIR / "data" / "prepared" / "cardd_yolo" / "data.yaml"
DEFAULT_MODEL_PATH = ROOT_DIR / "artifacts" / "models" / "vision" / "damage_model.pt"
DEFAULT_METRICS_PATH = ROOT_DIR / "artifacts" / "metrics" / "vision" / "damage_metrics.json"
CLASS_NAMES = ("scratch", "dent", "crack", "glass_shatter", "lamp_broken", "tire_flat")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a CarDD YOLO model and export metrics.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", type=Path, default=ROOT_DIR / "runs" / "detect")
    parser.add_argument("--name", default="evaluation")
    return parser.parse_args()


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    array = np.asarray(value).reshape(-1)
    return float(array[0]) if array.size else None


def class_metrics(box_metrics: Any, class_id: int) -> dict[str, float | None]:
    try:
        precision, recall, map50, map50_95 = box_metrics.class_result(class_id)
    except (AttributeError, IndexError, TypeError):
        return {"precision": None, "recall": None, "map50": None, "map50_95": None}
    return {
        "precision": as_float(precision),
        "recall": as_float(recall),
        "map50": as_float(map50),
        "map50_95": as_float(map50_95),
    }


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    model_path = args.model.resolve()
    if not data_path.exists():
        raise SystemExit(f"YOLO dataset configuration was not found: {data_path}")
    if not model_path.exists():
        raise SystemExit(f"Trained model was not found: {model_path}. Run train_damage_model.py first.")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("ultralytics is not installed. Run `pip install -r requirements.txt`.") from exc

    model = YOLO(str(model_path))
    validation_args = {
        "data": str(data_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "conf": 0.25,
        "iou": 0.7,
        "max_det": 20,
        "project": str(args.project.resolve()),
        "name": args.name,
        "plots": True,
        "exist_ok": True,
    }
    if args.device is not None:
        validation_args["device"] = args.device
    results = model.val(**validation_args)
    box_metrics = results.box
    names = getattr(results, "names", getattr(model, "names", {}))
    names_by_id = names if isinstance(names, dict) else dict(enumerate(names))

    class_payload: dict[str, dict[str, float | None]] = {}
    for class_name in CLASS_NAMES:
        matching_id = next((index for index, name in names_by_id.items() if str(name) == class_name), None)
        class_payload[class_name] = (
            class_metrics(box_metrics, int(matching_id))
            if matching_id is not None
            else {"precision": None, "recall": None, "map50": None, "map50_95": None}
        )

    metrics = {
        "status": "evaluated",
        "model_path": str(model_path),
        "data_path": str(data_path),
        "split": args.split,
        "precision": as_float(box_metrics.mp),
        "recall": as_float(box_metrics.mr),
        "map50": as_float(box_metrics.map50),
        "map50_95": as_float(box_metrics.map),
        "classes": class_payload,
        "artifacts_dir": str(getattr(results, "save_dir", args.project / args.name)),
    }
    DEFAULT_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Metrics saved to: {DEFAULT_METRICS_PATH}")


if __name__ == "__main__":
    main()
