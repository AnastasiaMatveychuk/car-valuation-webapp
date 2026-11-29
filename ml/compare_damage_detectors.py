"""Compare YOLO11n and YOLOv8n under a validation-first protocol.

Candidates are selected on CarDD ``val``.  The ``test`` split is opened once,
only after the choice is made.  Inference latency is measured for both trained
candidates in the same runtime rather than inferred from model size.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT_DIR / "config" / "detector_comparison.json"
DEFAULT_DATA = ROOT_DIR / "data" / "prepared" / "cardd_yolo" / "data.yaml"
DEFAULT_PROJECT = ROOT_DIR / "runs" / "detector_comparison"
METRICS_DIR = ROOT_DIR / "artifacts" / "metrics" / "vision"
MODELS_DIR = ROOT_DIR / "artifacts" / "models" / "vision" / "comparison"
FIGURES_DIR = ROOT_DIR / "artifacts" / "figures" / "vision" / "comparison"
CLASS_NAMES = ("scratch", "dent", "crack", "glass_shatter", "lamp_broken", "tire_flat")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Сравнение YOLO11n и YOLOv8n на CarDD с выбором по val.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--benchmark-images", type=int, default=100)
    parser.add_argument("--warmup-runs", type=int, default=10)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"models", "epochs", "imgsz", "batch", "seed", "optimizer", "lr0", "weight_decay"}
    missing = sorted(required - set(config))
    if missing:
        raise SystemExit(f"В конфигурации отсутствуют параметры: {', '.join(missing)}")
    if len(config["models"]) != 2:
        raise SystemExit("Для сравнения должны быть указаны ровно две исходные модели.")
    return config


def scalar(value: Any) -> float | None:
    if value is None:
        return None
    values = np.asarray(value).reshape(-1)
    return float(values[0]) if values.size else None


def collect_class_metrics(box: Any, names: dict[int, str]) -> dict[str, dict[str, float | None]]:
    result: dict[str, dict[str, float | None]] = {}
    for class_name in CLASS_NAMES:
        class_id = next((identifier for identifier, name in names.items() if str(name) == class_name), None)
        if class_id is None:
            result[class_name] = {"precision": None, "recall": None, "map50": None, "map50_95": None}
            continue
        try:
            precision, recall, map50, map50_95 = box.class_result(int(class_id))
        except (AttributeError, IndexError, TypeError):
            result[class_name] = {"precision": None, "recall": None, "map50": None, "map50_95": None}
            continue
        result[class_name] = {
            "precision": scalar(precision),
            "recall": scalar(recall),
            "map50": scalar(map50),
            "map50_95": scalar(map50_95),
        }
    return result


def metric_summary(metrics: Any) -> dict[str, Any]:
    names = metrics.names if isinstance(metrics.names, dict) else dict(enumerate(metrics.names))
    return {
        "precision": scalar(metrics.box.mp),
        "recall": scalar(metrics.box.mr),
        "map50": scalar(metrics.box.map50),
        "map50_95": scalar(metrics.box.map),
        "classes": collect_class_metrics(metrics.box, names),
    }


def environment_snapshot(torch: Any, ultralytics: Any) -> dict[str, Any]:
    gpu = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {"name": torch.cuda.get_device_name(0), "memory_gib": round(props.total_memory / 1024**3, 2), "cuda": torch.version.cuda}
    packages = {}
    for name in ("ultralytics", "torch", "numpy", "PyYAML"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "packages": packages,
        "gpu": gpu,
    }


def copy_artifacts(run_dir: Path, prefix: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for filename in ("results.png", "PR_curve.png", "F1_curve.png", "confusion_matrix.png", "args.yaml"):
        source = run_dir / filename
        if source.is_file():
            shutil.copy2(source, FIGURES_DIR / f"{prefix}_{filename}")


def train_and_validate_candidate(model_name: str, config: dict[str, Any], data: Path, project: Path, device: str, YOLO: Any) -> dict[str, Any]:
    """Train one model and obtain selection metrics on val, never on test."""

    run_name = Path(model_name).stem
    model = YOLO(model_name)
    train_parameters = {key: value for key, value in config.items() if key not in {"models", "selection_metric"}}
    model.train(data=str(data), project=str(project), name=run_name, device=device, plots=True, exist_ok=True, **train_parameters)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError(f"Не найдены лучшие веса после обучения {model_name}.")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    destination = MODELS_DIR / f"{run_name}_best.pt"
    shutil.copy2(best, destination)
    train_dir = best.parent.parent
    copy_artifacts(train_dir, run_name)

    evaluated = YOLO(str(best))
    validation = evaluated.val(
        data=str(data), split="val", imgsz=config["imgsz"], batch=config["batch"], device=device,
        conf=0.25, iou=0.7, max_det=20, project=str(project), name=f"{run_name}_val", plots=True, exist_ok=True,
    )
    copy_artifacts(Path(validation.save_dir), f"{run_name}_val")
    return {
        "model": model_name,
        "best_weights": str(destination),
        "train_run": str(train_dir),
        "validation_run": str(validation.save_dir),
        "validation": metric_summary(validation),
    }


def evaluate_selected_on_test(selected: dict[str, Any], config: dict[str, Any], data: Path, project: Path, device: str, YOLO: Any) -> dict[str, Any]:
    """Evaluate one validation-selected candidate once on the test split."""

    model = YOLO(str(selected["best_weights"]))
    evaluation = model.val(
        data=str(data), split="test", imgsz=config["imgsz"], batch=config["batch"], device=device,
        conf=0.25, iou=0.7, max_det=20, project=str(project), name="selected_model_test", plots=True, exist_ok=True,
    )
    copy_artifacts(Path(evaluation.save_dir), "selected_test")
    return {"run": str(evaluation.save_dir), **metric_summary(evaluation)}


def _resolve_val_images(data: Path, limit: int) -> list[Path]:
    import yaml

    spec = yaml.safe_load(data.read_text(encoding="utf-8"))
    root = Path(spec.get("path", data.parent))
    if not root.is_absolute():
        root = (data.parent / root).resolve()
    val = spec.get("val")
    if not isinstance(val, str):
        raise ValueError("В data.yaml не указан путь val для замера инференса.")
    directory = Path(val)
    if not directory.is_absolute():
        directory = root / directory
    paths = sorted(path for path in directory.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not paths:
        raise FileNotFoundError(f"Не найдены изображения валидации: {directory}")
    return paths[: min(limit, len(paths))]


def _sync_cuda(torch: Any) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_inference(candidate: dict[str, Any], config: dict[str, Any], images: list[Path], warmup_runs: int, device: str, YOLO: Any, torch: Any) -> dict[str, Any]:
    """Measure end-to-end sequential prediction time after a fixed warm-up."""

    model = YOLO(str(candidate["best_weights"]))
    for index in range(warmup_runs):
        model.predict(source=str(images[index % len(images)]), imgsz=config["imgsz"], device=device, conf=0.25, verbose=False)
    _sync_cuda(torch)
    durations: list[float] = []
    for image in images:
        _sync_cuda(torch)
        started = time.perf_counter()
        model.predict(source=str(image), imgsz=config["imgsz"], device=device, conf=0.25, verbose=False)
        _sync_cuda(torch)
        durations.append((time.perf_counter() - started) * 1_000)
    return {
        "split": "val",
        "images": len(images),
        "warmup_runs": warmup_runs,
        "measurement": "sequential end-to-end prediction; includes preprocessing, inference and postprocessing",
        "mean_ms_per_image": round(float(np.mean(durations)), 3),
        "median_ms_per_image": round(float(np.median(durations)), 3),
        "p95_ms_per_image": round(float(np.quantile(durations, 0.95)), 3),
    }


def write_csv(candidates: list[dict[str, Any]], selected: dict[str, Any], test_evaluation: dict[str, Any]) -> None:
    with (METRICS_DIR / "detector_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ("model", "selection_split", "precision", "recall", "map50", "map50_95", "mean_ms_per_image", "p95_ms_per_image", "selected")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for candidate in candidates:
            metrics = candidate["validation"]
            timing = candidate["inference_benchmark"]
            writer.writerow({
                "model": candidate["model"], "selection_split": "val",
                **{key: metrics[key] for key in ("precision", "recall", "map50", "map50_95")},
                "mean_ms_per_image": timing["mean_ms_per_image"], "p95_ms_per_image": timing["p95_ms_per_image"],
                "selected": candidate["model"] == selected["model"],
            })
    with (METRICS_DIR / "detector_per_class_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("evaluation", "model", "class", "precision", "recall", "map50", "map50_95"))
        writer.writeheader()
        for candidate in candidates:
            for class_name, metrics in candidate["validation"]["classes"].items():
                writer.writerow({"evaluation": "validation", "model": candidate["model"], "class": class_name, **metrics})
        for class_name, metrics in test_evaluation["classes"].items():
            writer.writerow({"evaluation": "independent_test", "model": selected["model"], "class": class_name, **metrics})


def main() -> None:
    args = parse_args()
    config = load_config(args.config.resolve())
    data = args.data.resolve()
    if not data.is_file():
        raise SystemExit(f"Не найден файл набора данных: {data}")
    try:
        import torch
        import ultralytics
        from ultralytics import YOLO, settings
    except ImportError as exc:
        raise SystemExit("Не установлены зависимости YOLO. Установите requirements.txt.") from exc

    settings.update({"wandb": False})
    candidates = [train_and_validate_candidate(name, config, data, args.project.resolve(), args.device, YOLO) for name in config["models"]]
    selection_metric = str(config.get("selection_metric", "map50"))
    if selection_metric not in {"map50", "map50_95", "precision", "recall"}:
        raise SystemExit("selection_metric должен быть одним из: map50, map50_95, precision, recall.")
    selected = max(candidates, key=lambda item: float(item["validation"][selection_metric] or float("-inf")))
    images = _resolve_val_images(data, args.benchmark_images)
    for candidate in candidates:
        candidate["inference_benchmark"] = benchmark_inference(candidate, config, images, args.warmup_runs, args.device, YOLO, torch)
    test_evaluation = evaluate_selected_on_test(selected, config, data, args.project.resolve(), args.device, YOLO)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": {
            "candidate_training": "Both candidates use the same configuration, seed, CarDD splits and augmentations.",
            "selection_split": "val",
            "selection_metric": selection_metric,
            "test_split": "The test split is evaluated once, after validation-based selection.",
            "speed_measurement": "Both candidates are warmed up and measured sequentially on the same validation images in one runtime.",
        },
        "data": str(data), "config": config, "environment": environment_snapshot(torch, ultralytics),
        "candidates": candidates,
        "selected_candidate": {"model": selected["model"], "validation": selected["validation"], "test": test_evaluation},
    }
    (METRICS_DIR / "detector_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(candidates, selected, test_evaluation)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Сводный отчёт: {METRICS_DIR / 'detector_comparison.json'}")


if __name__ == "__main__":
    main()
