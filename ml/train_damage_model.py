"""Reproducible YOLO training entry point for the CarDD detector."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "yolo_training.json"
DEFAULT_MODEL_PATH = ROOT_DIR / "artifacts" / "models" / "vision" / "damage_model.pt"
DEFAULT_PROJECT_DIR = ROOT_DIR / "runs" / "detect"
METRICS_DIR = ROOT_DIR / "artifacts" / "metrics" / "vision"
FIGURES_DIR = ROOT_DIR / "artifacts" / "figures" / "vision"
RUN_ARCHIVE_ROOT = ROOT_DIR / "artifacts" / "runs" / "vision"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Воспроизводимое дообучение YOLO11n на CarDD.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="JSON-конфигурация обучения.")
    parser.add_argument("--data", type=Path, default=None, help="Переопределить путь data.yaml.")
    parser.add_argument("--device", default=None, help="Переопределить устройство, например 0 или cpu.")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT_DIR)
    parser.add_argument("--name", default="train")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Не найдена конфигурация обучения: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Конфигурация обучения содержит некорректный JSON: {exc}") from exc
    required = {"model", "data", "epochs", "imgsz", "batch", "seed", "optimizer", "lr0", "weight_decay"}
    missing = sorted(required - payload.keys())
    if missing:
        raise SystemExit(f"В конфигурации отсутствуют параметры: {', '.join(missing)}")
    return payload


def environment_snapshot(torch_module: Any, ultralytics_module: Any) -> dict[str, Any]:
    gpu: dict[str, Any] | None = None
    if torch_module.cuda.is_available():
        properties = torch_module.cuda.get_device_properties(0)
        gpu = {
            "name": torch_module.cuda.get_device_name(0),
            "total_memory_gib": round(properties.total_memory / 1024**3, 2),
            "cuda_runtime": torch_module.version.cuda,
        }
    package_names = ("ultralytics", "torch", "numpy", "pandas", "scikit-learn", "Pillow", "PyYAML")
    packages = {name: metadata.version(name) for name in package_names if _is_installed(name)}
    return {
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "packages": packages,
        "ultralytics": getattr(ultralytics_module, "__version__", None),
        "torch": getattr(torch_module, "__version__", None),
        "gpu": gpu,
    }


def _is_installed(package: str) -> bool:
    try:
        metadata.version(package)
    except metadata.PackageNotFoundError:
        return False
    return True


def archive_training_run(run_dir: Path, config: dict[str, Any], environment: dict[str, Any]) -> Path:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RUN_ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive_dir = RUN_ARCHIVE_ROOT / run_stamp
    shutil.copytree(run_dir, archive_dir)
    (METRICS_DIR / "training_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (METRICS_DIR / "environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("args.yaml", "results.csv"):
        source = run_dir / name
        if source.is_file():
            shutil.copy2(source, METRICS_DIR / name)
    for source in run_dir.glob("*.png"):
        shutil.copy2(source, FIGURES_DIR / source.name)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], text=True, capture_output=True, check=False)
    (METRICS_DIR / "pip_freeze.txt").write_text(freeze.stdout, encoding="utf-8")
    return archive_dir


def main() -> None:
    args = parse_args()
    config = load_config(args.config.resolve())
    data_path = args.data.resolve() if args.data else (ROOT_DIR / str(config["data"])).resolve()
    if not data_path.is_file():
        raise SystemExit(f"Не найден data.yaml: {data_path}. Сначала запустите prepare_cardd_yolo.py.")
    try:
        import torch
        import ultralytics
        from ultralytics import YOLO, settings
    except ImportError as exc:
        raise SystemExit("Не установлены зависимости YOLO. Выполните установку requirements.txt.") from exc

    settings.update({"wandb": False})
    model = YOLO(str(config["model"]))
    train_args = {
        **{key: value for key, value in config.items() if key not in {"model", "data"}},
        "data": str(data_path),
        "project": str(args.project.resolve()),
        "name": args.name,
        "plots": True,
        "exist_ok": True,
    }
    if args.device is not None:
        train_args["device"] = args.device
    model.train(**train_args)
    trainer = getattr(model, "trainer", None)
    best_path = Path(getattr(trainer, "best", ""))
    if not best_path.is_file():
        raise RuntimeError("Обучение завершилось без файла best.pt; проверьте журнал запуска.")

    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, DEFAULT_MODEL_PATH)
    run_dir = best_path.parent.parent
    archived_config = {**config, "data": str(data_path), "project": str(args.project.resolve()), "name": args.name}
    archive_dir = archive_training_run(run_dir, archived_config, environment_snapshot(torch, ultralytics))
    print(f"Веса сохранены: {DEFAULT_MODEL_PATH}")
    print(f"Архив обучения: {archive_dir}")
    print("Далее запустите ml/evaluate_damage_model.py для записи метрик по классам.")


if __name__ == "__main__":
    main()
