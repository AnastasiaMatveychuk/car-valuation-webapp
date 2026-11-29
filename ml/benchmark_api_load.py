"""Load-test the complete API path with trained YOLO only.

The script intentionally refuses to publish a report if any measured request did
not use the YOLO detector.  An heuristic fallback can be useful for development,
but it is not a performance result for the system described in the thesis.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import platform
import shutil
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import httpx
import psutil
import uvicorn


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "test_car.jpg"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _load_payload(photo_count: int) -> dict[str, Any]:
    encoded_image = base64.b64encode(FIXTURE_PATH.read_bytes()).decode("utf-8")
    images = [
        {"image_base64": encoded_image, "image_name": f"benchmark_view_{index}.jpg"}
        for index in range(1, photo_count + 1)
    ]
    return {
        "brand": "Toyota", "model": "Camry", "year": 2018, "mileage": 85_000,
        "body_type": "sedan", "engine_type": "gasoline", "transmission": "automatic",
        "region": "Moscow", "engine_volume": 2.5, "drivetrain": "fwd", "owners_count": 2,
        "trim_level": "Prestige", "images": images,
    }


def _wait_for_server(base_url: str, server_thread: threading.Thread, timeout_seconds: float = 90.0) -> None:
    deadline = time.perf_counter() + timeout_seconds
    while time.perf_counter() < deadline:
        if not server_thread.is_alive():
            raise RuntimeError("Сервер завершился до старта нагрузочного замера.")
        try:
            with httpx.Client(timeout=1.0, trust_env=False) as client:
                if client.get(f"{base_url}/api/health").status_code == 200:
                    return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise TimeoutError("Сервер не ответил на проверку работоспособности за 90 секунд.")


def _percentile_95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)]


def _remove_temporary_directory(directory: Path) -> bool:
    for _ in range(50):
        try:
            shutil.rmtree(directory)
            return True
        except PermissionError:
            time.sleep(0.3)
    return False


def _run_requests(
    *, base_url: str, endpoint: str, payload: dict[str, Any], concurrency: int, request_count: int
) -> dict[str, Any]:
    requests_per_worker = [request_count // concurrency] * concurrency
    for index in range(request_count % concurrency):
        requests_per_worker[index] += 1
    barrier = threading.Barrier(concurrency)

    def worker(own_requests: int) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with httpx.Client(base_url=base_url, timeout=120.0, trust_env=False) as client:
            barrier.wait(timeout=20)
            for _ in range(own_requests):
                started = time.perf_counter()
                try:
                    response = client.post(endpoint, json=payload)
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
                    records.append(
                        {
                            "elapsed_ms": elapsed_ms, "status_code": response.status_code,
                            "detector_mode": body.get("detector_mode"), "price_model_mode": body.get("price_model_mode"),
                            "error": body.get("detail") if response.status_code >= 400 else None,
                        }
                    )
                except httpx.HTTPError as exc:
                    records.append({"elapsed_ms": None, "status_code": None, "error": str(exc)})
        return records

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        batches = list(executor.map(worker, requests_per_worker))
    measurements = [item for batch in batches for item in batch]
    successful = [item for item in measurements if item["status_code"] is not None and item["status_code"] < 400]
    durations = [float(item["elapsed_ms"]) for item in successful if item["elapsed_ms"] is not None]
    errors = [item.get("error") or f"HTTP {item['status_code']}" for item in measurements if item not in successful]
    return {
        "requests": len(measurements), "successful_requests": len(successful),
        "failed_requests": len(measurements) - len(successful),
        "success_rate_percent": round(len(successful) / len(measurements) * 100, 2) if measurements else 0.0,
        "latency_ms": {
            "min": round(min(durations), 2) if durations else None,
            "mean": round(sum(durations) / len(durations), 2) if durations else None,
            "max": round(max(durations), 2) if durations else None,
            "p95": round(_percentile_95(durations), 2) if durations else None,
        },
        "detector_modes": sorted({item["detector_mode"] for item in successful if item.get("detector_mode")}),
        "price_model_modes": sorted({item["price_model_mode"] for item in successful if item.get("price_model_mode")}),
        "errors": errors[:10],
    }


def _warm_up(*, base_url: str, endpoint: str, payload: dict[str, Any], requests: int) -> dict[str, Any]:
    return _run_requests(base_url=base_url, endpoint=endpoint, payload=payload, concurrency=1, request_count=requests)


def _model_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_environment(model_path: Path) -> dict[str, Any]:
    packages = {}
    for name in ("fastapi", "uvicorn", "ultralytics", "torch", "numpy", "pandas", "scikit-learn", "Pillow", "httpx", "psutil"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    gpu: dict[str, Any] | None = None
    try:
        import torch

        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            gpu = {
                "name": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
                "total_memory_gib": round(properties.total_memory / 1024**3, 2),
            }
    except ImportError:
        pass
    return {
        "os": {"platform": platform.platform(), "system": platform.system(), "release": platform.release()},
        "cpu": {"logical_cores": os.cpu_count(), "physical_cores": psutil.cpu_count(logical=False), "processor": platform.processor()},
        "ram": {"total_gib": round(psutil.virtual_memory().total / 1024**3, 2)},
        "python": sys.version,
        "libraries": packages,
        "gpu": gpu,
        "yolo_weights": {"path": str(model_path.resolve()), "sha256": _model_sha256(model_path)},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Нагрузочный замер полного API-пути только с YOLO.")
    parser.add_argument("--endpoint", default="/api/predict", choices=("/api/predict", "/api/detect-damage"))
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--photo-counts", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--requests-per-level", type=int, default=20, help="Не менее 20 запросов в каждом сценарии.")
    parser.add_argument("--warmup-requests", type=int, default=3)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "metrics" / "performance" / "load_test_results.json")
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "artifacts" / "models" / "vision" / "damage_model.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not FIXTURE_PATH.is_file():
        raise SystemExit(f"Не найдено тестовое изображение: {FIXTURE_PATH}")
    if not args.model_path.is_file():
        raise SystemExit("Публикуемый нагрузочный замер возможен только при наличии обученных весов YOLO.")
    if args.requests_per_level < 20:
        raise SystemExit("Для каждого уровня требуется не менее 20 измеряемых запросов.")
    if args.warmup_requests < 1 or any(value < 1 for value in [*args.concurrency, *args.photo_counts]):
        raise SystemExit("Параметры сценариев должны быть положительными.")
    if any(value > args.requests_per_level for value in args.concurrency):
        raise SystemExit("Параллельность не может превышать число запросов в уровне.")

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    temporary_root = Path(tempfile.mkdtemp(prefix="benchmark-", dir=PROJECT_ROOT / "app" / "static"))
    cleanup_complete = False
    results: list[dict[str, Any]] = []
    previous_environment: dict[str, str | None] = {}
    try:
        overrides = {
            "CAR_PRICE_DB_PATH": str(temporary_root / "assessments.db"),
            "CAR_PRICE_UPLOAD_DIR": str(temporary_root / "uploads"),
            "CAR_PRICE_RESULT_DIR": str(temporary_root / "results"),
            "YOLO_DAMAGE_MODEL_PATH": str(args.model_path.resolve()),
        }
        previous_environment = {key: os.environ.get(key) for key in overrides}
        os.environ.update(overrides)
        from app.config import get_settings

        get_settings.cache_clear()
        server = uvicorn.Server(uvicorn.Config("app.main:app", host="127.0.0.1", port=port, log_level="warning"))
        server_thread = threading.Thread(target=server.run, name="benchmark-api-server", daemon=True)
        server_thread.start()
        try:
            _wait_for_server(base_url, server_thread)
            for photo_count in args.photo_counts:
                payload = _load_payload(photo_count)
                endpoint_payload = payload if args.endpoint == "/api/predict" else {"images": payload["images"]}
                warmup = _warm_up(base_url=base_url, endpoint=args.endpoint, payload=endpoint_payload, requests=args.warmup_requests)
                if warmup["detector_modes"] != ["yolo"] or warmup["failed_requests"]:
                    raise RuntimeError("Прогрев не выполнил полный путь YOLO; результат нельзя публиковать.")
                for concurrency in args.concurrency:
                    measurement = _run_requests(
                        base_url=base_url, endpoint=args.endpoint, payload=endpoint_payload,
                        concurrency=concurrency, request_count=args.requests_per_level,
                    )
                    measurement.update({"photo_count": photo_count, "concurrency": concurrency, "warmup": warmup})
                    results.append(measurement)
            if any(result["detector_modes"] != ["yolo"] or result["failed_requests"] for result in results):
                raise RuntimeError("Не все измеряемые запросы обработаны YOLO; результат не будет опубликован.")
        finally:
            server.should_exit = True
            server_thread.join(timeout=20)
            for key, previous_value in previous_environment.items():
                if previous_value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = previous_value
            get_settings.cache_clear()
    finally:
        cleanup_complete = _remove_temporary_directory(temporary_root)

    report = {
        "publication_status": "valid: every warm-up and measured request used YOLO",
        "measured_at_utc": datetime.now(UTC).isoformat(), "endpoint": args.endpoint,
        "protocol": {"warmup_requests_per_photo_scenario": args.warmup_requests, "requests_per_level": args.requests_per_level, "photo_counts": args.photo_counts, "concurrency": args.concurrency},
        "environment": _runtime_environment(args.model_path),
        "fixture": str(FIXTURE_PATH.relative_to(PROJECT_ROOT)),
        "temporary_data_cleanup_completed": cleanup_complete,
        "results": results,
    }
    output_path = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Результаты сохранены: {output_path}")


if __name__ == "__main__":
    main()
