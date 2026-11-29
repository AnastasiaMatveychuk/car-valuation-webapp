from __future__ import annotations

import argparse
import base64
import json
import subprocess
import urllib.request
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT_DIR / "docs" / "screenshots"
DEFAULT_FIXTURE = ROOT_DIR / "tests" / "fixtures" / "test_car.jpg"
CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture reproducible screenshots for the VQR chapter.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--chrome-binary", type=Path, default=None)
    return parser.parse_args()


def create_assessment(base_url: str, fixture: Path) -> int:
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
        "images": [
            {
                "image_base64": base64.b64encode(fixture.read_bytes()).decode("ascii"),
                "image_name": "000001.jpg",
            }
        ],
    }
    request = urllib.request.Request(
        f"{base_url}/api/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.loads(response.read().decode("utf-8"))
    return int(result["assessment_id"])


def resolve_chrome(binary: Path | None) -> Path:
    if binary:
        if binary.exists():
            return binary
        raise SystemExit(f"Browser binary was not found: {binary}")
    detected = next((candidate for candidate in CHROME_CANDIDATES if candidate.exists()), None)
    if detected:
        return detected
    raise SystemExit("Chrome or Edge was not found. Pass --chrome-binary with an explicit path.")


def capture(chrome: Path, url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--window-size=1440,1100",
            "--virtual-time-budget=1500",
            f"--screenshot={target}",
            url,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0 or not target.exists():
        raise RuntimeError(f"Chrome could not capture {url}: {result.stderr.strip()}")


def main() -> None:
    args = parse_args()
    if not args.fixture.exists():
        raise SystemExit(f"Screenshot fixture was not found: {args.fixture}")

    base_url = args.base_url.rstrip("/")
    chrome = resolve_chrome(args.chrome_binary)
    output_dir = args.output_dir.resolve()
    assessment_id = create_assessment(base_url, args.fixture)
    result_url = f"{base_url}/result/{assessment_id}"
    targets = (
        (f"{base_url}/", "01_home.png"),
        (f"{base_url}/?focus=assessment-form", "02_form.png"),
        (f"{result_url}?focus=detection", "03_detection_result.png"),
        (result_url, "04_price_result.png"),
        (f"{base_url}/history", "05_history.png"),
        (f"{base_url}/docs", "06_swagger.png"),
    )
    for url, filename in targets:
        capture(chrome, url, output_dir / filename)
    print(f"Screenshots saved to: {output_dir}")


if __name__ == "__main__":
    main()
