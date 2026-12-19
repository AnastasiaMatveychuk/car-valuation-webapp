"""Record a real AUTO VALUE demonstration and export presentation assets.

The script uses the running web application itself: it fills the form in
Chromium, uploads four supplied photos, waits for the real assessment result,
captures the requested screens and converts Playwright's WebM recording to a
PowerPoint-friendly H.264 MP4.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Browser, Page, Playwright, sync_playwright


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT_DIR / "docs" / "presentation_assets"
DEFAULT_PHOTOS = (
    Path(r"D:\Загрузки\1.ou0EeLa4DgQyz4wJTALGkgvYDAK62YwSMtQMBrTRBg6y.webp"),
    Path(r"D:\Загрузки\1.5F0sD7a4SLQauMq5aHS2IyOvSrKSrsqiGqNKtpymQL6a.9fU3GjHBG-mRyZI3aU91ciHfvkWK6kMqXseaX0vtC2c"),
    Path(r"D:\Загрузки\1.wAj9xra4bOHLce7s8aWbdfJmbudDZ-73y2pu401vZOtL.jpg"),
    Path(r"D:\Загрузки\1.WJIJ6La49Hs_X3Z2NckI6AZI9n23SXZtP0T2eblB_HG_.G5XozKTBUeuv3-4OAl96GvAwcjvswBhQyLaPSToMNdQ"),
)
PHOTO_NAMES = (
    "01_front_three_quarter.webp",
    "02_left_side_detail.webp",
    "03_rear.jpg",
    "04_right_side.webp",
)
MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record the AUTO VALUE presentation demo.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--photos", nargs=4, type=Path, default=list(DEFAULT_PHOTOS))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--skip-video", action="store_true", help="Only capture screenshots.")
    return parser.parse_args()


def app_is_available(base_url: str) -> bool:
    try:
        with urlopen(f"{base_url.rstrip('/')}/", timeout=1) as response:
            return response.status < 500
    except (OSError, URLError):
        return False


def start_app_if_needed(base_url: str, port: int) -> subprocess.Popen[bytes] | None:
    if app_is_available(base_url):
        return None
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        if app_is_available(base_url):
            return process
        if process.poll() is not None:
            raise RuntimeError("Приложение завершилось до того, как стало доступно.")
        time.sleep(0.5)
    process.terminate()
    raise TimeoutError(f"Приложение не отвечает по адресу {base_url}.")


def prepare_photos(photos: list[Path], output_dir: Path) -> list[dict[str, object]]:
    if len(photos) != 4:
        raise ValueError("Для демонстрации нужны ровно четыре фотографии.")
    source_dir = output_dir / "source_photos"
    source_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[dict[str, object]] = []
    for index, (photo, display_name) in enumerate(zip(photos, PHOTO_NAMES, strict=True), start=1):
        if not photo.is_file():
            raise FileNotFoundError(f"Фото не найдено: {photo}")
        image_bytes = photo.read_bytes()
        Image.open(photo).verify()
        suffix = Path(display_name).suffix
        copied = source_dir / display_name
        copied.write_bytes(image_bytes)
        prepared.append(
            {
                "index": index,
                "path": photo,
                "display_name": display_name,
                "mime_type": MIME_TYPES[suffix],
                "bytes": image_bytes,
            }
        )
    return prepared


def create_assessment_via_api(base_url: str, prepared: list[dict[str, object]]) -> int:
    payload = {
        "brand": "Kia",
        "model": "Rio",
        "year": 2017,
        "mileage": 284757,
        "body_type": "седан",
        "engine_type": "бензин",
        "transmission": "автоматическая",
        "region": "Москва",
        "engine_volume": 1.5,
        "drivetrain": "передний",
        "owners_count": 4,
        "trim_level": "Базовая",
        "images": [
            {
                "image_base64": base64.b64encode(item["bytes"]).decode("ascii"),
                "image_name": item["display_name"],
            }
            for item in prepared
        ],
    }
    request = Request(
        f"{base_url.rstrip('/')}/api/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    return int(result["assessment_id"])


def fill_form(page: Page, prepared: list[dict[str, object]]) -> None:
    fields = {
        "brand": "Kia",
        "model": "Rio",
        "year": "2017",
        "mileage": "284757",
        "body_type": "седан",
        "engine_type": "бензин",
        "engine_volume": "1.5",
        "transmission": "автоматическая",
        "drivetrain": "передний",
        "region": "Москва",
        "owners_count": "4",
        "trim_level": "Базовая",
    }
    for name, value in fields.items():
        page.locator(f'input[name="{name}"]').fill(value)
    files = [
        {"name": item["display_name"], "mimeType": item["mime_type"], "buffer": item["bytes"]}
        for item in prepared
    ]
    page.locator("#image-input").set_input_files(files)
    page.locator(".preview-gallery img").nth(3).wait_for(state="visible")


def wait_for_result(page: Page) -> str:
    page.locator("#submit-button").click()
    page.wait_for_url(re.compile(r"/result/\d+"), timeout=180_000)
    page.locator("#price-summary").wait_for(state="visible", timeout=60_000)
    page.locator(".photo-analysis-card").nth(3).wait_for(state="visible", timeout=60_000)
    return page.url


def capture_screenshots(page: Page, output_dir: Path, result_url: str) -> None:
    page.goto(f"{result_url}?focus=detection", wait_until="networkidle")
    page.locator(".photo-analysis-card").nth(3).wait_for(state="visible")
    page.add_style_tag(
        content="""
        #detection > .card:not(.media-card) { display: none !important; }
        #detection { margin-top: 0 !important; }
        """
    )
    page.locator(".media-card").scroll_into_view_if_needed()
    page.wait_for_timeout(3000)
    page.screenshot(path=output_dir / "04_analysis_views.png", full_page=False)

    page.goto(f"{result_url}?focus=detection", wait_until="networkidle")
    page.locator("#detection > .card:not(.media-card)").wait_for(state="visible")
    page.add_style_tag(
        content="""
        #detection > .media-card { display: none !important; }
        #detection { margin-top: 0 !important; }
        """
    )
    page.locator("#detection > .card:not(.media-card)").scroll_into_view_if_needed()
    page.wait_for_timeout(3000)
    page.screenshot(path=output_dir / "05_visual_conclusion.png", full_page=False)


def create_combined_slide_image(output_dir: Path) -> None:
    first = Image.open(output_dir / "04_analysis_views.png").convert("RGB")
    second = Image.open(output_dir / "05_visual_conclusion.png").convert("RGB")
    width, height = 1920, 1080
    canvas = Image.new("RGB", (width, height), "#f4efe5")
    target_size = (width // 2, height - 76)
    for index, image in enumerate((first, second)):
        image.thumbnail(target_size)
        x = index * (width // 2) + (width // 2 - image.width) // 2
        y = 52 + (target_size[1] - image.height) // 2
        canvas.paste(image, (x, y))
    draw = ImageDraw.Draw(canvas)
    font_path = Path(r"C:\Windows\Fonts\segoeui.ttf")
    font = ImageFont.truetype(str(font_path), 28) if font_path.exists() else None
    draw.text((40, 18), "Результаты анализа", fill="#20231f", font=font)
    draw.text((width // 2 + 40, 18), "Визуальное заключение", fill="#20231f", font=font)
    draw.line((width // 2, 0, width // 2, height), fill="#cfc8ba", width=2)
    canvas.save(output_dir / "04_05_combined_for_slide.png")


def create_cover(output_dir: Path) -> None:
    cover = Image.open(output_dir / "01_home_page.png").convert("RGBA")
    draw = ImageDraw.Draw(cover, "RGBA")
    center = (cover.width // 2, cover.height // 2)
    radius = min(cover.width, cover.height) // 9
    draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), fill=(20, 23, 21, 220))
    triangle = [
        (center[0] - radius // 3, center[1] - radius // 2),
        (center[0] - radius // 3, center[1] + radius // 2),
        (center[0] + radius // 2, center[1]),
    ]
    draw.polygon(triangle, fill=(255, 249, 238, 255))
    cover.convert("RGB").save(output_dir / "demo_cover.png")


def convert_to_mp4(webm_path: Path, output_path: Path) -> None:
    command = [
        "ffmpeg", "-y", "-i", str(webm_path),
        "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=#f4efe5",
        "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output_path),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


def record_browser(base_url: str, output_dir: Path, prepared: list[dict[str, object]], make_video: bool) -> str:
    video_dir = output_dir / "_playwright_video"
    video_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser: Browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            screen={"width": 1920, "height": 1080},
            record_video_dir=str(video_dir) if make_video else None,
            record_video_size={"width": 1920, "height": 1080} if make_video else None,
        )
        page = context.new_page()
        page.goto(base_url, wait_until="networkidle")
        page.wait_for_timeout(5000)
        page.screenshot(path=output_dir / "01_home_page.png", full_page=False)

        page.locator("#assessment-form").scroll_into_view_if_needed()
        page.wait_for_timeout(3000)
        fill_form(page, prepared)
        page.wait_for_timeout(4500)
        page.screenshot(path=output_dir / "02_input_form.png", full_page=False)

        result_url = wait_for_result(page)
        page.wait_for_timeout(5000)
        page.locator("#price-summary").scroll_into_view_if_needed()
        page.wait_for_timeout(3000)
        page.screenshot(path=output_dir / "03_result_summary.png", full_page=False)

        capture_screenshots(page, output_dir, result_url)
        page.goto(f"{base_url.rstrip('/')}/history", wait_until="networkidle")
        page.wait_for_timeout(5000)
        history_link = page.locator(f'a[href="{re.sub(base_url.rstrip("/"), "", result_url)}"]')
        if history_link.count():
            history_link.first.click()
        else:
            page.locator(".history-item").first.click()
        page.wait_for_url(re.compile(r"/result/\d+"))
        page.wait_for_timeout(8500)
        context.close()
        browser.close()
    if make_video:
        recordings = sorted(video_dir.glob("*.webm"), key=lambda path: path.stat().st_mtime)
        if not recordings:
            raise FileNotFoundError("Playwright не создал WebM-запись.")
        convert_to_mp4(recordings[-1], output_dir / "demo.mp4")
    shutil.rmtree(video_dir, ignore_errors=True)
    return result_url


def main() -> None:
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepare_photos(args.photos, output_dir)
    server = start_app_if_needed(base_url, args.port)
    try:
        record_browser(base_url, output_dir, prepared, not args.skip_video)
        create_combined_slide_image(output_dir)
        create_cover(output_dir)
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
    print(f"Presentation assets saved to: {output_dir}")


if __name__ == "__main__":
    main()
