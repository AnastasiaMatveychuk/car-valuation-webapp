"""Create a readable three-case panel from the existing CarDD test predictions."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT_DIR = Path(__file__).resolve().parents[1]
SOURCE = ROOT_DIR / "artifacts" / "figures" / "vision" / "test_evaluation_val_batch1_pred.jpg"
OUTPUT = ROOT_DIR / "artifacts" / "figures" / "vision" / "cardd_test_detection_examples.png"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/times.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"Не найден результат тестовой детекции: {SOURCE}")
    montage = Image.open(SOURCE).convert("RGB")
    # The Ultralytics validation montage is a 4 x 4 grid of 480 x 320 tiles.
    # Crop ten pixels above the next row: its label otherwise overlaps the
    # bottom of the displayed example.
    cases = [
        ("Спущенное колесо", (960, 0, 1440, 300)),
        ("Вмятина", (1440, 320, 1920, 620)),
        ("Разбитое стекло", (1440, 640, 1920, 940)),
    ]
    title_height = 72
    padding = 18
    tile_w, tile_h = 480, 300
    canvas = Image.new("RGB", (padding + len(cases) * (tile_w + padding), title_height + tile_h + 2 * padding), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = _font(24)
    note_font = _font(16)
    for index, (title, box) in enumerate(cases):
        x = padding + index * (tile_w + padding)
        canvas.paste(montage.crop(box), (x, title_height + padding))
        draw.text((x, 14), title, fill="black", font=title_font)
        draw.text((x, 45), "YOLO11n, тестовая часть CarDD", fill="#404040", font=note_font)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
