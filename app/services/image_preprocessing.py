from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from app.config import Settings


class ImageValidationError(ValueError):
    """Raised when the uploaded image does not satisfy the requirements."""


@dataclass
class ValidatedImage:
    filename: str
    extension: str
    image: Image.Image
    raw_bytes: bytes
    warnings: list[str]

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height


def load_and_validate_image(image_base64: str, image_name: str, settings: Settings) -> ValidatedImage:
    if "," in image_base64 and image_base64.strip().startswith("data:"):
        _, image_base64 = image_base64.split(",", 1)

    try:
        raw_bytes = base64.b64decode(image_base64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ImageValidationError("Не удалось декодировать изображение. Проверьте формат данных.") from exc

    if len(raw_bytes) > settings.max_upload_size_bytes:
        raise ImageValidationError("Размер изображения превышает 10 МБ.")

    suffix = Path(image_name).suffix.lower().lstrip(".")
    if suffix not in settings.allowed_extensions:
        raise ImageValidationError("Поддерживаются только изображения JPG, JPEG, PNG и WEBP.")

    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except OSError as exc:
        raise ImageValidationError("Файл не удалось прочитать как изображение.") from exc

    if image.width < settings.min_width or image.height < settings.min_height:
        raise ImageValidationError(
            f"Минимальное разрешение изображения: {settings.min_width}x{settings.min_height}."
        )

    warnings = detect_quality_warnings(image)
    filename = f"{Path(image_name).stem}_{uuid4().hex[:10]}.{suffix}"
    return ValidatedImage(
        filename=filename,
        extension=suffix,
        image=image,
        raw_bytes=raw_bytes,
        warnings=warnings,
    )


def detect_quality_warnings(image: Image.Image) -> list[str]:
    array = np.asarray(image.convert("L"), dtype=np.float32)
    brightness = float(array.mean() / 255.0)
    grad_x = np.abs(np.diff(array, axis=1)).mean()
    grad_y = np.abs(np.diff(array, axis=0)).mean()
    sharpness = float((grad_x + grad_y) / 2.0)
    warnings: list[str] = []
    if brightness < 0.18:
        warnings.append("Изображение выглядит слишком темным, результаты могут быть менее точными.")
    if brightness > 0.92:
        warnings.append("Изображение выглядит пересвеченным, результаты могут быть менее точными.")
    if sharpness < 7.5:
        warnings.append("Изображение может быть размытым, что снижает качество детекции.")
    return warnings


def persist_image(validated_image: ValidatedImage, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / validated_image.filename
    validated_image.image.save(file_path)
    return file_path
