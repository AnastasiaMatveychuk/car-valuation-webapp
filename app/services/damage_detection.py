from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

# Load the Torch/Ultralytics runtime before tabular libraries in the web app.
# This avoids a Windows DLL load conflict caused by a later pandas import.
try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - the application exposes heuristic mode when unavailable
    YOLO = None

from app.config import Settings
from app.services.damage_config import CLASS_LABELS


@dataclass
class Component:
    x1: int
    y1: int
    x2: int
    y2: int
    area: int


def normalize_class_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


class DamageDetector:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.annotation_index = self._load_cardd_annotations(settings.cardd_dir)
        self.yolo = self._load_yolo_model(settings.yolo_model_path)

    def _load_yolo_model(self, model_path: Path) -> Any | None:
        if not model_path.exists() or YOLO is None:
            return None
        try:
            return YOLO(str(model_path))
        except Exception:
            return None

    def _load_cardd_annotations(self, cardd_dir: Path) -> dict[str, list[dict[str, Any]]]:
        annotation_dir = cardd_dir / "annotations"
        if not annotation_dir.exists():
            return {}

        indexed: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for split_name in ("instances_train2017.json", "instances_val2017.json", "instances_test2017.json"):
            split_path = annotation_dir / split_name
            if not split_path.exists():
                continue
            with split_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            categories = {category["id"]: normalize_class_name(category["name"]) for category in payload["categories"]}
            images = {image["id"]: image["file_name"] for image in payload["images"]}
            for annotation in payload["annotations"]:
                file_name = images.get(annotation["image_id"])
                if not file_name:
                    continue
                x, y, width, height = annotation["bbox"]
                indexed[file_name].append(
                    {
                        "class": categories[annotation["category_id"]],
                        "confidence": 0.99,
                        "bbox": [int(x), int(y), int(x + width), int(y + height)],
                        "source": "cardd_annotation",
                    }
                )
        return indexed

    def detect(self, image: Image.Image, image_name: str) -> tuple[list[dict[str, Any]], str]:
        if self.yolo is not None:
            detections = self._detect_with_yolo(image)
            if detections is not None:
                return self._add_metadata(detections, image.size), "yolo"

        file_name = Path(image_name).name
        if file_name in self.annotation_index:
            return self._add_metadata(self.annotation_index[file_name], image.size), "cardd-annotation"

        return self._add_metadata(self._detect_heuristically(image), image.size), "heuristic"

    def _detect_with_yolo(self, image: Image.Image) -> list[dict[str, Any]] | None:
        try:
            results = self.yolo.predict(
                image,
                conf=self.settings.detection_confidence_threshold,
                iou=0.7,
                max_det=20,
                verbose=False,
            )
        except Exception:
            return None

        if not results:
            return []

        names = results[0].names
        detections: list[dict[str, Any]] = []
        for box in results[0].boxes:
            class_id = int(box.cls[0].item())
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            detections.append(
                {
                    "class": normalize_class_name(names[class_id]),
                    "confidence": round(float(box.conf[0].item()), 3),
                    "bbox": [x1, y1, x2, y2],
                    "source": "yolo",
                }
            )
        return detections

    def _add_metadata(
        self,
        detections: list[dict[str, Any]],
        image_size: tuple[int, int],
    ) -> list[dict[str, Any]]:
        image_width, image_height = image_size
        image_area = max(1, image_width * image_height)
        enriched: list[dict[str, Any]] = []

        for detection in detections:
            class_name = normalize_class_name(str(detection["class"]))
            x1, y1, x2, y2 = [int(value) for value in detection["bbox"]]
            bbox = [
                max(0, min(x1, image_width)),
                max(0, min(y1, image_height)),
                max(0, min(x2, image_width)),
                max(0, min(y2, image_height)),
            ]
            area_ratio = max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1]) / image_area
            enriched.append(
                {
                    **detection,
                    "class": class_name,
                    "label_ru": CLASS_LABELS.get(class_name, class_name),
                    "confidence": round(float(detection["confidence"]), 3),
                    "bbox": bbox,
                    "area_ratio": round(area_ratio, 5),
                }
            )
        return enriched

    def _detect_heuristically(self, image: Image.Image) -> list[dict[str, Any]]:
        original_width, original_height = image.size
        resized = image.copy()
        resized.thumbnail((640, 640))
        array = np.asarray(resized.convert("RGB"), dtype=np.float32)
        gray = array.mean(axis=2)
        grad_x = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
        grad_y = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
        gradient = (grad_x + grad_y) / 255.0

        threshold = max(float(np.percentile(gradient, 98.5)), 0.18)
        edge_mask = gradient > threshold
        dark_mask = gray < np.percentile(gray, 45)
        mask = edge_mask & dark_mask

        components = self._connected_components(mask)
        if not components:
            return []

        scale_x = original_width / resized.width
        scale_y = original_height / resized.height
        detections: list[dict[str, Any]] = []

        for component in components[:8]:
            width = component.x2 - component.x1 + 1
            height = component.y2 - component.y1 + 1
            bbox_area = width * height
            relative_area = bbox_area / float(resized.width * resized.height)
            if bbox_area < 140 or relative_area < 0.001:
                continue

            crop = gray[component.y1 : component.y2 + 1, component.x1 : component.x2 + 1]
            if crop.size == 0:
                continue
            mean_gray = float(crop.mean())
            fill_ratio = component.area / float(max(1, bbox_area))
            aspect_ratio = max(width, height) / max(1.0, min(width, height))
            class_name = self._classify_component(
                component=component,
                image_width=resized.width,
                image_height=resized.height,
                relative_area=relative_area,
                mean_gray=mean_gray,
                aspect_ratio=aspect_ratio,
                fill_ratio=fill_ratio,
            )
            confidence = min(0.89, 0.38 + fill_ratio * 0.22 + min(0.18, relative_area * 10) + min(0.11, aspect_ratio / 15))
            detections.append(
                {
                    "class": class_name,
                    "confidence": round(confidence, 3),
                    "bbox": [
                        int(component.x1 * scale_x),
                        int(component.y1 * scale_y),
                        int(component.x2 * scale_x),
                        int(component.y2 * scale_y),
                    ],
                    "source": "heuristic",
                }
            )

        return self._non_max_suppression(detections)

    def _classify_component(
        self,
        *,
        component: Component,
        image_width: int,
        image_height: int,
        relative_area: float,
        mean_gray: float,
        aspect_ratio: float,
        fill_ratio: float,
    ) -> str:
        center_x = (component.x1 + component.x2) / 2
        center_y = (component.y1 + component.y2) / 2
        width = component.x2 - component.x1 + 1
        height = component.y2 - component.y1 + 1

        if center_y > image_height * 0.78 and width > height * 1.5:
            return "tire_flat"
        if (center_x < image_width * 0.2 or center_x > image_width * 0.8) and center_y < image_height * 0.45:
            return "lamp_broken"
        if center_y < image_height * 0.32 and fill_ratio > 0.22 and relative_area > 0.004:
            return "glass_shatter"
        if aspect_ratio > 4.5:
            return "crack" if mean_gray < 95 else "scratch"
        if relative_area > 0.012 or fill_ratio > 0.45:
            return "dent"
        return "scratch"

    def _connected_components(self, mask: np.ndarray) -> list[Component]:
        visited = np.zeros(mask.shape, dtype=bool)
        components: list[Component] = []
        height, width = mask.shape
        neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1))

        for y in range(height):
            for x in range(width):
                if not mask[y, x] or visited[y, x]:
                    continue
                queue = deque([(x, y)])
                visited[y, x] = True
                area = 0
                x1 = x2 = x
                y1 = y2 = y

                while queue:
                    current_x, current_y = queue.popleft()
                    area += 1
                    x1 = min(x1, current_x)
                    y1 = min(y1, current_y)
                    x2 = max(x2, current_x)
                    y2 = max(y2, current_y)
                    for dx, dy in neighbors:
                        next_x = current_x + dx
                        next_y = current_y + dy
                        if 0 <= next_x < width and 0 <= next_y < height and mask[next_y, next_x] and not visited[next_y, next_x]:
                            visited[next_y, next_x] = True
                            queue.append((next_x, next_y))

                components.append(Component(x1=x1, y1=y1, x2=x2, y2=y2, area=area))

        return sorted(components, key=lambda item: item.area, reverse=True)

    def _non_max_suppression(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
            if any(self._iou(detection["bbox"], existing["bbox"]) > 0.45 for existing in kept):
                continue
            kept.append(detection)
        return kept[:5]

    def _iou(self, left: list[int], right: list[int]) -> float:
        x1 = max(left[0], right[0])
        y1 = max(left[1], right[1])
        x2 = min(left[2], right[2])
        y2 = min(left[3], right[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        intersection = (x2 - x1) * (y2 - y1)
        left_area = max(1, (left[2] - left[0]) * (left[3] - left[1]))
        right_area = max(1, (right[2] - right[0]) * (right[3] - right[1]))
        return intersection / float(left_area + right_area - intersection)

    def render_detections(self, image: Image.Image, detections: list[dict[str, Any]], target_path: Path) -> Path:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        canvas = image.copy()
        draw = ImageDraw.Draw(canvas)

        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            class_name = detection["class"]
            confidence = detection["confidence"]
            color = self._class_color(class_name)
            draw.rectangle((x1, y1, x2, y2), outline=color, width=4)
            label = f"{CLASS_LABELS.get(class_name, class_name)} {confidence:.2f}"
            draw.rectangle((x1, max(0, y1 - 24), x1 + 220, y1), fill=color)
            draw.text((x1 + 6, max(0, y1 - 20)), label, fill="#0B0D10")

        canvas.save(target_path)
        return target_path

    def _class_color(self, class_name: str) -> str:
        return {
            "dent": "#EF4444",
            "scratch": "#F59E0B",
            "crack": "#F97316",
            "glass_shatter": "#38BDF8",
            "lamp_broken": "#EAB308",
            "tire_flat": "#A855F7",
        }.get(class_name, "#22C55E")
