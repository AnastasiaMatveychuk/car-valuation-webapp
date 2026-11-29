from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = ROOT_DIR / "CarDD_release" / "CarDD_release" / "CarDD_COCO"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "prepared" / "cardd_yolo"
CLASS_NAMES = ("scratch", "dent", "crack", "glass_shatter", "lamp_broken", "tire_flat")
SPLITS = {"train": "train2017", "val": "val2017", "test": "test2017"}


def normalize_class_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert CarDD COCO annotations to Ultralytics YOLO format.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--skip-image-copy",
        action="store_true",
        help="Create labels and data.yaml only; image files must already exist in the output directory.",
    )
    return parser.parse_args()


def load_coco_split(annotation_path: Path) -> tuple[dict[int, dict[str, Any]], dict[int, str], list[dict[str, Any]]]:
    with annotation_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    images = {int(image["id"]): image for image in payload["images"]}
    categories = {int(category["id"]): normalize_class_name(category["name"]) for category in payload["categories"]}
    return images, categories, list(payload["annotations"])


def coco_bbox_to_yolo(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float] | None:
    x, y, box_width, box_height = [float(value) for value in bbox]
    x1 = max(0.0, min(x, float(width)))
    y1 = max(0.0, min(y, float(height)))
    x2 = max(0.0, min(x + box_width, float(width)))
    y2 = max(0.0, min(y + box_height, float(height)))
    if x2 <= x1 or y2 <= y1:
        return None
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)


def prepare_split(source_dir: Path, output_dir: Path, split_name: str, coco_split: str, copy_images: bool) -> dict[str, int]:
    annotation_path = source_dir / "annotations" / f"instances_{coco_split}.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"CarDD annotation file was not found: {annotation_path}")

    images, categories, annotations = load_coco_split(annotation_path)
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in annotations:
        annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)

    image_target_dir = output_dir / "images" / split_name
    label_target_dir = output_dir / "labels" / split_name
    image_target_dir.mkdir(parents=True, exist_ok=True)
    label_target_dir.mkdir(parents=True, exist_ok=True)

    class_counts: Counter[str] = Counter()
    labels_written = 0
    for image_id, image in images.items():
        image_name = str(image["file_name"])
        source_image = source_dir / coco_split / image_name
        if not source_image.exists():
            raise FileNotFoundError(f"CarDD image was not found: {source_image}")
        if copy_images:
            shutil.copy2(source_image, image_target_dir / image_name)

        rows: list[str] = []
        for annotation in annotations_by_image.get(image_id, []):
            class_name = categories.get(int(annotation["category_id"]))
            if class_name not in CLASS_NAMES:
                continue
            converted = coco_bbox_to_yolo(annotation["bbox"], int(image["width"]), int(image["height"]))
            if converted is None:
                continue
            class_id = CLASS_NAMES.index(class_name)
            rows.append(f"{class_id} {' '.join(f'{value:.6f}' for value in converted)}")
            class_counts[class_name] += 1

        label_path = label_target_dir / f"{Path(image_name).stem}.txt"
        label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        labels_written += 1

    return {"images": len(images), "labels": labels_written, **dict(sorted(class_counts.items()))}


def write_data_yaml(output_dir: Path) -> Path:
    yaml_path = output_dir / "data.yaml"
    payload = {
        "path": output_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    yaml_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return yaml_path


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not source_dir.exists():
        raise SystemExit(f"CarDD source directory was not found: {source_dir}")

    summary = {
        split_name: prepare_split(source_dir, output_dir, split_name, coco_split, not args.skip_image_copy)
        for split_name, coco_split in SPLITS.items()
    }
    yaml_path = write_data_yaml(output_dir)
    manifest_path = output_dir / "preparation_manifest.json"
    manifest_path.write_text(
        json.dumps({"source_dir": str(source_dir), "data_yaml": str(yaml_path), "classes": CLASS_NAMES, "splits": summary}, indent=2),
        encoding="utf-8",
    )
    print(f"CarDD prepared for YOLO: {yaml_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
