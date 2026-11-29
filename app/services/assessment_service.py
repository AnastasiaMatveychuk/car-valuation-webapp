from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import Settings
from app.models.database import AssessmentRepository
from app.models.schemas import AssessmentRequest, DamageDetectionRequest, ImageInput
from app.services.damage_detection import DamageDetector
from app.services.feature_builder import aggregate_visual_summary, build_photo_summary
from app.services.image_preprocessing import load_and_validate_image, persist_image
from app.services.price_prediction import PricePredictor


class AssessmentService:
    def __init__(
        self,
        *,
        settings: Settings,
        repository: AssessmentRepository,
        detector: DamageDetector,
        predictor: PricePredictor,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.detector = detector
        self.predictor = predictor

    def run_assessment(self, request_data: AssessmentRequest) -> dict[str, Any]:
        payload = request_data.model_dump(exclude={"images"})
        photo_results, visual_summary, detector_mode, quality_warnings = self._analyse_images(request_data.images)
        price_result = self.predictor.predict(payload)
        created_at = datetime.now(UTC)

        record = {
            **payload,
            "detected_defects": [
                {**defect, "photo_index": photo["photo_index"]}
                for photo in photo_results
                for defect in photo["detected_defects"]
            ],
            "visual_summary": visual_summary,
            "quality_warnings": quality_warnings,
            "photo_results": photo_results,
            "detector_mode": detector_mode,
            "detector_warning": self._detector_warning(detector_mode),
            "created_at": created_at,
            **price_result,
        }
        assessment_id = self.repository.save_assessment(record)
        record["assessment_id"] = assessment_id
        record["request_snapshot"] = self._request_snapshot(payload, photo_results)
        return record

    def detect_damage(self, request_data: DamageDetectionRequest) -> dict[str, Any]:
        photo_results, visual_summary, detector_mode, quality_warnings = self._analyse_images(request_data.images)
        return {
            "detected_defects": [
                {**defect, "photo_index": photo["photo_index"]}
                for photo in photo_results
                for defect in photo["detected_defects"]
            ],
            "visual_summary": visual_summary,
            "quality_warnings": quality_warnings,
            "photo_results": photo_results,
            "detector_mode": detector_mode,
            "detector_warning": self._detector_warning(detector_mode),
        }

    def get_assessment(self, assessment_id: int) -> dict[str, Any] | None:
        record = self.repository.get_assessment(assessment_id)
        if record:
            record["assessment_id"] = record["id"]
            record["request_snapshot"] = self._request_snapshot(record, record.get("photo_results", []))
            record["visual_summary"] = aggregate_visual_summary(
                [build_photo_summary(photo["detected_defects"]) for photo in record.get("photo_results", [])]
            )
        return record

    def list_history(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.repository.list_assessments(limit=limit)

    def _analyse_images(
        self,
        images: list[ImageInput],
    ) -> tuple[list[dict[str, Any]], dict[str, Any], str, list[str]]:
        photo_results: list[dict[str, Any]] = []
        per_photo_summaries: list[dict[str, Any]] = []
        modes: list[str] = []
        all_warnings: list[str] = []

        for photo_index, image_input in enumerate(images, start=1):
            validated_image = load_and_validate_image(
                image_input.image_base64,
                image_input.image_name,
                self.settings,
            )
            upload_path = persist_image(validated_image, self.settings.upload_dir)
            detections, detector_mode = self.detector.detect(validated_image.image, image_input.image_name)
            annotated_name = f"{Path(upload_path).stem}_detected_{uuid4().hex[:8]}.png"
            annotated_path = self.detector.render_detections(
                validated_image.image,
                detections,
                self.settings.result_dir / annotated_name,
            )
            summary = build_photo_summary(detections)
            per_photo_summaries.append(summary)
            modes.append(detector_mode)

            photo_warnings = list(validated_image.warnings)
            all_warnings.extend(f"{image_input.image_name}: {warning}" for warning in photo_warnings)
            photo_results.append(
                {
                    "photo_index": photo_index,
                    "image_name": image_input.image_name,
                    "image_path": self._to_static_url(upload_path),
                    "annotated_image_path": self._to_static_url(annotated_path),
                    "detected_defects": detections,
                    "visual_summary": summary,
                    "quality_warnings": photo_warnings,
                    "detector_mode": detector_mode,
                }
            )

        visual_summary = aggregate_visual_summary(per_photo_summaries)
        detector_mode = "yolo" if set(modes) == {"yolo"} else (modes[0] if len(set(modes)) == 1 else "mixed")
        return photo_results, visual_summary, detector_mode, all_warnings

    def _to_static_url(self, path: Path) -> str:
        app_static = self.settings.base_dir / "app" / "static"
        relative = path.relative_to(app_static)
        return f"/static/{relative.as_posix()}"

    def _request_snapshot(self, payload: dict[str, Any], photo_results: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "brand": payload.get("brand"),
            "model": payload.get("model"),
            "year": payload.get("year"),
            "mileage": payload.get("mileage"),
            "body_type": payload.get("body_type"),
            "engine_type": payload.get("engine_type"),
            "engine_volume": payload.get("engine_volume"),
            "transmission": payload.get("transmission"),
            "drivetrain": payload.get("drivetrain"),
            "region": payload.get("region"),
            "owners_count": payload.get("owners_count"),
            "trim_level": payload.get("trim_level"),
            "photo_count": len(photo_results),
            "image_names": [photo["image_name"] for photo in photo_results],
        }

    @staticmethod
    def _detector_warning(detector_mode: str) -> str | None:
        if detector_mode == "yolo":
            return None
        if detector_mode == "mixed":
            return "Не для всех фотографий применена YOLO; результат содержит резервные режимы детекции."
        return "Использован резервный режим детекции; результаты имеют демонстрационный характер."
