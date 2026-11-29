import sqlite3
from datetime import UTC, datetime

from app.models.database import AssessmentRepository


def _photo(index: int) -> dict[str, object]:
    return {
        "photo_index": index,
        "image_name": f"view-{index}.jpg",
        "image_path": f"/static/uploads/view-{index}.jpg",
        "annotated_image_path": f"/static/results/view-{index}.png",
        "detected_defects": [
            {
                "class": "scratch", "label_ru": "Царапина", "confidence": 0.91,
                "bbox": [10, 20, 30, 40], "area_ratio": 0.02, "source": "yolo",
            }
        ],
        "visual_summary": {"defects_count": 1},
        "quality_warnings": [],
        "detector_mode": "yolo",
    }


def _record() -> dict[str, object]:
    return {
        "brand": "Kia", "model": "Rio", "year": 2019, "mileage": 65_000,
        "body_type": "sedan", "engine_type": "gasoline", "transmission": "automatic",
        "region": "Moscow", "engine_volume": 1.6, "drivetrain": "fwd", "owners_count": 1,
        "trim_level": "Comfort", "forecast_price": 1_200_000,
        "price_range": {"min": 1_000_000, "max": 1_360_000}, "explanation": ["test"],
        "detector_mode": "yolo", "detector_warning": None,
        "price_model_mode": "real-listings structured forecast", "data_completeness": 1.0,
        "created_at": datetime.now(UTC), "photo_results": [_photo(1), _photo(2)],
    }


def test_repository_stores_photos_and_detections_in_separate_tables(tmp_path) -> None:
    db_path = tmp_path / "assessments.db"
    repository = AssessmentRepository(db_path)
    repository.init_db()
    assessment_id = repository.save_assessment(_record())

    with sqlite3.connect(db_path) as connection:
        assessment_columns = {row[1] for row in connection.execute("PRAGMA table_info(assessments)")}
        photo_count = connection.execute(
            "SELECT COUNT(*) FROM assessment_photos WHERE assessment_id = ?", (assessment_id,)
        ).fetchone()[0]
        detection_count = connection.execute("SELECT COUNT(*) FROM photo_detections").fetchone()[0]

    restored = repository.get_assessment(assessment_id)
    assert "forecast_price" in assessment_columns
    assert "visual_summary" not in assessment_columns
    assert "detected_defects" not in assessment_columns
    assert photo_count == 2
    assert detection_count == 2
    assert restored is not None
    assert [photo["photo_index"] for photo in restored["photo_results"]] == [1, 2]
    assert restored["photo_results"][0]["detected_defects"][0]["class"] == "scratch"
