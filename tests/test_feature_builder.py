from app.services.feature_builder import aggregate_visual_summary, build_photo_summary


def _detection(class_name: str, confidence: float, area_ratio: float = 0.01) -> dict:
    return {
        "class": class_name,
        "confidence": confidence,
        "area_ratio": area_ratio,
        "bbox": [1, 1, 10, 10],
    }


def test_photo_summary_describes_detections() -> None:
    summary = build_photo_summary([_detection("scratch", 0.8), _detection("dent", 0.9)])

    assert summary["defects_count"] == 2
    assert summary["classes_present"] == ["dent", "scratch"]
    assert summary["frame_bbox_coverage"] == 0.02
    assert set(summary) == {
        "defects_count", "frame_bbox_coverage", "max_confidence", "avg_confidence",
        "critical_damage", "classes_present", "class_counts", "conclusion",
    }
    assert summary["conclusion"] == "На этом ракурсе выявлены видимые признаки: вмятина, царапина."


def test_photo_summary_does_not_claim_car_is_defect_free_when_no_detections() -> None:
    summary = build_photo_summary([])

    assert summary["conclusion"] == "На этом ракурсе детекции видимых повреждений не получены."


def test_aggregate_summary_keeps_multi_view_findings_descriptive() -> None:
    result = aggregate_visual_summary(
        [
            build_photo_summary([_detection("scratch", 0.8)]),
            build_photo_summary([_detection("scratch", 0.9), _detection("crack", 0.7)]),
        ]
    )

    assert result["photo_count"] == 2
    assert result["detections_count"] == 3
    assert result["class_counts"] == {"crack": 1, "scratch": 2}
    assert result["critical_damage"] is True
    assert result["aggregation_rule"] == "per_view_descriptive_summary"
    assert result["detected_photo_count"] == 2
    assert result["conclusion"] == (
        "На 2 из 2 ракурсов выявлены видимые признаки: трещина, царапина — 2."
    )
