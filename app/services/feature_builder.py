from __future__ import annotations

from collections import Counter
from typing import Any

from app.services.damage_config import CLASS_LABELS, CRITICAL_CLASSES


def _format_findings(class_counts: Counter[str] | dict[str, int]) -> str:
    """Return a user-facing list of detected classes without pricing claims."""
    findings: list[str] = []
    for class_name, count in sorted(class_counts.items()):
        label = CLASS_LABELS.get(class_name, class_name).lower()
        findings.append(f"{label} — {count}" if count > 1 else label)
    return ", ".join(findings)


def build_photo_summary(detections: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe visible findings on one photograph without pricing them.

    A detector bounding box describes a finding in a frame. It is not treated
    as the physical area of a defect or as a monetary loss.
    """
    counts = Counter(str(item["class"]) for item in detections)
    confidences = [float(item.get("confidence", 0.0)) for item in detections]
    coverage = sum(float(item.get("area_ratio", 0.0)) for item in detections)

    class_counts = dict(sorted(counts.items()))
    findings_text = _format_findings(class_counts)
    conclusion = (
        f"На этом ракурсе выявлены видимые признаки: {findings_text}."
        if findings_text
        else "На этом ракурсе детекции видимых повреждений не получены."
    )

    return {
        "defects_count": len(detections),
        "frame_bbox_coverage": round(coverage, 4),
        "max_confidence": round(max(confidences, default=0.0), 3),
        "avg_confidence": round(sum(confidences) / len(confidences), 3) if confidences else 0.0,
        "critical_damage": any(item["class"] in CRITICAL_CLASSES for item in detections),
        "classes_present": sorted(counts),
        "class_counts": class_counts,
        "conclusion": conclusion,
    }


def aggregate_visual_summary(per_photo_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate separate exterior views into an explainable visual report.

    Findings from distinct views are not deduplicated automatically: the
    detector cannot reliably decide whether two frames show the same damage.
    The report therefore keeps per-view findings and exposes only descriptive
    aggregate counts.
    """
    if not per_photo_summaries:
        raise ValueError("At least one analysed photograph is required.")

    counts: Counter[str] = Counter()
    confidences: list[float] = []
    coverages: list[float] = []
    total_detections = 0
    detected_photo_count = 0
    critical = False

    for summary in per_photo_summaries:
        counts.update(summary.get("class_counts", {}))
        total_detections += int(summary.get("defects_count", 0))
        detected_photo_count += int(summary.get("defects_count", 0) > 0)
        confidences.append(float(summary.get("avg_confidence", 0.0)))
        coverages.append(float(summary.get("frame_bbox_coverage", 0.0)))
        critical = critical or bool(summary.get("critical_damage", False))

    class_counts = dict(sorted(counts.items()))
    findings_text = _format_findings(class_counts)
    conclusion = (
        "По загруженным фотографиям детекции видимых повреждений не получены."
        if not findings_text
        else (
            f"На {detected_photo_count} из {len(per_photo_summaries)} ракурсов "
            f"выявлены видимые признаки: {findings_text}."
        )
    )

    return {
        "photo_count": len(per_photo_summaries),
        "detections_count": total_detections,
        "classes_present": sorted(counts),
        "class_counts": class_counts,
        "detected_photo_count": detected_photo_count,
        "critical_damage": critical,
        "max_frame_bbox_coverage": round(max(coverages, default=0.0), 4),
        "mean_frame_bbox_coverage": round(sum(coverages) / len(coverages), 4),
        "avg_detection_confidence": round(sum(confidences) / len(confidences), 3),
        "aggregation_rule": "per_view_descriptive_summary",
        "conclusion": conclusion,
    }
