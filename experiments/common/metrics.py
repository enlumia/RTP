"""Metric implementations shared by the paper's reportable result tables."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any


def box_area(box: Iterable[float] | None) -> float:
    if box is None:
        return 0.0
    values = [float(value) for value in box]
    if len(values) != 4:
        return 0.0
    x0, y0, x1, y1 = values
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def intersection(left: Iterable[float], right: Iterable[float]) -> list[float] | None:
    a0, b0, a1, b1 = (float(value) for value in left)
    c0, d0, c1, d1 = (float(value) for value in right)
    result = [max(a0, c0), max(b0, d0), min(a1, c1), min(b1, d1)]
    return result if box_area(result) > 0.0 else None


def union_area(boxes: Iterable[Iterable[float] | None]) -> float:
    """Exact union area for axis-aligned boxes by a vertical sweep."""
    valid = [list(map(float, box)) for box in boxes if box is not None and box_area(box) > 0.0]
    if not valid:
        return 0.0
    points = sorted({value for box in valid for value in (box[0], box[2])})
    total = 0.0
    for start, end in zip(points[:-1], points[1:]):
        spans = sorted((box[1], box[3]) for box in valid if box[0] < end and box[2] > start)
        merged: list[list[float]] = []
        for top, bottom in spans:
            if not merged or top > merged[-1][1]:
                merged.append([top, bottom])
            else:
                merged[-1][1] = max(merged[-1][1], bottom)
        total += (end - start) * sum(bottom - top for top, bottom in merged)
    return total


def iou(left: Iterable[float], right: Iterable[float]) -> float:
    overlap = intersection(left, right)
    return box_area(overlap or []) / max(box_area(left) + box_area(right) - box_area(overlap or []), 1e-12)


def iog(target: Iterable[float], candidate: Iterable[float]) -> float:
    overlap = intersection(target, candidate)
    return box_area(overlap or []) / max(box_area(target), 1e-12)


def selected_boxes(row: Mapping[str, Any], stage: str) -> list[list[float]]:
    records_key = {"hsar": "records_full", "psp": "records_psp"}.get(stage, stage)
    records = row.get(records_key, [])
    return [list(map(float, box)) for record in records for box in record.get("boxes", [])]


def localization_row(predicted: Iterable[Iterable[float]], targets: Iterable[Iterable[float]]) -> dict[str, float]:
    boxes = [list(map(float, box)) for box in predicted]
    gt_boxes = [list(map(float, box)) for box in targets]
    if not gt_boxes:
        raise ValueError("Localization annotation must provide at least one target box")
    recalls, best_ious, single_iogs = [], [], []
    for target in gt_boxes:
        overlaps = [intersection(target, box) for box in boxes]
        recalls.append(union_area(overlaps) / max(box_area(target), 1e-12))
        best_ious.append(max([iou(target, box) for box in boxes] or [0.0]))
        single_iogs.append(max([iog(target, box) for box in boxes] or [0.0]))
    target_overlap = union_area([intersection(target, box) for target in gt_boxes for box in boxes])
    precision = target_overlap / max(union_area(boxes), 1e-12)
    return {
        "precision": float(precision),
        "recall": float(sum(recalls) / len(recalls)),
        "cov50": float(sum(value >= 0.5 for value in recalls) / len(recalls)),
        "gt_at_50": float(sum(value >= 0.5 for value in single_iogs) / len(single_iogs)),
        "best_iou": float(sum(best_ious) / len(best_ious)),
        "mean_gt_coverage": float(sum(recalls) / len(recalls)),
        "boxes": float(len(boxes)),
    }


def answer_summary(rows: Iterable[Mapping[str, Any]], answer_key: str) -> dict[str, Any]:
    values = list(rows)
    total = len(values)
    correct = sum(str(row.get(answer_key, "")) == str(row.get("gt", "")) for row in values)
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    for row in values:
        category = str(row.get("category", "Overall") or "Overall")
        by_category[category]["total"] += 1
        by_category[category]["correct"] += int(str(row.get(answer_key, "")) == str(row.get("gt", "")))
    return {
        "samples": total,
        "correct": correct,
        "accuracy_percent": 100.0 * correct / total if total else 0.0,
        "by_category": {
            category: {
                **counts,
                "accuracy_percent": 100.0 * counts["correct"] / counts["total"] if counts["total"] else 0.0,
            }
            for category, counts in sorted(by_category.items())
        },
    }
