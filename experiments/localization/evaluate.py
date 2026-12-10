#!/usr/bin/env python3
"""Evaluate candidate or retained RTP crops against frozen target boxes.

Annotation JSON can be either a list of rows or an ID-keyed object.  Each row
must contain ``id`` and ``gt_boxes_xyxy`` (or ``boxes``).  The script reports
question-mean target purity precision, union GT-coverage recall, mean box
count, Cov@50, and single-crop GT@50 for a standard RTP ``results.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
for directory in (HERE.parent / "common",):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from json_io import read_jsonl, write_json
from metrics import localization_row, selected_boxes


def annotations(path: Path) -> dict[str, list[list[float]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.values() if isinstance(payload, dict) else payload
    output = {}
    for row in rows:
        identifier = str(row["id"])
        boxes = row.get("gt_boxes_xyxy", row.get("boxes"))
        if not boxes:
            raise ValueError(f"Annotation {identifier} has no target boxes")
        output[identifier] = [[float(value) for value in box] for box in boxes]
    return output


def average(rows: list[dict]) -> dict:
    fields = ("precision", "recall", "cov50", "gt_at_50", "best_iou", "mean_gt_coverage", "boxes")
    return {field: sum(float(row[field]) for row in rows) / len(rows) if rows else 0.0 for field in fields}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--stage", choices=("hsar", "psp"), default="psp")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predicted = read_jsonl(args.results)
    targets = annotations(args.annotations)
    if set(predicted) - set(targets):
        raise ValueError("Some result IDs have no localization annotation")
    records = []
    for identifier, row in predicted.items():
        metric = localization_row(selected_boxes(row, args.stage), targets[identifier])
        records.append({"id": identifier, "category": str(row.get("category", "Overall") or "Overall"), **metric})
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        grouped[row["category"]].append(row)
    payload = {
        "stage": args.stage,
        "overall": average(records),
        "by_category": {category: average(values) for category, values in sorted(grouped.items())},
        "per_question": records,
    }
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
