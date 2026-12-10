#!/usr/bin/env python3
"""Aggregate the frozen PSP selector-ablation replay.

When V* target annotations are supplied, this also computes retained-packet
Cov@50 from the exact boxes rendered by each selector.  It never re-runs the
selector or decoder.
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
from metrics import localization_row


def load_annotations(path: Path | None) -> dict[str, list[list[float]]]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.values() if isinstance(raw, dict) else raw
    return {
        str(row["id"]): [list(map(float, box)) for box in row.get("gt_boxes_xyxy", row.get("boxes", []))]
        for row in rows
    }


def aggregate(rows: list[dict], annotations: dict[str, list[list[float]]]) -> dict:
    total = len(rows)
    result = {
        "samples": total,
        "accuracy_percent": 100.0 * sum(str(row["answer"]) == str(row["gt"]) for row in rows) / total if total else 0.0,
        "mean_role_tagged_crops": sum(float(row["selected_crop_count"]) for row in rows) / total if total else 0.0,
    }
    if annotations:
        metrics = []
        for row in rows:
            identifier = str(row["id"])
            if identifier not in annotations or not annotations[identifier]:
                raise ValueError(f"Missing target annotation for replay ID {identifier}")
            boxes = [box for record in row.get("selected_records", []) for box in record.get("boxes", [])]
            metrics.append(localization_row(boxes, annotations[identifier]))
        result["cov50_percent"] = 100.0 * sum(metric["cov50"] for metric in metrics) / len(metrics) if metrics else 0.0
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="PSP replay results.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, help="Optional V* target annotations from localization/build_vstar_annotations.py")
    args = parser.parse_args()
    rows = list(read_jsonl(args.results, key="replay_key").values())
    if not rows:
        raise ValueError("No PSP replay rows found")
    annotations = load_annotations(args.annotations)
    by_variant: dict[str, list[dict]] = defaultdict(list)
    by_variant_category: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        variant = str(row["variant"])
        by_variant[variant].append(row)
        by_variant_category[(variant, str(row.get("category", "Overall") or "Overall"))].append(row)
    payload = {
        "overall": {variant: aggregate(values, annotations) for variant, values in sorted(by_variant.items())},
        "by_category": {
            variant: {category: aggregate(values, annotations) for (name, category), values in sorted(by_variant_category.items()) if name == variant}
            for variant in sorted(by_variant)
        },
    }
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
