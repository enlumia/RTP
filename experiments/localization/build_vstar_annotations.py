#!/usr/bin/env python3
"""Export V* sidecar boxes into the path-neutral localization-evaluator schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def resolve_image(value: str, workspace: Path, dataset: Path) -> Path:
    if "VStar-Bench" in value:
        return workspace / "VStar-Bench" / value.split("VStar-Bench", 1)[1].lstrip("/\\")
    path = Path(value)
    return path if path.is_absolute() else dataset.parent / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.dataset_path.read_text(encoding="utf-8"))
    output = []
    for row in rows:
        image = resolve_image(str(row["image_path"]), args.workspace_root, args.dataset_path)
        annotation = json.loads(image.with_suffix(".json").read_text(encoding="utf-8"))
        with Image.open(image) as source:
            width, height = source.size
        boxes = []
        for x, y, box_width, box_height in annotation.get("bbox", []):
            x0, y0 = max(0.0, float(x)), max(0.0, float(y))
            x1, y1 = min(float(width), float(x) + float(box_width)), min(float(height), float(y) + float(box_height))
            if x1 > x0 and y1 > y0:
                boxes.append([x0, y0, x1, y1])
        output.append({"id": str(row["id"]), "gt_boxes_xyxy": boxes})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
