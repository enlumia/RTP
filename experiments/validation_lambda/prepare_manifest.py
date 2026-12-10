#!/usr/bin/env python3
"""Sample an external RefCOCO+ validation set for lambda selection."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


SOURCE_REPOSITORY = "https://huggingface.co/datasets/lmms-lab/RefCOCOplus"
SOURCE_COMMIT = "a283082593c437efc2bb9876d43bc3075cd914fe"


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def bbox_xyxy(box: list[float]) -> list[float]:
    x, y, width, height = (float(value) for value in box)
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"Invalid RefCOCO+ target box: {box}")
    return [x, y, x + width, y + height]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory containing exactly two val-*.parquet files.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    files = sorted(args.source_dir.glob("val-*.parquet"))
    if len(files) != 2:
        raise FileNotFoundError("Expected exactly two RefCOCO+ validation parquet files")
    grouped: dict[str, list[dict]] = {}
    for path in files:
        for row in pq.read_table(path).to_pylist():
            image_id = str(row["image"]["path"])
            expression = str((row.get("answer") or [""])[0]).strip()
            if expression:
                grouped.setdefault(image_id, []).append(row)
    representatives = []
    for image_id, candidates in grouped.items():
        # Hash ordering makes the choice independent of parquet row order.
        row = min(candidates, key=lambda value: digest(f"{args.seed}:representative:{image_id}:{value['question_id']}"))
        raw = row["image"].get("bytes")
        if not raw:
            raise ValueError(f"RefCOCO+ record has no image bytes: {image_id}")
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
        box = bbox_xyxy(row["bbox"])
        representatives.append({
            "source_question_id": str(row["question_id"]), "source_image_id": image_id,
            "expression": str(row["answer"][0]).strip(), "gt_box_xyxy": box,
            "width": int(width), "height": int(height), "image_bytes": raw,
            "area_fraction": (box[2] - box[0]) * (box[3] - box[1]) / float(width * height),
        })
    ranked = sorted(representatives, key=lambda value: (value["area_fraction"], value["source_image_id"]))
    if len(ranked) < 300:
        raise ValueError("The source split has fewer than 300 eligible distinct images")
    sections = (ranked[:len(ranked) // 3], ranked[len(ranked) // 3:2 * len(ranked) // 3], ranked[2 * len(ranked) // 3:])
    selected = []
    for stratum, section in enumerate(sections):
        label = ("small", "medium", "large")[stratum]
        chosen = sorted(section, key=lambda value: digest(f"{args.seed}:stratum:{stratum}:{value['source_image_id']}"))[:100]
        selected.extend((label, value) for value in chosen)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = args.output_dir / "images"
    image_dir.mkdir(exist_ok=True)
    manifest = []
    for identifier, (stratum, row) in enumerate(sorted(selected, key=lambda value: value[1]["source_image_id"])):
        target = image_dir / f"{identifier:03d}.jpg"
        target.write_bytes(row["image_bytes"])
        manifest.append({
            "id": str(identifier), "source_question_id": row["source_question_id"], "source_image_id": row["source_image_id"],
            "expression": row["expression"], "gt_box_xyxy": row["gt_box_xyxy"],
            "width": row["width"], "height": row["height"], "target_area_fraction": row["area_fraction"],
            "stratum": stratum, "image": str(Path("images") / target.name),
        })
    protocol = {
        "source": {"dataset": "RefCOCO+", "repository": SOURCE_REPOSITORY, "repository_commit": SOURCE_COMMIT, "split": "val"},
        "sampling": {"seed": args.seed, "samples": 300, "distinct_images": 300, "strata": {"small": 100, "medium": 100, "large": 100}},
        "evaluation": {"stage": "HSAR only", "no_vqa_answer": True, "no_psp": True, "lambda_grid": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]},
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
