#!/usr/bin/env python3
"""Prepare the paper split for RefCOCO+ lambda selection or sample a new split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from PIL import Image


CONFIG = Path(__file__).resolve().parents[1] / "configs/validation_lambda_refcocoplus.json"
SPEC = json.loads(CONFIG.read_text(encoding="utf-8"))


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def bbox_xyxy(box: list[float]) -> list[float]:
    x, y, width, height = (float(value) for value in box)
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"Invalid RefCOCO+ target box: {box}")
    return [x, y, x + width, y + height]


def sample_record(row):
    image_id = str(row["image"]["path"])
    raw = row["image"].get("bytes")
    if not raw:
        raise ValueError(f"RefCOCO+ record has no image bytes: {image_id}")
    with Image.open(io.BytesIO(raw)) as image:
        width, height = image.size
    box = bbox_xyxy(row["bbox"])
    return {
        "source_question_id": str(row["question_id"]), "source_image_id": image_id,
        "expression": str(row["answer"][0]).strip(), "gt_box_xyxy": box,
        "width": int(width), "height": int(height), "image_bytes": raw,
        "area_fraction": (box[2] - box[0]) * (box[3] - box[1]) / float(width * height),
    }


def paper_sample(grouped):
    with CONFIG.with_name(SPEC["paper_ids"]).open(newline="", encoding="utf-8") as stream:
        ids = list(csv.DictReader(stream))
    selected, signature = [], []
    for entry in ids:
        image_id, question_id = entry["source_image_id"], entry["source_question_id"]
        matches = [r for r in grouped.get(image_id, []) if str(r["question_id"]) == question_id]
        if len(matches) != 1:
            raise ValueError(f"Expected one record for {image_id}, question {question_id}")
        row = sample_record(matches[0])
        selected.append((entry["stratum"], row))
        signature.append((image_id, question_id, entry["stratum"], row["expression"],
                          row["gt_box_xyxy"], hashlib.sha256(row["image_bytes"]).hexdigest()))
    if digest(json.dumps(signature, separators=(",", ":"))) != SPEC["paper_sample_sha256"]:
        raise ValueError("Paper sample differs. Check the ID list and RefCOCO+ revision.")
    return selected


def resample(grouped, seed):
    representatives = []
    for image_id, candidates in grouped.items():
        row = min(candidates, key=lambda value: digest(f"{seed}:representative:{image_id}:{value['question_id']}"))
        representatives.append(sample_record(row))
    ranked = sorted(representatives, key=lambda value: (value["area_fraction"], value["source_image_id"]))
    if len(ranked) < 300:
        raise ValueError("The source split has fewer than 300 eligible distinct images")
    sections = (ranked[:len(ranked) // 3], ranked[len(ranked) // 3:2 * len(ranked) // 3], ranked[2 * len(ranked) // 3:])
    selected = []
    for stratum, section in enumerate(sections):
        label = ("small", "medium", "large")[stratum]
        chosen = sorted(section, key=lambda value: digest(f"{seed}:stratum:{stratum}:{value['source_image_id']}"))[:100]
        selected.extend((label, value) for value in chosen)
    return selected


def read_source(source_dir):
    files = sorted(source_dir.glob("val-*.parquet"))
    if len(files) != 2:
        raise FileNotFoundError("Expected exactly two RefCOCO+ validation parquet files")
    import pyarrow.parquet as pq

    grouped: dict[str, list[dict]] = {}
    for path in files:
        for row in pq.read_table(path).to_pylist():
            image_id = str(row["image"]["path"])
            expression = str((row.get("answer") or [""])[0]).strip()
            if expression:
                grouped.setdefault(image_id, []).append(row)
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory containing exactly two val-*.parquet files.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resample", action="store_true", help="Draw a new stratified split (default seed 123)")
    parser.add_argument("--seed", type=int, help="Resampling seed. Supplying a seed implies --resample.")
    args = parser.parse_args()
    grouped = read_source(args.source_dir)
    if args.resample or args.seed is not None:
        seed = SPEC["resampling_seed"] if args.seed is None else args.seed
        selected = resample(grouped, seed)
        sampling = {"mode": "resample", "seed": seed}
    else:
        selected = paper_sample(grouped)
        sampling = {"mode": "paper", "paper_sample_sha256": SPEC["paper_sample_sha256"]}
    selected.sort(key=lambda pair: pair[1]["source_image_id"])
    manifest = []
    for identifier, (stratum, row) in enumerate(selected):
        target = Path("images") / f"{identifier:03d}.jpg"
        manifest.append({
            "id": str(identifier), "source_question_id": row["source_question_id"], "source_image_id": row["source_image_id"],
            "expression": row["expression"], "gt_box_xyxy": row["gt_box_xyxy"],
            "width": row["width"], "height": row["height"], "target_area_fraction": row["area_fraction"],
            "stratum": stratum, "image": str(target),
        })
    protocol = {
        "source": {"dataset": "RefCOCO+", "repository": SPEC["source_repository"],
                   "repository_commit": SPEC["source_commit"], "split": "val"},
        "sampling": {**sampling, "samples": len(manifest), "distinct_images": len(manifest),
                     "strata": SPEC["strata"]},
        "evaluation": {"stage": "HSAR only", "no_vqa_answer": True, "no_psp": True,
                       "lambda_grid": SPEC["lambda_values"]},
    }
    current = args.output_dir / "manifest.json"
    if current.exists() and json.loads(current.read_text(encoding="utf-8")) != manifest:
        raise FileExistsError("A different sample exists here. Use a new output directory.")
    (args.output_dir / "images").mkdir(parents=True, exist_ok=True)
    for item, (_, row) in zip(manifest, selected):
        (args.output_dir / item["image"]).write_bytes(row["image_bytes"])
    current.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
