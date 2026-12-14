#!/usr/bin/env python3
"""Run a cached, stage-one-only RefCOCO+ lambda grid for one frozen backbone."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


HERE = Path(__file__).resolve().parent
RELEASE_ROOT = HERE.parents[1]
for directory in (RELEASE_ROOT / "rtp" / "hsar", HERE.parent / "common"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from hsar_core import component_boxes, semantic_residual_fusion
from run_identity import checkpoint_identity, sha256, start_run


PRESETS = {
    "qwen25": {"attention_layer": 15, "hidden_layers": [7, 15, 23], "sigma": 3.0, "alpha": 0.7, "max_pixels": 16384},
    "qwen3": {"attention_layer": 19, "hidden_layers": [9, 19, 29], "sigma": 3.0, "alpha": 0.7, "max_pixels": 16384},
    "internvl3": {"attention_layer": 17, "hidden_layers": [7, 15, 23], "sigma": 2.0, "alpha": 0.6, "max_tiles": 36, "vision_microbatch_size": 8, "language_mlp_chunk_size": 2048, "language_norm_chunk_size": 2048},
}


def import_runner(backbone: str):
    path = RELEASE_ROOT / "rtp" / "adapters" / backbone / "rtp_runner.py"
    spec = importlib.util.spec_from_file_location(f"rtp_{backbone}_lambda", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def area(box):
    if box is None or len(box) != 4:
        return 0.0
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def overlap(left, right):
    box = [max(left[0], right[0]), max(left[1], right[1]), min(left[2], right[2]), min(left[3], right[3])]
    return box if area(box) > 0 else None


def union_area(boxes):
    valid = [box for box in boxes if box is not None and area(box) > 0]
    points = sorted({value for box in valid for value in (box[0], box[2])})
    total = 0.0
    for start, end in zip(points[:-1], points[1:]):
        spans = sorted((box[1], box[3]) for box in valid if box[0] < end and box[2] > start)
        merged = []
        for top, bottom in spans:
            if not merged or top > merged[-1][1]:
                merged.append([top, bottom])
            else:
                merged[-1][1] = max(merged[-1][1], bottom)
        total += (end - start) * sum(bottom - top for top, bottom in merged)
    return total


def metrics(gt, boxes, width, height):
    intersections = [overlap(gt, box) for box in boxes]
    covered = union_area(intersections)
    gt_area = area(gt)
    best_iou = max([area(item or []) / max(gt_area + area(box) - area(item or []), 1e-12) for box, item in zip(boxes, intersections)] or [0.0])
    coverage = covered / max(gt_area, 1e-12)
    return {"loc_acc_iou50": best_iou >= 0.5, "object_cov50": coverage >= 0.5, "gt_coverage": coverage, "best_iou": best_iou, "area_ratio": union_area(boxes) / float(width * height), "box_count": len(boxes)}


class Extractor:
    def __init__(self, kind: str, model_path: Path):
        self.kind, self.preset, self.runner = kind, PRESETS[kind], import_runner(kind)
        if kind == "qwen25":
            self.model, self.processor = self.runner.load_model(str(model_path), self.preset["max_pixels"])
        elif kind == "qwen3":
            self.model, self.processor = self.runner.load_model(str(model_path), self.preset["max_pixels"])
        else:
            self.model, self.tokenizer = self.runner.load_model(str(model_path), self.preset["vision_microbatch_size"], self.preset["language_mlp_chunk_size"], self.preset["language_norm_chunk_size"])

    def capture(self, image_path: Path, expression: str):
        config = {**self.preset, "lambda": 0.0, "semantic_sigma": 0.0, "hsar_variant": "full_hsar"}
        if self.kind == "qwen25":
            evidence = self.runner.build_entity_evidence_maps(self.model, self.processor, str(image_path), expression, sigma=int(config["sigma"]), semantic_sigma=0.0, layers=tuple(config["hidden_layers"]), residual_strength=0.0, token_selection="all")
            payload = evidence[0]
        elif self.kind == "qwen3":
            evidence = self.runner.build_entity_evidence_maps(self.model, self.processor, str(image_path), expression, sigma=int(config["sigma"]), semantic_sigma=0.0, layers=tuple(config["hidden_layers"]), residual_strength=0.0, token_selection="all", attention_layers=(int(config["attention_layer"]),))
            payload = evidence[0]
        else:
            with Image.open(image_path) as source:
                image = source.convert("RGBA")
            pixels, blocks = self.runner.internvl.load_image(image, max_num=config["max_tiles"])
            pixels = pixels.to(dtype=torch.bfloat16, device=self.model.device)
            with torch.inference_mode():
                features = self.model.extract_feature(pixels)
            _boxes, _metadata, payload = self.runner.localize_role(self.model, self.tokenizer, pixels, blocks, features, image.size, expression, config)
            del pixels, features
            torch.cuda.empty_cache()
        return np.asarray(payload["attention"], dtype=np.float32), np.asarray(payload["semantic"], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=tuple(PRESETS), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lambdas", default="0.0,0.2,0.4,0.6,0.8,1.0")
    parser.add_argument("--ids", default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(args.model_path)
    lambdas = [float(value) for value in args.lambdas.split(",") if value.strip()]
    if not lambdas or len(set(lambdas)) != len(lambdas) or any(not 0.0 <= value <= 1.0 for value in lambdas):
        raise ValueError("--lambdas must be distinct values in [0,1]")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    wanted = None if args.ids == "all" else {part.strip() for part in args.ids.split(",") if part.strip()}
    manifest = [row for row in manifest if wanted is None or str(row["id"]) in wanted]
    by_id = {str(r["id"]): r for r in manifest}
    if not manifest or len(by_id) != len(manifest) or (wanted is not None and set(by_id) != wanted):
        parser.error("Expected one manifest record per requested ID")
    images = {sid: sha256(args.image_root / row["image"]) for sid, row in by_id.items()}
    config = {
        "backbone": args.backbone, "preset": PRESETS[args.backbone], "lambdas": lambdas,
        "manifest": str(args.manifest.resolve()), "manifest_sha256": sha256(args.manifest),
        "checkpoint": checkpoint_identity(args.model_path), "stage1_only": True,
        "image_sha256": images,
    }
    existing = start_run(args.output_dir, config, args.resume)
    for sid, result in existing.items():
        if (sid not in by_id or result.get("backbone") != args.backbone
                or result.get("image_sha256") != images[sid]
                or any(result.get(k) != v for k, v in by_id[sid].items())
                or set(result["lambda_results"]) != {str(x) for x in lambdas}):
            raise ValueError(f"Saved validation result differs from this run: {sid}")
    if len(existing) == len(manifest):
        return
    results_path = args.output_dir / "results.jsonl"
    extractor = Extractor(args.backbone, args.model_path)
    with results_path.open("a", encoding="utf-8") as handle:
        for row in manifest:
            identifier = str(row["id"])
            if identifier in existing:
                continue
            image_path = args.image_root / row["image"]
            attention, semantic = extractor.capture(image_path, str(row["expression"]))
            cache = args.output_dir / "map_cache" / f"{identifier}.npz"
            cache.parent.mkdir(exist_ok=True)
            np.savez_compressed(cache, attention=attention, semantic=semantic)
            outcomes = {}
            for lam in lambdas:
                fused = semantic_residual_fusion(attention, semantic, lam)
                grid, raw_count = component_boxes(fused, PRESETS[args.backbone]["alpha"], top_n=100)
                boxes = [[round(x0 / fused.shape[1] * row["width"]), round(y0 / fused.shape[0] * row["height"]), round(x1 / fused.shape[1] * row["width"]), round(y1 / fused.shape[0] * row["height"])] for x0, y0, x1, y1 in grid]
                outcomes[str(lam)] = {"boxes": boxes, "raw_region_count_before_top100": raw_count, "metrics": metrics(row["gt_box_xyxy"], boxes, row["width"], row["height"])}
            record = {**row, "backbone": args.backbone, "image_sha256": images[identifier],
                      "map_cache": str(cache), "lambda_results": outcomes}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


if __name__ == "__main__":
    main()
