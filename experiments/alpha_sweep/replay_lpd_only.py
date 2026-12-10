#!/usr/bin/env python3
"""Decode frozen HSAR or PSP packets from compact LPD evidence alone.

This replay implements the answer-decoding half of the reported attention-only
threshold analyses. Its source runs provide the frozen candidate packets and,
when requested, PSP selections. The full source image is read only by the
deterministic renderer and is never passed to the answerer.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
RELEASE_ROOT = EXPERIMENTS.parent
if str(EXPERIMENTS / "common") not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS / "common"))

from json_io import append_jsonl, read_jsonl, write_json


def _module(backbone: str):
    path = RELEASE_ROOT / "rtp" / "adapters" / backbone / "rtp_runner.py"
    spec = importlib.util.spec_from_file_location(f"rtp_{backbone}_lpd_replay", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load RTP adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _decoder(backbone: str, model_path: Path, config: dict):
    module = _module(backbone)
    if backbone == "qwen25":
        model, processor = module.load_model(str(model_path), int(config["max_pixels"]))
        adapter = module.Qwen25Adapter(model, processor)
        return lambda row, records: adapter.answer_lpd_only_records(
            str(row["image"]), records, {"Text": row["question"]}, config
        )
    if backbone == "qwen3":
        model, processor = module.load_model(str(model_path), int(config["max_pixels"]))
        adapter = module.Qwen3Adapter(model, processor)
        return lambda row, records: adapter.answer_lpd_only_records(
            str(row["image"]), records, {"Text": row["question"]}, config
        )
    if backbone == "internvl3":
        from PIL import Image

        model, tokenizer = module.load_model(
            str(model_path),
            int(config["vision_microbatch_size"]),
            int(config["language_mlp_chunk_size"]),
            int(config["language_norm_chunk_size"]),
        )

        def answer(row: dict, records: list[dict]):
            with Image.open(row["image"]) as source:
                image = source.convert("RGBA")
            return module.answer_lpd_only_records(
                model, tokenizer, {"Text": row["question"]}, image, records,
                int(config["max_tiles"]),
            )

        return answer
    raise ValueError(f"Unsupported backbone: {backbone}")


def _source_runs(root: Path) -> list[Path]:
    if (root / "results.jsonl").is_file():
        return [root]
    runs = sorted(path for path in root.iterdir() if path.is_dir() and (path / "results.jsonl").is_file())
    if not runs:
        raise FileNotFoundError(f"No completed RTP runs found under {root}")
    return runs


def _alpha(row: dict, source: Path) -> float:
    config = row.get("configuration", {})
    if "alpha" in config:
        return float(config["alpha"])
    raise ValueError(f"{source}/results.jsonl lacks configuration.alpha")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Grid root or one completed source run.")
    parser.add_argument("--backbone", choices=("qwen25", "qwen3", "internvl3"), required=True)
    parser.add_argument("--model-path", type=Path, required=True, help="Checkpoint used solely for LPD-only decoding.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stages", default="hsar,psp", help="Comma-separated subset of hsar,psp.")
    parser.add_argument("--ids", default="all", help="Optional comma-separated source IDs.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(args.model_path)
    stages = tuple(part.strip() for part in args.stages.split(",") if part.strip())
    if not stages or set(stages) - {"hsar", "psp"}:
        raise ValueError("--stages must be a non-empty subset of hsar,psp")
    requested = None if args.ids == "all" else {part.strip() for part in args.ids.split(",") if part.strip()}
    source_runs = _source_runs(args.source_root.resolve())
    source_rows = []
    seen = set()
    for source in source_runs:
        for identifier, row in read_jsonl(source / "results.jsonl").items():
            if requested is not None and identifier not in requested:
                continue
            alpha = _alpha(row, source)
            key = (alpha, identifier)
            if key in seen:
                raise ValueError(f"Duplicate source alpha/ID pair: {key}")
            seen.add(key)
            source_rows.append((alpha, identifier, source, row))
    if not source_rows:
        raise ValueError("No source records matched --ids")
    source_rows.sort(key=lambda value: (value[0], int(value[1]) if value[1].isdigit() else value[1]))
    common = []
    for _alpha_value, _identifier, _source, row in source_rows:
        config = dict(row["configuration"])
        config.pop("alpha", None)
        common.append(json.dumps(config, sort_keys=True))
    if len(set(common)) != 1:
        raise ValueError("Source runs must share one non-alpha configuration")
    frozen_config = dict(source_rows[0][3]["configuration"])
    if str(frozen_config.get("hsar_variant")) != "attention_only":
        raise ValueError("LPD threshold replay requires attention_only source packets")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "results.jsonl"
    existing = read_jsonl(result_path, key="replay_key") if args.resume and result_path.exists() else {}
    if result_path.exists() and not args.resume:
        raise FileExistsError(f"{result_path} already exists; use --resume or a new --output-dir")
    decoder = _decoder(args.backbone, args.model_path, frozen_config)
    for alpha, identifier, source, row in source_rows:
        for stage in stages:
            replay_key = f"{alpha:.6f}:{identifier}:{stage}"
            if replay_key in existing:
                continue
            records = row["records_full"] if stage == "hsar" else row["records_psp"]
            answer, raw = decoder(row, records)
            payload = {
                "replay_key": replay_key,
                "id": identifier,
                "alpha": alpha,
                "stage": stage,
                "gt": str(row["gt"]),
                "category": str(row.get("category", "")),
                "answer": str(answer),
                "raw": str(raw),
                "crop_count": sum(len(record.get("boxes", [])) for record in records),
                "source_run": str(source),
                "visual_input": "compact LPD only; original image excluded from the answerer",
            }
            append_jsonl(result_path, payload)
            existing[replay_key] = payload
    grouped: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for row in existing.values():
        grouped[(float(row["alpha"]), str(row["stage"]))].append(row)
    summary = []
    for (alpha, stage), rows in sorted(grouped.items()):
        summary.append({
            "alpha": alpha,
            "stage": stage,
            "samples": len(rows),
            "accuracy_percent": 100.0 * sum(row["answer"] == row["gt"] for row in rows) / len(rows),
            "mean_crops": sum(float(row["crop_count"]) for row in rows) / len(rows),
        })
    write_json(args.output_dir / "config.json", {
        "experiment": "Attention-only threshold LPD replay",
        "source_runs": [str(path) for path in source_runs],
        "decoder_backbone": args.backbone,
        "model_path": str(args.model_path),
        "stages": list(stages),
        "frozen_source_configuration": frozen_config,
        "visual_input": "compact LPD only; original image excluded from the answerer",
    })
    write_json(args.output_dir / "summary.json", {"results": summary})


if __name__ == "__main__":
    main()
