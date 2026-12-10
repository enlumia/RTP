#!/usr/bin/env python3
"""Run the direct whole-image Base condition used in the main comparison.

This script intentionally bypasses role extraction, HSAR, crop rendering, and
PSP. It uses the same final-answer instruction and greedy decoding convention
as the corresponding RTP adapter.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path


RELEASE_ROOT = Path(__file__).resolve().parents[1]
ANSWER_MAX_NEW_TOKENS = {
    "qwen25": 1024,
    "qwen3": 8,
    "internvl3": 1024,
}


def load_module(backbone: str):
    locations = {
        "qwen25": RELEASE_ROOT / "rtp" / "adapters" / "qwen25" / "rtp_runner.py",
        "qwen3": RELEASE_ROOT / "rtp" / "adapters" / "qwen3" / "rtp_runner.py",
        "internvl3": RELEASE_ROOT / "rtp" / "adapters" / "internvl3" / "rtp_runner.py",
    }
    path = locations[backbone]
    spec = importlib.util.spec_from_file_location(f"rtp_base_{backbone}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def question_prompt(module, item: dict) -> str:
    prompt = str(item["Text"])
    instruction = getattr(module, "ANSWER_INSTRUCTION", "")
    if instruction and "return exactly one uppercase option letter" not in prompt.lower():
        prompt += instruction
    elif not instruction and "answer with the option" not in prompt.lower():
        prompt += "\nAnswer with the option's letter from the given choices directly."
    return prompt


def internvl_answer(
    module,
    model,
    tokenizer,
    max_tiles: int,
    max_new_tokens: int,
    item: dict,
):
    from PIL import Image

    with Image.open(item["image"]) as source:
        image = source.convert("RGBA")
    raw = module.model_chat(
        model,
        tokenizer,
        [image],
        question_prompt(module, item),
        int(max_tiles),
        int(max_new_tokens),
        pack_images=False,
    )
    match = re.search(r"(?:^|\b)([A-D])(?:\b|$)", raw.upper())
    return match.group(1) if match else "", raw


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def run_configuration(args: argparse.Namespace) -> dict:
    """Record inputs and inference settings used to validate a resumed run."""
    return {
        "method": "Base", "backbone": args.backbone, "dataset": args.dataset,
        "model_path": str(args.model_path.resolve()),
        "dataset_path": str(args.dataset_path.resolve()),
        "workspace_root": str(args.workspace_root.resolve()),
        "max_pixels": args.max_pixels, "max_tiles": args.max_tiles,
        "vision_microbatch_size": args.vision_microbatch_size,
        "language_mlp_chunk_size": args.language_mlp_chunk_size,
        "language_norm_chunk_size": args.language_norm_chunk_size,
        "decoding": "greedy",
        "answer_max_new_tokens": ANSWER_MAX_NEW_TOKENS[args.backbone],
        "role_extraction": False, "hsar": False, "psp": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("qwen25", "qwen3", "internvl3"), required=True)
    parser.add_argument("--dataset", choices=("vstar", "hr4k", "hr8k"), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, default=RELEASE_ROOT)
    parser.add_argument("--ids", default="all")
    parser.add_argument("--max-pixels", type=int, default=16384)
    parser.add_argument("--max-tiles", type=int, default=36)
    parser.add_argument("--vision-microbatch-size", type=int, default=8)
    parser.add_argument("--language-mlp-chunk-size", type=int, default=2048)
    parser.add_argument("--language-norm-chunk-size", type=int, default=2048)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # Keep the command help lightweight; the shared iterator imports the
    # HSAR numerical stack only after a real Base run has been requested.
    for directory in (
        RELEASE_ROOT / "rtp" / "hsar",
        RELEASE_ROOT / "rtp" / "psp",
        RELEASE_ROOT / "rtp" / "runtime",
    ):
        sys.path.insert(0, str(directory))
    from rtp_runtime import iter_hrbench, iter_vstar, parse_ids

    if not args.model_path.exists() or not args.dataset_path.is_file():
        raise FileNotFoundError("Provide existing --model-path and --dataset-path values.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "results.jsonl"
    if result_path.exists() and not args.resume:
        raise FileExistsError("Output already exists; use --resume or a new --output-dir.")
    configuration = run_configuration(args)
    config_path = args.output_dir / "config.json"
    if args.resume and result_path.exists():
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != configuration:
            raise ValueError("Resume inputs/settings differ from config.json; use a new output directory.")
    completed = set()
    if args.resume and result_path.exists():
        completed = {
            str(json.loads(line)["id"])
            for line in result_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    write_json(config_path, configuration)
    requested = parse_ids(args.ids)
    if args.dataset == "vstar":
        items = iter_vstar(args.dataset_path, requested, args.workspace_root)
    else:
        items = iter_hrbench(args.dataset_path, args.output_dir / "image_cache", requested)

    module = load_module(args.backbone)
    if args.backbone in {"qwen25", "qwen3"}:
        model, processor = module.load_model(str(args.model_path), int(args.max_pixels))
        adapter_type = module.Qwen25Adapter if args.backbone == "qwen25" else module.Qwen3Adapter
        adapter = adapter_type(model, processor)
        def answer(item):
            _, _, _, inputs, _ = module.get_inputs(
                module.messages([str(item["image"])], question_prompt(module, item)),
                adapter.processor,
                adapter.model,
            )
            output, _ = module.messages2out(
                adapter.model,
                adapter.processor,
                inputs,
                max_new_tokens=ANSWER_MAX_NEW_TOKENS[args.backbone],
                use_cache=True,
            )
            raw = str(output[0] if output else "")
            return module.answer_letter(raw), raw
    else:
        model, tokenizer = module.load_model(
            str(args.model_path),
            int(args.vision_microbatch_size),
            int(args.language_mlp_chunk_size),
            int(args.language_norm_chunk_size),
        )
        def answer(item):
            return internvl_answer(
                module,
                model,
                tokenizer,
                args.max_tiles,
                ANSWER_MAX_NEW_TOKENS[args.backbone],
                item,
            )

    rows = []
    for item in items:
        if str(item["id"]) in completed:
            continue
        prediction, raw = answer(item)
        row = {
            "id": str(item["id"]),
            "group_id": str(item["group_id"]),
            "gt": str(item["Ground truth"]),
            "prediction": prediction,
            "raw_prediction": raw,
            "category": str(item.get("category", "")),
        }
        append_jsonl(result_path, row)
        rows.append(row)
        print(json.dumps({"id": row["id"], "prediction": prediction, "gt": row["gt"]}), flush=True)
    all_rows = [
        json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    correct = sum(row["prediction"] == row["gt"] for row in all_rows)
    write_json(args.output_dir / "summary.json", {
        "method": "Base",
        "backbone": args.backbone,
        "dataset": args.dataset,
        "completed_samples": len(all_rows),
        "correct": correct,
        "accuracy": correct / len(all_rows) if all_rows else 0.0,
    })


if __name__ == "__main__":
    main()
