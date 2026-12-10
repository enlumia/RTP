#!/usr/bin/env python3
"""Run one frozen RTP preset on V*, HR-Bench-4K, or HR-Bench-8K.

The selected preset fixes all algorithmic settings. Paths are provided at run
time; checkpoints and benchmark images remain external.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


RELEASE_ROOT = Path(__file__).resolve().parents[1]
PRESETS_PATH = RELEASE_ROOT / "configs" / "rtp_presets.json"


def read_presets() -> dict[str, dict]:
    payload = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    return {str(item["id"]): item for item in payload["presets"]}


def command_for(preset: dict, args: argparse.Namespace) -> list[str]:
    model = str(preset["model"])
    entrypoints = {
        "qwen25": RELEASE_ROOT / "rtp" / "adapters" / "qwen25" / "rtp_runner.py",
        "qwen3": RELEASE_ROOT / "rtp" / "adapters" / "qwen3" / "rtp_runner.py",
        "internvl3": RELEASE_ROOT / "rtp" / "adapters" / "internvl3" / "rtp_runner.py",
    }
    entrypoint = entrypoints.get(model)
    if entrypoint is None:
        raise ValueError(f"Unsupported model preset: {model}")
    command = [
        args.python,
        str(entrypoint),
        "--dataset", str(preset["dataset"]),
        "--dataset-path", str(args.dataset_path),
        "--model-path", str(args.model_path),
        "--workspace-root", str(args.workspace_root),
        "--output-dir", str(args.output_dir),
        "--attention-layer", str(preset["attention_layer"]),
        "--hidden-layers", ",".join(map(str, preset["hidden_layers"])),
        "--sigma", str(preset["sigma"]),
        "--alpha", str(preset["alpha"]),
        "--lambda-residual", str(preset["lambda"]),
    ]
    if model in {"qwen25", "qwen3"}:
        command.extend([
            "--max-pixels", str(preset["max_pixels"]),
            "--answer-max-new-tokens", str(preset["answer_max_new_tokens"]),
        ])
    else:
        command.extend([
            "--max-tiles", str(preset["max_tiles"]),
            "--vision-microbatch-size", str(preset["vision_microbatch_size"]),
            "--language-mlp-chunk-size", str(preset["language_mlp_chunk_size"]),
            "--language-norm-chunk-size", str(preset["language_norm_chunk_size"]),
        ])
    if args.ids:
        command.extend(["--ids", args.ids])
    if args.resume:
        command.append("--resume")
    if args.retry_oom:
        command.append("--retry-oom")
    return command


def main() -> None:
    presets = read_presets()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(presets), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=RELEASE_ROOT,
        help="Directory containing VStar-Bench when V* image paths use that prefix.",
    )
    parser.add_argument("--ids", help="Optional comma-separated sample IDs; default runs all samples.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-oom", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {args.model_path}")
    if not args.dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {args.dataset_path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    command = command_for(presets[args.preset], args)
    print("Launching:", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=RELEASE_ROOT, check=True)


if __name__ == "__main__":
    main()
