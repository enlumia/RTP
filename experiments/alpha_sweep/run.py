#!/usr/bin/env python3
"""Run one frozen attention-only alpha sweep used in the paradox analysis."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_CONFIG = ROOT / "experiments/configs/attention_alpha_sweep_vstar_qwen25.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help="Frozen alpha-sweep specification (Qwen2.5, Qwen3, or InternVL3).",
    )
    parser.add_argument("--ids")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    command = [sys.executable, str(ROOT / "experiments/common/grid.py"), "--config", str(args.config), "--model-path", str(args.model_path), "--dataset-path", str(args.dataset_path), "--workspace-root", str(args.workspace_root), "--output-root", str(args.output_root)]
    if args.ids:
        command.extend(["--ids", args.ids])
    if args.resume:
        command.append("--resume")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
