#!/usr/bin/env python3
"""Run the four frozen HSAR internal-ablation conditions."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / "experiments/configs/hsar_internal_ablation_vstar_qwen25.json"
GRID = ROOT / "experiments/common/grid.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ids")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec = json.loads(CONFIG.read_text(encoding="utf-8"))
    for variant in spec["variants"]:
        temporary = dict(spec)
        temporary["hsar_variant"] = variant
        temporary_path = args.output_root / f"{variant}_config.json"
        temporary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path.write_text(json.dumps(temporary, indent=2) + "\n", encoding="utf-8")
        command = [sys.executable, str(GRID), "--config", str(temporary_path), "--model-path", str(args.model_path), "--dataset-path", str(args.dataset_path), "--workspace-root", str(args.workspace_root), "--output-root", str(args.output_root / variant)]
        if args.ids:
            command.extend(["--ids", args.ids])
        if args.resume:
            command.append("--resume")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
