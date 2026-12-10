#!/usr/bin/env python3
"""Aggregate frozen HSAR/RTP grid cells into accuracy and crop-count rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from json_io import read_json, write_json


def collect(root: Path) -> list[Path]:
    direct = root / "summary.json"
    if direct.is_file() and (root / "config.json").is_file():
        return [root]
    # Aggregate summaries may live inside the grid; only cells have a config.
    return sorted({path.parent for path in root.rglob("summary.json")
                   if (path.parent / "config.json").is_file()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-roots", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for root in args.run_roots:
        for run in collect(root):
            summary, config = read_json(run / "summary.json"), read_json(run / "config.json")
            total = int(summary.get("completed_samples", summary.get("total", 0)))
            if total <= 0:
                continue
            hsar_correct = int(summary.get("hsar_correct", 0))
            psp_correct = int(summary.get("psp_correct", 0))
            hsar_crops = float(summary.get("hsar_box_count", 0)) / total
            psp_crops = float(summary.get("psp_box_count", 0)) / total
            rows.append({
                "run": str(run), "alpha": config.get("alpha"), "lambda": config.get("lambda"),
                "hsar_variant": config.get("hsar_variant", "full_hsar"), "samples": total,
                "hsar_accuracy_percent": 100.0 * hsar_correct / total,
                "rtp_accuracy_percent": 100.0 * psp_correct / total,
                "hsar_mean_crops": hsar_crops, "rtp_mean_crops": psp_crops,
            })
    rows.sort(key=lambda row: (str(row["hsar_variant"]), float(row["alpha"]), float(row["lambda"])))
    write_json(args.output, {"rows": rows})


if __name__ == "__main__":
    main()
