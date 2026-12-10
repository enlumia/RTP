#!/usr/bin/env python3
"""Aggregate three frozen RefCOCO+ lambda sweeps and select the global value."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def harmonic3(values):
    return 0.0 if any(value <= 0.0 for value in values) else 3.0 / sum(1.0 / value for value in values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, type=Path, required=True, metavar=("QWEN25", "QWEN3", "INTERNVL3"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    all_rows = []
    for directory in args.runs:
        rows = [json.loads(line) for line in (directory / "results.jsonl").read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != 300:
            raise ValueError(f"Expected 300 validation rows in {directory}, found {len(rows)}")
        all_rows.extend(rows)
    keys = sorted(all_rows[0]["lambda_results"], key=float)
    table = []
    for key in keys:
        values = [row["lambda_results"][key]["metrics"] for row in all_rows]
        loc = sum(float(value["loc_acc_iou50"]) for value in values) / len(values)
        gt50 = sum(float(value["object_cov50"]) for value in values) / len(values)
        area = sum(float(value["area_ratio"]) for value in values) / len(values)
        table.append({"lambda": float(key), "loc_acc_iou50": loc, "gt50": gt50, "area_ratio": area, "utility": harmonic3((loc, gt50, 1.0 - area))})
    selected = max(table, key=lambda row: (row["utility"], -row["area_ratio"], -row["lambda"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": table, "selected_lambda": selected["lambda"], "selection_rule": "max harmonic mean of LocAcc@0.5, GT@50, and 1-union-area ratio"}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
