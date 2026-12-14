#!/usr/bin/env python3
"""Aggregate three frozen RefCOCO+ lambda sweeps and select the global value."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def harmonic3(values):
    return 0.0 if any(value <= 0.0 for value in values) else 3.0 / sum(1.0 / value for value in values)


def checked_runs(directories):
    if len({p.resolve() for p in directories}) != 3:
        raise ValueError("Expected three distinct run directories")
    required = {"qwen25", "qwen3", "internvl3"}
    seen, all_rows = set(), []
    reference, grid = None, None
    for directory in directories:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        # Accept both the original sweep metadata and the public runner schema.
        model = config.get("backbone", config.get("model_kind"))
        if model not in required or model in seen:
            raise ValueError("Use one run each for qwen25, qwen3 and internvl3")
        seen.add(model)
        values = config.get("lambdas", config.get("lambda_candidates", []))
        keys = {str(float(v)) for v in values}
        if not keys or len(keys) != len(values) or any(not 0 <= float(v) <= 1 for v in keys):
            raise ValueError(f"Invalid lambda grid in {directory}")
        if grid is not None and grid != keys:
            raise ValueError("Lambda grids differ across runs")
        grid = keys
        samples, images, questions = {}, set(), set()
        with (directory / "results.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                sid = str(row["id"])
                image, question = str(row["source_image_id"]), str(row["source_question_id"])
                if sid in samples or image in images or question in questions:
                    raise ValueError(f"Duplicate sample, image or question in {directory}: {sid}")
                images.add(image)
                questions.add(question)
                if row.get("backbone", model) != model or set(row["lambda_results"]) != grid:
                    raise ValueError(f"Unexpected model or incomplete lambda grid in {directory}: {sid}")
                if "image_sha256" in config and (
                    row.get("image_sha256") != config["image_sha256"][sid] or "backbone" not in row
                ):
                    raise ValueError(f"Result does not match run configuration: {sid}")
                samples[sid] = (image, question, row["expression"], row["gt_box_xyxy"],
                                row["stratum"], row.get("image_sha256"))
                for result in row["lambda_results"].values():
                    metrics = result["metrics"]
                    if (metrics["loc_acc_iou50"] not in (0, 1) or metrics["object_cov50"] not in (0, 1)
                            or not 0 <= metrics["area_ratio"] <= 1):
                        raise ValueError(f"Invalid localization metrics in {directory}: {sid}")
                all_rows.append(row)
        if len(samples) != 300:
            raise ValueError(f"Expected 300 validation rows in {directory}, found {len(samples)}")
        if reference is not None and samples != reference:
            raise ValueError("Validation samples differ across runs")
        reference = samples
    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, type=Path, required=True, metavar=("QWEN25", "QWEN3", "INTERNVL3"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        all_rows = checked_runs(args.runs)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(f"Invalid validation inputs: {exc}")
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
