#!/usr/bin/env python3
"""Aggregate seed-level fixed-evidence interference and PSP purification runs."""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path


HERE = Path(__file__).resolve().parent
if str(HERE.parent / "common") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "common"))
from json_io import read_json, read_jsonl, write_json


def load_runs(sources: list[Path], config: Path | None) -> list[dict]:
    """Require one observation per sample in each seed, condition and crop count."""
    rows = []
    samples = defaultdict(set)
    for source in sources:
        path = source / "results.jsonl" if source.is_dir() else source
        if not path.is_file():
            raise ValueError(f"Missing results file: {path}")
        records = read_jsonl(path, key="run_key")
        if not records:
            raise ValueError(f"Empty results file: {path}")
        for row in records.values():
            group = (int(row["seed"]), str(row["control"]), int(row["k"]))
            sample = str(row["id"])
            if sample in samples[group]:
                raise ValueError(f"Duplicate sample {sample} in {group} at {path}")
            samples[group].add(sample)
            rows.append(row)

    if config is not None:
        spec = read_json(config)
        expected = set(product(map(int, spec["seeds"]), spec["controls"], map(int, spec["k_values"])))
        ids = set(map(str, spec["ids"]))
    else:
        # A partial study can use its own sample subset and seed list.
        conditions = {(control, k) for _, control, k in samples}
        expected = {(seed, control, k) for seed in {g[0] for g in samples}
                    for control, k in conditions}
        ids = next(iter(samples.values()))
    if samples.keys() != expected:
        raise ValueError(f"Run groups differ (seed, control, k). Missing: {sorted(expected - samples.keys())}. "
                         f"Unexpected: {sorted(samples.keys() - expected)}")
    for group, observed in samples.items():
        if observed != ids:
            raise ValueError(f"Sample IDs differ for {group}. Missing: {sorted(ids - observed)}. "
                             f"Unexpected: {sorted(observed - ids)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="One or more run directories or results.jsonl files.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Require all seeds, controls, k values and sample IDs in this protocol JSON.")
    args = parser.parse_args()
    try:
        rows = load_runs(args.runs, args.config)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(str(row["control"]), int(row["k"]))].append(row)
    summary = []
    for (control, k), values in sorted(groups.items()):
        by_seed: dict[int, list[dict]] = defaultdict(list)
        for row in values:
            by_seed[int(row["seed"])].append(row)
        per_seed = []
        for seed, seed_values in sorted(by_seed.items()):
            total = len(seed_values)
            targets = sum(int(row["target_count"]) for row in seed_values)
            distractors = sum(int(row["distractor_count"]) for row in seed_values)
            kept_targets = sum(int(row["kept_target_count"]) for row in seed_values)
            kept_distractors = sum(int(row["kept_distractor_count"]) for row in seed_values)
            before = sum(str(row["before_answer"]) == str(row["gt"]) for row in seed_values)
            after = sum(str(row["after_answer"]) == str(row["gt"]) for row in seed_values)
            per_seed.append({
                "seed": seed, "samples": total,
                "avg_input_crops": (targets + distractors) / total,
                "avg_psp_crops": (kept_targets + kept_distractors) / total,
                "before_accuracy_percent": 100.0 * before / total if total else 0.0,
                "after_psp_accuracy_percent": 100.0 * after / total if total else 0.0,
                "psp_delta_points": 100.0 * (after - before) / total if total else 0.0,
                "target_retention_percent": 100.0 * kept_targets / targets if targets else 0.0,
                "distractor_removal_percent": 100.0 * (distractors - kept_distractors) / distractors if distractors else 0.0,
            })

        def mean(field: str) -> float:
            return sum(float(row[field]) for row in per_seed) / len(per_seed) if per_seed else 0.0

        def sample_sd(field: str) -> float:
            if len(per_seed) < 2:
                return 0.0
            center = mean(field)
            return math.sqrt(sum((float(row[field]) - center) ** 2 for row in per_seed) / (len(per_seed) - 1))

        summary.append({
            "control": control, "k": k, "seeds": len(per_seed),
            "samples_per_seed": sorted({int(row["samples"]) for row in per_seed}),
            "avg_input_crops": mean("avg_input_crops"),
            "avg_psp_crops": mean("avg_psp_crops"),
            "before_accuracy_percent": mean("before_accuracy_percent"),
            "after_psp_accuracy_percent": mean("after_psp_accuracy_percent"),
            "psp_delta_points": mean("psp_delta_points"),
            "target_retention_percent": mean("target_retention_percent"),
            "distractor_removal_percent": mean("distractor_removal_percent"),
            "before_accuracy_sd": sample_sd("before_accuracy_percent"),
            "after_psp_accuracy_sd": sample_sd("after_psp_accuracy_percent"),
            "psp_delta_sd": sample_sd("psp_delta_points"),
            "target_retention_sd": sample_sd("target_retention_percent"),
            "distractor_removal_sd": sample_sd("distractor_removal_percent"),
            "per_seed": per_seed,
        })
    write_json(args.output, {"rows": summary, "input_rows": len(rows), "seeds": sorted({int(row["seed"]) for row in rows})})


if __name__ == "__main__":
    main()
