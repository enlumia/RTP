#!/usr/bin/env python3
"""Summarize the module-level HSAR-versus-RTP ablation from a formal RTP run."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
if str(HERE.parent / "common") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "common"))
from json_io import read_jsonl, write_json
from metrics import answer_summary


def crops(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows) if rows else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Formal RTP output directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(read_jsonl(args.run / "results.jsonl").values())
    if not rows:
        raise ValueError("No RTP result rows found")
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("category", "Overall") or "Overall")].append(row)
    payload = {
        "hsar": {**answer_summary(rows, "hsar_answer"), "mean_crops": crops(rows, "hsar_box_count")},
        "rtp": {**answer_summary(rows, "psp_answer"), "mean_crops": crops(rows, "psp_box_count")},
        "by_category": {},
    }
    for category, values in sorted(groups.items()):
        hsar = answer_summary(values, "hsar_answer")
        rtp = answer_summary(values, "psp_answer")
        payload["by_category"][category] = {
            "hsar_accuracy_percent": hsar["accuracy_percent"],
            "rtp_accuracy_percent": rtp["accuracy_percent"],
            "accuracy_delta_points": rtp["accuracy_percent"] - hsar["accuracy_percent"],
            "hsar_mean_crops": crops(values, "hsar_box_count"),
            "rtp_mean_crops": crops(values, "psp_box_count"),
            "removed_percent": 100.0 * (1.0 - sum(float(row["psp_box_count"]) for row in values) / max(1.0, sum(float(row["hsar_box_count"]) for row in values))),
        }
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
