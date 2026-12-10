#!/usr/bin/env python3
"""Aggregate RTP runtime and GPU-memory telemetry from formal run artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
if str(HERE.parent / "common") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "common"))
from json_io import read_json, read_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=HERE.parent / "configs" / "efficiency.json",
        help="Frozen efficiency-reporting specification.",
    )
    args = parser.parse_args()
    spec = read_json(args.config)
    if spec.get("experiment") != "Single-GPU RTP efficiency aggregation":
        raise ValueError("Unexpected efficiency configuration")
    summary = read_json(args.run / "summary.json")
    rows = list(read_jsonl(args.run / "results.jsonl").values())
    session_file = args.run / "execution_sessions.jsonl"
    # Runtime session records are append-only and have no sample/session ID.
    sessions = []
    if session_file.is_file():
        with session_file.open(encoding="utf-8") as handle:
            sessions = [json.loads(line) for line in handle if line.strip()]
    stage_one = [float(row.get("timing", {}).get("elapsed_wall_seconds", 0.0)) for row in rows]
    payload = {
        "samples": len(rows),
        "total_execution_wall_seconds": float(summary.get("total_execution_wall_seconds", summary.get("elapsed_seconds", 0.0))),
        "mean_per_sample_wall_seconds": sum(stage_one) / len(stage_one) if stage_one else 0.0,
        "execution_sessions": len(sessions),
        "peak_gpu_memory": summary.get("peak_gpu_memory", {}),
        "crop_observation_forwards": int(summary.get("crop_observation_forwards", 0)),
        "answer_forwards": int(summary.get("answer_forwards", 0)),
    }
    write_json(args.output, {"frozen_spec": spec, **payload})


if __name__ == "__main__":
    main()
