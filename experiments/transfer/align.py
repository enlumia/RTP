#!/usr/bin/env python3
"""Align the four Table 2 methods by question ID for paired statistics."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from transfer_inputs import CELLS, check_clusters, frozen_rows


def predictions(path, cell, expected):
    rows = {}
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row["id"])
            if sid in rows or sid not in expected:
                raise ValueError(f"{path}: duplicate or unexpected ID {sid}")
            if row["cell"] != cell or row["gt"] != expected[sid]["gt"] or (
                row["image_sha256"] != expected[sid]["image_sha256"]
            ):
                raise ValueError(f"{path}: model or input mismatch for {sid}")
            if row.get("status", "ok") != "ok" or row.get("psp_status") == "abstained_runtime_error":
                raise ValueError(f"{path}: inference failed for {sid}")
            rows[sid] = row
    if rows.keys() != expected.keys():
        raise ValueError(f"{path}: expected all {len(expected)} predictions, got {len(rows)}")
    return rows


def align(cell, rtp_dir, hide_dir):
    dataset, backbone = cell.split("_")
    expected = frozen_rows(dataset)
    rtp = predictions(rtp_dir / "results.jsonl", cell, expected)
    # Both plug-in runners retain the paired native prediction, including fallbacks.
    folder, key = ("qwen25_hide_psp", "baseline_hide_answer") if backbone == "qwen25" else (
        "psp", "baseline_answer"
    )
    hide = predictions(hide_dir / folder / "results.jsonl", cell, expected)
    rows = []
    for sid in expected:
        r, h = rtp[sid], hide[sid]
        if not r["rgb_cluster"] or r["rgb_cluster"] != h["rgb_cluster"]:
            raise ValueError(f"Image cluster mismatch for {sid}")
        rows.append(dict(id=sid, cell=cell, gt=r["gt"], rgb_cluster=r["rgb_cluster"],
                         base_answer=r["arms"]["base"]["answer"],
                         hide_answer=h[key], hide_psp_answer=h["answer"],
                         psp_answer=r["arms"]["full"]["answer"]))
    check_clusters(dataset, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--rtp-dir", type=Path, required=True)
    parser.add_argument("--hide-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = align(args.cell, args.rtp_dir, args.hide_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    print(f"{len(rows)} questions, {len({r['rgb_cluster'] for r in rows})} images: {args.output}")


if __name__ == "__main__":
    main()
