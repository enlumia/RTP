"""Evaluate Qwen3 HiDe VStar JSONL outputs without relying on answer formatting."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


FINAL_ANSWER = re.compile(r"<FINAL_OUTPUT>\s*\(?\s*([ABCD])\s*\)?\s*(?:</FINAL_OUTPUT>|$)", re.IGNORECASE)
OPTION = re.compile(r"(?<![A-Za-z0-9_])([ABCD])(?![A-Za-z0-9_])", re.IGNORECASE)


def read_json_objects(path):
    text = Path(path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    offset = 0
    while offset < len(text):
        while offset < len(text) and text[offset].isspace():
            offset += 1
        if offset >= len(text):
            break
        value, offset = decoder.raw_decode(text, offset)
        yield from value if isinstance(value, list) else [value]


def extract_option(text):
    """Read a tagged answer or a single unambiguous standalone option label."""
    final = FINAL_ANSWER.findall(str(text))
    if final:
        return final[-1].upper()
    options = OPTION.findall(str(text))
    labels = {option.upper() for option in options}
    return labels.pop() if len(labels) == 1 else None


def main(result_path, output_path=None):
    rows = list(read_json_objects(result_path))
    if not rows:
        raise ValueError(f"No result objects found in {result_path}")
    if all("id" in row for row in rows) and len({str(row["id"]) for row in rows}) != len(rows):
        raise ValueError("Repeated sample IDs; use one prediction per question")
    methods = sorted({method for row in rows for method in row["answer"]})
    totals = {method: {"correct": 0, "total": 0, "missing": 0} for method in methods}
    categories = defaultdict(lambda: {method: {"correct": 0, "total": 0, "missing": 0} for method in methods})
    for row in rows:
        ground_truth = str(row["Ground truth"]).strip().upper()
        if ground_truth not in {"A", "B", "C", "D"}:
            raise ValueError(f"Invalid ground-truth option: {ground_truth!r}")
        category = row.get("category", row.get("Category", ""))
        for method in methods:
            prediction = extract_option(row["answer"].get(method, ""))
            for stats in (totals[method], categories[category][method]):
                stats["total"] += 1
                stats["missing"] += prediction is None
                stats["correct"] += prediction == ground_truth

    def summarize(stats):
        return {
            method: {
                **values,
                "accuracy": values["correct"] / values["total"] if values["total"] else 0.0,
            }
            for method, values in stats.items()
        }

    report = {
        "answer_parser": "tag_or_unambiguous_standalone_option",
        "num_samples": len(rows),
        "overall": summarize(totals),
        "by_category": {category: summarize(stats) for category, stats in sorted(categories.items())},
    }
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if output_path is None:
        print(serialized)
    else:
        Path(output_path).write_text(serialized + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VStar Qwen3 HiDe results.")
    parser.add_argument("result_path", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    main(arguments.result_path, arguments.output)
