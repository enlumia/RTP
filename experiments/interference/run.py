#!/usr/bin/env python3
"""Run one seed of the fixed-evidence random-crop interference protocol.

The protocol fixes all available V* target boxes, then injects non-overlapping
224x224 crops.  PSP receives no target/random identity: it sees only role-wise
isolated-crop observations.  ``--controls`` reproduces the real, blank,
patch-shuffled, and layout-matched semantic-control conditions.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image


HERE = Path(__file__).resolve().parent
RELEASE_ROOT = HERE.parents[1]
for directory in (RELEASE_ROOT / "experiments" / "common", RELEASE_ROOT / "rtp" / "adapters" / "qwen25", RELEASE_ROOT / "rtp" / "hsar", RELEASE_ROOT / "rtp" / "psp", RELEASE_ROOT / "rtp" / "runtime", HERE):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from hsar_core import LOCATOR_ENTITY_PROMPT, parse_entity_list, question_without_choices
from json_io import append_jsonl, read_json
from run_identity import checkpoint_identity, sha256, start_run
from psp_selector import option_null_observation_prompt, presence_observation_prompt, select_posterior_sufficient_pruning
from rtp_runtime import option_letters, parse_answer_letter, resolve_vstar_image
from rtp_runner import Qwen25Adapter, load_model, messages
from Get_box import get_inputs, messages2out
from protocol import CONTROLS, answer_prompt, compact_layout, controlled_crops, sample_nonoverlapping_boxes, square_around, xywh_to_xyxy


def load_items(dataset_path: Path, workspace_root: Path, ids: set[str] | None) -> list[dict]:
    rows = json.loads(dataset_path.read_text(encoding="utf-8"))
    output = []
    for row in rows:
        sample_id = str(row["id"])
        if ids is not None and sample_id not in ids:
            continue
        image = resolve_vstar_image(row["image_path"], workspace_root, dataset_path)
        with Image.open(image) as source:
            width, height = source.size
        annotation = image.with_suffix(".json")
        payload = json.loads(annotation.read_text(encoding="utf-8"))
        targets = [xywh_to_xyxy(box, width, height) for box in payload.get("bbox", [])]
        if not targets:
            raise ValueError(f"No V* target box annotation for sample {sample_id}")
        output.append({
            "id": sample_id,
            "image": str(image),
            "question": str(row["question"]),
            "gt": str(row.get("labels", row.get("answer", ""))).strip().upper(),
            "category": str(row.get("category", "")),
            "target_boxes": targets,
        })
    return output


def entities(adapter: Qwen25Adapter, question: str, fixed: dict[str, list[str]], sample_id: str) -> list[str]:
    if sample_id in fixed:
        return fixed[sample_id]
    parsed, _raw = adapter.extract_entities(question_without_choices(question))
    return parsed or [question_without_choices(question)]


def decode(model, processor, image_path: str, lpd: Image.Image, question: str) -> tuple[str, str]:
    _ids, _pixels, _grid, inputs, _prompt = get_inputs(
        messages([image_path, lpd], answer_prompt(question)), processor, model
    )
    output, _ = messages2out(model, processor, inputs, max_new_tokens=8, use_cache=True)
    raw = str(output[0] if output else "")
    return parse_answer_letter(raw), raw


def parse_ids(value: str) -> set[str] | None:
    if value.lower() == "all":
        return None
    return {part.strip() for part in value.split(",") if part.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=RELEASE_ROOT / "experiments" / "configs" / "interference_curve_strict169.json",
        help="Frozen protocol JSON. The seed and controls must be declared there.",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--controls", help="Optional comma-separated subset of configured controls.")
    parser.add_argument("--ids", default="all")
    parser.add_argument("--entities-json", type=Path, help="Optional frozen mapping from ID to extracted visual roles.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec = read_json(args.config)
    required = {"experiment", "crop_side", "k_values", "seeds", "controls", "ids"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"Interference config is missing: {sorted(missing)}")
    if args.seed not in {int(value) for value in spec["seeds"]}:
        raise ValueError("--seed is not declared by the frozen interference config")
    controls = tuple(
        part.strip() for part in (args.controls or ",".join(spec["controls"])).split(",") if part.strip()
    )
    if not controls or len(set(controls)) != len(controls) or any(control not in CONTROLS for control in controls):
        raise ValueError(f"--controls must be a subset of {CONTROLS}")
    undeclared = set(controls) - set(spec["controls"])
    if undeclared:
        raise ValueError(f"--controls includes values not declared by the frozen config: {sorted(undeclared)}")
    k_values = sorted({int(value) for value in spec["k_values"]})
    if not k_values or len(k_values) != len(spec["k_values"]) or any(value < 0 or value > 8 for value in k_values):
        raise ValueError("config k_values must be distinct values in [0, 8]")
    max_k = max(k_values)
    crop_side = int(spec["crop_side"])
    if crop_side <= 0:
        raise ValueError("config crop_side must be positive")
    fixed_entities = json.loads(args.entities_json.read_text(encoding="utf-8")) if args.entities_json else {}
    configured_ids = {str(value) for value in spec["ids"]}
    requested_ids = configured_ids if args.ids == "all" else parse_ids(args.ids)
    if requested_ids is None:
        requested_ids = configured_ids
    unknown_ids = requested_ids - configured_ids
    if unknown_ids:
        raise ValueError("--ids must be a subset of the frozen strict-set IDs")
    items = load_items(args.dataset_path, args.workspace_root, requested_ids)
    found_ids = {item["id"] for item in items}
    if not items or found_ids != requested_ids or len(items) != len(found_ids):
        raise ValueError("The supplied V* dataset does not contain every requested strict-set ID")
    if len(items) < 2 and "layout_matched" in controls:
        raise ValueError("layout-matched controls require at least two samples")
    by_id = {item["id"]: item for item in items}
    config = {
        "experiment": spec["experiment"], "frozen_protocol": spec,
        "dataset": str(args.dataset_path.resolve()), "dataset_sha256": sha256(args.dataset_path),
        "seed": args.seed, "crop_side": crop_side, "k_values": k_values, "controls": list(controls),
        "checkpoint": checkpoint_identity(args.model_path), "model": str(args.model_path.resolve()),
        "entities_sha256": sha256(args.entities_json) if args.entities_json else None,
        "image_sha256": {sid: sha256(Path(item["image"])) for sid, item in by_id.items()},
        "target_boxes": {sid: item["target_boxes"] for sid, item in by_id.items()},
        "selection_uses_target_identity": False, "selection_uses_answer": False,
    }
    completed = start_run(args.output_dir, config, args.resume, key="run_key")
    for key, result in completed.items():
        sid, control, k = str(result["id"]), result["control"], result["k"]
        if (sid not in by_id or control not in controls or k not in k_values
                or key != f"{sid}:{control}:{k}" or result["seed"] != args.seed
                or result["gt"] != by_id[sid]["gt"]):
            raise ValueError(f"Saved interference result differs from this run: {key}")
    if len(completed) == len(items) * len(controls) * len(k_values):
        return
    result_path = args.output_dir / "results.jsonl"
    model, processor = load_model(str(args.model_path), 16384)
    adapter = Qwen25Adapter(model, processor)
    ordered_ids = sorted(by_id, key=lambda value: (0, int(value)) if value.isdigit() else (1, value))
    donor = {sample_id: by_id[ordered_ids[(position + 1) % len(ordered_ids)]]["image"] for position, sample_id in enumerate(ordered_ids)}
    for item in items:
        with Image.open(item["image"]) as source:
            image = source.convert("RGB")
        gt_boxes = [square_around(box, image.width, image.height, crop_side) for box in item["target_boxes"]]
        random_boxes = sample_nonoverlapping_boxes(
            image.width, image.height, crop_side, max_k, gt_boxes,
            random.Random(args.seed + int(item["id"])),
        )
        roles = entities(adapter, item["question"], fixed_entities, item["id"])
        for control in controls:
            donor_image = None
            if control == "layout_matched":
                with Image.open(donor[item["id"]]) as source:
                    donor_image = source.convert("RGB")
            crops = controlled_crops(image, gt_boxes, random_boxes, control, item["id"], args.seed, donor_image)
            boxes = gt_boxes + random_boxes
            for k in k_values:
                key = f"{item['id']}:{control}:{k}"
                if key in completed:
                    continue
                active_boxes, active_crops = boxes[:len(gt_boxes) + k], crops[:len(gt_boxes) + k]
                before_lpd = compact_layout(active_boxes, active_crops)
                before_answer, before_raw = decode(model, processor, item["image"], before_lpd, item["question"])
                if k == 0:
                    selected_physical, diagnostics, after_answer, after_raw = list(range(len(gt_boxes))), {"singleton_clean_reference": True}, before_answer, before_raw
                else:
                    family = "option_null" if len(roles) == 1 else "presence"
                    observations, candidates = [], []
                    for role_position, role in enumerate(roles):
                        for physical_index, crop in enumerate(active_crops):
                            symbols = option_letters(item["question"]) + ["X"] if family == "option_null" else ["Y", "N"]
                            observation_prompt = option_null_observation_prompt(role, item["question"], symbols) if family == "option_null" else presence_observation_prompt(role)
                            probabilities = adapter.score_symbols([crop], observation_prompt, symbols, {"max_pixels": 16384})
                            valid = 1.0 - float(probabilities["X"]) if family == "option_null" else float(probabilities["Y"])
                            entry = role_position * len(active_crops) + physical_index
                            candidates.append(entry)
                            observations.append({
                                "entry_idx": entry, "entity_pos": role_position, "box_idx": physical_index,
                                "valid_probability": valid, "evidence_bayes_factor": valid / max(1.0 - valid, 1e-12),
                            })
                    selected_entries, diagnostics = select_posterior_sufficient_pruning(len(roles), candidates, observations)
                    selected_physical = sorted({entry % len(active_crops) for entry in selected_entries})
                    after_lpd = compact_layout([active_boxes[index] for index in selected_physical], [active_crops[index] for index in selected_physical])
                    after_answer, after_raw = decode(model, processor, item["image"], after_lpd, item["question"])
                selected = set(selected_physical)
                target_count = len(gt_boxes)
                payload = {
                    "run_key": key, "id": item["id"], "seed": args.seed, "control": control, "k": k,
                    "gt": item["gt"], "category": item["category"], "roles": roles,
                    "before_answer": before_answer, "before_raw": before_raw,
                    "after_answer": after_answer, "after_raw": after_raw,
                    "selected_physical_indices": selected_physical, "diagnostics": diagnostics,
                    "target_count": target_count, "distractor_count": k,
                    "kept_target_count": len(selected & set(range(target_count))),
                    "kept_distractor_count": len(selected & set(range(target_count, target_count + k))),
                }
                append_jsonl(result_path, payload)
                completed[key] = payload
    print(json.dumps({"completed": len(completed), "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
