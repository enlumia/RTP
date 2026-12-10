#!/usr/bin/env python3
"""Paired original-HiDe vs original-HiDe+PSP evaluation on V*.

This runner deliberately treats the copied HiDe Qwen2.5 implementation as an
immutable first stage.  It calls the original ``once_infer`` to obtain the
original TAD attention, component proposals, LPD crop, and baseline answer.
PSP receives only the original token/component proposals returned by
``from_img_and_att_get_cropbox``.  It never calls HSAR evidence code, never
changes HiDe's sigma/threshold/coordinate conversion, and uses the original
LPD renderer for every candidate and for the selected final crop.

The original HiDe final crop is a *single* union of all components.  PSP
therefore has to be inserted after original component proposals and before
that final union is decoded; inserting it after ``highlight_imgs`` would leave
no candidate set to select from.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from transformers import AutoProcessor


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SOURCE = HERE / "source_qwen25"
PSP = PROJECT / "rtp" / "psp"

# The baseline source copy wins over similarly named modules elsewhere.
sys.path[:0] = [str(SOURCE), str(PSP)]

from Get_box import (  # noqa: E402
    compact_and_center_with_relative_pos,
    from_img_and_att_get_cropbox,
    get_inputs,
    messages2att,
    messages2out,
)
from inference import once_infer  # noqa: E402
from modeling_qwen2_5_vl_re_infer import Qwen2_5_VLForConditionalGeneration  # noqa: E402
from psp_selector import (  # noqa: E402
    ALGORITHM_VERSION as PSP_VERSION,
    option_null_observation_prompt,
    presence_observation_prompt,
    select_posterior_sufficient_pruning,
)
from utiles import load_dataset_vstar  # noqa: E402


SOURCE_FILES = (
    "Get_box.py",
    "inference.py",
    "modeling_qwen2_5_vl_re_infer.py",
    "utiles.py",
)
VSTAR_DEFAULT = PROJECT / "data" / "VStar" / "vstar.json"
MODEL_DEFAULT = PROJECT / "models" / "Qwen2.5-VL-7B-Instruct"
WORKSPACE_DEFAULT = PROJECT
HIDE_ANSWER_SUFFIX = "\nAnswer with the option's letter from the given choices directly."
SEARCH_PREFIX = "Search the following entities in the images: "


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row["id"])
        if sample_id in rows:
            raise ValueError(f"duplicate result ID {sample_id} in {path}:{line_number}")
        rows[sample_id] = row
    return rows


def source_manifest() -> dict:
    missing = [name for name in SOURCE_FILES if not (SOURCE / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing copied HiDe files: {missing}")
    return {
        "source_kind": "frozen_original_HiDe_Qwen2.5_compatibility_snapshot",
        "copied_files": {name: sha256_file(SOURCE / name) for name in SOURCE_FILES},
        "shared_psp_core": str(PSP / "psp_selector.py"),
        "shared_psp_core_sha256": sha256_file(PSP / "psp_selector.py"),
        "psp_version": PSP_VERSION,
    }


def answer_messages(images: Iterable[object], question: str) -> list[dict]:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": question + HIDE_ANSWER_SUFFIX})
    return [{"role": "user", "content": content}]


def observation_messages(images: Iterable[object], prompt: str) -> list[dict]:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def strict_answer(raw: object) -> str:
    """Use the original Vstar_Metric equality convention, not a forgiving parser."""
    return str(raw or "").strip().upper()


def option_letters(question: str) -> list[str]:
    # V* contains both four-way attribute questions and two-way spatial
    # questions.  Preserve the option alphabet actually printed in the
    # question; imposing A--D would add nonexistent observation outcomes.
    letters = re.findall(r"\(([A-Z])\)", question.upper())
    found = []
    for letter in letters:
        if letter not in found:
            found.append(letter)
    if len(found) < 2:
        raise ValueError(f"V* question has unexpected options: {found!r}")
    return found


def crop_digest(crops: object) -> list[str]:
    values = list(crops or [])
    return [sha256_bytes(str(value).encode("utf-8")) for value in values]


def split_entity_spans(query: str) -> list[tuple[str, int, int]]:
    """Return nonempty comma-delimited original-HIDE entity spans in ``query``."""
    spans = []
    for match in re.finditer(r"[^,]+", query):
        raw = match.group(0)
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        entity = raw.strip()
        if entity:
            spans.append((entity, match.start() + left, match.start() + right))
    return spans


def _tokenized_template(processor, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = processor.tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    ids = [int(value) for value in encoded["input_ids"]]
    offsets = [tuple(map(int, value)) for value in encoded["offset_mapping"]]
    if len(ids) != len(offsets):
        raise AssertionError("tokenizer ID/offset count mismatch")
    return ids, offsets


def map_original_hide_candidate_tokens(
    *,
    processor,
    chat_text: str,
    actual_input_ids: list[int],
    image_end: int,
    query: str,
    candidate_positions: Iterable[int],
) -> tuple[list[str], dict[int, int], dict[int, dict]]:
    """Map HiDe token/component proposals to the exact original entity spans.

    ``from_img_and_att_get_cropbox`` stores candidates by actual input token
    position.  We align the text-only chat template tail after ``vision_end``
    with the processor-expanded model input tail, then use tokenizer character
    offsets.  Original HiDe deliberately computes diagnostic attention for
    *every* token after the image, rather than only lexical entity tokens.
    Consequently its candidate dictionary can also contain leading whitespace
    in a generated entity string, a comma delimiter, and the closing
    ``<|im_end|>`` token.  They are not discarded: leading query whitespace is
    attributed to the first entity, each inter-entity delimiter to the entity
    immediately to its left, and the closing chat token to the final entity.
    This retains every original HiDe component while keeping the roles equal to
    the comma-separated entity program.  All other template tokens remain an
    explicit abstention condition.
    """
    entities = split_entity_spans(query)
    if not entities:
        raise ValueError("original HiDe query has no nonempty entity span")
    query_start = chat_text.find(query)
    if query_start < 0:
        raise RuntimeError("could not locate original HiDe search query in its chat template")
    text_ids, offsets = _tokenized_template(processor, chat_text)
    vision_end_positions = [idx for idx, token in enumerate(text_ids) if token == 151653]
    if not vision_end_positions:
        raise RuntimeError("text template lacks original Qwen vision_end token")
    text_tail_start = vision_end_positions[-1] + 1
    actual_tail_start = int(image_end) + 1
    template_tail_ids = text_ids[text_tail_start:]
    actual_tail_ids = actual_input_ids[actual_tail_start:]
    if template_tail_ids != actual_tail_ids:
        raise RuntimeError(
            "original HiDe text-token tail did not align with processor-expanded input; "
            "refusing approximate role mapping"
        )
    absolute_spans = [
        (entity, query_start + start, query_start + end)
        for entity, start, end in entities
    ]
    role_for_position: dict[int, int] = {}
    detail: dict[int, dict] = {}
    for position in sorted({int(value) for value in candidate_positions}):
        relative = position - actual_tail_start
        if relative < 0 or relative >= len(template_tail_ids):
            detail[position] = {"status": "outside_text_tail"}
            continue
        start, end = offsets[text_tail_start + relative]
        overlaps = [
            role_idx
            for role_idx, (_entity, left, right) in enumerate(absolute_spans)
            if max(start, left) < min(end, right)
        ]
        token_text = chat_text[start:end]
        if len(overlaps) == 1:
            role_for_position[position] = overlaps[0]
            detail[position] = {
                "status": "assigned",
                "entity_pos": overlaps[0],
                "offset": [start, end],
                "text": token_text,
                "attribution": "entity_token_overlap",
            }
        elif not overlaps:
            # The whitespace/comma span between two original HIDE entities
            # belongs to the preceding predicate segment.  Retaining it is
            # required for exact proposal-set equivalence with HIDE.
            preceding = [
                role_idx
                for role_idx, (_entity, _left, right) in enumerate(absolute_spans)
                if right <= start
            ]
            is_query_delimiter = query_start <= start and end <= query_start + len(query)
            is_closing_chat_token = start >= query_start + len(query) and token_text == "<|im_end|>"
            # Some Qwen tokenizations attach a generated leading space to the
            # fixed search-prefix, so the textual search for ``query`` can be
            # one space early.  A whitespace candidate before *any* mapped
            # entity segment has no predecessor and is therefore exactly the
            # leading delimiter of the first entity.
            is_leading_query_whitespace = not preceding and token_text.isspace()
            if is_leading_query_whitespace:
                role = 0
                attribution = "leading_query_whitespace_to_first_entity"
            elif preceding and (is_query_delimiter or is_closing_chat_token):
                role = preceding[-1]
                attribution = (
                    "delimiter_to_preceding_entity"
                    if is_query_delimiter
                    else "closing_chat_token_to_final_entity"
                )
            else:
                role = None
                attribution = None
            if role is not None:
                role_for_position[position] = role
                detail[position] = {
                    "status": "assigned",
                    "entity_pos": role,
                    "offset": [start, end],
                    "text": token_text,
                    "attribution": attribution,
                }
            else:
                detail[position] = {
                    "status": "unassigned_nonentity_token",
                    "offset": [start, end],
                    "text": token_text,
                }
        else:
            detail[position] = {
                "status": "ambiguous_entity_boundary",
                "offset": [start, end],
                "text": chat_text[start:end],
                "entity_positions": overlaps,
            }
    return [item[0] for item in entities], role_for_position, detail


def flatten_original_hide_proposals(
    img_merged_boxes: Mapping[object, Mapping[object, list]],
    role_for_position: Mapping[int, int],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Preserve the original insertion order and normalized coordinates exactly."""
    full: list[dict] = []
    assigned: list[dict] = []
    unassigned: list[dict] = []
    source_order = 0
    entry_idx = 0
    for token_position, by_image in img_merged_boxes.items():
        token_position = int(token_position)
        role = role_for_position.get(token_position)
        for image_index, boxes in by_image.items():
            image_index = int(image_index)
            for box_position, box in enumerate(boxes):
                normalized = [float(value) for value in box]
                if len(normalized) != 4:
                    raise ValueError(f"invalid original HiDe box: {normalized!r}")
                row = {
                    "token_position": token_position,
                    "image_index": image_index,
                    "box_position": int(box_position),
                    "box": normalized,
                    "source_order": source_order,
                }
                full.append(row)
                source_order += 1
                if role is None:
                    unassigned.append(row)
                else:
                    assigned.append({**row, "entity_pos": int(role), "entry_idx": entry_idx})
                    entry_idx += 1
    return full, assigned, unassigned


def records_from_entries(role_names: list[str], entries: Iterable[Mapping[str, object]]) -> list[dict]:
    records = [{"entity": entity, "boxes": []} for entity in role_names]
    for entry in entries:
        records[int(entry["entity_pos"])]["boxes"].append(list(entry["box"]))
    return records


def render_original_hide_boxes(image_path: str, boxes: list[list[float]]) -> list[object]:
    if not boxes:
        raise RuntimeError("cannot ask original HiDe renderer to render an empty selection")
    rendered, _returned_boxes = compact_and_center_with_relative_pos(0, 1, image_path, boxes)
    if not rendered:
        raise RuntimeError("original HiDe LPD renderer returned no crop")
    return list(rendered)


def score_symbols(model, processor, crops: list[object], prompt: str, symbols: list[str]) -> dict[str, float]:
    """The shared PSP Qwen symbol-likelihood observation, without an HSAR frontend."""
    _text, _image_inputs, _video_inputs, inputs, _kwargs = get_inputs(
        observation_messages(crops, prompt), processor, model
    )
    with torch.inference_mode():
        output = model(**inputs, use_cache=False, logits_to_keep=1)
    logits = output.logits[0, -1].float()
    values = []
    for symbol in symbols:
        token_ids = set()
        for spelling in (symbol, " " + symbol):
            encoded = processor.tokenizer.encode(spelling, add_special_tokens=False)
            if len(encoded) == 1:
                token_ids.add(int(encoded[0]))
        if not token_ids:
            raise RuntimeError(f"no single-token realization for observation symbol {symbol!r}")
        values.append(torch.logsumexp(logits[sorted(token_ids)], dim=0))
    probabilities = torch.softmax(torch.stack(values), dim=0).detach().cpu().tolist()
    del inputs, output, logits, values
    torch.cuda.empty_cache()
    return {symbol: float(probabilities[index]) for index, symbol in enumerate(symbols)}


def answer_with_original_hide_decoder(
    model,
    processor,
    image_path: str,
    highlights: list[object],
    question: str,
) -> str:
    _text, _image_inputs, _video_inputs, inputs, _kwargs = get_inputs(
        answer_messages([image_path] + list(highlights), question), processor, model
    )
    output, _ = messages2out(model, processor, inputs)
    return str(output[0] if output else "")


def build_observations(
    model,
    processor,
    entries: list[dict],
    role_names: list[str],
    question: str,
    letters: list[str],
    image_path: str,
) -> tuple[str, list[dict], int]:
    family = "option_null" if len(role_names) == 1 else "presence"
    observations = []
    for entry in entries:
        candidate_crop = render_original_hide_boxes(image_path, [list(entry["box"])])
        entity = role_names[int(entry["entity_pos"])]
        if family == "presence":
            symbols = ["Y", "N"]
            prompt = presence_observation_prompt(entity)
            probabilities = score_symbols(model, processor, candidate_crop, prompt, symbols)
            valid = float(probabilities["Y"])
        else:
            symbols = letters + ["X"]
            prompt = option_null_observation_prompt(entity, question, symbols)
            probabilities = score_symbols(model, processor, candidate_crop, prompt, symbols)
            valid = 1.0 - float(probabilities["X"])
        observations.append({
            "entry_idx": int(entry["entry_idx"]),
            "entity_pos": int(entry["entity_pos"]),
            "token_position": int(entry["token_position"]),
            "source_order": int(entry["source_order"]),
            "box": list(entry["box"]),
            "observation_prompt": prompt,
            "observation_symbols": symbols,
            "probabilities": probabilities,
            "valid_probability": valid,
            "evidence_bayes_factor": valid / max(1.0 - valid, 1e-12),
            "candidate_crop_digest": crop_digest(candidate_crop),
        })
    return family, observations, len(observations)


def original_hide_frontend(model, processor, sample: Mapping[str, object], sigma: float, alpha: float) -> dict:
    """Run the copied original HiDe path and retain its unmodified proposals."""
    image_path = str(sample["image"])
    question = str(sample["Text"])
    messages = [{"role": "user", "content": [{"type": "image", "image": image_path}]}]
    outputs = once_infer(
        model,
        processor,
        dict(sample),
        messages,
        [image_path],
        [image_path],
        question,
        [float(sigma)],
        [float(alpha)],
    )
    payload = outputs[str(float(sigma))][str(float(alpha))]
    (
        prompt_output,
        baseline_output,
        _crop_list,
        highlight_imgs,
        _baseline_messages,
        words_lines,
        img_merged_boxes,
        bounding_boxes,
        attention_maps,
    ) = payload
    # Recreate only the processor inputs (no extra model forward) for exact
    # token-offset role mapping of the already-produced original proposals.
    entity_query = str(prompt_output[0] if prompt_output else "")
    if entity_query:
        search_query = entity_query
        search_messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": SEARCH_PREFIX + search_query},
            ],
        }]
    else:
        search_query = question + HIDE_ANSWER_SUFFIX
        search_messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": SEARCH_PREFIX + search_query},
            ],
        }]
    chat_text, _image_inputs, _video_inputs, mapping_inputs, _kwargs = get_inputs(
        search_messages, processor, model
    )
    actual_input_ids = [int(value) for value in mapping_inputs["input_ids"][0].detach().cpu().tolist()]
    image_end_positions = [
        idx for idx, value in enumerate(actual_input_ids) if int(value) == 151653
    ]
    if not image_end_positions:
        raise RuntimeError("original HiDe mapping input has no vision_end marker")
    del mapping_inputs
    torch.cuda.empty_cache()
    return {
        "entity_query": entity_query,
        "search_query": search_query,
        "chat_text": chat_text,
        "actual_input_ids": actual_input_ids,
        "image_end": image_end_positions[-1],
        "baseline_raw": str(baseline_output[0] if baseline_output else ""),
        "baseline_highlights": list(highlight_imgs),
        "baseline_crop_digest": crop_digest(highlight_imgs),
        "img_merged_boxes": img_merged_boxes,
        "words_lines": words_lines,
        "bounding_boxes_after_original_lpd": bounding_boxes,
        "attention_map_token_positions": sorted(int(key) for key in attention_maps.get(0, {})),
    }


def evaluate_sample(model, processor, sample: Mapping[str, object], args) -> dict:
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    front = original_hide_frontend(model, processor, sample, args.sigma, args.alpha)
    baseline_answer = strict_answer(front["baseline_raw"])
    candidate_positions = [int(value) for value in front["img_merged_boxes"].keys()]
    roles, mapping, mapping_detail = map_original_hide_candidate_tokens(
        processor=processor,
        chat_text=str(front["chat_text"]),
        actual_input_ids=list(front["actual_input_ids"]),
        image_end=int(front["image_end"]),
        query=str(front["search_query"]),
        candidate_positions=candidate_positions,
    )
    full, entries, unassigned = flatten_original_hide_proposals(front["img_merged_boxes"], mapping)
    source_boxes = [list(row["box"]) for row in full]
    if not source_boxes:
        raise RuntimeError("original HiDe produced no token/component proposals")
    # This parity check is deliberately executed before PSP.  It proves that
    # the source proposals, their order, and the original LPD renderer still
    # reconstruct the crop decoded by the original HiDe baseline.
    rerendered_full = render_original_hide_boxes(str(sample["image"]), source_boxes)
    full_crop_parity = crop_digest(rerendered_full) == list(front["baseline_crop_digest"])
    if not full_crop_parity:
        raise RuntimeError("original HiDe all-candidate crop did not reproduce baseline highlight crop")

    role_counts = Counter(int(entry["entity_pos"]) for entry in entries)
    missing_roles = [index for index in range(len(roles)) if role_counts[index] == 0]
    eligible = not unassigned and not missing_roles and bool(entries)
    observations: list[dict] = []
    crop_observation_forwards = 0
    selector_diagnostics: dict
    selected_indices: list[int]
    observation_family = "option_null" if len(roles) == 1 else "presence"
    psp_status = "applied"
    if not eligible:
        # This is an explicit abstention, never a hidden fallback.  In
        # particular, dropping unmatched original-HIDE components would make
        # the apparent PSP result no longer a post-HIDE selection experiment.
        selected_indices = [int(entry["entry_idx"]) for entry in entries]
        selector_diagnostics = {
            "algorithm_version": PSP_VERSION,
            "abstained": True,
            "reason": "unmapped_original_candidate_or_role_without_candidate",
            "unassigned_component_count": len(unassigned),
            "missing_role_positions": missing_roles,
        }
        psp_status = "abstained"
        selected_highlights = list(front["baseline_highlights"])
        psp_raw = str(front["baseline_raw"])
        answer_source = "original_hide_baseline_cache"
    else:
        singleton_shortcut = all(role_counts[index] == 1 for index in range(len(roles)))
        if singleton_shortcut:
            selector_diagnostics = {
                "algorithm_version": PSP_VERSION,
                "abstained": True,
                "reason": "unobserved_singleton_shortcut",
            }
            selected_indices = [int(entry["entry_idx"]) for entry in entries]
        else:
            observation_family, observations, crop_observation_forwards = build_observations(
                model,
                processor,
                entries,
                roles,
                str(sample["Text"]),
                option_letters(str(sample["Text"])),
                str(sample["image"]),
            )
            selected_indices, selector_diagnostics = select_posterior_sufficient_pruning(
                len(roles),
                [int(entry["entry_idx"]) for entry in entries],
                observations,
            )
        selected_set = set(selected_indices)
        selected_entries = [
            entry for entry in sorted(entries, key=lambda row: int(row["source_order"]))
            if int(entry["entry_idx"]) in selected_set
        ]
        all_entry_indices = {int(entry["entry_idx"]) for entry in entries}
        if selected_set == all_entry_indices:
            selected_highlights = list(front["baseline_highlights"])
            psp_raw = str(front["baseline_raw"])
            answer_source = "original_hide_baseline_cache"
        else:
            selected_highlights = render_original_hide_boxes(
                str(sample["image"]), [list(entry["box"]) for entry in selected_entries]
            )
            psp_raw = answer_with_original_hide_decoder(
                model,
                processor,
                str(sample["image"]),
                selected_highlights,
                str(sample["Text"]),
            )
            answer_source = "fresh_original_hide_decoder"
    psp_answer = strict_answer(psp_raw)
    elapsed = time.perf_counter() - started
    return {
        "id": str(sample["id"]),
        "category": str(sample.get("category", "")),
        "gt": str(sample["Ground truth"]).strip().upper(),
        "question": str(sample["Text"]),
        "image": str(sample["image"]),
        "front_end": "copied_original_HiDe_Qwen2.5_TAD_LPD",
        "candidate_source": "original_HiDe_img_merged_boxes_before_final_LPD_union",
        "original_hide_parameters": {
            "attention_layer": 15,
            "sigma": float(args.sigma),
            "alpha": float(args.alpha),
            "max_pixels": int(args.max_pixels),
            "renderer_coordinate_rule": "original_HiDe_int(normalized_bound * image_extent)",
        },
        "original_hide_entity_query": front["entity_query"],
        "original_hide_search_query": front["search_query"],
        "original_hide_baseline_raw": front["baseline_raw"],
        "original_hide_answer": baseline_answer,
        "original_hide_crop_digest": front["baseline_crop_digest"],
        "original_hide_full_crop_replay_digest": crop_digest(rerendered_full),
        "original_hide_full_crop_parity": full_crop_parity,
        "roles": roles,
        "role_mapping": {str(key): value for key, value in mapping_detail.items()},
        "raw_component_candidates": full,
        "psp_candidates": entries,
        "unassigned_original_components": unassigned,
        "missing_role_positions": missing_roles,
        "observation_family": observation_family,
        "observations": observations,
        "crop_observation_forwards": crop_observation_forwards,
        "psp_status": psp_status,
        "psp_version": PSP_VERSION,
        "psp_diagnostics": selector_diagnostics,
        "selected_indices": selected_indices,
        "selected_component_count": len(selected_indices),
        "psp_crop_digest": crop_digest(selected_highlights),
        "psp_raw": psp_raw,
        "psp_answer": psp_answer,
        "psp_answer_source": answer_source,
        "timing": {"elapsed_seconds": elapsed},
        "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def write_checkpoint(run_dir: Path, rows: Mapping[str, dict], failures: list[dict]) -> None:
    json_dump(run_dir / "checkpoint.json", {
        "updated_at_utc": utc_now(),
        "completed_ids": sorted(rows, key=lambda value: int(value)),
        "completed_count": len(rows),
        "failure_count": len(failures),
    })


def validate_result(row: Mapping[str, object]) -> None:
    if not bool(row["original_hide_full_crop_parity"]):
        raise ValueError(f"crop parity failed for ID {row['id']}")
    if str(row["psp_status"]) == "applied":
        candidates = row["psp_candidates"]
        observations = row["observations"]
        indices = [int(entry["entry_idx"]) for entry in candidates]
        if observations:
            actual, diagnostics = select_posterior_sufficient_pruning(
                len(row["roles"]), indices, observations
            )
            if actual != [int(value) for value in row["selected_indices"]]:
                raise ValueError(f"PSP reselection mismatch for ID {row['id']}")
            if not diagnostics.get("abstained") and float(diagnostics["joint_coverage"]) <= 0.5:
                raise ValueError(f"non-strict PSP coverage for ID {row['id']}")


def summarize(rows: list[dict], expected_ids: set[str], failures: list[dict], manifest: Mapping[str, object]) -> dict:
    ids = {str(row["id"]) for row in rows}
    if len(ids) != len(rows):
        raise ValueError("duplicate IDs in result table")
    missing = sorted(expected_ids - ids, key=int)
    extras = sorted(ids - expected_ids, key=int)
    for row in rows:
        validate_result(row)
    baseline_correct = sum(row["original_hide_answer"] == row["gt"] for row in rows)
    psp_correct = sum(row["psp_answer"] == row["gt"] for row in rows)
    fixes = [row["id"] for row in rows if row["original_hide_answer"] != row["gt"] and row["psp_answer"] == row["gt"]]
    regressions = [row["id"] for row in rows if row["original_hide_answer"] == row["gt"] and row["psp_answer"] != row["gt"]]
    eligible = [row for row in rows if row["psp_status"] == "applied"]
    return {
        "status": "PASS" if not missing and not extras and not failures else "INCOMPLETE",
        "experiment": "copied-original-HiDe-Qwen2.5-V* + PSP-v2",
        "method_boundary": "PSP is applied after original HiDe token/component proposals and before original final LPD union/decode",
        "total_expected": len(expected_ids),
        "completed": len(rows),
        "missing_ids": missing,
        "extra_ids": extras,
        "failure_events": len(failures),
        "original_hide_correct": baseline_correct,
        "original_hide_accuracy": baseline_correct / len(rows) if rows else 0.0,
        "hide_psp_correct": psp_correct,
        "hide_psp_accuracy": psp_correct / len(rows) if rows else 0.0,
        "fixes_vs_original_hide": fixes,
        "regressions_vs_original_hide": regressions,
        "net_gain": len(fixes) - len(regressions),
        "psp_applied_samples": len(eligible),
        "psp_abstained_samples": len(rows) - len(eligible),
        "original_component_candidates": sum(len(row["raw_component_candidates"]) for row in rows),
        "psp_candidate_components": sum(len(row["psp_candidates"]) for row in rows),
        "psp_selected_components": sum(int(row["selected_component_count"]) for row in rows),
        "crop_observation_forwards": sum(int(row["crop_observation_forwards"]) for row in rows),
        "fresh_selected_decodes": sum(row["psp_answer_source"] == "fresh_original_hide_decoder" for row in rows),
        "all_original_hide_crop_parity": all(bool(row["original_hide_full_crop_parity"]) for row in rows),
        "sum_sample_elapsed_seconds": sum(float(row["timing"]["elapsed_seconds"]) for row in rows),
        "peak_allocated_bytes": max((int(row["peak_memory_allocated_bytes"]) for row in rows), default=0),
        "peak_reserved_bytes": max((int(row["peak_memory_reserved_bytes"]) for row in rows), default=0),
        "manifest": manifest,
    }


def load_model(model_path: Path, max_pixels: int, device: str):
    processor = AutoProcessor.from_pretrained(
        str(model_path), use_fast=True,
        min_pixels=256 * 28 * 28,
        max_pixels=int(max_pixels) * 28 * 28,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=device,
    ).eval()
    return model, processor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, default=VSTAR_DEFAULT)
    parser.add_argument("--workspace-root", type=Path, default=WORKSPACE_DEFAULT)
    parser.add_argument("--model-path", type=Path, default=MODEL_DEFAULT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-pixels", type=int, default=16384)
    parser.add_argument("--sigma", type=float, default=3.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=2077)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    if (args.sigma, args.alpha, args.max_pixels) != (3.0, 0.7, 16384):
        raise ValueError("this original-HiDe comparison is frozen at sigma=3, alpha=0.7, max_pixels=16384")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the copied original HiDe Qwen2.5 runner")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at_utc": utc_now(),
        "dataset": "V*",
        "dataset_path": str(args.dataset_path.resolve()),
        "model_path": str(args.model_path.resolve()),
        "runtime": {"device": args.device, "max_pixels": args.max_pixels, "seed": args.seed},
        "original_hide": {"attention_layer": 15, "sigma": 3.0, "alpha": 0.7},
        "psp": {
            "version": PSP_VERSION,
            "prior": "p(|H|=k) proportional to 1/(k(k+1))",
            "decision": "exact_minimum_cardinality_strict_joint_coverage_greater_than_half",
            "observation": "option_null_if_one_original_HiDe_entity_else_presence",
        },
        "source": source_manifest(),
    }
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists():
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        comparable = {key: value for key, value in manifest.items() if key != "created_at_utc"}
        stored_comparable = {key: value for key, value in stored.items() if key != "created_at_utc"}
        if stored_comparable != comparable:
            raise ValueError("run directory manifest differs from the requested frozen original-HiDe+PSP configuration")
    else:
        json_dump(manifest_path, manifest)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = load_dataset_vstar(args.dataset_path, str(args.workspace_root))
    expected_ids = {str(item["id"]) for item in dataset}
    if args.ids is not None:
        wanted = {str(value) for value in args.ids}
        dataset = [item for item in dataset if str(item["id"]) in wanted]
        expected_ids = wanted
        absent = wanted - {str(item["id"]) for item in dataset}
        if absent:
            raise ValueError(f"requested IDs not in V*: {sorted(absent, key=int)}")
    if len(expected_ids) != len(dataset):
        raise ValueError("duplicate/missing V* IDs before evaluation")
    results_path = run_dir / "results.jsonl"
    failures_path = run_dir / "failures.jsonl"
    completed = read_jsonl(results_path) if args.resume else {}
    if completed and not args.resume:
        raise FileExistsError("run directory already contains results; pass --resume")
    failures = []
    if failures_path.exists():
        failures = [json.loads(line) for line in failures_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    model, processor = load_model(args.model_path, args.max_pixels, args.device)
    started = time.perf_counter()
    for sample in dataset:
        sample_id = str(sample["id"])
        if sample_id in completed:
            continue
        try:
            row = evaluate_sample(model, processor, sample, args)
            row["manifest_sha256"] = sha256_file(manifest_path)
            append_jsonl(results_path, row)
            completed[sample_id] = row
            write_checkpoint(run_dir, completed, failures)
            print(json.dumps({
                "id": sample_id,
                "hide": row["original_hide_answer"],
                "psp": row["psp_answer"],
                "gt": row["gt"],
                "status": row["psp_status"],
                "candidates": len(row["psp_candidates"]),
                "selected": row["selected_component_count"],
                "crop_observation_forwards": row["crop_observation_forwards"],
                "seconds": row["timing"]["elapsed_seconds"],
            }, ensure_ascii=False), flush=True)
        except Exception as error:  # Preserve an actionable failure record for resume.
            event = {
                "at_utc": utc_now(),
                "id": sample_id,
                "exception": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            }
            append_jsonl(failures_path, event)
            failures.append(event)
            torch.cuda.empty_cache()
            write_checkpoint(run_dir, completed, failures)
            if args.fail_fast:
                raise
    del model
    torch.cuda.empty_cache()
    rows = [completed[key] for key in sorted(completed, key=int)]
    summary = summarize(rows, expected_ids, failures, manifest)
    summary["wall_seconds_this_invocation"] = time.perf_counter() - started
    json_dump(run_dir / "summary.json", summary)
    json_dump(run_dir / "strict_audit.json", {
        "status": "PASS" if summary["status"] == "PASS" else "INCOMPLETE",
        "checks": [
            "copied_source_hashes",
            "original_HiDe_all_component_crop_replay_parity",
            "exact_shared_PSP_v2_reselection",
            "strict_joint_coverage_when_PSP_applied",
            "no_HSAR_v3_frontend_or_round_quantization",
            "paired_original_HiDe_answer_protocol",
        ],
        "summary": summary,
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
