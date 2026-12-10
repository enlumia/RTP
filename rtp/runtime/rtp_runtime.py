"""Model-independent end-to-end runner for the released RTP method.

The two Qwen entry points in this release implement only a thin model adapter.
Dataset iteration, exact cache signatures, candidate flattening, PSP, answer
accounting, resume semantics, and the result schema live here so Qwen2.5,
Qwen3, and InternVL3 cannot silently acquire different second-stage rules.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import re
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image

from psp_selector import (
    ALGORITHM_VERSION as PSP_VERSION,
    option_null_observation_prompt,
    presence_observation_prompt,
    select_posterior_sufficient_pruning,
)
from hsar_core import (
    ALGORITHM_VERSION as HSAR_VERSION,
    DEFAULT_COMPONENT_LIMIT,
    ENTITY_PARSER_VERSION,
    component_boxes,
    normalize_map,
    parse_entity_list,
    question_without_choices,
)


RUNTIME_VERSION = "rtp_runtime_v1_exact_recoverable_observability"
ARTIFACT_SCHEMA_VERSION = "rtp_artifacts_v1"
CHECKPOINT_SCHEMA_VERSION = "rtp_checkpoint_v1"
FAILURE_SCHEMA_VERSION = "rtp_failure_v1"
SESSION_SCHEMA_VERSION = "rtp_execution_session_v1"
OPTION_RE = re.compile(r"\(([A-Z])\)")


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def same_algorithm_configuration(
    left: Mapping[str, object], right: Mapping[str, object]
) -> bool:
    """Compare persisted configurations while ignoring generation-cache I/O.

    Generation-cache usage controls execution memory and is excluded from
    the comparison of algorithm settings.
    """
    ignored = {"generation_use_cache"}
    return (
        {key: value for key, value in left.items() if key not in ignored}
        == {key: value for key, value in right.items() if key not in ignored}
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(value: object) -> str:
    return sha256_bytes((canonical_json(value) + "\n").encode("utf-8"))


def write_json(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")


def _torch():
    """Import torch lazily so deterministic selector/unit tests stay light."""
    try:
        import torch
    except ImportError:
        return None
    return torch


def reset_cuda_peak_memory() -> None:
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def synchronize_cuda() -> None:
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except RuntimeError as error:
            # A failed allocation can leave a pending CUDA error. The caller
            # will record the original OOM and continue after cache release.
            if not is_cuda_oom(error):
                raise


def cuda_memory_snapshot() -> dict:
    """Return process-local CUDA memory telemetry without affecting inference."""
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "device": None,
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "peak_allocated_bytes": 0,
            "peak_reserved_bytes": 0,
        }
    device = torch.cuda.current_device()
    return {
        "cuda_available": True,
        "device": int(device),
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def release_cuda_after_oom() -> None:
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_cuda_oom(error: BaseException) -> bool:
    torch = _torch()
    oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if oom_type is not None and isinstance(error, oom_type):
        return True
    text = str(error).lower()
    return "out of memory" in text and (
        "cuda" in text or "cudnn" in text or "cublas" in text
    )


def failure_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    output = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                output.append(json.loads(line))
    return output


def execution_session_rows(path: str | Path) -> list[dict]:
    return failure_rows(path)


def update_peak_memory(high_water: Mapping[str, object], current: Mapping[str, object]) -> dict:
    """Combine process-local peak snapshots without changing CUDA state."""
    result = dict(high_water)
    for key in ("peak_allocated_bytes", "peak_reserved_bytes", "allocated_bytes", "reserved_bytes"):
        result[key] = max(int(result.get(key, 0)), int(current.get(key, 0)))
    result["cuda_available"] = bool(result.get("cuda_available", False) or current.get("cuda_available", False))
    if current.get("device") is not None:
        result["device"] = current["device"]
    else:
        result.setdefault("device", None)
    return result


def unresolved_oom_ids(path: str | Path, completed_ids: Iterable[str]) -> set[str]:
    """Return failed OOM samples not subsequently completed successfully."""
    completed = {str(value) for value in completed_ids}
    return {
        str(row["id"])
        for row in failure_rows(path)
        if str(row.get("kind")) == "cuda_oom" and str(row.get("id")) not in completed
    }


def write_checkpoint(
    output_dir: str | Path,
    *,
    dataset: str,
    config: Mapping[str, object],
    completed_ids: Iterable[str],
    deferred_oom_ids: Iterable[str],
    last_event: Mapping[str, object],
) -> None:
    """Atomically persist the exact resume state after every terminal sample event."""
    write_json(Path(output_dir) / "checkpoint.json", {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "updated_at_utc": utc_now(),
        "dataset": str(dataset),
        "configuration_signature": signature(dict(config)),
        "completed_ids": sorted((str(value) for value in completed_ids), key=lambda value: int(value)),
        "deferred_oom_ids": sorted((str(value) for value in deferred_oom_ids), key=lambda value: int(value)),
        "last_event": dict(last_event),
    })


def append_execution_session(
    output_dir: str | Path,
    *,
    dataset: str,
    config: Mapping[str, object],
    started_at_utc: str,
    started: float,
    completed_start: int,
    completed_end: int,
    successful_samples: int,
    oom_samples: int,
    skipped_deferred_oom_samples: int,
    session_peak: Mapping[str, object],
    status: str,
    execution_options: Mapping[str, object] | None = None,
) -> None:
    append_jsonl(Path(output_dir) / "execution_sessions.jsonl", {
        "schema_version": SESSION_SCHEMA_VERSION,
        "started_at_utc": str(started_at_utc),
        "finished_at_utc": utc_now(),
        "dataset": str(dataset),
        "configuration_signature": signature(dict(config)),
        "elapsed_wall_seconds": float(time.perf_counter() - started),
        "completed_samples_at_start": int(completed_start),
        "completed_samples_at_end": int(completed_end),
        "successful_samples_this_session": int(successful_samples),
        "oom_samples_this_session": int(oom_samples),
        "skipped_deferred_oom_samples": int(skipped_deferred_oom_samples),
        "peak_gpu_memory": dict(session_peak),
        "status": str(status),
        "execution_options": dict(execution_options or {}),
    })


def _relative_artifact_path(path: Path, output_dir: Path) -> str:
    return path.resolve().relative_to(output_dir.resolve()).as_posix()


def save_evidence_artifact(
    output_dir: str | Path,
    localization_signature_value: str,
    entity_index: int,
    entity: str,
    evidence: Mapping[str, object],
    alpha: float,
) -> dict:
    """Persist the exact HSAR role maps without changing localization.

    The cache contains the purified attention evidence A, scale-matched
    semantic evidence S, fused evidence F, residual S(1-A), and the alpha
    superlevel mask used by connected-component proposal generation.
    """
    output_root = Path(output_dir)
    path = output_root / "evidence_cache" / str(localization_signature_value) / f"role_{int(entity_index):03d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    key_map = {
        "attention": "attention_map",
        "semantic": "semantic_map",
        "fused": "fused_map",
        "residual": "semantic_residual_map",
    }
    for source_key, stored_key in key_map.items():
        value = evidence.get(source_key)
        if value is not None:
            current = np.asarray(value, dtype=np.float32)
            if current.size:
                arrays[stored_key] = current
    if "fused_map" not in arrays:
        raise ValueError(f"Missing fused HSAR evidence for role {entity!r}")
    if "semantic_residual_map" not in arrays and {
        "attention_map", "semantic_map"
    }.issubset(arrays):
        arrays["semantic_residual_map"] = arrays["semantic_map"] * (1.0 - arrays["attention_map"])
    arrays["threshold_mask"] = (arrays["fused_map"] >= float(alpha)).astype(np.uint8)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "entity_index": int(entity_index),
        "entity": str(entity),
        "path": _relative_artifact_path(path, output_root),
        "sha256": sha256_file(path),
        "arrays": {
            key: {"shape": [int(value) for value in array.shape], "dtype": str(array.dtype)}
            for key, array in arrays.items()
        },
    }


def _rendered_item_to_image(value: object) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGBA")
    if isinstance(value, np.ndarray):
        return Image.fromarray(value).convert("RGBA")
    text = str(value)
    if "base64," in text:
        raw = base64.b64decode(text.split("base64,", 1)[1])
        return Image.open(io.BytesIO(raw)).convert("RGBA")
    path = Path(text)
    if path.is_file():
        return Image.open(path).convert("RGBA")
    try:
        raw = base64.b64decode(text, validate=True)
        return Image.open(io.BytesIO(raw)).convert("RGBA")
    except Exception as error:
        raise ValueError("Unsupported rendered crop artifact") from error


def save_rendered_artifact(
    output_dir: str | Path,
    localization_signature_value: str,
    name: str,
    rendered: object,
) -> list[dict]:
    """Save the exact model-adapter crop representation as relocatable PNGs."""
    output_root = Path(output_dir)
    directory = output_root / "crop_cache" / str(localization_signature_value)
    directory.mkdir(parents=True, exist_ok=True)
    items = list(rendered) if isinstance(rendered, (list, tuple)) else [rendered]
    artifacts = []
    for index, item in enumerate(items):
        suffix = f"_{index:02d}" if len(items) > 1 else ""
        path = directory / f"{name}{suffix}.png"
        temporary = path.with_name(path.name + ".tmp")
        image = _rendered_item_to_image(item)
        image.save(temporary, format="PNG")
        temporary.replace(path)
        artifacts.append({
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "path": _relative_artifact_path(path, output_root),
            "sha256": sha256_file(path),
            "size": [int(image.width), int(image.height)],
            "mode": image.mode,
        })
        image.close()
    return artifacts


def localization_artifacts_exist(localization: Mapping[str, object], output_dir: str | Path) -> bool:
    artifacts = localization.get("evidence_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return False
    root = Path(output_dir)
    return all(
        isinstance(row, Mapping)
        and (root / str(row.get("path", ""))).is_file()
        and sha256_file(root / str(row["path"])) == str(row.get("sha256", ""))
        for row in artifacts
    )


def jsonl_table(path: str | Path, key: str = "id") -> dict[str, dict]:
    path = Path(path)
    output: dict[str, dict] = {}
    if not path.exists():
        return output
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                output[str(row[key])] = row
    return output


def parse_ids(value: object) -> set[int] | None:
    text = str(value).strip().lower()
    if text == "all":
        return None
    return {int(part.strip()) for part in text.split(",") if part.strip()}


def validate_frozen_hsar_preset(
    args: argparse.Namespace,
    *,
    attention_layer: int,
    hidden_layers: Iterable[int],
    sigma: float = 3.0,
    alpha: float = 0.7,
    lambda_residual: float = 0.6,
) -> None:
    """Reject accidental ablation parameters in a formal experiment entry point."""
    actual_hidden = [
        int(value) for value in str(args.hidden_layers).split(",") if value.strip()
    ]
    expected_hidden = [int(value) for value in hidden_layers]
    mismatches = []
    if int(args.attention_layer) != int(attention_layer):
        mismatches.append(f"attention_layer={args.attention_layer}, expected {attention_layer}")
    if actual_hidden != expected_hidden:
        mismatches.append(f"hidden_layers={actual_hidden}, expected {expected_hidden}")
    for name, actual, expected in (
        ("sigma", float(args.sigma), float(sigma)),
        ("alpha", float(args.alpha), float(alpha)),
        ("lambda_residual", float(args.lambda_residual), float(lambda_residual)),
    ):
        if actual != expected:
            mismatches.append(f"{name}={actual}, expected {expected}")
    if mismatches:
        raise ValueError(
            "Formal HSAR+PSP entry points use the frozen release preset; "
            "run ablations from analysis scripts instead: " + "; ".join(mismatches)
        )


def resolve_vstar_image(raw: object, workspace_root: str | Path, json_path: str | Path) -> Path:
    value = str(raw)
    root = Path(workspace_root)
    if "VStar-Bench" in value:
        suffix = value.split("VStar-Bench", 1)[1].lstrip("/\\")
        candidate = root / "VStar-Bench" / suffix
    else:
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = Path(json_path).resolve().parent / candidate
    if not candidate.exists():
        raise FileNotFoundError(candidate)
    return candidate.resolve()


def iter_vstar(path: str | Path, requested: set[int] | None, workspace_root: str | Path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    for raw in rows:
        sample_id = int(raw["id"])
        if requested is not None and sample_id not in requested:
            continue
        yield {
            "id": str(sample_id),
            "group_id": str(sample_id),
            "Text": str(raw["question"]),
            "Ground truth": str(raw.get("labels", raw.get("answer", ""))).strip().upper(),
            "category": str(raw.get("category", "")),
            "image": str(resolve_vstar_image(raw["image_path"], workspace_root, path)),
        }


def cached_base64_image(encoded: object, cache_dir: str | Path) -> Path:
    text = str(encoded)
    if text.startswith("data:image") and "," in text:
        text = text.split(",", 1)[1]
    raw = base64.b64decode(text)
    path = Path(cache_dir) / (sha256_bytes(raw) + ".img")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path


def iter_hrbench(path: str | Path, cache_dir: str | Path, requested: set[int] | None):
    """Read option-permuted HR-Bench rows and materialize their embedded images."""
    import pyarrow.parquet as pq

    columns = ["index", "answer", "question", "A", "B", "C", "D", "category", "cycle_category", "image"]
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=16, columns=columns):
        for raw in batch.to_pylist():
            sample_id = int(raw["index"])
            if requested is not None and sample_id not in requested:
                continue
            text = "\n".join([
                str(raw["question"]),
                "(A) " + str(raw["A"]),
                "(B) " + str(raw["B"]),
                "(C) " + str(raw["C"]),
                "(D) " + str(raw["D"]),
            ])
            yield {
                "id": str(sample_id),
                "group_id": str(sample_id // 4),
                "Text": text,
                "Ground truth": str(raw["answer"]).strip().upper(),
                "category": str(raw.get("category", "")),
                "cycle_category": str(raw.get("cycle_category", "")),
                "image": str(cached_base64_image(raw["image"], cache_dir)),
            }


def option_letters(question: object) -> list[str]:
    values = OPTION_RE.findall(str(question))
    return values or ["A", "B", "C", "D"]


def parse_answer_letter(value: object) -> str:
    text = str(value or "").strip().upper()
    match = re.search(r"(?:^|\b)([A-D])(?:\b|$)", text)
    return match.group(1) if match else ""


def flatten_candidates(records: list[dict]) -> list[dict]:
    """Assign stable global IDs in role order, then box order within each role."""
    rows = []
    for entity_pos, record in enumerate(records):
        for box_idx, box in enumerate(record.get("boxes", [])):
            rows.append({
                "entry_idx": len(rows),
                "entity_pos": int(entity_pos),
                "box_idx": int(box_idx),
                "box": [float(value) for value in box],
            })
    return rows


def records_from_selection(records: list[dict], candidates: list[dict], selected_indices: Iterable[int]) -> list[dict]:
    """Rebuild the renderer's role-grouped records from global candidate IDs."""
    chosen = set(int(value) for value in selected_indices)
    output = []
    for entity_pos, record in enumerate(records):
        boxes = [
            candidate["box"] for candidate in candidates
            if int(candidate["entity_pos"]) == entity_pos and int(candidate["entry_idx"]) in chosen
        ]
        if boxes:
            output.append({**record, "boxes": boxes})
    return output


def quantize_records_for_renderer(records: list[dict], config: Mapping[str, object]) -> list[dict]:
    """Round image-space bounds once, before crop scoring or packet rendering.

    The unpruned and pruned packets use the same rounded geometry, which is
    also stored in the cache signatures and output records.
    """
    rule = str(config.get("bbox_renderer_coordinate_quantization", ""))
    if rule != "python_round_before_original_lpd":
        raise ValueError(f"Unsupported formal bbox quantization rule: {rule!r}")
    return [
        {
            **record,
            "boxes": [
                [float(round(float(bound))) for bound in box]
                for box in record.get("boxes", [])
            ],
        }
        for record in records
    ]


def normalized_records_for_renderer(
    records: list[dict],
    image_size: tuple[int, int],
) -> list[dict]:
    """Normalize rounded image bounds for the original HiDe LPD renderer."""
    width, height = (int(image_size[0]), int(image_size[1]))
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size for renderer normalization: {image_size}")

    def normalized(bound: object, extent: int) -> float:
        value = float(bound)
        if not value.is_integer():
            raise ValueError(f"renderer received a non-quantized bound: {value}")
        return value / float(extent)

    return [
        {
            **record,
            "boxes": [
                [
                    normalized(box[0], width),
                    normalized(box[1], height),
                    normalized(box[2], width),
                    normalized(box[3], height),
                ]
                for box in record.get("boxes", [])
            ],
        }
        for record in records
    ]


def localization_signature(item: Mapping[str, object], config: Mapping[str, object]) -> str:
    return signature({
        "image_sha256": sha256_file(str(item["image"])),
        "question_stem": question_without_choices(item["Text"]),
        "entity_parser_version": ENTITY_PARSER_VERSION,
        "model": config.get("model"),
        "hsar_version": config.get("hsar_version", HSAR_VERSION),
        "attention_layer": config.get("attention_layer"),
        "hidden_layers": config.get("hidden_layers"),
        "sigma": config.get("sigma"),
        "semantic_sigma": config.get("semantic_sigma"),
        "alpha": config.get("alpha"),
        "lambda": config.get("lambda"),
        "hsar_variant": config.get("hsar_variant", "full_hsar"),
        "bbox_renderer_coordinate_quantization": config.get(
            "bbox_renderer_coordinate_quantization"
        ),
    })


def observation_signature(item: Mapping[str, object], records: list[dict], config: Mapping[str, object]) -> str:
    family = "option_null" if len(records) == 1 else "presence"
    return signature({
        "image_sha256": sha256_file(str(item["image"])),
        "entities": [{"entity": r.get("entity"), "boxes": r.get("boxes", [])} for r in records],
        # Presence asks only whether a role exists in the crop; HR-Bench's
        # four answer permutations must therefore share it.  Option-null is
        # question/choice dependent and intentionally keeps the full text.
        "question": item["Text"] if family == "option_null" else None,
        "model": config.get("model"),
        "visual_budget": config.get("max_pixels", config.get("max_tiles")),
        "psp_version": config.get("psp_version", PSP_VERSION),
        "observation_family": family,
    })


def localize_sample(
    adapter: Any,
    item: Mapping[str, object],
    config: Mapping[str, object],
    output_dir: str | Path,
) -> dict:
    """Extract roles from the question stem and save their image-space crops."""
    stem = question_without_choices(item["Text"])
    loc_sig = localization_signature(item, config)
    raw_entities = adapter.extract_entities(stem)
    if isinstance(raw_entities, tuple):
        entities, raw = raw_entities[0], raw_entities[1]
    else:
        entities, raw = raw_entities, ""
    entities = parse_entity_list(", ".join(str(value) for value in entities)) or [stem]
    records = []
    diagnostics = []
    evidence_artifacts = []
    for entity_idx, entity in enumerate(entities):
        role_output = adapter.localize_role(str(item["image"]), entity, config)
        if len(role_output) == 3:
            boxes, meta, evidence = role_output
        else:
            boxes, meta = role_output
            evidence = None
        if not boxes:
            raise RuntimeError(f"HSAR produced no component box for entity {entity!r}")
        if evidence is None:
            raise RuntimeError(f"Adapter did not expose reusable HSAR evidence for entity {entity!r}")
        records.append({"entity_idx": entity_idx, "entity": entity, "boxes": boxes})
        diagnostics.append({"entity_idx": entity_idx, "entity": entity, **(meta or {})})
        evidence_artifacts.append(save_evidence_artifact(
            output_dir, loc_sig, entity_idx, entity, evidence, float(config["alpha"])
        ))
    records = quantize_records_for_renderer(records, config)
    return {
        "localization_signature": loc_sig,
        "group_id": str(item["group_id"]),
        "representative_id": str(item["id"]),
        "image": str(item["image"]),
        "question_stem": stem,
        "entities": entities,
        "entity_raw": str(raw),
        "entity_source": "locator_question_stem_without_choices",
        "records": records,
        "diagnostics": diagnostics,
        "evidence_artifacts": evidence_artifacts,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "config": dict(config),
    }


def observe_candidates(
    adapter: Any,
    item: Mapping[str, object],
    records: list[dict],
    candidates: list[dict],
    config: Mapping[str, object],
    output_dir: str | Path,
    localization_signature_value: str,
):
    """Score each crop alone: answer-or-null for one role, presence for several."""
    family = "option_null" if len(records) == 1 else "presence"
    letters = option_letters(item["Text"])
    rows = []
    for candidate in candidates:
        # Observation sees only this crop; the full image is used for rendering.
        isolated = records_from_selection(records, candidates, [candidate["entry_idx"]])
        crop = adapter.render_records(str(item["image"]), isolated)
        crop_artifacts = save_rendered_artifact(
            output_dir,
            localization_signature_value,
            f"candidate_{int(candidate['entry_idx']):05d}",
            crop,
        )
        entity = str(records[int(candidate["entity_pos"])].get("entity", ""))
        if family == "presence":
            symbols = ["Y", "N"]
            prompt = presence_observation_prompt(entity)
            probabilities = adapter.score_symbols(crop, prompt, symbols, config)
            valid = float(probabilities["Y"])
        else:
            symbols = letters + ["X"]
            prompt = option_null_observation_prompt(entity, item["Text"], symbols)
            probabilities = adapter.score_symbols(crop, prompt, symbols, config)
            valid = 1.0 - float(probabilities["X"])
        rows.append({
            **candidate,
            "observation_prompt": prompt,
            "observation_symbols": symbols,
            "probabilities": {str(k): float(v) for k, v in probabilities.items()},
            "valid_probability": float(valid),
            "evidence_bayes_factor": float(valid / max(1.0 - valid, 1e-12)),
            "crop_artifacts": crop_artifacts,
        })
    return family, rows


def summarize(
    rows: list[dict],
    dataset: str,
    config: Mapping[str, object],
    started: float,
    *,
    output_dir: str | Path | None = None,
    total_samples: int | None = None,
) -> dict:
    fixes = [r["id"] for r in rows if r["hsar_answer"] != r["gt"] and r["psp_answer"] == r["gt"]]
    regressions = [r["id"] for r in rows if r["hsar_answer"] == r["gt"] and r["psp_answer"] != r["gt"]]
    sample_peak_allocated = max(
        (int(r.get("resource_usage", {}).get("peak_gpu_memory", {}).get("peak_allocated_bytes", 0)) for r in rows),
        default=0,
    )
    sample_peak_reserved = max(
        (int(r.get("resource_usage", {}).get("peak_gpu_memory", {}).get("peak_reserved_bytes", 0)) for r in rows),
        default=0,
    )
    failures = failure_rows(Path(output_dir) / "failures.jsonl") if output_dir is not None else []
    completed_ids = {str(row["id"]) for row in rows}
    deferred_oom = sorted({
        str(row["id"]) for row in failures
        if str(row.get("kind")) == "cuda_oom" and str(row.get("id")) not in completed_ids
    }, key=lambda value: int(value))
    result = {
        "experiment": f"{config.get('model_name', config.get('model', 'model'))} {dataset} HSAR + PSP",
        "algorithm_version": PSP_VERSION,
        "configuration": dict(config),
        "total": len(rows),
        "expected_samples": int(total_samples) if total_samples is not None else None,
        "completed_samples": len(rows),
        "deferred_oom_ids": deferred_oom,
        "deferred_oom_count": len(deferred_oom),
        "failure_event_count": len(failures),
        "hsar_correct": sum(r["hsar_answer"] == r["gt"] for r in rows),
        "psp_correct": sum(r["psp_answer"] == r["gt"] for r in rows),
        "fixes_vs_hsar": fixes,
        "regressions_vs_hsar": regressions,
        "net_gain": len(fixes) - len(regressions),
        "hsar_box_count": sum(int(r["hsar_box_count"]) for r in rows),
        "psp_box_count": sum(int(r["psp_box_count"]) for r in rows),
        "crop_observation_forwards": sum(int(r["crop_observation_forwards"]) for r in rows),
        "answer_forwards": sum(int(r["answer_forwards"]) for r in rows),
        "answer_sources": dict(Counter(r["psp_answer_source"] for r in rows)),
        "elapsed_seconds": float(time.time() - started),
        "peak_gpu_memory": {
            "peak_allocated_bytes_across_completed_samples": int(sample_peak_allocated),
            "peak_reserved_bytes_across_completed_samples": int(sample_peak_reserved),
        },
    }
    return result


def run_evaluation(adapter: Any, args: argparse.Namespace, config: dict) -> dict:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **config, "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "dataset": str(args.dataset),
        "dataset_path": str(Path(args.dataset_path).resolve()),
        "workspace_root": str(Path(args.workspace_root).resolve()),
    }
    # Record generation-cache usage separately from HSAR/PSP settings so a
    # resumed run can change this memory option without invalidating evidence.
    # The adapters use opposite flag conventions; normalize them for telemetry.
    if hasattr(args, "generation_use_cache"):
        generation_kv_cache_enabled = bool(args.generation_use_cache)
    else:
        generation_kv_cache_enabled = not bool(
            getattr(args, "disable_generation_kv_cache", False)
        )
    execution_options = {
        "generation_kv_cache_enabled": generation_kv_cache_enabled,
    }
    config_path = output_dir / "config.json"
    if args.resume and config_path.exists():
        stored = json.loads(config_path.read_text(encoding="utf-8"))
        if not same_algorithm_configuration(stored, config):
            raise ValueError("Resume configuration does not match stored config.json")
        # Preserve the configuration stored by the run being resumed.
        config = stored
    elif not args.resume and (output_dir / "results.jsonl").exists():
        raise FileExistsError("Output already contains results; use --resume or a new directory")
    write_json(config_path, config)
    requested = parse_ids(args.ids)
    if args.dataset == "vstar":
        iterator = iter_vstar(args.dataset_path, requested, args.workspace_root)
    else:
        iterator = iter_hrbench(args.dataset_path, output_dir / "image_cache", requested)
    results_path = output_dir / "results.jsonl"
    localization_path = output_dir / "localization.jsonl"
    observations_path = output_dir / "observations.jsonl"
    failures_path = output_dir / "failures.jsonl"
    completed = jsonl_table(results_path) if args.resume else {}
    localizations = jsonl_table(localization_path, "localization_signature") if args.resume else {}
    observations = {}
    if args.resume:
        for row in jsonl_table(observations_path, "observation_signature").values():
            observations[str(row["observation_signature"])] = {
                "family": str(row["family"]),
                "observations": row.get("observations", []),
            }
        for row in completed.values():
            sig = row.get("observation_signature")
            if sig and str(sig) not in observations:
                observations[str(sig)] = {
                    "family": str(row.get("realized_observation", "")),
                    "observations": row.get("observations", []),
                }
    expected_total = 191 if args.dataset == "vstar" else 800
    started = time.time()
    started_perf = time.perf_counter()
    started_at_utc = utc_now()
    completed_at_start = len(completed)
    successful_this_session = 0
    oom_this_session = 0
    skipped_deferred_oom = 0
    reset_cuda_peak_memory()
    run_peak = cuda_memory_snapshot()
    deferred_oom = unresolved_oom_ids(failures_path, completed)

    def persist_checkpoint(event: Mapping[str, object]) -> None:
        write_checkpoint(
            output_dir,
            dataset=args.dataset,
            config=config,
            completed_ids=completed,
            deferred_oom_ids=deferred_oom,
            last_event=event,
        )

    for position, item in enumerate(iterator, start=1):
        sample_id = str(item["id"])
        if sample_id in completed:
            continue
        if sample_id in deferred_oom and not args.retry_oom:
            skipped_deferred_oom += 1
            continue
        reset_cuda_peak_memory()
        sample_started = time.perf_counter()
        sample_started_at_utc = utc_now()
        try:
            loc_sig = localization_signature(item, config)
            localization = localizations.get(loc_sig)
            if localization is not None and not localization_artifacts_exist(localization, output_dir):
                localization = None
            if localization is None:
                localization = localize_sample(adapter, item, config, output_dir)
                append_jsonl(localization_path, localization)
                localizations[loc_sig] = localization
            records = localization["records"]
            candidates = flatten_candidates(records)
            candidate_indices = [int(row["entry_idx"]) for row in candidates]
            if not candidate_indices:
                raise RuntimeError(f"HSAR returned no candidates for sample {sample_id}")
            singleton_shortcut = all(len(record.get("boxes", [])) == 1 for record in records)
            obs_sig = observation_signature(item, records, config)
            if singleton_shortcut:
                realized, obs_rows, obs_reused = ("option_null" if len(records) == 1 else "presence"), [], False
            elif obs_sig in observations:
                cached_observation = observations[obs_sig]
                realized = str(cached_observation["family"])
                obs_rows = cached_observation["observations"]
                obs_reused = True
            else:
                realized, obs_rows = observe_candidates(
                    adapter, item, records, candidates, config, output_dir, loc_sig
                )
                obs_reused = False
                observations[obs_sig] = {"family": realized, "observations": obs_rows}
                append_jsonl(observations_path, {
                    "observation_signature": obs_sig,
                    "localization_signature": loc_sig,
                    "family": realized,
                    "observations": obs_rows,
                    "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
                })
            selected_indices, selector_diagnostics = select_posterior_sufficient_pruning(
                len(records), candidate_indices, obs_rows
            )
            selected_records = records_from_selection(records, candidates, selected_indices)
            hsar_rendered = adapter.render_records(str(item["image"]), records)
            hsar_crop_artifacts = save_rendered_artifact(
                output_dir, loc_sig, "hsar_full", hsar_rendered
            )
            if selected_indices == candidate_indices:
                psp_crop_artifacts = hsar_crop_artifacts
            else:
                selected_rendered = adapter.render_records(str(item["image"]), selected_records)
                psp_crop_artifacts = save_rendered_artifact(
                    output_dir,
                    loc_sig,
                    "psp_" + signature(selected_indices)[:16],
                    selected_rendered,
                )
            hsar_answer, hsar_raw = adapter.answer_records(str(item["image"]), records, item, config)
            answer_forwards = 1
            if selected_indices == candidate_indices:
                psp_answer, psp_raw, answer_source = hsar_answer, hsar_raw, "hsar_cache"
            else:
                psp_answer, psp_raw = adapter.answer_records(str(item["image"]), selected_records, item, config)
                answer_source, answer_forwards = "fresh_selected_decode", 2
            synchronize_cuda()
            sample_elapsed = float(time.perf_counter() - sample_started)
            sample_peak = cuda_memory_snapshot()
            run_peak = update_peak_memory(run_peak, sample_peak)
            payload = {
            "id": sample_id,
            "group_id": str(item["group_id"]),
            "dataset": args.dataset,
            "algorithm_version": PSP_VERSION,
            "configuration": config,
            "gt": str(item["Ground truth"]),
            "category": item.get("category", ""),
            "cycle_category": item.get("cycle_category", ""),
            "question": item["Text"],
            "image": item["image"],
            "localization_signature": loc_sig,
            "observation_signature": obs_sig,
            "entities": localization["entities"],
            "records_full": records,
            "records_psp": selected_records,
            "realized_observation": realized,
            "forced_coverage_shortcut": singleton_shortcut,
            "observations": obs_rows,
            "observations_reused": obs_reused,
            "selected_indices": selected_indices,
            "diagnostics": selector_diagnostics,
            "artifacts": {
                "schema_version": ARTIFACT_SCHEMA_VERSION,
                "evidence": localization["evidence_artifacts"],
                "hsar_crops": hsar_crop_artifacts,
                "psp_crops": psp_crop_artifacts,
            },
            "hsar_answer": parse_answer_letter(hsar_answer),
            "hsar_raw": str(hsar_raw),
            "psp_answer": parse_answer_letter(psp_answer),
            "psp_raw": str(psp_raw),
            "psp_answer_source": answer_source,
            "hsar_box_count": len(candidates),
            "psp_box_count": len(selected_indices),
            "crop_observation_forwards": 0 if singleton_shortcut or obs_reused else len(obs_rows),
                "answer_forwards": answer_forwards,
                "timing": {
                    "elapsed_wall_seconds": sample_elapsed,
                    "started_at_utc": sample_started_at_utc,
                    "finished_at_utc": utc_now(),
                },
            "resource_usage": {"peak_gpu_memory": sample_peak},
            "execution_options": execution_options,
            }
            append_jsonl(results_path, payload)
            completed[sample_id] = payload
            deferred_oom.discard(sample_id)
            successful_this_session += 1
            ordered = sorted(completed.values(), key=lambda row: int(row["id"]))
            write_json(
                output_dir / "summary.json",
                summarize(ordered, args.dataset, config, started, output_dir=output_dir, total_samples=expected_total),
            )
            persist_checkpoint({
                "kind": "completed",
                "id": sample_id,
                "position": int(position),
                "elapsed_wall_seconds": sample_elapsed,
            })
            print(json.dumps({"progress": position, "id": sample_id, "boxes": [len(candidates), len(selected_indices)], "answers": [payload["hsar_answer"], payload["psp_answer"], payload["gt"]], "elapsed_seconds": sample_elapsed, "peak_gpu_memory": payload["resource_usage"]["peak_gpu_memory"]}, ensure_ascii=False), flush=True)
        except BaseException as error:
            if not is_cuda_oom(error):
                raise
            synchronize_cuda()
            failure_peak = cuda_memory_snapshot()
            run_peak = update_peak_memory(run_peak, failure_peak)
            failure = {
                "schema_version": FAILURE_SCHEMA_VERSION,
                "occurred_at_utc": utc_now(),
                "kind": "cuda_oom",
                "id": sample_id,
                "group_id": str(item["group_id"]),
                "dataset": args.dataset,
                "position": int(position),
                "elapsed_wall_seconds": float(time.perf_counter() - sample_started),
                "error": str(error),
                "traceback": traceback.format_exc(),
                "resource_usage": {"peak_gpu_memory": failure_peak},
                "retry_required": True,
            }
            append_jsonl(failures_path, failure)
            deferred_oom.add(sample_id)
            oom_this_session += 1
            release_cuda_after_oom()
            persist_checkpoint({
                "kind": "cuda_oom",
                "id": sample_id,
                "position": int(position),
                "elapsed_wall_seconds": failure["elapsed_wall_seconds"],
            })
            print(json.dumps({"progress": position, "id": sample_id, "status": "deferred_cuda_oom", "elapsed_seconds": failure["elapsed_wall_seconds"]}, ensure_ascii=False), flush=True)
    ordered = sorted(completed.values(), key=lambda row: int(row["id"]))
    session_peak = update_peak_memory(run_peak, cuda_memory_snapshot())
    result = summarize(
        ordered, args.dataset, config, started, output_dir=output_dir, total_samples=expected_total
    )
    write_json(output_dir / "summary.json", result)
    persist_checkpoint({"kind": "session_complete", "completed_samples": len(completed)})
    append_execution_session(
        output_dir,
        dataset=args.dataset,
        config=config,
        started_at_utc=started_at_utc,
        started=started_perf,
        completed_start=completed_at_start,
        completed_end=len(completed),
        successful_samples=successful_this_session,
        oom_samples=oom_this_session,
        skipped_deferred_oom_samples=skipped_deferred_oom,
        session_peak=session_peak,
        status="completed_with_deferred_oom" if deferred_oom else "completed",
        execution_options=execution_options,
    )
    all_sessions = execution_session_rows(output_dir / "execution_sessions.jsonl")
    result["execution_sessions"] = len(all_sessions)
    result["total_execution_wall_seconds"] = float(sum(
        float(row.get("elapsed_wall_seconds", 0.0)) for row in all_sessions
    ))
    result["peak_gpu_memory"].update({
        "peak_allocated_bytes_across_execution_sessions": max(
            (int(row.get("peak_gpu_memory", {}).get("peak_allocated_bytes", 0)) for row in all_sessions),
            default=0,
        ),
        "peak_reserved_bytes_across_execution_sessions": max(
            (int(row.get("peak_gpu_memory", {}).get("peak_reserved_bytes", 0)) for row in all_sessions),
            default=0,
        ),
    })
    write_json(output_dir / "summary.json", result)
    return result


def add_common_arguments(parser: argparse.ArgumentParser, defaults: Mapping[str, object]) -> argparse.ArgumentParser:
    parser.add_argument("--dataset", choices=("vstar", "hr4k", "hr8k"), required=True)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--ids", default="all")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", default=defaults["model_path"])
    parser.add_argument("--workspace-root", type=Path, default=defaults["workspace_root"])
    parser.add_argument("--attention-layer", type=int, default=defaults["attention_layer"])
    parser.add_argument("--hidden-layers", default=defaults["hidden_layers"])
    parser.add_argument("--sigma", type=float, default=defaults["sigma"])
    parser.add_argument("--alpha", type=float, default=defaults["alpha"])
    parser.add_argument("--lambda-residual", type=float, default=0.6)
    parser.add_argument(
        "--hsar-variant",
        choices=("attention_only", "hidden_state_only", "direct_addition", "full_hsar"),
        default="full_hsar",
        help="Stage-one fusion rule. Non-default options require --experimental.",
    )
    parser.add_argument(
        "--experimental",
        action="store_true",
        help="Enable a frozen reportable ablation or sensitivity configuration.",
    )
    parser.add_argument("--max-pixels", type=int, default=defaults["max_pixels"])
    parser.add_argument("--answer-max-new-tokens", type=int, default=defaults["answer_max_new_tokens"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-oom",
        action="store_true",
        help="Attempt samples previously recorded as CUDA OOM in this run directory.",
    )
    return parser


__all__ = [
    "ARTIFACT_SCHEMA_VERSION", "CHECKPOINT_SCHEMA_VERSION", "DEFAULT_COMPONENT_LIMIT", "FAILURE_SCHEMA_VERSION",
    "HSAR_VERSION", "PSP_VERSION", "RUNTIME_VERSION", "SESSION_SCHEMA_VERSION",
    "add_common_arguments", "component_boxes", "localization_signature", "normalize_map",
    "append_execution_session", "cuda_memory_snapshot", "execution_session_rows", "is_cuda_oom", "localization_artifacts_exist",
    "parse_answer_letter", "parse_ids", "question_without_choices", "release_cuda_after_oom",
    "normalized_records_for_renderer", "quantize_records_for_renderer", "records_from_selection", "run_evaluation", "save_evidence_artifact",
    "save_rendered_artifact", "sha256_file", "signature", "synchronize_cuda", "unresolved_oom_ids", "update_peak_memory", "utc_now",
    "validate_frozen_hsar_preset",
]
