#!/usr/bin/env python3
"""InternVL3-8B RTP evaluation (HSAR followed by exact PSP).

This adapter deliberately keeps the original HiDe InternVL image tiling and
LPD semantics while using the current Transformers Qwen2 forward unchanged.
HSAR localization is observed through temporary hooks; all decoding and
crop-likelihood forwards therefore use the unmodified InternVL3 model.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parent
HSAR = PACKAGE_ROOT / "hsar"
PSP = PACKAGE_ROOT / "psp"
RUNTIME = PACKAGE_ROOT / "runtime"
sys.path[:0] = [str(HERE), str(HSAR), str(PSP), str(RUNTIME), str(PACKAGE_ROOT)]

import internvl_utils as internvl
from hsar_core import (
    ALGORITHM_VERSION as HSAR_VERSION,
    DEFAULT_COMPONENT_LIMIT,
    ENTITY_SEARCH_PREFIX,
    LOCATOR_ENTITY_PROMPT,
    component_boxes,
    fuse_token_maps,
    normalize_map,
    parse_entity_list,
    prompt_token_domains,
    question_without_choices,
    scale_match_semantic_map,
    select_entity_token_indices,
    semantic_residual_fusion,
    select_hsar_variant,
    softmax_quality_weights,
)
from psp_selector import (
    ALGORITHM_VERSION as PSP_VERSION,
    option_null_observation_prompt,
    presence_observation_prompt,
    select_posterior_sufficient_pruning,
)
from rtp_runtime import (
    ARTIFACT_SCHEMA_VERSION,
    CHECKPOINT_SCHEMA_VERSION,
    FAILURE_SCHEMA_VERSION,
    SESSION_SCHEMA_VERSION,
    append_execution_session,
    cuda_memory_snapshot,
    update_peak_memory,
    localization_signature as shared_localization_signature,
    localization_artifacts_exist,
    observation_signature as shared_observation_signature,
    is_cuda_oom,
    release_cuda_after_oom,
    reset_cuda_peak_memory,
    save_evidence_artifact,
    save_rendered_artifact,
    signature as shared_signature,
    normalized_records_for_renderer,
    quantize_records_for_renderer,
    synchronize_cuda,
    unresolved_oom_ids,
    utc_now,
    validate_frozen_hsar_preset,
    write_checkpoint,
)


METHOD_VERSION = "internvl3_rtp_v1_att17_tiles36_exact_shared_hsar"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "InternVL3-8B"
DEFAULT_VSTAR = PROJECT_ROOT / "data" / "VStar" / "vstar.json"
DEFAULT_WORKSPACE_ROOT = PROJECT_ROOT
DEFAULT_HR4K = PROJECT_ROOT / "data" / "HR-Bench-4K" / "hr_bench_4k.parquet"
DEFAULT_HR8K = PROJECT_ROOT / "data" / "HR-Bench-8K" / "hr_bench_8k.parquet"
def parse_layers(value):
    layers = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if not layers:
        raise ValueError("At least one hidden layer is required")
    return layers


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()


def jsonl_table(path, key="id"):
    path = Path(path)
    rows = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row[key])] = row
    return rows


def parse_ids(value):
    text = str(value).strip().lower()
    if text == "all":
        return None
    return {int(part.strip()) for part in text.split(",") if part.strip()}


def resolve_vstar_image(raw, workspace_root):
    text = str(raw)
    if "VStar-Bench" in text:
        suffix = text.split("VStar-Bench", 1)[1].lstrip("/\\")
        candidate = Path(workspace_root) / "VStar-Bench" / suffix
    else:
        candidate = (DEFAULT_VSTAR.parent / text).resolve()
    if not candidate.exists():
        raise FileNotFoundError(candidate)
    return candidate


def iter_vstar(path, requested, workspace_root):
    for raw in json.loads(Path(path).read_text(encoding="utf-8")):
        sample_id = int(raw["id"])
        if requested is not None and sample_id not in requested:
            continue
        yield {
            "id": str(sample_id),
            "group_id": str(sample_id),
            "Text": str(raw["question"]),
            "Ground truth": str(raw["labels"]).strip().upper(),
            "category": str(raw.get("category", "")),
            "image": str(resolve_vstar_image(raw["image_path"], workspace_root)),
        }


def cached_base64_image(encoded, cache_dir):
    text = str(encoded)
    if text.startswith("data:image") and "," in text:
        text = text.split(",", 1)[1]
    raw = base64.b64decode(text)
    path = Path(cache_dir) / (hashlib.sha256(raw).hexdigest() + ".jpg")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path


def iter_hrbench(path, cache_dir, requested):
    columns = ["index", "answer", "question", "A", "B", "C", "D", "category", "cycle_category", "image"]
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=4, columns=columns):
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


def model_chat(model, tokenizer, images, text, max_tiles, max_new_tokens=1024, pack_images=False):
    pixels = []
    counts = []
    for image in images:
        value, _indices = internvl.load_image(image.convert("RGBA"), max_num=max_tiles)
        pixels.append(value)
        counts.append(int(value.shape[0]))
    pixel_values = None
    question = text
    if pixels:
        pixel_values = torch.cat(pixels, dim=0).to(dtype=torch.bfloat16, device=model.device)
        question = ("<image>\n" if pack_images else "".join("<image>\n" for _ in images)) + text
        if pack_images:
            counts = [sum(counts)]
    config = {"max_new_tokens": int(max_new_tokens), "do_sample": False}
    with torch.inference_mode():
        response = model.chat(
            tokenizer,
            pixel_values,
            question,
            config,
            num_patches_list=counts if counts else None,
            history=None,
            return_history=False,
        )
    del pixel_values
    torch.cuda.empty_cache()
    return str(response)


def extract_entities(model, tokenizer, question):
    stem = question_without_choices(question)
    prompt = LOCATOR_ENTITY_PROMPT.format(input_text=stem)
    raw = model_chat(model, tokenizer, [], prompt, 1, 1024)
    entities = parse_entity_list(raw) or [stem]
    return entities, raw, stem


def prepare_dialog(model, tokenizer, pixel_values, text, patch_count):
    config = {"max_new_tokens": 1, "do_sample": False}
    return internvl.get_input(
        model,
        tokenizer,
        pixel_values,
        "<image>\n" + text,
        config,
        num_patches_list=[patch_count],
    )


def inject_visual_embeddings(model, pixel_values, input_ids, visual_features=None):
    if visual_features is None:
        visual_features = model.extract_feature(pixel_values)
    inputs_embeds = model.language_model.get_input_embeddings()(input_ids)
    selected = input_ids.reshape(-1) == model.img_context_token_id
    flat = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
    values = visual_features.reshape(-1, visual_features.shape[-1]).to(flat.device)
    if int(selected.sum()) != int(values.shape[0]):
        raise ValueError(f"Visual token mismatch: {int(selected.sum())} != {int(values.shape[0])}")
    flat[selected] = values
    return flat.reshape_as(inputs_embeds), visual_features


def image_spans(input_ids, patch_count, tokens_per_patch):
    values = input_ids[0].detach().cpu().tolist()
    starts = [idx + 1 for idx, value in enumerate(values) if value == 151665]
    ends = [idx for idx, value in enumerate(values) if value == 151666]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError(f"Expected one InternVL image span, found {starts}, {ends}")
    start, end = starts[0], ends[0]
    if end - start != patch_count * tokens_per_patch:
        raise ValueError(f"Image span mismatch: {end-start} != {patch_count}*{tokens_per_patch}")
    return [(start + index * tokens_per_patch, start + (index + 1) * tokens_per_patch) for index in range(patch_count)], end


def qwen_diagnostic_attention(selected_query, repeated_key, head_dim):
    """Exact unmasked head-mean diagnostic attention used by Qwen HSAR."""
    batch, heads, targets, _ = selected_query.shape
    averaged = torch.zeros(
        batch,
        1,
        targets,
        repeated_key.shape[2],
        dtype=selected_query.dtype,
        device=selected_query.device,
    )
    scale = 1.0 / math.sqrt(int(head_dim))
    for head_index in range(heads):
        scores = torch.matmul(
            selected_query[:, head_index : head_index + 1],
            repeated_key[:, head_index : head_index + 1].transpose(2, 3),
        ) * scale
        if selected_query.dtype in (torch.float16, torch.bfloat16):
            scores = torch.where(torch.isinf(scores), torch.zeros_like(scores), scores)
        averaged += F.softmax(scores, dim=-1, dtype=torch.float32).to(selected_query.dtype)
    return averaged / heads


def attention_capture_hook(target_indices, output):
    target = torch.tensor(target_indices, dtype=torch.long)

    def hook(module, args, kwargs):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        position_embeddings = kwargs["position_embeddings"]
        device_target = target.to(hidden.device)
        shape = (*hidden.shape[:-1], -1, module.head_dim)
        query = module.q_proj(hidden).view(shape).transpose(1, 2)
        key = module.k_proj(hidden).view(shape).transpose(1, 2)
        cos, sin = position_embeddings
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        key = repeat_kv(key, module.num_key_value_groups)
        selected_query = query.index_select(2, device_target)
        # This probe is intentionally unmasked over the completed search
        # prompt. It observes the model without changing its causal forward.
        weights = qwen_diagnostic_attention(
            selected_query, key, module.head_dim
        )[0, 0].float()
        for row, token_index in enumerate(target_indices):
            output[int(token_index)] = weights[row].detach().cpu().numpy().astype(np.float32)
        del query, key, selected_query, weights

    return hook


def hidden_capture_hook(layer_index, selected_indices, output):
    selected = torch.tensor(selected_indices, dtype=torch.long)

    def hook(_module, args, _kwargs):
        hidden = args[0]
        output[layer_index] = hidden[0].index_select(0, selected.to(hidden.device)).detach().cpu()

    return hook


def captured_hsar_forward(model, inputs_embeds, attention_mask, attention_layer, hidden_layers, selected_indices, target_indices):
    """Capture selected prompt rows and layer inputs in one language-model pass."""
    attention = {}
    hidden = {}
    handles = []
    layers = model.language_model.model.layers
    attention_index = int(attention_layer) - 1  # upstream HiDe SELECT_LAYER is one-based
    if not 0 <= attention_index < len(layers):
        raise ValueError(f"Invalid attention layer {attention_layer}")
    handles.append(
        layers[attention_index].self_attn.register_forward_pre_hook(
            attention_capture_hook(target_indices, attention), with_kwargs=True
        )
    )
    for layer_index in hidden_layers:
        if not 0 <= layer_index < len(layers):
            raise ValueError(f"Invalid hidden layer {layer_index}")
        handles.append(
            layers[layer_index].register_forward_pre_hook(
                hidden_capture_hook(layer_index, selected_indices, hidden), with_kwargs=True
            )
        )
    try:
        with torch.inference_mode():
            model.language_model.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )
    finally:
        # These hooks are local to localization; scoring and QA run without them.
        for handle in handles:
            handle.remove()
    if set(hidden) != set(hidden_layers) or set(attention) != set(target_indices):
        raise RuntimeError("Incomplete HSAR hook capture")
    return attention, hidden


def tile_layout(block_indices):
    active = list(range(len(block_indices)))
    if len(active) > 1 and list(block_indices[-1]) == [-1, -1]:
        active = active[:-1]
    if not active:
        active = [0]
    width = max(int(block_indices[index][0]) for index in active) + 1
    height = max(int(block_indices[index][1]) for index in active) + 1
    return active, width, height


def reconstruct_attention(row, spans, block_indices):
    active, width, height = tile_layout(block_indices)
    result = np.zeros((height * 16, width * 16), dtype=np.float32)
    for index in active:
        start, end = spans[index]
        tile = np.asarray(row[start:end], dtype=np.float32).reshape(16, 16)
        x, y = block_indices[index]
        result[int(y) * 16 : (int(y) + 1) * 16, int(x) * 16 : (int(x) + 1) * 16] = tile
    return result


def purified_token_attention_maps(
    attention, candidate_indices, noise_indices, spans, block_indices, sigma
):
    """InternVL adapter for the original HiDe prefix-noise purifier.

    The canonical singular search template uses the same eight-position
    prompt-noise prefix as Qwen2.5/Qwen3.  Smoothing, subtraction, clipping,
    normalization and later content-token fusion are shared verbatim.
    """
    noise_maps = []
    for token_index in noise_indices:
        current = reconstruct_attention(attention[token_index], spans, block_indices)
        if sigma > 0:
            current = gaussian_filter(current, sigma=sigma)
        noise_maps.append(normalize_map(current))
    background = np.mean(noise_maps, axis=0) if noise_maps else 0.0
    token_maps = {}
    for token_index in candidate_indices:
        current = reconstruct_attention(attention[token_index], spans, block_indices)
        if sigma > 0:
            current = gaussian_filter(current, sigma=sigma)
        current = normalize_map(current)
        current = normalize_map(np.maximum(current - background, 0.0))
        if float(current.max()) > 0.0:
            token_maps[int(token_index)] = current
    return token_maps


def semantic_hidden_map(
    hidden,
    hidden_layers,
    visual_count,
    candidate_indices,
    entity_indices,
    block_indices,
    sigma,
):
    active, width, height = tile_layout(block_indices)
    layer_maps = []
    quality = []
    # Captured rows concatenate visual tokens and candidate text tokens.
    candidate_offsets = {index: visual_count + position for position, index in enumerate(candidate_indices)}
    entity_offsets = [candidate_offsets[index] for index in entity_indices]
    for layer_index in hidden_layers:
        values = hidden[layer_index].float()
        visual = F.normalize(values[:visual_count], dim=-1)
        target = F.normalize(values[entity_offsets].mean(dim=0, keepdim=True), dim=-1)
        scores = torch.matmul(visual, target.transpose(0, 1)).squeeze(-1).numpy()
        current = np.zeros((height * 16, width * 16), dtype=np.float32)
        # Reassemble local 16x16 token grids at their original tile positions.
        for patch_index in active:
            tile = scores[patch_index * 256 : (patch_index + 1) * 256].reshape(16, 16)
            x, y = block_indices[patch_index]
            current[int(y) * 16 : (int(y) + 1) * 16, int(x) * 16 : (int(x) + 1) * 16] = tile
        current = normalize_map(current)
        if current is None or not current.size or float(current.max()) <= 0.0:
            continue
        layer_maps.append(current)
        quality.append(float(current.max() - np.median(current)))
    if not layer_maps:
        raise RuntimeError("InternVL3 returned no usable hidden semantic map")
    weights = softmax_quality_weights(quality)
    semantic = sum(float(weight) * value for weight, value in zip(weights, layer_maps))
    semantic = scale_match_semantic_map(semantic, sigma)
    return semantic, {
        "layers": [int(layer) for layer in hidden_layers],
        "layer_quality": quality,
        "layer_weights": weights.tolist(),
        "semantic_gaussian_sigma": float(sigma),
    }


def boxes_from_map(values, alpha, image_size):
    """Convert exclusive map-cell bounds to float original-image coordinates."""
    grid_boxes, raw_region_count = component_boxes(
        values, alpha, top_n=DEFAULT_COMPONENT_LIMIT
    )
    height, width = values.shape
    image_width, image_height = image_size
    boxes = []
    for x0, y0, x1, y1 in grid_boxes:
        boxes.append([
            float(x0 / width * image_width),
            float(y0 / height * image_height),
            float(x1 / width * image_width),
            float(y1 / height * image_height),
        ])
    return boxes, raw_region_count


def localize_role(model, tokenizer, pixel_values, block_indices, visual_features, image_size, entity, config):
    prompt = ENTITY_SEARCH_PREFIX + entity
    _, input_ids, attention_mask, _ = prepare_dialog(
        model, tokenizer, pixel_values, prompt, len(block_indices)
    )
    spans, image_end = image_spans(input_ids, len(block_indices), model.num_image_token)
    start_k = image_end + 1
    end_k = int(input_ids.shape[-1])
    # Exact shared Qwen domain: drop four chat-template trailer positions,
    # use the first eight prompt positions as prefix noise, and treat the rest
    # as candidate entity tokens.  No token-id filtering is applied.
    noise_indices, candidate_indices = prompt_token_domains(start_k, end_k)
    if not candidate_indices:
        raise RuntimeError(f"No post-prefix prompt tokens for HSAR role {entity!r}")
    target_indices = sorted(set(noise_indices + candidate_indices))
    visual_indices = [index for start, end in spans for index in range(start, end)]
    selected_indices = visual_indices + candidate_indices
    inputs_embeds, _ = inject_visual_embeddings(
        model, pixel_values, input_ids, visual_features=visual_features
    )
    attention, hidden = captured_hsar_forward(
        model,
        inputs_embeds,
        attention_mask,
        config["attention_layer"],
        config["hidden_layers"],
        selected_indices,
        target_indices,
    )
    token_maps = purified_token_attention_maps(
        attention,
        candidate_indices,
        noise_indices,
        spans,
        block_indices,
        config["sigma"],
    )
    token_text = lambda index: tokenizer.decode(
        input_ids[0, int(index) : int(index) + 1],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    entity_indices = select_entity_token_indices(
        token_maps.keys(), token_text, token_selection="all"
    )
    if not entity_indices:
        raise RuntimeError(f"No purified entity content tokens for HSAR role {entity!r}")
    routed = fuse_token_maps([token_maps[index] for index in entity_indices])
    if routed is None:
        raise RuntimeError(f"No routed attention map for HSAR role {entity!r}")
    entity_token_texts = [token_text(index) for index in entity_indices]
    semantic, semantic_meta = semantic_hidden_map(
        hidden,
        config["hidden_layers"],
        len(visual_indices),
        candidate_indices,
        entity_indices,
        block_indices,
        config["semantic_sigma"],
    )
    residual = semantic * (1.0 - routed)
    fused = select_hsar_variant(
        routed, semantic, float(config["lambda"]),
        str(config.get("hsar_variant", "full_hsar")),
    )
    boxes, raw_region_count = boxes_from_map(fused, config["alpha"], image_size)
    del input_ids, attention_mask, inputs_embeds, attention, hidden
    torch.cuda.empty_cache()
    return boxes, {
        "prompt": prompt,
        "entity_token_indices": entity_indices,
        "entity_token_texts": entity_token_texts,
        "purified_token_indices": sorted(int(index) for index in token_maps),
        "candidate_token_domain_indices": candidate_indices,
        "noise_token_count": len(noise_indices),
        "noise_token_indices": noise_indices,
        "prompt_token_start": int(start_k),
        "prompt_token_end": int(end_k),
        "map_shape": list(fused.shape),
        "attention_max": float(routed.max()),
        "semantic_max": float(semantic.max()),
        "residual_max": float(residual.max()),
        "hsar_variant": str(config.get("hsar_variant", "full_hsar")),
        "fused_max": float(fused.max()),
        "candidate_region_count_before_top_n": int(raw_region_count),
        "candidate_box_count": len(boxes),
        "component_connectivity": 2,
        "component_top_n": DEFAULT_COMPONENT_LIMIT,
        **semantic_meta,
    }, {
        "attention": routed,
        "semantic": semantic,
        "fused": fused,
        "residual": residual,
    }


def localize_sample(model, tokenizer, item, config, output_dir):
    with Image.open(item["image"]) as source:
        image = source.convert("RGBA")
    entities, entity_raw, extraction_input = extract_entities(
        model, tokenizer, item["Text"]
    )
    pixel_values, block_indices = internvl.load_image(image, max_num=config["max_tiles"])
    pixel_values = pixel_values.to(dtype=torch.bfloat16, device=model.device)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    with torch.inference_mode():
        visual_features = model.extract_feature(pixel_values)
    records = []
    diagnostics = []
    evidence_artifacts = []
    loc_sig = shared_localization_signature(item, config)
    for entity_pos, entity in enumerate(entities):
        boxes, meta, evidence = localize_role(
            model, tokenizer, pixel_values, block_indices, visual_features, image.size, entity, config
        )
        if not boxes:
            raise RuntimeError(
                f"HSAR produced no alpha={config['alpha']} component for role {entity!r}"
            )
        records.append({"entity_idx": entity_pos, "entity": entity, "boxes": boxes})
        diagnostics.append({"entity_idx": entity_pos, "entity": entity, **meta})
        evidence_artifacts.append(save_evidence_artifact(
            output_dir, loc_sig, entity_pos, entity, evidence, float(config["alpha"])
        ))
    del visual_features, pixel_values
    torch.cuda.empty_cache()
    records = quantize_records_for_renderer(records, config)
    return {
        "localization_signature": loc_sig,
        "group_id": str(item["group_id"]),
        "representative_id": str(item["id"]),
        "question_stem": extraction_input,
        "image": item["image"],
        "entities": entities,
        "entity_raw": entity_raw,
        "entity_source": "locator",
        "entity_extract_input": extraction_input,
        "records": records,
        "diagnostics": diagnostics,
        "evidence_artifacts": evidence_artifacts,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "config": config,
    }


def flatten_candidates(records):
    rows = []
    for entity_pos, record in enumerate(records):
        for box_idx, box in enumerate(record.get("boxes", [])):
            rows.append({
                "entry_idx": len(rows),
                "entity_pos": entity_pos,
                "box_idx": box_idx,
                "box": [float(value) for value in box],
            })
    return rows


def records_from_selection(records, candidates, selected_indices):
    selected = set(int(value) for value in selected_indices)
    output = []
    for entity_pos, record in enumerate(records):
        boxes = [
            candidate["box"] for candidate in candidates
            if candidate["entity_pos"] == entity_pos and candidate["entry_idx"] in selected
        ]
        if boxes:
            output.append({**record, "boxes": boxes})
    return output


def lpd_for_records(image, records):
    """Render with the original HiDe InternVL LPD implementation verbatim."""
    width, height = image.size
    normalized_records = normalized_records_for_renderer(records, (width, height))
    normalized = [
        box
        for record in normalized_records
        for box in record.get("boxes", [])
    ]
    lpd, _merged_boxes = internvl.compact_and_center_with_relative_pos(
        0,
        1,
        image.convert("RGBA"),
        normalized,
        save_debug=False,
    )
    if lpd is None:
        raise RuntimeError("Original InternVL LPD renderer received no valid HSAR crop")
    return lpd


def symbol_token_ids(tokenizer, symbols):
    output = {}
    for symbol in symbols:
        values = set()
        for text in (symbol, " " + symbol):
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if len(encoded) == 1:
                values.add(int(encoded[0]))
        if not values:
            raise RuntimeError(f"No one-token encoding for {symbol}")
        output[symbol] = sorted(values)
    return output


def score_symbols(model, tokenizer, images, prompt, symbols, max_tiles):
    pixels = []
    counts = []
    for image in images:
        current, _ = internvl.load_image(image.convert("RGBA"), max_num=max_tiles)
        pixels.append(current)
        counts.append(int(current.shape[0]))
    pixel_values = torch.cat(pixels, dim=0).to(dtype=torch.bfloat16, device=model.device)
    question = "".join("<image>\n" for _ in images) + prompt
    _, input_ids, attention_mask, _ = internvl.get_input(
        model,
        tokenizer,
        pixel_values,
        question,
        {"max_new_tokens": 1, "do_sample": False},
        num_patches_list=counts,
    )
    with torch.inference_mode():
        inputs_embeds, _features = inject_visual_embeddings(model, pixel_values, input_ids)
        output = model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            logits_to_keep=1,
        )
    logits = output.logits[0, -1].float()
    token_ids = symbol_token_ids(tokenizer, symbols)
    values = torch.stack([torch.logsumexp(logits[token_ids[symbol]], dim=0) for symbol in symbols])
    probabilities = torch.softmax(values, dim=0).detach().cpu().tolist()
    del pixel_values, input_ids, attention_mask, inputs_embeds, _features, output, logits, values
    torch.cuda.empty_cache()
    return {symbol: float(probabilities[index]) for index, symbol in enumerate(symbols)}


def score_symbols_batched(model, tokenizer, images, prompt, symbols, max_tiles, max_batch_patches=1):
    """Score independent one-image prompts together without changing each prompt.

    Only crops with the same dynamic-image patch count share a batch.  Their
    token sequences are therefore identical in length and no padding changes
    positional indices; batching only parallelizes the model forward.
    """
    if max_batch_patches <= 1 or len(images) <= 1:
        return [score_symbols(model, tokenizer, [image], prompt, symbols, max_tiles) for image in images]
    prepared = []
    for position, image in enumerate(images):
        pixels, _ = internvl.load_image(image.convert("RGBA"), max_num=max_tiles)
        prepared.append((position, pixels, int(pixels.shape[0])))
    token_ids = symbol_token_ids(tokenizer, symbols)
    results = [None] * len(prepared)
    by_patch_count = {}
    for value in prepared:
        by_patch_count.setdefault(value[2], []).append(value)
    for count, values in by_patch_count.items():
        batch_size = max(1, max_batch_patches // count)
        for start in range(0, len(values), batch_size):
            batch = values[start : start + batch_size]
            pixel_values = torch.cat([pixels for _, pixels, _ in batch], dim=0).to(dtype=torch.bfloat16, device=model.device)
            _pixels, input_ids, attention_mask, _config = internvl.get_input(
                model,
                tokenizer,
                batch[0][1],
                "<image>\n" + prompt,
                {"max_new_tokens": 1, "do_sample": False},
                num_patches_list=[count],
            )
            input_ids = input_ids.repeat(len(batch), 1)
            attention_mask = attention_mask.repeat(len(batch), 1)
            with torch.inference_mode():
                inputs_embeds, features = inject_visual_embeddings(model, pixel_values, input_ids)
                output = model.language_model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    use_cache=False,
                    logits_to_keep=1,
                )
            logits = output.logits[:, -1].float()
            for row, (position, _pixels, _count) in enumerate(batch):
                scores = torch.stack([torch.logsumexp(logits[row, token_ids[symbol]], dim=0) for symbol in symbols])
                probabilities = torch.softmax(scores, dim=0).detach().cpu().tolist()
                results[position] = {symbol: float(probabilities[index]) for index, symbol in enumerate(symbols)}
            del pixel_values, input_ids, attention_mask, inputs_embeds, features, output, logits
            torch.cuda.empty_cache()
    return results


def option_letters(question):
    values = re.findall(r"\(([A-Z])\)", str(question))
    return values or ["A", "B", "C", "D"]


def observe_candidates(
    model,
    tokenizer,
    item,
    image,
    records,
    candidates,
    max_tiles,
    output_dir,
    localization_signature_value,
    observation_batch_patches=1,
):
    observation = "option_null" if len(records) == 1 else "presence"
    letters = option_letters(item["Text"])
    prepared = []
    for candidate in candidates:
        isolated = records_from_selection(records, candidates, [candidate["entry_idx"]])
        crop = lpd_for_records(image, isolated)
        crop_artifacts = save_rendered_artifact(
            output_dir,
            localization_signature_value,
            f"candidate_{int(candidate['entry_idx']):05d}",
            crop,
        )
        entity = records[candidate["entity_pos"]].get("entity", "")
        if observation == "presence":
            symbols = ["Y", "N"]
            prompt = presence_observation_prompt(entity)
        else:
            symbols = letters + ["X"]
            prompt = option_null_observation_prompt(
                entity, item["Text"], symbols
            )
        prepared.append({
            "candidate": candidate,
            "crop": crop,
            "crop_artifacts": crop_artifacts,
            "prompt": prompt,
            "symbols": symbols,
        })
    grouped = {}
    for position, value in enumerate(prepared):
        grouped.setdefault((value["prompt"], tuple(value["symbols"])), []).append(position)
    for (prompt, symbols), positions in grouped.items():
        probabilities = score_symbols_batched(
            model,
            tokenizer,
            [prepared[position]["crop"] for position in positions],
            prompt,
            list(symbols),
            max_tiles,
            max_batch_patches=observation_batch_patches,
        )
        for position, value in zip(positions, probabilities):
            prepared[position]["probabilities"] = value
    observations = []
    for value in prepared:
        candidate, probabilities, symbols = value["candidate"], value["probabilities"], value["symbols"]
        if observation == "presence":
            valid = probabilities["Y"]
            bayes_factor = valid / max(probabilities["N"], 1e-12)
        else:
            valid = 1.0 - probabilities["X"]
            bayes_factor = valid / max(1.0 - valid, 1e-12)
        observations.append({
            **candidate,
            "observation_prompt": value["prompt"],
            "observation_symbols": symbols,
            "probabilities": probabilities,
            "valid_probability": float(valid),
            "evidence_bayes_factor": float(bayes_factor),
            "crop_artifacts": value["crop_artifacts"],
        })
    return observation, observations


def answer_records(model, tokenizer, item, image, records, max_tiles):
    lpd = lpd_for_records(image, records)
    prompt = item["Text"]
    if "answer with the option" not in prompt.lower():
        prompt += "\nAnswer with the option's letter from the given choices directly."
    # The original InternVL HiDe code concatenates original and LPD patches
    # into one visual token span, rather than presenting two image spans.
    raw = model_chat(model, tokenizer, [image, lpd], prompt, max_tiles, 1024, pack_images=True)
    match = re.search(r"(?:^|\b)([A-D])(?:\b|$)", raw.upper())
    return (match.group(1) if match else ""), raw


def answer_lpd_only_records(model, tokenizer, item, image, records, max_tiles):
    """Answer from the renderer-produced LPD without the original image.

    ``image`` is read only by ``lpd_for_records`` to produce the deterministic
    compact LPD.  The InternVL message itself contains exactly that LPD image
    and the question, so this path isolates the candidate evidence packet.
    """
    lpd = lpd_for_records(image, records)
    prompt = item["Text"]
    if "answer with the option" not in prompt.lower():
        prompt += "\nAnswer with the option's letter from the given choices directly."
    raw = model_chat(model, tokenizer, [lpd], prompt, max_tiles, 1024)
    match = re.search(r"(?:^|\b)([A-D])(?:\b|$)", raw.upper())
    return (match.group(1) if match else ""), raw


def config_from_args(args):
    dataset_path = args.dataset_path or {
        "vstar": DEFAULT_VSTAR, "hr4k": DEFAULT_HR4K, "hr8k": DEFAULT_HR8K,
    }[args.dataset]
    return {
        "method_version": METHOD_VERSION,
        "hsar_version": HSAR_VERSION,
        "psp_version": PSP_VERSION,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "model": str(Path(args.model_path).resolve()),
        "workspace_root": str(Path(args.workspace_root).resolve()),
        "dataset": str(args.dataset),
        "dataset_path": str(Path(dataset_path).resolve()),
        "attention_layer": int(args.attention_layer),
        "hidden_layers": parse_layers(args.hidden_layers),
        "sigma": float(args.sigma),
        "alpha": float(args.alpha),
        "lambda": float(args.lambda_residual),
        "hsar_variant": str(args.hsar_variant),
        "max_tiles": int(args.max_tiles),
        "vision_microbatch_size": int(args.vision_microbatch_size),
        "language_mlp_chunk_size": int(args.language_mlp_chunk_size),
        "language_norm_chunk_size": int(args.language_norm_chunk_size),
        "attention_layer_numbering": "one_based_upstream_HiDe_SELECT_LAYER",
        "hidden_layer_numbering": "zero_based_hidden_state_tuple",
        "entity_source": "locator_question_stem_without_choices",
        "entity_search_prefix": ENTITY_SEARCH_PREFIX,
        "entity_token_selection": "all_content_tokens_shared_qwen_stopwords",
        "attention_purifier": "canonical_search_template_eight_position_prefix_noise",
        "attention_probe": "unmasked_fp32_softmax_bf16_head_mean_shared_qwen",
        "prompt_trailer_tokens_excluded": 4,
        "attention_token_fusion": "mean_of_individually_normalized_maps",
        "hidden_layer_fusion": "softmax_temperature_4_of_max_minus_median",
        "evidence_fusion": "Norm(A + lambda * S * (1 - A))",
        "semantic_sigma": 0.0,
        "semantic_scale_matching": "none_raw_normalized_semantic_before_residual_fusion",
        "bbox_rule": "mass_ranked_8_connected_components_top_100_at_alpha",
        "bbox_renderer_coordinate_quantization": "python_round_before_original_lpd",
        "rounding_rule": "float(round(float(image_coordinate_bound)))",
        "lpd_renderer": "original_HiDe_InternVL_compact_and_center_with_relative_pos",
        "observation_family": "option_null_if_unary_else_presence",
        "selector": "exact_shared_psp_selector",
    }


def failure_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize(rows, dataset, config, started, output_dir=None, total_samples=None):
    fixes = [row["id"] for row in rows if row["hsar_answer"] != row["gt"] and row["psp_answer"] == row["gt"]]
    regressions = [row["id"] for row in rows if row["hsar_answer"] == row["gt"] and row["psp_answer"] != row["gt"]]
    failures = failure_rows(Path(output_dir) / "failures.jsonl") if output_dir is not None else []
    completed_ids = {str(row["id"]) for row in rows}
    deferred_oom = sorted({
        str(row["id"])
        for row in failures
        if str(row.get("kind")) == "cuda_oom" and str(row.get("id")) not in completed_ids
    }, key=lambda value: int(value))
    peak_allocated = max(
        (int(row.get("resource_usage", {}).get("peak_gpu_memory", {}).get("peak_allocated_bytes", 0)) for row in rows),
        default=0,
    )
    peak_reserved = max(
        (int(row.get("resource_usage", {}).get("peak_gpu_memory", {}).get("peak_reserved_bytes", 0)) for row in rows),
        default=0,
    )
    return {
        "experiment": f"InternVL3-8B {dataset} HSAR + PSP",
        "algorithm_version": PSP_VERSION,
        "configuration": config,
        "total": len(rows),
        "expected_samples": int(total_samples) if total_samples is not None else None,
        "completed_samples": len(rows),
        "deferred_oom_ids": deferred_oom,
        "deferred_oom_count": len(deferred_oom),
        "failure_event_count": len(failures),
        "hsar_correct": sum(row["hsar_answer"] == row["gt"] for row in rows),
        "psp_correct": sum(row["psp_answer"] == row["gt"] for row in rows),
        "fixes_vs_hsar": fixes,
        "regressions_vs_hsar": regressions,
        "net_gain": len(fixes) - len(regressions),
        "hsar_box_count": sum(int(row["hsar_box_count"]) for row in rows),
        "psp_box_count": sum(int(row["psp_box_count"]) for row in rows),
        "crop_observation_forwards": sum(int(row["crop_observation_forwards"]) for row in rows),
        "answer_forwards": sum(int(row["answer_forwards"]) for row in rows),
        "answer_sources": dict(Counter(row["psp_answer_source"] for row in rows)),
        "elapsed_seconds": float(time.time() - started),
        "peak_gpu_memory": {
            "peak_allocated_bytes_across_completed_samples": int(peak_allocated),
            "peak_reserved_bytes_across_completed_samples": int(peak_reserved),
        },
    }


def load_model(
    path,
    vision_microbatch_size,
    language_mlp_chunk_size,
    language_norm_chunk_size,
):
    model = internvl.AutoModel.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        trust_remote_code=True,
        device_map="cuda:0",
    ).eval()
    tokenizer = internvl.AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=True)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    original_extract_feature = model.extract_feature

    def chunked_extract_feature(pixel_values):
        if int(pixel_values.shape[0]) <= int(vision_microbatch_size):
            return original_extract_feature(pixel_values)
        return torch.cat([
            original_extract_feature(pixel_values[start : start + int(vision_microbatch_size)])
            for start in range(0, int(pixel_values.shape[0]), int(vision_microbatch_size))
        ], dim=0)

    # Execution-only memory adaptation: ViT tiles are independent in eval
    # mode, so microbatching preserves the configured tile computation.
    model.extract_feature = chunked_extract_feature
    for decoder_layer in model.language_model.model.layers:
        mlp = decoder_layer.mlp
        original_mlp_forward = mlp.forward

        def chunked_mlp_forward(hidden_states, original=original_mlp_forward):
            if int(hidden_states.shape[-2]) <= int(language_mlp_chunk_size):
                return original(hidden_states)
            return torch.cat([
                original(hidden_states[..., start : start + int(language_mlp_chunk_size), :])
                for start in range(0, int(hidden_states.shape[-2]), int(language_mlp_chunk_size))
            ], dim=-2)

        # Qwen's MLP is token-wise. Chunking this dimension changes neither
        # weights nor the mathematical forward and prevents 32K-token peaks.
        mlp.forward = chunked_mlp_forward

    norms = [model.language_model.model.norm]
    for decoder_layer in model.language_model.model.layers:
        norms.extend([
            decoder_layer.input_layernorm,
            decoder_layer.post_attention_layernorm,
        ])
    for norm in norms:
        original_norm_forward = norm.forward

        def chunked_norm_forward(hidden_states, original=original_norm_forward):
            if int(hidden_states.shape[-2]) <= int(language_norm_chunk_size):
                return original(hidden_states)
            return torch.cat([
                original(hidden_states[..., start : start + int(language_norm_chunk_size), :])
                for start in range(0, int(hidden_states.shape[-2]), int(language_norm_chunk_size))
            ], dim=-2)

        # Qwen2RMSNorm reduces only the hidden dimension of each token.  The
        # token-wise split is therefore mathematically identical, while it
        # bounds the temporary fp32 tensor created by the upstream module.
        norm.forward = chunked_norm_forward
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("vstar", "hr4k", "hr8k"), required=True)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--ids", default="all")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--attention-layer", type=int, default=17)
    parser.add_argument("--hidden-layers", default="7,15,23")
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.6)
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
    parser.add_argument("--max-tiles", type=int, default=36)
    parser.add_argument("--vision-microbatch-size", type=int, default=8)
    parser.add_argument("--language-mlp-chunk-size", type=int, default=2048)
    parser.add_argument("--language-norm-chunk-size", type=int, default=2048)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-oom",
        action="store_true",
        help="Attempt samples previously recorded as CUDA OOM in this run directory.",
    )
    args = parser.parse_args()
    if not args.experimental:
        validate_frozen_hsar_preset(
            args, attention_layer=17, hidden_layers=(7, 15, 23), sigma=2.0, alpha=0.6
        )
    if not args.experimental and int(args.max_tiles) != 36:
        raise ValueError(
            "Formal InternVL3 entry points use max_tiles=36; run budget ablations "
            "outside the frozen release."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = config_from_args(args)
    config_path = args.output_dir / "config.json"
    if args.resume and config_path.exists():
        stored_config = json.loads(config_path.read_text(encoding="utf-8"))
        if stored_config != config:
            raise ValueError("Resume configuration does not match the stored experiment configuration")
    elif not args.resume and (args.output_dir / "results.jsonl").exists():
        raise FileExistsError("Output already contains results; pass --resume or choose a new directory")
    write_json(config_path, config)
    requested = parse_ids(args.ids)
    results_path = args.output_dir / "results.jsonl"
    localization_path = args.output_dir / "localization.jsonl"
    observations_path = args.output_dir / "observations.jsonl"
    failures_path = args.output_dir / "failures.jsonl"
    completed = jsonl_table(results_path) if args.resume else {}
    localizations = jsonl_table(localization_path, "localization_signature") if args.resume else {}
    if args.dataset == "vstar":
        dataset_path = args.dataset_path or DEFAULT_VSTAR
        iterator = iter_vstar(dataset_path, requested, args.workspace_root)
    else:
        dataset_path = args.dataset_path or (DEFAULT_HR4K if args.dataset == "hr4k" else DEFAULT_HR8K)
        iterator = iter_hrbench(dataset_path, args.output_dir / "image_cache", requested)
    model, tokenizer = load_model(
        args.model_path,
        args.vision_microbatch_size,
        args.language_mlp_chunk_size,
        args.language_norm_chunk_size,
    )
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

    def persist_checkpoint(event):
        write_checkpoint(
            args.output_dir,
            dataset=args.dataset,
            config=config,
            completed_ids=completed,
            deferred_oom_ids=deferred_oom,
            last_event=event,
        )

    observation_cache = {}
    if args.resume:
        for row in jsonl_table(observations_path, "observation_signature").values():
            observation_cache[str(row["observation_signature"])] = {
                "family": str(row["family"]),
                "observations": row.get("observations", []),
            }
        for row in completed.values():
            signature_value = str(row.get("observation_signature", ""))
            if signature_value and signature_value not in observation_cache:
                observation_cache[signature_value] = {
                    "family": str(row.get("realized_observation", "")),
                    "observations": row.get("observations", []),
                }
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
            group_id = str(item["group_id"])
            loc_sig = shared_localization_signature(item, config)
            localization = localizations.get(loc_sig)
            if localization is not None and not localization_artifacts_exist(localization, args.output_dir):
                localization = None
            if localization is None:
                localization = localize_sample(model, tokenizer, item, config, args.output_dir)
                append_jsonl(localization_path, localization)
                localizations[loc_sig] = localization
            records = localization["records"]
            candidates = flatten_candidates(records)
            candidate_indices = [int(row["entry_idx"]) for row in candidates]
            if not candidate_indices:
                raise RuntimeError(f"HSAR returned no candidates for sample {sample_id}")
            singleton_shortcut = all(len(record.get("boxes", [])) == 1 for record in records)
            with Image.open(item["image"]) as source:
                image = source.convert("RGBA")
            observations_reused = False
            obs_sig = shared_observation_signature(item, records, config)
            if singleton_shortcut:
                realized_observation, observations = (
                    "option_null" if len(records) == 1 else "presence",
                    [],
                )
            elif obs_sig in observation_cache:
                cached_observation = observation_cache[obs_sig]
                realized_observation = str(cached_observation["family"])
                observations = cached_observation["observations"]
                observations_reused = True
            else:
                realized_observation, observations = observe_candidates(
                    model,
                    tokenizer,
                    item,
                    image,
                    records,
                    candidates,
                    args.max_tiles,
                    args.output_dir,
                    loc_sig,
                )
                observation_cache[obs_sig] = {
                    "family": realized_observation,
                    "observations": observations,
                }
                append_jsonl(observations_path, {
                    "observation_signature": obs_sig,
                    "localization_signature": loc_sig,
                    "family": realized_observation,
                    "observations": observations,
                    "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
                })
            selected_indices, diagnostics = select_posterior_sufficient_pruning(
                len(records), candidate_indices, observations
            )
            selected_records = records_from_selection(records, candidates, selected_indices)
            hsar_rendered = lpd_for_records(image, records)
            hsar_crop_artifacts = save_rendered_artifact(
                args.output_dir, loc_sig, "hsar_full", hsar_rendered
            )
            if selected_indices == candidate_indices:
                psp_crop_artifacts = hsar_crop_artifacts
            else:
                selected_rendered = lpd_for_records(image, selected_records)
                psp_crop_artifacts = save_rendered_artifact(
                    args.output_dir,
                    loc_sig,
                    "psp_" + shared_signature(selected_indices)[:16],
                    selected_rendered,
                )
            hsar_answer, hsar_raw = answer_records(
                model, tokenizer, item, image, records, args.max_tiles
            )
            answer_forwards = 1
            if selected_indices == candidate_indices:
                psp_answer, psp_raw, answer_source = hsar_answer, hsar_raw, "hsar_cache"
            else:
                psp_answer, psp_raw = answer_records(
                    model, tokenizer, item, image, selected_records, args.max_tiles
                )
                answer_source = "fresh_selected_decode"
                answer_forwards += 1
            synchronize_cuda()
            sample_elapsed = float(time.perf_counter() - sample_started)
            sample_peak = cuda_memory_snapshot()
            run_peak = update_peak_memory(run_peak, sample_peak)
            payload = {
            "id": sample_id,
            "group_id": group_id,
            "dataset": args.dataset,
            "algorithm_version": PSP_VERSION,
            "configuration": config,
            "gt": item["Ground truth"],
            "category": item.get("category", ""),
            "question": item["Text"],
            "image": item["image"],
            "localization_signature": loc_sig,
            "observation_signature": obs_sig,
            "entities": localization["entities"],
            "records_full": records,
            "records_psp": selected_records,
            "realized_observation": realized_observation,
            "forced_coverage_shortcut": singleton_shortcut,
            "observations": observations,
            "observations_reused": observations_reused,
            "selected_indices": selected_indices,
            "diagnostics": diagnostics,
            "artifacts": {
                "schema_version": ARTIFACT_SCHEMA_VERSION,
                "evidence": localization["evidence_artifacts"],
                "hsar_crops": hsar_crop_artifacts,
                "psp_crops": psp_crop_artifacts,
            },
            "hsar_answer": hsar_answer,
            "hsar_raw": hsar_raw,
            "psp_answer": psp_answer,
            "psp_raw": psp_raw,
            "psp_answer_source": answer_source,
            "hsar_box_count": len(candidates),
            "psp_box_count": len(selected_indices),
            "crop_observation_forwards": 0 if singleton_shortcut or observations_reused else len(observations),
                "answer_forwards": answer_forwards,
                "timing": {
                    "elapsed_wall_seconds": sample_elapsed,
                    "started_at_utc": sample_started_at_utc,
                    "finished_at_utc": utc_now(),
                },
                "resource_usage": {"peak_gpu_memory": sample_peak},
            }
            append_jsonl(results_path, payload)
            completed[sample_id] = payload
            deferred_oom.discard(sample_id)
            successful_this_session += 1
            ordered = sorted(completed.values(), key=lambda value: int(value["id"]))
            write_json(
                args.output_dir / "summary.json",
                summarize(ordered, args.dataset, config, started, args.output_dir, expected_total),
            )
            persist_checkpoint({
                "kind": "completed",
                "id": sample_id,
                "position": int(position),
                "elapsed_wall_seconds": sample_elapsed,
            })
            print(json.dumps({
                "progress": position,
                "id": sample_id,
                "group": group_id,
                "entities": localization["entities"],
                "boxes": [len(candidates), len(selected_indices)],
                "answers": [hsar_answer, psp_answer, item["Ground truth"]],
                "source": answer_source,
                "elapsed_seconds": sample_elapsed,
                "peak_gpu_memory": payload["resource_usage"]["peak_gpu_memory"],
            }, ensure_ascii=False), flush=True)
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
                "traceback": __import__("traceback").format_exc(),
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
            print(json.dumps({
                "progress": position,
                "id": sample_id,
                "status": "deferred_cuda_oom",
                "elapsed_seconds": failure["elapsed_wall_seconds"],
            }, ensure_ascii=False), flush=True)
    ordered = sorted(completed.values(), key=lambda value: int(value["id"]))
    session_peak = update_peak_memory(run_peak, cuda_memory_snapshot())
    summary = summarize(ordered, args.dataset, config, started, args.output_dir, expected_total)
    write_json(args.output_dir / "summary.json", summary)
    persist_checkpoint({"kind": "session_complete", "completed_samples": len(completed)})
    append_execution_session(
        args.output_dir,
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
    )
    all_sessions = failure_rows(args.output_dir / "execution_sessions.jsonl")
    summary["execution_sessions"] = len(all_sessions)
    summary["total_execution_wall_seconds"] = float(sum(
        float(row.get("elapsed_wall_seconds", 0.0)) for row in all_sessions
    ))
    summary["peak_gpu_memory"].update({
        "peak_allocated_bytes_across_execution_sessions": max(
            (int(row.get("peak_gpu_memory", {}).get("peak_allocated_bytes", 0)) for row in all_sessions),
            default=0,
        ),
        "peak_reserved_bytes_across_execution_sessions": max(
            (int(row.get("peak_gpu_memory", {}).get("peak_reserved_bytes", 0)) for row in all_sessions),
            default=0,
        ),
    })
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
