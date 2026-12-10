"""Build HSAR attention and semantic maps from Qwen2.5-VL internal states."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HSAR_ROOT = Path(__file__).resolve().parents[3] / "hsar"
if str(HSAR_ROOT) not in sys.path:
    sys.path.insert(0, str(HSAR_ROOT))
from hsar_core import scale_match_semantic_map

try:
    from .Get_box import (
        _attention_token_text,
        _fuse_entity_token_attention,
        _is_entity_attention_token,
        _normalize_entity_attention,
        _select_entity_attention_tokens,
        get_inputs,
    )
    from .utiles import process
except ImportError:
    from Get_box import (
        _attention_token_text,
        _fuse_entity_token_attention,
        _is_entity_attention_token,
        _normalize_entity_attention,
        _select_entity_attention_tokens,
        get_inputs,
    )
    from utiles import process




def parse_layers(value: str | Iterable[int] | None) -> List[int]:
    if value is None:
        return [7, 15, 23]
    if isinstance(value, str):
        layers = [int(part.strip()) for part in value.split(",") if part.strip()]
    else:
        layers = [int(layer) for layer in value]
    return layers or [7, 15, 23]


def make_image_messages(image_paths: Sequence[str], text: str):
    messages = [{"role": "user", "content": []}]
    for image_path in image_paths:
        messages[-1]["content"].append({"type": "image", "image": image_path})
    messages[-1]["content"].append({"type": "text", "text": text})
    return messages


def image_token_spans(inputs, processor):
    input_ids = inputs["input_ids"][0]
    idx2word = {}
    img_start = []
    img_end = []
    for idx, token_id in enumerate(input_ids):
        token_id_int = int(token_id.detach().cpu().item())
        idx2word[token_id_int] = processor.post_process_image_text_to_text(
            torch.tensor([token_id_int]),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        if token_id_int == 151652:
            img_start.append(idx + 1)
        elif token_id_int == 151653:
            img_end.append(idx)
    if not img_end:
        raise ValueError("No image token span found in model inputs.")
    return idx2word, img_start, img_end


def forward_attention_hidden(model, processor, inputs, need_attention: bool = True):
    inputs = inputs.to(model.device)
    idx2word, img_start, img_end = image_token_spans(inputs, processor)
    target_indices = torch.tensor(
        [idx for idx in range(len(inputs["input_ids"][0])) if idx > img_end[-1]],
        dtype=torch.long,
        device=model.device,
    )
    with torch.inference_mode():
        output = model(
            **inputs,
            output_attentions=need_attention,
            output_hidden_states=True,
            target_indices=target_indices if need_attention else None,
            logits_to_keep=1,
            use_cache=False,
        )
    attention = [att for att in output.attentions if att is not None] if need_attention else []
    hidden_states = tuple(state.detach() for state in output.hidden_states)
    del output
    torch.cuda.empty_cache()
    return attention, hidden_states, idx2word, img_start, img_end


def entity_token_indices(inputs, idx2word, img_end, token_selection: str = "all", available_indices=None):
    start_k = img_end[-1] + 1
    end_k = len(inputs["input_ids"][0])
    indices = sorted(int(idx) for idx in available_indices) if available_indices is not None else list(range(start_k, end_k))
    indices = [
        token_idx
        for token_idx in indices
        if _is_entity_attention_token(_attention_token_text(inputs, idx2word, token_idx))
    ] or indices
    return _select_entity_attention_tokens(indices, inputs=inputs, dicts=idx2word, token_selection=token_selection)


def _softmax_np(values, temperature: float = 4.0):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    values = values * float(temperature)
    values = values - float(values.max())
    exp_values = np.exp(values)
    denom = float(exp_values.sum())
    return exp_values / denom if denom > 0 else np.ones_like(values) / float(values.size)


def semantic_map_for_image(hidden_states, inputs, img_idx, img_start, img_end, token_indices, layers):
    """Fuse layer-wise visual/role cosine similarities on the merged token grid."""
    grid = inputs["image_grid_thw"][img_idx]
    grid_h = int(grid[1].detach().cpu().item()) // 2
    grid_w = int(grid[2].detach().cpu().item()) // 2
    start = img_start[img_idx]
    end = img_end[img_idx]
    maps = []
    quality = []
    for layer in [layer for layer in layers if 0 <= layer < len(hidden_states)]:
        layer_hidden = hidden_states[layer][0]
        # visual: [N_visual, D]; target: mean role embedding [1, D].
        visual = F.normalize(layer_hidden[start:end].float(), dim=-1)
        target = F.normalize(layer_hidden[token_indices].float().mean(dim=0, keepdim=True), dim=-1)
        scores = torch.matmul(visual, target.transpose(0, 1)).squeeze(-1)
        score_map = scores.reshape(-1, grid_h, grid_w).mean(dim=0).detach().cpu().numpy().astype(np.float32)
        score_map = _normalize_entity_attention(score_map)
        if score_map is not None and score_map.size and float(score_map.max()) > 0:
            maps.append(score_map)
            quality.append(float(score_map.max() - np.median(score_map)))
    if not maps:
        return None, {"layers": [], "layer_quality": [], "layer_weights": []}
    weights = _softmax_np(quality)
    semantic = np.zeros_like(maps[0], dtype=np.float32)
    for weight, score_map in zip(weights, maps):
        semantic += float(weight) * score_map
    return _normalize_entity_attention(semantic), {
        "layers": [int(layer) for layer in layers if 0 <= layer < len(hidden_states)],
        "layer_quality": [float(value) for value in quality],
        "layer_weights": [float(value) for value in weights],
    }


def attention_maps_for_entity(inputs, attention, idx2word, img_start, img_end, sigma, token_selection="all"):
    start_k = img_end[-1] + 1
    end_k = len(inputs["input_ids"][0])
    accept_att = process(idx2word, start_k, end_k, attention, inputs, img_start, img_end, sigma)
    output = {}
    for img_idx, accept_word_att in accept_att.items():
        all_indices = sorted(accept_word_att.keys())
        token_indices = entity_token_indices(inputs, idx2word, img_end, token_selection, all_indices)
        token_maps = [accept_word_att[token_idx][0] for token_idx in token_indices if token_idx in accept_word_att]
        fused = _fuse_entity_token_attention(token_maps, fusion="mean")
        if fused is not None:
            output[int(img_idx)] = {
                "attention": fused,
                "token_indices": [int(idx) for idx in token_indices],
                "token_texts": [_attention_token_text(inputs, idx2word, idx) for idx in token_indices],
            }
    return output


def build_entity_evidence_maps(
    model,
    processor,
    image_path: str,
    entity: str,
    sigma: int = 3,
    semantic_sigma: float | None = None,
    layers: Sequence[int] = (7, 15, 23),
    residual_strength: float = 0.6,
    token_selection: str = "all",
):
    if semantic_sigma is None:
        semantic_sigma = float(sigma)
    messages = make_image_messages([image_path], "Search the following entity in the image: " + entity)
    _, _, _, inputs, _ = get_inputs(messages, processor, model)
    attention, hidden_states, idx2word, img_start, img_end = forward_attention_hidden(model, processor, inputs)
    attention_by_img = attention_maps_for_entity(inputs, attention, idx2word, img_start, img_end, sigma, token_selection)
    evidence = {}
    for img_idx, payload in attention_by_img.items():
        token_indices = payload["token_indices"]
        semantic, semantic_meta = semantic_map_for_image(hidden_states, inputs, img_idx, img_start, img_end, token_indices, layers)
        semantic = scale_match_semantic_map(semantic, semantic_sigma)
        semantic_meta["semantic_gaussian_sigma"] = float(semantic_sigma)
        attention_map = _normalize_entity_attention(payload["attention"])
        if semantic is None:
            fused = attention_map
        elif attention_map is None:
            fused = semantic
        else:
            residual = semantic * (1.0 - attention_map)
            fused = _normalize_entity_attention(attention_map + float(residual_strength) * residual)
        evidence[int(img_idx)] = {
            "attention": attention_map,
            "semantic": semantic,
            "fused": fused,
            "token_indices": token_indices,
            "token_texts": payload["token_texts"],
            "semantic_meta": semantic_meta,
        }
    del inputs, attention, hidden_states
    torch.cuda.empty_cache()
    return evidence
