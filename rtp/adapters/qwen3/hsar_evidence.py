"""Qwen3-VL implementation of HSAR evidence acquisition.

The model-specific attention implementation remains in ``modeling_qwen3_vl_re_infer``.
This module only consumes its attention and hidden-state outputs to build HSAR
evidence maps. It is independent of the PSP selection stage.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

HSAR_ROOT = Path(__file__).resolve().parents[2] / "hsar"
if str(HSAR_ROOT) not in sys.path:
    sys.path.insert(0, str(HSAR_ROOT))

from Get_box import get_inputs
from utiles import process
from hsar_core import scale_match_semantic_map


# Qwen3-VL-8B baseline: 0-based pre-decoder hidden states and 1-based attention layer.
DEFAULT_HSAR_LAYERS = (9, 19, 29)
DEFAULT_ATTENTION_LAYERS = (19,)


ENTITY_ATTENTION_STOPWORDS = {
    "",
    "a",
    "an",
    "the",
    "of",
    "with",
    "in",
    "on",
    "at",
    "to",
    "from",
    "by",
    "for",
    "and",
    "or",
    "is",
    "are",
    "search",
    "following",
    "entity",
    "entities",
    "image",
    "images",
    "user",
    "assistant",
    "system",
    "color",
    "material",
    "pose",
    "side",
    "left",
    "right",
    "above",
    "below",
    "choice",
    "choices",
}


def parse_layers(value: str | Iterable[int] | None) -> list[int]:
    if value is None:
        return list(DEFAULT_HSAR_LAYERS)
    if isinstance(value, str):
        layers = [int(part.strip()) for part in value.split(",") if part.strip()]
    else:
        layers = [int(layer) for layer in value]
    return layers or list(DEFAULT_HSAR_LAYERS)


def _token_text(inputs, token_texts: Mapping[int, str], token_idx: int) -> str:
    token_id = int(inputs["input_ids"][0][token_idx].detach().cpu().item())
    return str(token_texts.get(token_id, ""))


def _is_entity_token(value: str) -> bool:
    text = str(value or "").strip().lower()
    normalized = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", text)
    return bool(normalized) and normalized not in ENTITY_ATTENTION_STOPWORDS and any(
        character.isalnum() for character in normalized
    )


def _normalise_map(score_map):
    if score_map is None:
        return None
    score_map = np.asarray(score_map, dtype=np.float32)
    if score_map.ndim == 3 and score_map.shape[0] == 1:
        score_map = score_map[0]
    if not score_map.size:
        return score_map
    score_map = score_map - float(score_map.min())
    maximum = float(score_map.max())
    return score_map / maximum if maximum > 0.0 else score_map


def _softmax(values, temperature: float = 4.0):
    values = np.asarray(values, dtype=np.float32)
    if not values.size:
        return values
    values = values * float(temperature)
    values -= float(values.max())
    weights = np.exp(values)
    total = float(weights.sum())
    return weights / total if total > 0.0 else np.full_like(weights, 1.0 / len(weights))


def _image_token_spans(inputs, processor, model):
    start_token = int(getattr(model.config, "vision_start_token_id", 151652))
    end_token = int(getattr(model.config, "vision_end_token_id", 151653))
    token_texts = {}
    starts = []
    ends = []
    for idx, token_id in enumerate(inputs["input_ids"][0]):
        value = int(token_id.detach().cpu().item())
        token_texts[value] = processor.post_process_image_text_to_text(
            torch.tensor([value]),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        if value == start_token:
            starts.append(idx + 1)
        elif value == end_token:
            ends.append(idx)
    if not starts or not ends:
        raise ValueError("Qwen3-VL input does not contain an image token span.")
    return token_texts, starts, ends


def _forward_attention_hidden(model, processor, inputs, layers, attention_layers=None):
    inputs = inputs.to(model.device)
    token_texts, img_start, img_end = _image_token_spans(inputs, processor, model)
    target_indices = torch.tensor(
        [idx for idx in range(len(inputs["input_ids"][0])) if idx > img_end[-1]],
        dtype=torch.long,
        device=model.device,
    )
    with torch.inference_mode():
        output = model(
            **inputs,
            output_attentions=True,
            capture_hsar_hidden_states=True,
            hsar_hidden_layers=layers,
            hsar_attention_layers=attention_layers,
            target_indices=target_indices,
            logits_to_keep=1,
            use_cache=False,
    )
    attention = [item for item in (output.attentions or ()) if item is not None]
    raw_hidden_states = output.hidden_states or ()
    if isinstance(raw_hidden_states, Mapping):
        hidden_states = {int(layer): state.detach() for layer, state in raw_hidden_states.items()}
    else:
        hidden_states = tuple(item.detach() for item in raw_hidden_states)
    if not attention:
        raise RuntimeError("Qwen3-VL did not return attention maps for HSAR.")
    if not hidden_states:
        raise RuntimeError("Qwen3-VL did not return hidden states for HSAR.")
    del output
    torch.cuda.empty_cache()
    return attention, hidden_states, token_texts, img_start, img_end


def _entity_token_indices(inputs, token_texts, img_end, token_selection: str, available_indices=None):
    indices = (
        sorted(int(index) for index in available_indices)
        if available_indices is not None
        else list(range(img_end[-1] + 1, len(inputs["input_ids"][0])))
    )
    entity_indices = [idx for idx in indices if _is_entity_token(_token_text(inputs, token_texts, idx))] or indices
    if token_selection == "last":
        return entity_indices[-1:]
    if token_selection == "lastword":
        groups = []
        current = []
        for idx in entity_indices:
            text = _token_text(inputs, token_texts, idx)
            if current and text.startswith((" ", "\n", "\t")):
                groups.append(current)
                current = []
            current.append(idx)
        if current:
            groups.append(current)
        return groups[-1] if groups else entity_indices
    return entity_indices


def _attention_maps(inputs, attention, token_texts, img_start, img_end, sigma, token_selection):
    start_k = img_end[-1] + 1
    end_k = len(inputs["input_ids"][0])
    purified = process(token_texts, start_k, end_k, attention, inputs, img_start, img_end, sigma)
    output = {}
    for img_idx, token_maps in purified.items():
        candidate_indices = _entity_token_indices(
            inputs,
            token_texts,
            img_end,
            token_selection,
            available_indices=token_maps.keys(),
        )
        maps = [token_maps[idx][0] for idx in candidate_indices if idx in token_maps]
        maps = [_normalise_map(item) for item in maps]
        maps = [item for item in maps if item is not None and item.size and float(item.max()) > 0.0]
        if not maps:
            continue
        output[int(img_idx)] = {
            "attention": _normalise_map(np.stack(maps, axis=0).mean(axis=0)),
            "token_indices": [int(idx) for idx in candidate_indices if idx in token_maps],
            "token_texts": [_token_text(inputs, token_texts, idx) for idx in candidate_indices if idx in token_maps],
        }
    return output


def _semantic_map(hidden_states, inputs, img_idx, img_start, img_end, token_indices, layers, merge_size):
    """Compare visual tokens to the mean role embedding, then fuse layer maps."""
    grid = inputs["image_grid_thw"][img_idx]
    grid_h = int(grid[1].detach().cpu().item()) // merge_size
    grid_w = int(grid[2].detach().cpu().item()) // merge_size
    start = img_start[img_idx]
    end = img_end[img_idx]
    maps = []
    quality = []
    if isinstance(hidden_states, Mapping):
        selected_layers = [int(layer) for layer in layers if int(layer) in hidden_states]
    else:
        selected_layers = [int(layer) for layer in layers if 0 <= int(layer) < len(hidden_states)]
    for layer in selected_layers:
        state = hidden_states[int(layer)][0]
        # visual: [N_visual, D]; text: [1, D]. Normalize before cosine similarity.
        visual = F.normalize(state[start:end].float(), dim=-1)
        text = F.normalize(state[token_indices].float().mean(dim=0, keepdim=True), dim=-1)
        scores = torch.matmul(visual, text.transpose(0, 1)).squeeze(-1)
        score_map = scores.reshape(-1, grid_h, grid_w).mean(dim=0).detach().cpu().numpy()
        score_map = _normalise_map(score_map)
        if score_map is not None and score_map.size and float(score_map.max()) > 0.0:
            maps.append(score_map)
            quality.append(float(score_map.max() - np.median(score_map)))
    if not maps:
        return None, {"layers": [], "layer_quality": [], "layer_weights": []}
    weights = _softmax(quality)
    semantic = np.zeros_like(maps[0], dtype=np.float32)
    for weight, score_map in zip(weights, maps):
        semantic += float(weight) * score_map
    return _normalise_map(semantic), {
        "layers": [int(layer) for layer in selected_layers],
        "layer_quality": [float(value) for value in quality],
        "layer_weights": [float(value) for value in weights],
    }


def build_entity_evidence_maps(
    model,
    processor,
    image_path: str,
    entity: str,
    sigma: int,
    layers: Sequence[int],
    residual_strength: float,
    token_selection: str,
    semantic_sigma: float | None = None,
    attention_layers: Sequence[int] | None = None,
):
    if semantic_sigma is None:
        semantic_sigma = float(sigma)
    messages = [{"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": "Search the following entity in the image: " + entity}]}]
    _, _, _, inputs, _ = get_inputs(messages, processor, model)
    attention, hidden_states, token_texts, img_start, img_end = _forward_attention_hidden(
        model,
        processor,
        inputs,
        layers,
        attention_layers,
    )
    attention_by_image = _attention_maps(inputs, attention, token_texts, img_start, img_end, sigma, token_selection)
    merge_size = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
    evidence = {}
    for img_idx, payload in attention_by_image.items():
        semantic, semantic_meta = _semantic_map(
            hidden_states,
            inputs,
            img_idx,
            img_start,
            img_end,
            payload["token_indices"],
            layers,
            merge_size,
        )
        semantic = scale_match_semantic_map(semantic, semantic_sigma)
        semantic_meta["semantic_gaussian_sigma"] = float(semantic_sigma)
        attention_map = _normalise_map(payload["attention"])
        if semantic is None:
            fused = attention_map
        else:
            fused = _normalise_map(attention_map + float(residual_strength) * semantic * (1.0 - attention_map))
        evidence[img_idx] = {
            "attention": attention_map,
            "semantic": semantic,
            "fused": fused,
            "token_indices": payload["token_indices"],
            "token_texts": payload["token_texts"],
            "semantic_meta": semantic_meta,
        }
    del inputs, attention, hidden_states
    torch.cuda.empty_cache()
    return evidence
