"""Paper-configured InternVL3 HiDe primitives.

The attention and box logic follows the upstream HiDe InternVL implementation.
The compatibility change is deliberately narrow: the custom Qwen2 attention
forward is active only while extracting selected-layer attention, then native
InternVL generation is restored before either chat call.
"""

from contextlib import contextmanager
import json
from pathlib import Path
import types

import cv2
import numpy as np
import torch
from PIL import Image

import utiles_internvl as upstream


ENTITY_PROMPT = """Your task is to extract entities from a user's question. You must follow a strict set of rules to deconstruct and reformat these entities into a canonical, attribute-based format. The output should be a single line of comma-separated values.

Extraction Rules:

Deconstruct Object Descriptions: For any object described with adjectives, first state the core noun, then list its properties using a with [property] format.

Example Transformation: "the large blue truck" becomes truck with large size with blue color.
Example Transformation: "the man in the green shirt" becomes man in a shirt with green color.
Standardize Possessives: Convert possessive forms (like X's Y) into an of structure (Y of X).

Examples:

Question: Which one is closer to the camera, the black vehicle or the silver vehicle?
Answer: vehicle with black color, vehicle with silver color

Question: What is the color of the woman's handbag? Blue or white?
Answer: handbag of woman

Question: What is the man in the green shirt holding next to the wooden table?
Answer: man in a shirt with green color, table with wooden material

Question: What is the color of the guard's glove?
Answer: glove of guard

Question: Is the dog on the left or right side of the scooter?
Answer: dog, scooter

Now, extract entities from the question: """

ANSWER_SUFFIX = "\nAnswer with the option's letter from the given choices directly."


def generation_config(max_new_tokens=64):
    return {"max_new_tokens": max_new_tokens, "do_sample": False, "temperature": 0}


@contextmanager
def selected_attention_patch(model, layer):
    """Temporarily install upstream's attention patch for a single forward."""
    base = model.language_model.model
    old_model_forward = base.forward
    old_layer_forwards = [decoder.self_attn.forward for decoder in base.layers]
    old_layer_select = list(upstream.SELECT_LAYER)
    if getattr(base.config, "head_dim", None) is None:
        base.config.head_dim = base.config.hidden_size // base.config.num_attention_heads
    upstream.SELECT_LAYER[:] = [int(layer)]
    for decoder in base.layers:
        decoder.self_attn.head_dim = base.config.head_dim
        decoder.self_attn.forward = types.MethodType(upstream.layer_forward, decoder.self_attn)
    base.forward = types.MethodType(upstream.qwen2_forward, base)
    try:
        yield
    finally:
        base.forward = old_model_forward
        for decoder, old_forward in zip(base.layers, old_layer_forwards):
            decoder.self_attn.forward = old_forward
        upstream.SELECT_LAYER[:] = old_layer_select


def native_chat(model, tokenizer, pixel_values, question, max_new_tokens=64):
    """Use unpatched InternVL chat so EOS handling remains checkpoint-native."""
    answer = model.chat(tokenizer, pixel_values, question, generation_config(max_new_tokens))
    if isinstance(answer, tuple):
        answer = answer[0]
    return str(answer).strip()


def attention_payload(model, tokenizer, pixel_values, entity_text, layer):
    question = "Search the following entities in the images: " + entity_text
    with selected_attention_patch(model, layer):
        attention, _, img_start, img_end = upstream.messages2att(
            model, tokenizer, pixel_values, question, generation_config()
        )
    if not attention or not img_start or not img_end:
        raise RuntimeError("Selected-layer attention extraction returned no image attention.")
    return question, attention, img_start, img_end


def _end_question_index(tokenizer, input_ids):
    positions = [
        index for index in range(len(input_ids[0]))
        if tokenizer.decode(input_ids[0][index]) == "<|im_end|>"
    ]
    if not positions:
        raise RuntimeError("Could not locate InternVL end-of-question token.")
    return positions[-1]


def attention_to_boxes(model, tokenizer, pixel_values, block_indices, image, question,
                       attention, img_start, img_end, sigma, threshold):
    _, input_ids, _, _ = upstream.get_input(
        model, tokenizer, pixel_values, question, generation_config()
    )
    accepted = upstream.process_notsave(
        block_indices, img_end[-1], _end_question_index(tokenizer, input_ids),
        attention, input_ids, [image], img_start, img_end, sigma,
    )
    maps = accepted.get(0, {})
    alpha = np.asarray(image.convert("RGBA"))[:, :, 3]
    boxes = []
    normalized_maps = {}
    for token_index, value in maps.items():
        attention_map = np.asarray(value, dtype=np.float32)
        if attention_map.ndim == 3 and attention_map.shape[0] == 1:
            attention_map = attention_map[0]
        mask = cv2.resize(alpha, (attention_map.shape[1], attention_map.shape[0])) > 127
        attention_map = attention_map * mask
        normalized_maps[int(token_index)] = attention_map
        for x0, y0, x1, y1 in upstream.find_top_n_attended_regions(
            attention_map, 100, threshold
        )[0]:
            height, width = attention_map.shape
            boxes.append([x0 / width, y0 / height, x1 / width, y1 / height])
    if not normalized_maps or not boxes:
        raise RuntimeError("HiDe selected-layer attention produced no valid bounding boxes.")
    return normalized_maps, boxes


def compact_evidence_crop(image, normalized_boxes):
    """No-file variant of upstream compact_and_center_with_relative_pos."""
    image = image.convert("RGBA")
    source = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGBA2BGRA)
    height, width = source.shape[:2]
    pixel_boxes = []
    for x0, y0, x1, y1 in normalized_boxes:
        box = [int(x0 * width), int(y0 * height), int(x1 * width), int(y1 * height)]
        if box[2] > box[0] and box[3] > box[1]:
            pixel_boxes.append(box)
    merged = upstream.merge_overlapping_bboxes(pixel_boxes)
    boxes = []
    for box in merged:
        boxes.extend(upstream.decompose_bbox_by_alpha(source, box))
    if not boxes:
        raise RuntimeError("HiDe boxes contain no non-transparent evidence pixels.")
    boxes = np.asarray(boxes, dtype=int)
    xs = sorted(set(boxes[:, [0, 2]].flatten()))
    ys = sorted(set(boxes[:, [1, 3]].flatten()))
    x_map, y_map, new_x, new_y = {}, {}, 0, 0
    for left, right in zip(xs[:-1], xs[1:]):
        x_map[left] = new_x
        if any(box[0] < right and box[2] > left for box in boxes):
            new_x += right - left
    x_map[xs[-1]] = new_x
    for top, bottom in zip(ys[:-1], ys[1:]):
        y_map[top] = new_y
        if any(box[1] < bottom and box[3] > top for box in boxes):
            new_y += bottom - top
    y_map[ys[-1]] = new_y
    compact = np.zeros((new_y, new_x, 4), dtype=np.uint8)
    for x0, y0, x1, y1 in boxes:
        roi = source[y0:y1, x0:x1]
        px, py = x_map[x0], y_map[y0]
        compact[py:py + roi.shape[0], px:px + roi.shape[1]] = roi
    crop = Image.fromarray(cv2.cvtColor(compact, cv2.COLOR_BGRA2RGBA))
    saved_boxes = [[x0 / width, y0 / height, x1 / width, y1 / height] for x0, y0, x1, y1 in boxes]
    return crop, saved_boxes


def final_pixel_values(image, crop, max_blocks=36):
    """Follow upstream HiDe: ``max_num`` is applied independently to both views.

    InternVL's published implementation first encodes the original image and
    then encodes the compact HiDe evidence image with the same ``max_num``.
    ``max_num=36`` therefore means a per-image tile limit, rather than an
    artificial combined-image limit.  This function intentionally preserves
    that behavior; the caller records both counts for auditability.
    """
    image_pixels, image_blocks = upstream.load_image(image, max_num=int(max_blocks))
    crop_pixels, crop_blocks = upstream.load_image(crop, max_num=int(max_blocks))
    return torch.cat([image_pixels, crop_pixels], dim=0), {
        "original_visual_blocks": len(image_pixels),
        "crop_visual_blocks": len(crop_pixels),
        "original_tile_blocks": len([block for block in image_blocks if block != [-1, -1]]),
        "crop_tile_blocks": len([block for block in crop_blocks if block != [-1, -1]]),
    }


def save_artifacts(root, sample_id, sigma, threshold, maps, boxes, entity):
    directory = Path(root) / f"sample_{sample_id}" / f"sigma_{sigma}_threshold_{threshold}"
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {f"image_0_token_{token}": value for token, value in maps.items()}
    np.savez_compressed(directory / "attention_maps.npz", **arrays)
    metadata = {
        "sample_id": str(sample_id), "sigma": sigma, "threshold": threshold,
        "selected_layer": 17, "entity": entity,
        "maps": [
            {"map_name": key, "image_index": 0, "token_index": int(token),
             "shape": list(value.shape)}
            for token, value in maps.items() for key in [f"image_0_token_{token}"]
        ],
    }
    (directory / "attention_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (directory / "bounding_boxes.json").write_text(
        json.dumps({"0": boxes}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "attention_maps_npz": str(directory / "attention_maps.npz"),
        "attention_metadata_json": str(directory / "attention_metadata.json"),
        "bounding_boxes_json": str(directory / "bounding_boxes.json"),
    }
