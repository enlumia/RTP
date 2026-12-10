#!/usr/bin/env python3
"""Canonical Qwen2.5-VL-7B RTP runner (HSAR followed by PSP).

Only this file knows Qwen2.5's processor/model API.  The complete control
flow (data, signatures, observations, PSP, answers and resume) is shared
with Qwen3 by ``rtp.runtime.rtp_runtime``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parent
QWEN25 = HERE / "hsar_impl"
HSAR = PACKAGE_ROOT / "hsar"
PSP = PACKAGE_ROOT / "psp"
RUNTIME = PACKAGE_ROOT / "runtime"
sys.path[:0] = [str(HERE), str(QWEN25), str(HSAR), str(PSP), str(RUNTIME), str(PACKAGE_ROOT)]

from Get_box import compact_and_center_with_relative_pos, get_inputs, messages2out
from hidden_state_evidence import build_entity_evidence_maps
from modeling_qwen2_5_vl_re_infer import Qwen2_5_VLForConditionalGeneration
from rtp_runtime import (
    HSAR_VERSION,
    PSP_VERSION,
    RUNTIME_VERSION,
    add_common_arguments,
    component_boxes,
    normalized_records_for_renderer,
    run_evaluation,
    validate_frozen_hsar_preset,
)
from hsar_core import LOCATOR_ENTITY_PROMPT, normalize_map, parse_entity_list, select_hsar_variant


MODEL_DEFAULT = PROJECT_ROOT / "models" / "Qwen2.5-VL-7B-Instruct"
WORKSPACE_DEFAULT = PROJECT_ROOT
DATASET_DEFAULTS = {
    "vstar": PROJECT_ROOT / "data" / "VStar" / "vstar.json",
    "hr4k": PROJECT_ROOT / "data" / "HR-Bench-4K" / "hr_bench_4k.parquet",
    "hr8k": PROJECT_ROOT / "data" / "HR-Bench-8K" / "hr_bench_8k.parquet",
}
ANSWER_INSTRUCTION = (
    "\nReturn exactly one uppercase option letter: A, B, C, or D. "
    "Do not include the option text, an explanation, punctuation, or any other characters."
)


def messages(images: list[object], text: str) -> list[dict]:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def answer_letter(text: object) -> str:
    match = re.search(r"(?:^|\b)([A-D])(?:\b|$)", str(text or "").upper())
    return match.group(1) if match else ""


class Qwen25Adapter:
    name = "Qwen2.5-VL-7B"

    def __init__(self, model, processor, *, generate_use_cache: bool = True):
        self.model = model
        self.processor = processor
        self.generate_use_cache = bool(generate_use_cache)

    def extract_entities(self, stem: str):
        prompt = LOCATOR_ENTITY_PROMPT.format(input_text=stem)
        _, _, _, inputs, _ = get_inputs(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            self.processor,
            self.model,
        )
        output, _ = messages2out(
            self.model,
            self.processor,
            inputs,
            max_new_tokens=1024,
            use_cache=self.generate_use_cache,
        )
        raw = str(output[0] if output else "")
        return parse_entity_list(raw) or [stem], raw

    def localize_role(self, image_path: str, entity: str, config: dict):
        evidence = build_entity_evidence_maps(
            self.model,
            self.processor,
            image_path,
            entity,
            sigma=int(config["sigma"]),
            semantic_sigma=float(config["semantic_sigma"]),
            layers=tuple(int(value) for value in config["hidden_layers"]),
            residual_strength=float(config["lambda"]),
            token_selection="all",
        )
        if 0 not in evidence:
            raise RuntimeError(f"Qwen2.5 returned no evidence map for {entity!r}")
        payload = evidence[0]
        fused = select_hsar_variant(
            payload.get("attention"),
            payload.get("semantic"),
            float(config["lambda"]),
            str(config.get("hsar_variant", "full_hsar")),
        )
        if fused is None or not fused.size:
            raise RuntimeError(f"Qwen2.5 returned an empty fused map for {entity!r}")
        grid_boxes, raw_count = component_boxes(fused, float(config["alpha"]), top_n=100)
        with Image.open(image_path) as image:
            width, height = image.size
        map_height, map_width = fused.shape
        # Map-cell bounds become original-image pixels; runtime rounds them
        # once before either the full or pruned packet reaches the renderer.
        boxes = [
            [
                float(x0 / map_width * width),
                float(y0 / map_height * height),
                float(x1 / map_width * width),
                float(y1 / map_height * height),
            ]
            for x0, y0, x1, y1 in grid_boxes
        ]
        semantic_meta = payload.get("semantic_meta", {})
        return boxes, {
            "prompt": "Search the following entity in the image: " + entity,
            "entity_token_indices": [int(value) for value in payload.get("token_indices", [])],
            "entity_token_texts": [str(value) for value in payload.get("token_texts", [])],
            "map_shape": [int(value) for value in fused.shape],
            "attention_max": float(np.asarray(payload["attention"]).max()),
            "semantic_max": float(np.asarray(payload["semantic"]).max()) if payload.get("semantic") is not None else 0.0,
            "hsar_variant": str(config.get("hsar_variant", "full_hsar")),
            "fused_max": float(fused.max()),
            "candidate_region_count_before_top_n": int(raw_count),
            "candidate_box_count": len(boxes),
            "component_connectivity": 2,
            "component_top_n": 100,
            **semantic_meta,
        }, {
            "attention": payload.get("attention"),
            "semantic": payload.get("semantic"),
            "fused": fused,
            "residual": (
                np.asarray(payload["semantic"], dtype=np.float32)
                * (1.0 - np.asarray(payload["attention"], dtype=np.float32))
                if payload.get("semantic") is not None and payload.get("attention") is not None
                else None
            ),
        }

    def render_records(self, image_path: str, records: list[dict]):
        with Image.open(image_path) as image:
            width, height = image.size
        normalized_records = normalized_records_for_renderer(records, (width, height))
        normalized = [
            box for record in normalized_records for box in record.get("boxes", [])
        ]
        if not normalized:
            raise RuntimeError("Cannot render an empty PSP record set")
        rendered, _ = compact_and_center_with_relative_pos(0, 1, image_path, normalized, save_debug=False)
        if not rendered:
            raise RuntimeError("Qwen2.5 LPD renderer returned no crop")
        return rendered

    def score_symbols(self, images: list[object], prompt: str, symbols: list[str], config: dict):
        """Normalize next-token scores over the allowed observation symbols."""
        _, _, _, inputs, _ = get_inputs(messages(images, prompt), self.processor, self.model)
        with torch.inference_mode():
            output = self.model(**inputs, use_cache=False, logits_to_keep=1)
        logits = output.logits[0, -1].float()
        tokenizer = self.processor.tokenizer
        values = []
        for symbol in symbols:
            token_ids = set()
            # A symbol may have distinct bare and leading-space token IDs.
            for text in (symbol, " " + symbol):
                ids = tokenizer.encode(text, add_special_tokens=False)
                if len(ids) == 1:
                    token_ids.add(int(ids[0]))
            if not token_ids:
                raise RuntimeError(f"No single-token encoding for {symbol!r}")
            values.append(torch.logsumexp(logits[sorted(token_ids)], dim=0))
        probabilities = torch.softmax(torch.stack(values), dim=0).detach().cpu().tolist()
        del inputs, output, logits, values
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {symbol: float(probabilities[index]) for index, symbol in enumerate(symbols)}

    def answer_records(self, image_path: str, records: list[dict], item: dict, config: dict):
        crop = self.render_records(image_path, records)
        prompt = str(item["Text"])
        if "return exactly one uppercase option letter" not in prompt.lower():
            prompt += ANSWER_INSTRUCTION
        _, _, _, inputs, _ = get_inputs(messages([image_path] + crop, prompt), self.processor, self.model)
        output, _ = messages2out(
            self.model,
            self.processor,
            inputs,
            max_new_tokens=int(config["answer_max_new_tokens"]),
            use_cache=self.generate_use_cache,
        )
        raw = str(output[0] if output else "")
        return answer_letter(raw), raw

    def answer_lpd_only_records(self, image_path: str, records: list[dict], item: dict, config: dict):
        """Answer from the compact LPD alone, without the original full image.

        ``image_path`` is used only by the deterministic LPD renderer to crop
        the saved boxes.  The model message itself contains the resulting LPD
        image(s) and the question, never the source image.
        """
        crop = self.render_records(image_path, records)
        prompt = str(item["Text"])
        if "return exactly one uppercase option letter" not in prompt.lower():
            prompt += ANSWER_INSTRUCTION
        _, _, _, inputs, _ = get_inputs(messages(crop, prompt), self.processor, self.model)
        output, _ = messages2out(
            self.model,
            self.processor,
            inputs,
            max_new_tokens=int(config["answer_max_new_tokens"]),
            use_cache=self.generate_use_cache,
        )
        raw = str(output[0] if output else "")
        return answer_letter(raw), raw


def load_model(model_path: str, max_pixels: int):
    processor = AutoProcessor.from_pretrained(
        model_path,
        use_fast=True,
        min_pixels=256 * 28 * 28,
        max_pixels=int(max_pixels) * 28 * 28,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cuda:0",
    ).eval()
    return model, processor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, {
        "model_path": MODEL_DEFAULT,
        "workspace_root": WORKSPACE_DEFAULT,
        "attention_layer": 15,
        "hidden_layers": "7,15,23",
        "sigma": 3.0,
        "alpha": 0.7,
        "max_pixels": 16384,
        "answer_max_new_tokens": 1024,
    })
    parser.add_argument(
        "--disable-generation-kv-cache",
        action="store_true",
        help=(
            "Run greedy text generation without the KV cache. This is an "
            "OOM-recovery execution option and does not alter HSAR or PSP."
        ),
    )
    args = parser.parse_args()
    if args.dataset_path is None:
        args.dataset_path = DATASET_DEFAULTS[args.dataset]
    if not args.experimental:
        validate_frozen_hsar_preset(
            args, attention_layer=15, hidden_layers=(7, 15, 23)
        )
    config = {
        "method_version": "qwen25_rtp_v1_exact_shared_runtime",
        "runtime_version": RUNTIME_VERSION,
        "hsar_version": HSAR_VERSION,
        "psp_version": PSP_VERSION,
        "model": str(Path(args.model_path).resolve()),
        "model_name": Qwen25Adapter.name,
        "workspace_root": str(Path(args.workspace_root).resolve()),
        "attention_layer": int(args.attention_layer),
        "hidden_layers": [int(value) for value in str(args.hidden_layers).split(",") if value.strip()],
        "sigma": float(args.sigma),
        "alpha": float(args.alpha),
        "lambda": float(args.lambda_residual),
        "hsar_variant": str(args.hsar_variant),
        "max_pixels": int(args.max_pixels),
        "answer_max_new_tokens": int(args.answer_max_new_tokens),
        "entity_source": "locator_question_stem_without_choices",
        "entity_token_selection": "all_content_tokens_shared_qwen_stopwords",
        "semantic_sigma": 0.0,
        "semantic_scale_matching": "none_raw_normalized_semantic_before_residual_fusion",
        "evidence_fusion": "Norm(A + lambda * S * (1 - A))",
        "bbox_rule": "mass_ranked_8_connected_components_top_100_at_alpha",
        "bbox_renderer_coordinate_quantization": "python_round_before_original_lpd",
        "rounding_rule": "float(round(float(image_coordinate_bound)))",
        "observation_family": "option_null_if_unary_else_presence",
        "selector": PSP_VERSION,
    }
    model, processor = load_model(args.model_path, args.max_pixels)
    args.dataset_path = Path(args.dataset_path)
    run_evaluation(
        Qwen25Adapter(
            model,
            processor,
            generate_use_cache=not bool(args.disable_generation_kv_cache),
        ),
        args,
        config,
    )


if __name__ == "__main__":
    main()
