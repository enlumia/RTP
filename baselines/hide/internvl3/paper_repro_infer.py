"""Run the paper-configured, environment-compatible InternVL3 HiDe path."""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from paper_repro_core import (
    ANSWER_SUFFIX,
    ENTITY_PROMPT,
    attention_payload,
    attention_to_boxes,
    compact_evidence_crop,
    final_pixel_values,
    native_chat,
    save_artifacts,
)
from utiles_internvl import load_benchmark_dataset, load_image, materialize_dataset_image


PAPER = {"layer": 17, "sigma": 2.0, "threshold": 0.6, "max_blocks": 36}


def _worker(rank, gpu_id, samples, output_dir, model_path):
    device = f"cuda:{gpu_id}"
    started = time.perf_counter()
    load_started = time.perf_counter()
    model = AutoModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        use_flash_attn=True, trust_remote_code=True, device_map=device,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
    model_load_seconds = time.perf_counter() - load_started
    artifact_root = Path(output_dir) / "results_intermediates"
    rows, per_question = [], []

    for sample in tqdm(samples, desc=f"HiDe paper worker {rank}"):
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        question_started = time.perf_counter()
        materialize_dataset_image(sample)
        image = Image.open(sample["image"]).convert("RGBA")
        analysis_pixels, block_indices = load_image(image, max_num=PAPER["max_blocks"])
        analysis_visual_blocks = len(analysis_pixels)
        analysis_pixels = analysis_pixels.to(torch.bfloat16).to(device)

        entity_started = time.perf_counter()
        entity_question = ENTITY_PROMPT + str(sample["Text"]).split("\n")[0] + "\nAnswer: "
        entity = native_chat(model, tokenizer, None, entity_question)
        entity_seconds = time.perf_counter() - entity_started

        attention_started = time.perf_counter()
        attention_question, attention, img_start, img_end = attention_payload(
            model, tokenizer, analysis_pixels, entity, PAPER["layer"]
        )
        maps, boxes = attention_to_boxes(
            model, tokenizer, analysis_pixels, [block_indices], image,
            attention_question, attention, img_start, img_end,
            PAPER["sigma"], PAPER["threshold"],
        )
        torch.cuda.synchronize(device)
        attention_seconds = time.perf_counter() - attention_started

        crop_started = time.perf_counter()
        crop, saved_boxes = compact_evidence_crop(image, boxes)
        artifacts = save_artifacts(
            artifact_root, sample["id"], PAPER["sigma"], PAPER["threshold"],
            maps, saved_boxes, entity,
        )
        final_pixels, final_layout = final_pixel_values(image, crop, PAPER["max_blocks"])
        final_visual_blocks = len(final_pixels)
        final_pixels = final_pixels.to(torch.bfloat16).to(device)
        crop_seconds = time.perf_counter() - crop_started

        answer_started = time.perf_counter()
        final_question = "<image>\n" + str(sample["Text"]) + ANSWER_SUFFIX
        answer = native_chat(model, tokenizer, final_pixels, final_question)
        torch.cuda.synchronize(device)
        answer_seconds = time.perf_counter() - answer_started
        runtime = {
            "algorithm_seconds": time.perf_counter() - question_started,
            "entity_seconds": entity_seconds,
            "attention_seconds": attention_seconds,
            "crop_seconds": crop_seconds,
            "answer_seconds": answer_seconds,
            "base_model_skipped": True,
            "analysis_visual_blocks": analysis_visual_blocks,
            "final_visual_blocks": final_visual_blocks,
            **final_layout,
            "peak_memory_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
            "peak_memory_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
        }
        row = dict(sample)
        row.pop("image", None)
        method = "HiDe_s2.0_t0.6"
        row["answer"] = {method: answer}
        row["entity"] = entity
        row["bounding_box"] = {method: {"0": saved_boxes}}
        row["intermediate_artifacts"] = {method: artifacts}
        row["runtime"] = runtime
        row["paper_config"] = PAPER
        rows.append(row)
        per_question.append({"id": str(sample["id"]), **runtime})

    part = Path(output_dir) / f"part_{rank}.json"
    part.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "rank": rank, "gpu_id": gpu_id, "sample_count": len(rows),
        "model_load_seconds": model_load_seconds,
        "worker_total_seconds": time.perf_counter() - started,
        "per_question": per_question,
    }


def _parse_gpu_ids(value):
    return [int(item) for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("vstar", "hr4k", "hr8k"), default="vstar")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    parser.add_argument("--model-path", type=Path, default=Path("./InternVL3-8B"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--ids", nargs="*", default=None)
    args = parser.parse_args()
    gpu_ids = _parse_gpu_ids(args.gpus)
    if not gpu_ids:
        raise ValueError("Provide at least one GPU ID with --gpus")
    if max(gpu_ids) >= torch.cuda.device_count():
        raise RuntimeError(f"Requested GPUs {gpu_ids}, visible devices: {torch.cuda.device_count()}")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    samples = load_benchmark_dataset(
        args.dataset, args.dataset_path, args.workspace_root, output.parent / "image_cache"
    )
    if args.ids:
        requested = {str(item) for item in args.ids}
        samples = [sample for sample in samples if str(sample["id"]) in requested]
    samples.sort(key=lambda sample: int(sample["id"]))
    if not samples:
        raise ValueError(f"No {args.dataset} samples selected.")
    workers = min(len(gpu_ids), len(samples))
    jobs = [
        (rank, gpu_ids[rank], list(split), output.parent, str(args.model_path))
        for rank, split in enumerate(np.array_split(samples, workers))
    ]
    started = time.perf_counter()
    context = mp.get_context("spawn")
    with context.Pool(workers) as pool:
        summaries = pool.starmap(_worker, jobs)
    rows = []
    for rank in range(workers):
        part = output.parent / f"part_{rank}.json"
        rows.extend(json.loads(part.read_text(encoding="utf-8")))
        part.unlink()
    rows.sort(key=lambda row: int(row["id"]))
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
    all_runtimes = [item for summary in summaries for item in summary["per_question"]]
    summary = {
        "sample_count": len(rows), "base_model_skipped": True,
        "paper_config": PAPER, "total_elapsed_seconds": time.perf_counter() - started,
        "mean_algorithm_seconds": float(np.mean([x["algorithm_seconds"] for x in all_runtimes])),
        "max_peak_memory_allocated_mib": max(x["peak_memory_allocated_mib"] for x in all_runtimes),
        "max_peak_memory_reserved_mib": max(x["peak_memory_reserved_mib"] for x in all_runtimes),
        "workers": summaries,
    }
    summary_path = output.with_name(output.stem + "_run_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {output}")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
