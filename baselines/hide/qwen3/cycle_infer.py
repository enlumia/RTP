import argparse
import os
from pathlib import Path
from transformers import AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
import numpy as np
from tqdm import tqdm
import json
import torch.multiprocessing as mp
import multiprocessing
from joblib import Parallel, delayed
import time
import random
from PIL import Image
import io
import numpy as np
import base64
import gc
import base64
import multiprocessing
from multiprocessing import Pool
from accelerate import infer_auto_device_map, dispatch_model
import shutil
from inference import cycle_epoch_infer
from utiles import *
import traceback
import subprocess

Image.MAX_IMAGE_PIXELS = 28000000000

def log_error(e):
    print(f"❌ 异常发生: {e}")
    print(f"Traceback:\n{traceback.format_exc()}")

def get_available_gpus(max_memory_mb=1000, max_gpus=None):
    """
    获取显存占用低于 max_memory_mb 的 GPU 设备 ID 列表，并按占用从小到大排序返回

    Args:
        max_memory_mb: 最大允许显存占用（MB），低于此值才认为是“可用”
        max_gpus: 最多返回几个 GPU，None 表示返回所有符合条件的

    Returns:
        按显存占用升序排列的可用 GPU ID 列表，例如 [2, 0, 3]
    """
    try:
        # 使用 nvidia-smi 获取每张 GPU 的显存使用情况
        result = subprocess.run([
            'nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'
        ], capture_output=True, text=True, check=True)
        
        # 解析显存使用量（MB）
        used_memory = [int(x.strip()) for x in result.stdout.strip().split('\n')]
        
        # 创建 (gpu_id, memory_used) 的列表并按显存使用量升序排序
        gpu_memory_pairs = [(i, mem) for i, mem in enumerate(used_memory)]
        gpu_memory_pairs.sort(key=lambda x: x[1])  # 按显存使用量从小到大排序
        
        # 筛选低于阈值的 GPU，并保留排序顺序
        available_gpus = [gpu_id for gpu_id, mem in gpu_memory_pairs if mem < max_memory_mb]
        
        # 限制返回数量
        if max_gpus is not None:
            available_gpus = available_gpus[:max_gpus]
        
        return available_gpus

    except Exception as e:
        print(f"Error detecting GPU memory: {e}")
        return []

def main(dataset, datasetdir, savedir, max_pixels, Parallels, sig, thre, para_nums=6,
         workspace_root=".", model_path="./Qwen3-VL-8B-Instruct", ids=None,
         strict_final_output=False, final_answer_max_new_tokens=1024, skip_base_model=False):
    run_started = time.perf_counter()
    if not Parallels: para_nums = 1
    image_cache_dir = Path(savedir).parent / "hrbench_image_cache" / dataset
    dataset_items = load_benchmark_dataset(
        dataset, datasetdir, workspace_root, image_cache_dir
    )
    if dataset == "vstar":
        random.shuffle(dataset_items)
    if ids is not None:
        selected_ids = {str(value) for value in ids}
        dataset_items = [item for item in dataset_items if str(item["id"]) in selected_ids]
        if not dataset_items:
            raise ValueError(f"None of --ids {sorted(selected_ids)} occur in {dataset}")
    available_gpus = get_available_gpus(max_memory_mb=1000, max_gpus=para_nums)
    if len(available_gpus) == 0:
        raise RuntimeError("No idle GPU found (memory used must be below 1000 MB)")
    print(f"✅ 找到 {len(available_gpus)} 个可用 GPU（占用显存 < 1000MB）: {available_gpus}")
    # 分割数据集到不同 GPU 上
    # 将 dataset 划分为 num_gpus 份，每份尽量均衡
    splits = np.array_split(dataset_items, len(available_gpus))
    print("文件加载完成")
    worker_summaries = []
    if not Parallels:
        for rank, gpu_id in tqdm(enumerate(available_gpus)):
            dataset_part = splits[rank]
            worker_summaries.append(
                cycle_epoch_infer(
                    gpu_id, rank, dataset_part, savedir, max_pixels, sig, thre, model_path,
                    strict_final_output, final_answer_max_new_tokens, skip_base_model,
                )
            )
    else:
        pool = Pool(processes=len(available_gpus))
        results = []
        for rank, gpu_id in tqdm(enumerate(available_gpus)):
            dataset_part = splits[rank]
            res = pool.apply_async(
                cycle_epoch_infer,
                args=(
                    gpu_id, rank, dataset_part, savedir, max_pixels, sig, thre, model_path,
                    strict_final_output, final_answer_max_new_tokens, skip_base_model,
                ),
                error_callback=log_error
            )
            results.append(res)
        pool.close()
        # 等待并获取结果（可选：获取返回值）
        for res in tqdm(results, desc="等待所有进程完成"):
            worker_summaries.append(res.get())
        pool.join()
    per_question = [
        item for worker in worker_summaries for item in worker["per_question"]
    ]
    summary = {
        "dataset": dataset,
        "sample_count": len(per_question),
        "total_elapsed_seconds": time.perf_counter() - run_started,
        "mean_algorithm_seconds": (
            sum(item["algorithm_seconds"] for item in per_question) / len(per_question)
            if per_question else 0.0
        ),
        "max_peak_memory_allocated_mib": max(
            (item["peak_memory_allocated_mib"] for item in per_question), default=0.0
        ),
        "max_peak_memory_reserved_mib": max(
            (item["peak_memory_reserved_mib"] for item in per_question), default=0.0
        ),
        "workers": worker_summaries,
    }
    summary_path = Path(savedir).parent / f"{Path(savedir).stem}_run_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"运行汇总已保存至 {summary_path}")
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run HiDe with VStar or HR-Bench annotations.")
    parser.add_argument("--dataset", choices=("vstar", "hr4k", "hr8k"), default="vstar")
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    parser.add_argument("--model-path", type=Path, default=Path("./Qwen3-VL-8B-Instruct"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-pixels", type=int, default=16384)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--sigma", type=float, nargs="+", default=[3])
    parser.add_argument("--threshold", type=float, nargs="+", default=[0.7])
    parser.add_argument("--seed", type=int, default=2077)
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--strict-final-output", action="store_true",
                        help="Require one tagged option letter for final answers; does not alter HiDe attention/crop.")
    parser.add_argument("--final-answer-max-new-tokens", type=int, default=1024)
    parser.add_argument("--skip-base-model", action="store_true",
                        help="Do not generate the unrelated ori baseline answer.")
    args = parser.parse_args()

    mp.set_start_method('spawn', force=True)
    random.seed(args.seed)
    dataset_path = args.dataset_path or DATASET_DEFAULTS[args.dataset]
    output = args.output or Path(f"{args.dataset}_results.json")
    main(
        args.dataset,
        dataset_path,
        output,
        args.max_pixels,
        args.parallel,
        args.sigma,
        args.threshold,
        args.num_gpus,
        args.workspace_root,
        args.model_path,
        args.ids,
        args.strict_final_output,
        args.final_answer_max_new_tokens,
        args.skip_base_model,
    )
