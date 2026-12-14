# [AAAI 2027] RTP: Recall Then Prune

Official implementation of **RTP: Recall Then Prune for the Recall–Interference Paradox in High-Resolution MLLMs**.

**Accepted to AAAI 2027.**

Enzhao Li, Xing Wang, Yan Kou, and Zongben Xu

RTP builds role-conditioned candidate crops with Hidden-State-Assisted Recall (HSAR), then selects a compact evidence packet with Posterior-Sufficient Pruning (PSP). The backbone stays frozen. Supported models are Qwen2.5-VL-7B, Qwen3-VL-8B and InternVL3-8B.

[Extended paper and supplementary data](https://github.com/enlumia/RTP-Extended)

To reproduce the full set of experiments, use the [main branch](https://github.com/enlumia/RTP/tree/main) and the [experiment instructions](experiments/README.md).

## Structure

```text
rtp/
  hsar/                 candidate construction and evidence fusion
  psp/                  finite-witness posterior and exact selection
  adapters/             model-specific attention/hidden-state access
  runtime/              data iteration, observations, rendering and output
scripts/                RTP, Base, HiDe, evaluation and input preparation
configs/                frozen presets and transfer input manifests
prompts/                locator, search and crop-observation prompts
baselines/              local HiDe and HiDe+PSP inference
experiments/            ablations, transfer, interference and evaluation
data/                  data preparation instructions and V* question index
tests/                 numerical and protocol tests
```

## Environment and data

Clone the repository first:

```bash
git clone https://github.com/enlumia/RTP.git
cd RTP
```

Run the commands below from the repository root. First install the inference
environment in [ENVIRONMENT.md](ENVIRONMENT.md), then download the checkpoints
and benchmark data listed in [data/README.md](data/README.md). Model inference
requires a CUDA GPU; the numerical tests and analysis of saved outputs run on CPU.

`data/vstar.json` preserves the question IDs, question/option strings and option order used in the experiments. Download the `VStar-Bench/` image tree separately. HR-Bench uses the original parquet files. Transfer preparation uses the frozen ZoomBench and TreeBench input manifests in `configs/`.

For model-free numerical tests:

```bash
pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
```

## Run RTP

Start with two V* questions to check the checkpoint, image paths and model
adapter. Replace each `/path/to/...` with your own path:

```bash
python scripts/run_rtp.py \
  --preset qwen25_vstar \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --dataset-path data/vstar.json \
  --workspace-root /path/to/workspace-containing-VStar-Bench \
  --ids 0,1 --output-dir outputs/smoke_qwen25_vstar
```

Then run the full split in a separate directory:

```bash
python scripts/run_rtp.py \
  --preset qwen25_vstar \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --dataset-path data/vstar.json \
  --workspace-root /path/to/workspace-containing-VStar-Bench \
  --output-dir outputs/qwen25_vstar
```

The nine presets cover three models on V*, HR-Bench-4K and HR-Bench-8K.
`--resume` continues a run with the same checkpoint, dataset and configuration.
Use a different output directory for a different model or experiment.
RTP and Base compare the saved input paths and settings before resuming;
keep the checkpoint and data at those paths unchanged.

| Checkpoint | V* preset | HR-Bench-4K preset | HR-Bench-8K preset |
|---|---|---|---|
| Qwen2.5-VL-7B-Instruct | `qwen25_vstar` | `qwen25_hr4k` | `qwen25_hr8k` |
| Qwen3-VL-8B-Instruct | `qwen3_vstar` | `qwen3_hr4k` | `qwen3_hr8k` |
| InternVL3-8B | `internvl3_vstar` | `internvl3_hr4k` | `internvl3_hr8k` |

For HR-Bench, set `--dataset-path` to the corresponding parquet file; the
runner extracts its embedded images locally. `--workspace-root` is needed
for the V* image tree. Model and dataset names are fixed by the RTP preset.

Run the direct whole-image baseline with:

```bash
python scripts/run_base.py --backbone qwen25 --dataset vstar \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --dataset-path data/vstar.json \
  --workspace-root /path/to/workspace-containing-VStar-Bench \
  --output-dir outputs/base_qwen25_vstar
```

## Main evaluation coverage

All three methods have entrypoints for the three backbones and the three
main datasets:

| Method | Entry point | Backbones | Datasets |
|---|---|---|---|
| RTP | `scripts/run_rtp.py` | `qwen25`, `qwen3`, `internvl3` | `vstar`, `hr4k`, `hr8k` via nine presets |
| Base | `scripts/run_base.py` | `qwen25`, `qwen3`, `internvl3` | `vstar`, `hr4k`, `hr8k` |
| HiDe | `scripts/run_hide.py` | `qwen25`, `qwen3`, `internvl3` | `vstar`, `hr4k`, `hr8k` |

For HiDe, for example:

```bash
python scripts/run_hide.py --backbone internvl3 --dataset hr4k \
  --model-path /path/to/InternVL3-8B \
  --dataset-path /path/to/hr_bench_4k.parquet \
  --output outputs/hide_internvl3_hr4k/predictions.json --gpus 0
python scripts/evaluate_hide.py \
  --input outputs/hide_internvl3_hr4k/predictions.json \
  --output outputs/hide_internvl3_hr4k/summary.json
```

Replace the backbone and dataset arguments to run the other cells. For V*,
use `--dataset-path data/vstar.json` and provide `--workspace-root`. Qwen
HiDe uses its existing idle-GPU selector; `--num-gpus 1` is the default and
`--parallel` enables its existing multi-process runner. InternVL3 uses the
visible GPU IDs in `--gpus`.

For small runs, RTP and Base use `--ids 0,1`; HiDe and the V* HiDe+PSP runner
use `--ids 0 1`. Omit `--ids` for the full split. The HiDe+PSP command is in
[baselines/README.md](baselines/README.md#hidepsp-on-v).

## Run outputs

An RTP output directory contains:

| File or directory | Contents |
|---|---|
| `config.json` | Checkpoint path and model/method settings |
| `results.jsonl` | One record per completed question: candidates, observations, selected indices and HSAR/PSP answers |
| `summary.json` | Completed-question counts, accuracy counts, crop counts and execution telemetry |
| `localization.jsonl`, `observations.jsonl` | Reusable localization and isolated-crop observations |
| `evidence_cache/`, `crop_cache/` | Saved maps and rendered crop images used by analysis/replay |
| `checkpoint.json`, `execution_sessions.jsonl` | Progress and execution-session records |

Check `completed_samples` and `deferred_oom_count` in `summary.json` before
reporting a full-split result. V* has 191 questions; each HR split has 800
evaluation records. If a run deferred CUDA out-of-memory samples, use the
same command with `--resume --retry-oom` after making enough memory available.
Keep the run directory and source data available when replaying crops.

## Evaluate your predictions

```bash
python experiments/statistics/summarize.py \
  --input outputs/base_qwen25_vstar/results.jsonl --answer-key prediction \
  --output outputs/base_qwen25_vstar/accuracy.json

python experiments/stage_ablation/summarize.py \
  --run outputs/qwen25_vstar --output outputs/qwen25_vstar/stage_summary.json

python experiments/statistics/summarize.py \
  --input outputs/qwen25_vstar/results.jsonl \
  --answer-key psp_answer --baseline-key hsar_answer --group-key image \
  --output outputs/qwen25_vstar/paired_statistics.json
```

`prediction` is the Base answer field; `hsar_answer` and `psp_answer` are the
unpruned and pruned RTP answer fields. HiDe uses its native JSON format and
the separate `scripts/evaluate_hide.py` command shown above.

The paired comparison requires an explicit field identifying the source
image, so repeated questions from one image are analyzed together. The
evaluator also accepts dotted fields such as `arms.full.answer` in transfer
outputs. Experiment-specific commands are in the [experiment guide](experiments/README.md).

## Random seeds

The RefCOCO+ validation run uses the [300 image and question IDs from the paper](experiments/configs/refcocoplus_validation_ids.csv) by default.
For a new stratified sample, use [`--resample`](experiments/validation_lambda/README.md#resampling)
with an optional seed. The selected coefficient can vary across samples.

| Run | Seed setting |
|---|---|
| Main RTP and Base | Greedy decoding (`do_sample=False`); no explicit seed set by these runners |
| Qwen HiDe | Python random seed `2077` in the native runner |
| InternVL3 HiDe | Greedy decoding; no explicit seed set by the native runner |
| V* HiDe+PSP | Python and PyTorch seed `2077` |
| Fixed-preset transfer | PyTorch and NumPy seed `39328` |
| Interference | `20260707`, `20260717`, `20260727` |
| Score permutation | `39328`, `20261030`, `20261031` |
| Paired bootstrap | `39328` |

Identical seeds alone do not guarantee identical numerical results across
different checkpoints, datasets or execution environments.

## Further experiments

[experiments/README.md](experiments/README.md) provides commands for stage and internal ablations, localization, fixed-evidence interference, validation-set parameter selection, threshold/capacity controls, transfer, selector comparisons and sensitivity analysis. [baselines/README.md](baselines/README.md) describes the local HiDe implementations.

The selector-replay manifest for a main dataset can be created with
`scripts/export_manifest.py`; the commands are in the experiment guide.

This distribution contains code, configurations, prompts and input metadata. Inference and analysis generate their outputs locally; completed experimental results and paper figures are not bundled.

## License and citation

RTP-authored code retains the MIT license. Copied model and baseline components retain their respective licenses in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). See `CITATION.cff` for authors and title.

```bibtex
@inproceedings{li2027rtp,
  title     = {RTP: Recall Then Prune for the Recall--Interference Paradox in High-Resolution MLLMs},
  author    = {Li, Enzhao and Wang, Xing and Kou, Yan and Xu, Zongben},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
