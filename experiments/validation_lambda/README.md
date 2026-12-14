# RefCOCO+ Validation-Set Selection

Tables A14 and A15 use 300 distinct images from RefCOCO+ validation. The
[ID list](../configs/refcocoplus_validation_ids.csv) pairs each image with
the question that supplies its first referring expression and target box.
The three target-area strata contain 100 images each.

## Paper split

Download both `val-*.parquet` files from the [pinned dataset revision](../../data/README.md#download-sources).
Run from the repository root:

```bash
python experiments/validation_lambda/prepare_manifest.py \
  --source-dir /path/to/refcocoplus-val-parquet \
  --output-dir outputs/refcocoplus_dev300
```

Preparation verifies the IDs, strata, expressions, boxes and image bytes
against the [paper sample checksum](../configs/validation_lambda_refcocoplus.json).
The output directory contains `manifest.json`, `protocol.json` and `images/`.

Run stage-one localization on the resulting manifest:

```bash
python experiments/validation_lambda/run.py --backbone qwen25 \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --manifest outputs/refcocoplus_dev300/manifest.json \
  --image-root outputs/refcocoplus_dev300 --output-dir outputs/refcoco_qwen25
```

Run the same command for `qwen3` and `internvl3` with their checkpoints and
separate output directories. Aggregate the three sweeps with:

```bash
python experiments/validation_lambda/summarize.py \
  --runs outputs/refcoco_qwen25 outputs/refcoco_qwen3 outputs/refcoco_internvl3 \
  --output outputs/refcocoplus_lambda_summary.json
```

This sweep evaluates localization only. It does not run PSP or final-answer
decoding. The aggregation selects the coefficient using the harmonic mean of
localization accuracy, target coverage and one minus the candidate-area ratio,
with ties resolved by smaller area and then smaller coefficient.

## Resampling

To draw a different stratified sample from the public validation split,
choose a seed and a separate directory:

```bash
python experiments/validation_lambda/prepare_manifest.py \
  --source-dir /path/to/refcocoplus-val-parquet \
  --output-dir outputs/refcoco_sample_42 --resample --seed 42
```

The sampler chooses one record per image by seeded hash order, ranks the
images by target area relative to image area, and draws 100 images from
each third. Use the resulting manifest and image directory for all three
models. Results may differ from Tables A14 and A15.

`--resample` uses seed 123 when no seed is given. For compatibility,
supplying `--seed` alone also requests resampling. Omit both flags to
reproduce the paper split.

## Resuming and aggregating

Repeat the same localization command with `--resume` to continue a run.
The runner checks the checkpoint, manifest, selected images, preset and
lambda grid before loading the model. Use a fresh output directory for
changed inputs or older runs without these checks.

The summary requires one complete run per backbone, with 300 distinct
images, matching question IDs, target annotations and the same lambda
values across all three runs. Keep each run's `config.json` alongside
`results.jsonl`.
