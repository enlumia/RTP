# RefCOCO+ Validation-Set Selection

This experiment selects the HSAR residual-fusion coefficient on the public
RefCOCO+ validation split. The data source, seed and parameter grid are listed
in [the configuration](../configs/validation_lambda_refcocoplus.json).

## Sample selection

1. Group validation records by source image, retaining records with a nonempty
   referring expression. Choose one record per image using the seed-controlled
   hash order of image and question IDs, and use its first official expression.
2. Compute the target bounding-box area divided by image area. Sort images by
   this ratio and split them into three equal-sized groups: small, medium and
   large. These are area-ratio terciles.
3. Select 100 images from each group using a seed-controlled hash order,
   producing 300 distinct validation images. Change `--seed` to select another
   sample using the same procedure.

Sampling starts from the public validation split. The script does not read an
exclusion list or require any author-provided sample IDs.

## Usage

Download the two `val-*.parquet` files from the data revision linked in
[data/README.md](../../data/README.md), then prepare the sample:

```bash
python experiments/validation_lambda/prepare_manifest.py \
  --source-dir /path/to/refcocoplus-val-parquet \
  --output-dir outputs/refcocoplus_dev300 --seed 123
```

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
