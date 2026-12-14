# Data and Checkpoints

Model checkpoints and benchmark images are external inputs.
The included V* index and transfer manifests specify benchmark inputs.

Provide the paths explicitly to every run command:

- `--model-path`: a local checkpoint for Qwen2.5-VL-7B-Instruct,
  Qwen3-VL-8B-Instruct, or InternVL3-8B;
- `--dataset-path`: the V* JSON file or HR-Bench-4K/HR-Bench-8K parquet file;
- `--workspace-root`: for V*, the directory that contains the `VStar-Bench/`
  image tree referenced by the JSON records.

Use `--dataset-path data/vstar.json` with the downloaded `VStar-Bench` image tree. This index preserves the question IDs, option wording and option order used in the experiments.

For V*, `--workspace-root` is the parent of `VStar-Bench`, for example:

```text
/path/to/benchmarks/                 <-- --workspace-root
  VStar-Bench/
    ...                            original image and sidecar tree
```

Keep the downloaded directory structure. The runner resolves the path after
the `VStar-Bench/` prefix in each index record under this tree. For HR-Bench,
pass the original parquet file directly; its embedded images are extracted to
the run's `image_cache/` directory.

The V* adapter expects records with `id`, `question`, `labels` (or `answer`),
`image_path`, and optional `category`. The HR-Bench adapter expects the
columns `index`, `answer`, `question`, `A`, `B`, `C`, `D`, `category`,
`cycle_category`, and base64 `image`.

The locator receives the question stem. Unary PSP scoring uses the question
and its answer options; multi-role scoring uses the target role. Ground-truth
answers and annotation boxes are evaluation inputs.

## Analysis Inputs

The repository includes the exact V* question/option index at `data/vstar.json`; benchmark images and localization sidecars remain external. The
analysis entrypoints expect the following external inputs:

- V* localization and fixed-evidence interference scripts read the official
  per-image sidecar JSON boxes next to the V* images. They are used only by
  evaluation or by the fixed-evidence intervention setup, never by HSAR or PSP
  selection.
- The validation-set lambda-selection scripts use the public RefCOCO+
  validation parquet files from the repository and commit recorded in
  `experiments/configs/validation_lambda_refcocoplus.json`. The manifest builder
  looks up the [300 published image and question IDs](../experiments/configs/refcocoplus_validation_ids.csv)
  and extracts the corresponding images and annotations locally.
- PSP ablation replay takes an RTP `results.jsonl` produced by the artifact;
  candidate boxes and isolated-crop observations are loaded from that run rather
  than recomputed or altered by the selector comparison.


## Download sources

- [V* Bench](https://github.com/penghao-wu/vstar): benchmark images and per-image question/box JSON. The current V* runner uses a list-format index JSON with `id`, `question`, `labels`, `image_path`, `category`.
- [HR-Bench](https://huggingface.co/datasets/DreamMr/HR-Bench): original 4K and 8K parquet files. Each reported split has 800 evaluation records (200 stems × 4 option arrangements).
- [ZoomBench](https://huggingface.co/datasets/inclusionAI/ZoomBench/tree/b788097e57d30510c6877824833234a73bf80d25): use `data/test.parquet` at this revision. The frozen native A–D subset contains 606 of 845 questions.
- [TreeBench](https://huggingface.co/datasets/HaochenWang/TreeBench/tree/a4eb437ab71d14f6ab1a4cf05213d0f72f831b71): use `TreeBench.tsv`. The frozen compatible subset contains 322 of 405 questions.
- [RefCOCO+](https://huggingface.co/datasets/lmms-lab/RefCOCOplus/tree/a283082593c437efc2bb9876d43bc3075cd914fe): validation source used by the 300-image manifest builder.
- Models: [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), [InternVL3-8B](https://huggingface.co/OpenGVLab/InternVL3-8B).

Use the original data/model licenses when obtaining external assets. Transfer preparation rejects mismatched images or option strings. Input identity manifests record the exact included IDs and hashes without redistributing the datasets.

For a selector replay on a main dataset, use
`scripts/export_manifest.py` to export the same input schema as the transfer
builder. See [the replay commands](../experiments/README.md#selection-and-scoring-controls).
This input manifest contains question text, image paths and benchmark labels;
candidate boxes and crop scores come from your RTP run.
