# Lambda Sensitivity

`run.py` runs the post-selection RTP sensitivity grid for Qwen2.5 or InternVL3.
Its two frozen configurations are in `../configs/` and cells are aggregated by
`../common/summarize_grid.py`.

Run the [sweep commands](../README.md#lambda-sensitivity) from the repository
root. Each coefficient is evaluated with its own candidates and final answers.
For selecting a coefficient on external validation data, use the separate
[RefCOCO+ procedure](../validation_lambda/README.md).

