# HSAR Internal Ablation

Run `run.py` with the Qwen2.5 V* paths, then aggregate the output grid
with `../common/summarize_grid.py`. The frozen settings are in
`../configs/hsar_internal_ablation_vstar_qwen25.json`.

The four cells compare attention-only, hidden-state-only, direct addition
and residual fusion. Each cell reruns localization, crop observation, PSP and
answer decoding. Commands are in the [experiment guide](../README.md#hsar-internal-ablation)
and run from the repository root.

