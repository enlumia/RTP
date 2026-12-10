# Attention-Only Threshold Analysis

`run.py` materializes the frozen attention-only candidate and PSP packets for
one of the three V* backbones. `replay_lpd_only.py` then decodes those fixed
packets from compact LPD evidence alone, excluding the original image. This
two-step protocol reproduces the threshold analyses in the paper and
supplement without allowing decoder inputs to change during a replay.

Use one of the three frozen configurations:

- `attention_alpha_sweep_vstar_qwen25.json`
- `attention_alpha_sweep_vstar_qwen3.json`
- `attention_alpha_sweep_vstar_internvl3.json`

For example, run and replay Qwen3 as follows from the artifact root:

```bash
python experiments/alpha_sweep/run.py \
  --config experiments/configs/attention_alpha_sweep_vstar_qwen3.json \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --dataset-path /path/to/vstar.json \
  --workspace-root /path/to/vstar-workspace \
  --output-root outputs/qwen3_attention_alpha

python experiments/alpha_sweep/replay_lpd_only.py \
  --source-root outputs/qwen3_attention_alpha \
  --backbone qwen3 --model-path /path/to/Qwen3-VL-8B-Instruct \
  --output-dir outputs/qwen3_attention_alpha_lpd
```

`summary.json` in the replay directory contains answer accuracy and mean crop
count by threshold for both the HSAR candidate packet and the PSP packet.
For the Qwen2.5 3B/7B frozen-LPD capacity control, first materialize source
packets with the 7B checkpoint and then replay the same source root twice with
`--backbone qwen25`, once for each checkpoint. The source run's crop records,
question, renderer configuration, and threshold are held fixed; only the
answer checkpoint changes.
