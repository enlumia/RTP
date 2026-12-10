# PSP Selector Ablation

`replay.py` uses a completed RTP `results.jsonl` as fixed HSAR evidence.
Its configuration is `../configs/psp_internal_ablation.json`; pass the matching
backbone checkpoint to re-decode packets selected by alternate rules.

`summarize.py` is the evaluation entrypoint. It reports accuracy and average
role-tagged crops; adding V* target annotations also reports retained-packet
Cov@50. The master command is:

```bash
python experiments/psp_ablation/summarize.py \
  --results outputs/psp_ablation_qwen25_vstar/results.jsonl \
  --output outputs/psp_ablation_qwen25_vstar/summary.json
```

Run from the repository root. For Cov@50, generate V* annotations with the
[localization builder](../README.md#localization-analysis) and add
`--annotations outputs/vstar_annotations.json`. Omit this argument for
accuracy/crop-count summaries and for HR-Bench.

## Conditioned Joint-Sufficiency Analysis

`conditioned_joint_sufficiency.py` is the dedicated mechanism-analysis
entrypoint for InternVL3 on HR-Bench-4K. It consumes the paired
`independent_roles` and `full_psp` rows emitted by one invocation of
`replay.py`; it does not rerun candidate generation, crop observation, or
answer decoding. For each Independent-roles packet, it reads the canonical
Full-PSP joint coverage computed from the saved odds, partitions samples by
the strict condition `G(A) > 0.5`, and reports the two table strata,
role-tagged packet identity, paired wins/losses, and conditional accuracies.

```bash
python experiments/psp_ablation/replay.py \
  --source-run outputs/internvl3_hr4k \
  --backbone internvl3 --model-path /path/to/InternVL3-8B \
  --output-dir outputs/psp_ablation_internvl3_hr4k
python experiments/psp_ablation/conditioned_joint_sufficiency.py \
  --results outputs/psp_ablation_internvl3_hr4k/results.jsonl \
  --config experiments/configs/psp_conditioned_joint_sufficiency_hr4k_internvl3.json \
  --output outputs/psp_ablation_internvl3_hr4k/conditioned_joint_sufficiency.json
```

The analysis computes the strata and statistics from the supplied run.
The configuration specifies the selector aliases and posterior threshold.
