# Cross-Stage Ablation

`summarize.py` compares the unpruned HSAR packet with the PSP-selected packet
recorded in the same RTP run. Both use the same candidate generation,
renderer and answer model.

Run from the repository root using the [stage-ablation command](../README.md#main-results-and-cross-stage-ablation).
The output reports accuracy, crop counts and pruning ratios; it does not run
model inference.

