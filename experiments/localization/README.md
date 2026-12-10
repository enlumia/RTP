# Localization Evaluation

Build V* sidecar annotations with `build_vstar_annotations.py`, then call
`evaluate.py` on a formal RTP `results.jsonl`. Metric definitions are frozen in
`../configs/localization_metrics.json`.

The builder requires the original V* sidecar JSON files beside the images.
Build this annotation file once, then reuse it for `--stage hsar` and
`--stage psp`. Commands are in the [experiment guide](../README.md#localization-analysis)
and run from the repository root.

