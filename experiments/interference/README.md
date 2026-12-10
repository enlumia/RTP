# Fixed-Evidence Interference

`run.py` is the single entrypoint for one frozen seed. It reads a protocol JSON
that fixes the strict V* IDs, 224x224 crop geometry, prefix sizes, controls,
and legal seeds. `summarize.py` computes means and sample standard deviations
across complete seed-aligned runs.

Use `../configs/interference_curve_strict169.json` for the real-crop curve and
`../configs/interference_semantic_controls_strict169.json` for the k=5
semantic controls. Run all three seeds for each protocol in separate output
directories before aggregation. Commands are in the
[experiment guide](../README.md#fixed-evidence-interference-and-psp-purification)
and run from the repository root.
