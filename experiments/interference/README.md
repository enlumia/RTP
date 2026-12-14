# Fixed-Evidence Interference

`run.py` is the single entrypoint for one frozen seed. It reads a protocol JSON
that fixes the strict V* IDs, 224x224 crop geometry, prefix sizes, controls,
and legal seeds. `summarize.py` computes means and sample standard deviations
across complete seed-aligned runs.

| Extended paper | Configuration | Distractors | Accuracy to report |
| --- | --- | --- | --- |
| Table A11 | [Full interference curve](../configs/interference_curve_full_strict169.json) | Every integer from 0 to 8 | 7B before and after PSP, with a shared clean baseline |
| Table A12 | [Fixed-geometry controls](../configs/interference_semantic_controls_strict169.json) | 5 at matched locations | 7B before and after PSP for each crop type |
| Table A18 | [Capacity comparison](../configs/interference_curve_strict169.json) (default) | 0, 2, 4, 6, 8 | 3B and 7B before PSP |

Pass the configuration explicitly with `--config` for Table A11 or A12.
Use a separate output directory for each configuration, checkpoint and seed.
To resume, repeat the original command with `--resume`. The checkpoint,
seed, protocol, selected questions, image and target data, optional role
mapping and controls must match. The selected questions determine the
donor images. Use a fresh directory for changed inputs or runs saved
without these checks.

Run the commands in the
[experiment guide](../README.md#fixed-evidence-interference-and-psp-purification)
from the repository root.
