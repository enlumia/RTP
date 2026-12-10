# Third-Party Notices

This artifact contains RTP-authored code and selected, modified third-party
source files needed to reproduce the executed HiDe and model-adapter paths.
The artifact-level MIT license in `LICENSE` applies only to RTP-authored code.
It does not replace the licenses below, which continue to govern copied or
modified components in their listed paths.

## HiDe

**Source:** [HiDe](https://github.com/Xianjie-1222/HiDe)

**License:** MIT; retained in `licenses/HiDe-MIT.txt`.

**Included material:** the local reproduction families in `baselines/hide/` and `baselines/hide_transfer/`, the
HiDe+PSP compatibility runner in `baselines/hide_psp_plugin/`, and
HiDe-derived attention, box, and rendering helpers in the model adapters.
These files preserve the model-specific execution structure used in the paper's
locally reproduced HiDe conditions.

## Hugging Face Transformers and Qwen Architecture Implementations

**Sources:** [Transformers v4.57.1](https://github.com/huggingface/transformers/tree/v4.57.1), including the
[Qwen2.5-VL](https://github.com/huggingface/transformers/tree/v4.57.1/src/transformers/models/qwen2_5_vl)
and [Qwen3-VL](https://github.com/huggingface/transformers/tree/v4.57.1/src/transformers/models/qwen3_vl)
implementations.

**License:** Apache License 2.0; retained in `licenses/Apache-2.0.txt`.

**Included material:** modified Qwen model implementation files at
`rtp/adapters/qwen25/hsar_impl/modeling_qwen2_5_vl_re_infer.py`,
`rtp/adapters/qwen3/modeling_qwen3_vl_re_infer.py`,
`baselines/hide/qwen25/modeling_qwen2_5_vl_re_infer.py`,
`baselines/hide/qwen3/modeling_qwen3_vl_re_infer.py`, and
`baselines/hide_psp_plugin/source_qwen25/modeling_qwen2_5_vl_re_infer.py`.
The local modifications expose the frozen attention and hidden-state capture
required by the reported evaluation; the upstream copyright and Apache-2.0
license notices are retained at the file level.

## InternVL

**Source:** [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)

**License:** MIT, Copyright (c) 2023 OpenGVLab; retained in
`licenses/InternVL-MIT.txt`.

**Included material:** InternVL-derived image preprocessing, tiling, and
inference helpers in `rtp/adapters/internvl3/internvl_utils.py` and
`baselines/hide/internvl3/utiles_internvl.py`. Local changes integrate these
helpers with the frozen RTP and HiDe reproduction paths.

## FastChat Conversation Templates

**Source:** [lm-sys/FastChat `conversation.py`](https://github.com/lm-sys/FastChat/blob/main/fastchat/conversation.py)

**License:** Apache License 2.0; retained in `licenses/Apache-2.0.txt`.

**Included material:** the adapted template modules at
`rtp/adapters/internvl3/conversation.py` and
`baselines/hide/internvl3/conversation.py`. Both modules retain their upstream
source attribution and carry an Apache-2.0 derivative notice.

## External Dependencies and Checkpoints

`requirements.txt` names runtime dependencies, including PyTorch,
Transformers, `qwen-vl-utils`, and vision libraries. These packages are not
redistributed by this archive and retain their own license terms. Qwen and
InternVL checkpoints, benchmark files, images, and external repositories are
also not redistributed; users must obtain them under the applicable upstream
model, dataset, and software terms.


## V* question index

`data/vstar.json` contains the V* question index used by the local HiDe/RTP
runs, with portable image paths. Benchmark questions originate from
[V* Bench](https://github.com/penghao-wu/vstar), with the question/choice
format supplied to the reproduced baseline. Benchmark material retains its
upstream terms; the repository's MIT license applies to RTP-authored code.
