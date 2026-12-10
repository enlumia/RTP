# Environment

The final reported experiments ran in a Python 3.10 environment with CUDA
12.1-compatible PyTorch 2.3.0, `transformers==4.57.1`, and FlashAttention
2.5.8. The commands below install these versions on a Linux CUDA host. Run
them from the repository root. Checkpoints and benchmark data are downloaded
separately following [data/README.md](data/README.md).

```bash
conda create -n rtp python=3.10 -y
conda activate rtp
pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.3.0+cu121 torchvision==0.18.0+cu121
pip install -r requirements.txt
pip install flash-attn==2.5.8 --no-build-isolation
```

`flash-attn` must be built against the installed PyTorch and CUDA toolchain.
If the local GPU or CUDA stack differs, install a compatible FlashAttention
build before launching an adapter. The frozen method configuration is in
`configs/rtp_presets.json`; the package contains no model weights, benchmark
images, or output caches.

The adapters use BF16 inference. Keep the preset's image budget and numerical
precision when comparing runs. GPU memory requirements depend on the backbone,
image size and candidate count; use the two-question check in the
[README](README.md#run-rtp) before starting a full split.

For CPU-only tests and analysis that does not load a model:

```bash
pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
```

Commands that decode answers or recompute model observations still need the
inference environment, even when their inputs come from a saved run.
