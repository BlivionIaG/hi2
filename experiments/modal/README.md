# Modal GPU experiments

`lfm3_w4a4_quality.py` is the model-level quality gate for Hi4 on LFM3-1.7B:
FP16 vs W4A16 vs W4A8 vs W4A4, fake-quant in PyTorch, WikiText-2 PPL.

## Why Modal, and what it cannot do

Modal GPUs are NVIDIA (L4/A10G/A100/H100). They run the **model-level** quality
gate fine, because fake quantization is plain PyTorch. They cannot run
`v_dot8_i32_i4`, `sdot4` or any gfx1030 kernel: the V620 dot-rate and decode
measurements still need the AMD box (par1-cs25) or an AMD cloud instance.
Use Modal for PPL/KL and for NVIDIA-reference checks; do not use it for
RDNA2 kernel timings.

## Setup

```bash
uv venv ~/.venvs/modal
uv pip install --python ~/.venvs/modal/bin/python modal
~/.venvs/modal/bin/modal token new      # browser auth, writes ~/.modal.toml
```

If `LiquidAI/LFM3-1.7B` is gated for the workspace, create a Modal secret:

```bash
~/.venvs/modal/bin/modal secret create huggingface HF_TOKEN=hf_...
```

The app uses it only when present; the HF cache persists in the
`hi2-hf-cache` volume.

## Run

```bash
cd v62-study
~/.venvs/modal/bin/modal run experiments/modal/lfm3_w4a4_quality.py --n-chunks 24
```

Output is JSON: `fp16`, `w4a16`, `w4a8`, `w4a4` PPL plus the number of
quantized Linear layers. `--n-chunks 24` = 24 x 2048 WikiText-2 test tokens
(~49k), a few minutes on an L4. Cost is a few cents per run.

## What it measures, and what it does not

* Weights: symmetric int4 per (row, 32) group, `max|w|/8` clip, `q in [-8,7]`.
* Activations (A4/A8): asymmetric per (token, 32) group, min/max scale + zero
  point, `q in [0,15]` / `[0,255]`.
* `lm_head` and the embedding are excluded; `a_bits=0` is W4A16.
* RTN only. GPTQ/LWC adds a calibration pass and is the next step; the
  per-layer GPTQ result on LFM3 is in
  `../hi2_v6/bench_hi4_gptq_lfm3.py` (-14 to -26 % output error vs RTN).
* It does not exercise the Hi4 decode path (see above); the per-layer
  v6.2-vs-Hi4 comparison is in `docs/specs/v62-vs-hi4.md`.
