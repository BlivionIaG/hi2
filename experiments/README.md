# Experiments

These scripts produced the HI2 v4.1 measurements and ablations summarized in
[../docs/format-spec-v4.md](../docs/format-spec-v4.md) and
[../docs/results.md](../docs/results.md). They are standalone experiment drivers
and study scripts (all paths supplied via CLI arguments or environment variables);
core library code lives under `hi2/`.

Raw experiment JSON artifacts live under `results/`.

## HI2 v4.1 PTQ, QAD, and Evaluation Drivers

| Script | Purpose |
| --- | --- |
| `quantize_inkling_v41.py` | Quantize Inkling-2-Mini with locked HI2 v4.1 defaults (`1D FWHT-128`, `gauss_lm`, Hessian GPTQ, `bits=(3,4)`) and export stacked safetensors. |
| `run_inkling_v41_qad.py` | Looped QAD driver (layer-wise + optional `final_kl_v4`) for HI2 v4.1 Inkling-2-Mini checkpoints. |
| `eval_inkling_v41_kl.py` | Evaluate Inkling-2-Mini HI2 v4.x stacked checkpoints (`KL(stock \|\| HI2)`, top-1, EAR, perplexity ratio) against FP32 teacher heads. |
| `eval_suite.py` | Standardized multi-domain evaluation suite: held-out text PPL/KL/Top-1, agentic tool-calling decision fidelity (`decision_fidelity.py`), and deterministic Python completion `pass@1`. |
| `decision_fidelity.py` | Tool-calling decision fidelity parser and scorer over `data/decision_prompts.json`. |
| `vllm_ppl.py` | Score perplexity via `prompt_logprobs` on an OpenAI-compatible vLLM endpoint over the same token slice as `hi2 eval`. |

## Format & Calibration Studies

| Script | Purpose |
| --- | --- |
| `tfq_concept_study.py` | Tile-level ablation measuring 1D `FWHT-128` vs 2D Hadamard and Gaussian Lloyd-Max vs coarse metadata scales (`tfq_concept_study.json`). |
| `bitwidth_ablation_v4.py` | Rate-distortion and bit-width candidate allocation study (`{2,4}`, `{3,4}`, `{2,3,4}`, `2..8`) under 1D `FWHT-128`. |
| `ablate_v41_ptq.py` | End-to-end PTQ ablation of smoothing, `--act-order`, `--refine-passes`, Hessian sensitivity, and `{3,4}` bit candidates (`Qwen3.5-0.8B`). |
| `inkling_build_calib_v2.py` | Build, verify, and gate the multi-domain v2 calibration / held-out / OOD token sets (`test_inkling_build_calib_v2.py`). |
| `inkling_union_calib.py` | Token-exact 50/50 union builder combining stage-4 and v2 balanced calibration corpora (`SRC`, `CALIB_V1`, `CALIB_V2`, `OUT_TXT`, `OUT_META` env vars). |

## HIP Microbenchmarks (`isa/`)

| File | Purpose |
| --- | --- |
| `isa/hi2v4_microbench.hip` | gfx1030 ALU microbenchmark comparing HI2 v4.1 LUT-free/register LUT inner loops. |
| `isa/probe.hip`, `isa/run.hip` | Minimal HIP device instruction/wavefront probes for RDNA2 (`gfx1030`). |
