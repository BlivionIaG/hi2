# References, Attributions & Original Work

`hi2` builds on foundational information theory, post-training quantization (PTQ),
quantization-aware distillation (QAD), and open-weight community formats. This file
tracks verified citations, licenses, and an honest boundary between prior art and
original contributions in `hi2`.

For the full W4A4/HI4-specific bibliography, see
[`docs/specs/hi4.md` §8](docs/specs/hi4.md#8-references--attribution). For
calibration dataset research, see
[`docs/dsv41-calibration-research.md`](docs/dsv41-calibration-research.md).

## 1. Foundational & Quantization Literature

### Rotation & Incoherence Processing

| Short Name | Title & Authors | Venue / Year | Link |
| --- | --- | --- | --- |
| **QuIP** | *QuIP: 2-Bit Quantization of Large Language Models With Guarantees* — J. Chee, Y. Cai, V. Kuleshov, C. M. De Sa | NeurIPS 2023 | [arXiv:2307.13304](https://arxiv.org/abs/2307.13304) |
| **QuIP#** | *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* — A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa | ICML 2024 | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) |
| **QuaRot** | *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* — S. Ashkboos, A. Mohtashami, M. L. Croci, B. Li, P. Cameron, M. Jaggi, D. Alistarh, T. Hoefler, J. Hensman | NeurIPS 2024 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) |
| **SpinQuant** | *SpinQuant: LLM Quantization with Learned Rotations* — Z. Liu, C. Zhao, I. Fedorov, B. Soran, D. Choudhary, R. Krishnamoorthi, V. Chandra, Y. Tian, T. Blankevoort | ICLR 2025 | [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) |
| **FlatQuant** | *FlatQuant: Flatness Matters for LLM Quantization* — Y. Sun, R. Liu, H. Bai, et al. | ICML 2025 | [arXiv:2410.09426](https://arxiv.org/abs/2410.09426) |
| **Block Rotation** | *Block Rotation is All You Need for MXFP4 Quantization* — Y.-T. Shao, P.-S. Wang, Y.-T. Chen, C. Xu, Z.-H. Wei, J. Cheng | 2025 | [arXiv:2511.04214](https://arxiv.org/abs/2511.04214) |
| **SignRot** | *SignRot: LLM Quantization with Massive Outlier-Aware Sign-Adjusted Rotation* — J. Gim, J. Kim, G. Kim, S. Y. Park | 2026 | [arXiv:2611.16502](https://arxiv.org/abs/2611.16502) |

### Trellis, Dynamic Programming & Scalar Quantization

| Short Name | Title & Authors | Venue / Year | Link |
| --- | --- | --- | --- |
| **Lloyd–Max** | *Least squares quantization in PCM* — S. P. Lloyd; *Quantizing for minimum distortion* — J. Max | *IEEE Trans. Inf. Theory* 1982 (memo 1957); *IRE Trans. Inf. Theory* 1960 | Classic |
| **Viterbi** | *Error bounds for convolutional codes and an asymptotically optimum decoding algorithm* — A. J. Viterbi | *IEEE Trans. Inf. Theory*, 13(2):260–269, 1967 | Classic |
| **TCQ** | *Trellis coded quantization of memoryless and Gauss-Markov sources* — M. W. Marcellin, T. R. Fischer | *IEEE Trans. Commun.*, 38(1):82–93, 1990 | Classic |
| **QTIP** | *QTIP: Quantization with Trellises and Incoherence Processing* — A. Tseng, Q. Sun, D. Hou, C. De Sa | NeurIPS 2024 Spotlight | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) |

### Second-Order Rounding & Error Feedback

| Short Name | Title & Authors | Venue / Year | Link |
| --- | --- | --- | --- |
| **OBQ / OBC** | *Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning* — E. Frantar, D. Alistarh | NeurIPS 2022 | [arXiv:2208.11580](https://arxiv.org/abs/2208.11580) |
| **GPTQ** | *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* — E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh | ICLR 2023 | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) |
| **CDQuant** | *CDQuant: Greedy Coordinate Descent for Accurate LLM Quantization* — Google DeepMind | 2024 | [arXiv:2406.17542](https://arxiv.org/abs/2406.17542) |
| **GPTAQ** | *GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration* — Y. Li, R. Yin, D. Lee, S. Xiao, P. Panda | ICML 2025 | [arXiv:2504.02692](https://arxiv.org/abs/2504.02692) |
| **Qronos** | *Qronos: Correcting the Past by Shaping the Future... in Post-Training Quantization* — S. Zhang, H. Zhang, I. Colbert, R. Saab *(companion: [arXiv:2508.04853](https://arxiv.org/abs/2508.04853))* | ICLR 2026 | [arXiv:2505.11695](https://arxiv.org/abs/2505.11695) |

### Outliers, Scaling & Mixed Precision

| Short Name | Title & Authors | Venue / Year | Link |
| --- | --- | --- | --- |
| **SmoothQuant** | *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* — G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, S. Han | ICML 2023 | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) |
| **AWQ** | *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* — J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan, S. Han | MLSys 2024 | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) |
| **SpQR** | *SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression* — T. Dettmers, R. Svirschevski, V. Egiazarian, D. Kuznedelev, E. Frantar, S. Ashkboos, A. Borzunov, T. Hoefler, D. Alistarh | ICLR 2024 | [arXiv:2306.03078](https://arxiv.org/abs/2306.03078) |
| **SqueezeLLM** | *SqueezeLLM: Dense-and-Sparse Quantization* — S. Kim, C. Hooper, A. Gholami, Z. Dong, X. Li, S. Shen, M. W. Mahoney, K. Keutzer | ICML 2024 | [arXiv:2306.07629](https://arxiv.org/abs/2306.07629) |
| **INT v.s. FP** | *INT v.s. FP: A Comprehensive Study of Fine-Grained Low-bit Quantization Formats* — M. Chen, M. Wu, H. Jin, Z. Yuan, J. Liu, C. Zhang, Y. Li, J. Huang, J. Ma, Z. Xue, Z. Liu, X. Bin, P. Luo | ICML 2026 | [arXiv:2510.25602](https://arxiv.org/abs/2510.25602) |
| **APEX4** | *APEX4: Efficient Pure W4A4 LLM Inference via Intra-SM Compute Rebalancing* — H. Guo, N. Guo, W. Wang, J. Otholt, C. Meinel, H. Yang | 2026 | [arXiv:2606.08761](https://arxiv.org/abs/2606.08761) |
| **SAW-INT4** | *SAW-INT4: System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving* — J. Jia, J. Li, Z. Zhou, J. H. Heo, J. Wang, T. Dao, S. L. Song, B. Athiwaratkun, C. Xu, T. Zhang, X. Wu | 2026 | [arXiv:2604.19157](https://arxiv.org/abs/2604.19157) |

### Curvature, QAD, Surrogate Gradients & Calibration

| Short Name | Title & Authors | Venue / Year | Link |
| --- | --- | --- | --- |
| **K-FAC** | *Optimizing Neural Networks with Kronecker-factored Approximate Curvature* — J. Martens, R. Grosse | ICML 2015 | PMLR 37:2408–2417 |
| **BRECQ** | *BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction* — Y. Li, R. Gong, X. Tan, Y. Yang, P. Hu, Q. Zhang, F.-W. Yu, W. Wang, S. Gu | ICLR 2021 | [arXiv:2102.05426](https://arxiv.org/abs/2102.05426) |
| **QuEST** | *QuEST: Stable Training of LLMs with 1-Bit Weights and Activations* — A. Panferov, J. Chen, S. Tabesh, M. Nikdan, D. Alistarh | ICML 2025 | [arXiv:2502.05003](https://arxiv.org/abs/2502.05003) |
| **YAQA** | *Model-Preserving Adaptive Rounding* — A. Tseng, Z. Sun, C. De Sa | 2025 | [arXiv:2505.22988](https://arxiv.org/abs/2505.22988) |
| **KronQ** | *KronQ: LLM Quantization via Kronecker-Factored Hessian* — D. Lee, Y. Li, R. Yin, P. Panda | 2026 | [arXiv:2607.07964](https://arxiv.org/abs/2607.07964) |
| **RFS / RFS-Act** | *Quantization Everywhere with Rotated Fourier Surrogate* — T. Chen et al. | Dec 2026 | [arXiv:2612.00568](https://arxiv.org/abs/2612.00568) |
| **Multilingual Calib** | *Calibrating Beyond English: Language Diversity for Better Quantized Multilingual LLMs* — E. A. Chimoto, M. Elhoushi, B. Bassett | 2026 | [arXiv:2601.18306](https://arxiv.org/abs/2601.18306) |

## 2. Upstream Projects, Standards & Companion Formats

| Project / Spec | Role in `hi2` | License | Link |
| --- | --- | --- | --- |
| **FITQ 2.0** (`Morrowmake/fitq`) | Native `fitq2-convert` target format, `input_major` tile order adopted by HI2 v7, `.pt` `H_out` compatibility | Apache-2.0 (code), CC BY 4.0 (spec) | [github.com/Morrowmake/fitq](https://github.com/Morrowmake/fitq) |
| **EXLR8** (`kindlingai/exlr8`) | Codec/SQNR comparison baseline, outer `svh` reference, TP sharding formula | MIT or Apache-2.0 | [github.com/kindlingai/exlr8](https://github.com/kindlingai/exlr8) |
| **ExLlamaV3 / EXL3** (`turboderp-org/exllamav3`) | QTIP-derived trellis comparison baseline & calibration methodology | MIT | [github.com/turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) |
| **OCP MX v1.0** | Microscaling block formats (`E2M1`, `E4M3`, `UE8M0`, `MXFP4`, `MXFP8`) decoded/targeted by `mx_source_decode.zig` and `v7_mxfp_e2m1` | Open Compute Project spec (Sep 2023) | [opencompute.org PDF](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) |
| **NVFP4** | NVIDIA Blackwell 4-bit floating-point source checkpoint decoding (`mx_source_decode.zig`) | Proprietary spec | — |
| **TrellisMX / IQR-V4** | Ecosystem format concepts referenced in `hi2-v7` design (`w4nl_perm`, `tcq_order=1` act-order ranking) | Community formats | — |
| **`llama.cpp` / GGUF** | Quality/benchmark comparison runtime (`libllama.so`, `imatrix`) | MIT | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| **Unsloth Dynamic GGUF** | Quality/benchmark comparison checkpoints (`UD-IQ4_NL`, `UD-Q4_K_XL`) & calibration notes | — | [unsloth.ai Dynamic 3.0](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs) |
| **Bartowski `imatrix`** | Calibration dataset mix reference | — | [HF blog](https://huggingface.co/blog/bartowski/imatrix-dataset) |
| **Intel AutoRound** | Calibration dataset mix reference | — | [github.com/intel/auto-round](https://github.com/intel/auto-round) |

## 3. Calibration & Evaluation Datasets

Raw calibration files are not committed to this repository; `tools/calib/corpus_v7_manifest.json`
records checksums and per-category provenance. Users calibrating checkpoints for
commercial redistribution should check upstream dataset terms — in particular
`HuggingFaceH4/no_robots` (`CC BY-NC 4.0`).

| Dataset / Source | Used For | License |
| --- | --- | --- |
| `Salesforce/wikitext` (WikiText-2) | Held-out evaluation windows | CC BY-SA 4.0 |
| `HuggingFaceH4/no_robots` | `chat` calibration category | **CC BY-NC 4.0** |
| `openbmb/UltraData-SFT-Agent-2609` | `agent_tools` calibration category | Apache-2.0 (plus upstream source terms) |
| `openai/grade-school-math` (GSM8K) | `math` calibration category | MIT |
| Tatoeba (`eng`/`fra`/`deu`/`spa`/`nld`) | Multilingual calibration categories | CC BY 2.0/4.0 or CC BY-SA (per sentence) |
| Wikipedia extracts (`fr`/`de`/`es`/`nl`) | Multilingual long-form calibration | CC BY-SA 4.0 |
| arXiv abstracts (`cs.LG`, physics/chem/control/robotics) | `research` and `science` calibration | arXiv metadata/abstracts |
| CISA KEV catalog + local security docs | `security` calibration category *(currently `public_source: true` in `corpus_v7_manifest.json` — pinned to `manifest_sha256` `71040917...`)* | U.S. public record (KEV) / repo-local internal docs; do **not** redistribute mixed `categories/security.txt` as purely public via `--public-only` until a future manifest revision splits or reclassifies it |
| Local redacted agent transcripts (`~/.cursor/projects/**/agent-transcripts/**/*.jsonl`) | `agentic` calibration category (`public_source: false`) | Private / local only; not redistributed in repo |
| Local `gfx1030_optimized` source tree | `code` calibration category (`public_source: false`) | Private / local repo source; verify component licenses before redistribution |
| Local agentic bench tasks, plans, and repo design docs | `complex_tasks` calibration category (`public_source: false`) | Private / local only; not redistributed in repo |

## 4. Supported Base Model Families

Derivative quantized checkpoints and Spotlight adapters inherit the license of
their respective base model (do not assume Apache-2.0 for every model).

| Model Family | Base License |
| --- | --- |
| `Qwen/Qwen4-35B-A3B` | Apache-2.0 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | MIT |
| `Mistral-5-Nano` (`NemoChonk-Nano-95B-A7B`) | Mistral 5 Ecosystem Open-Weight License *(revenue / MaaS restrictions)* |
| `Muse-Glimmer-1.5` | Apache-2.0 |
| `thinkingmachines/Inkling-2-Mini` | Apache-2.0 |
| `LiquidAI/LFM3-1.7B` | LFM Open License v1.0 *(revenue-capped commercial terms)* |

## 5. Original Work vs Prior Art in `hi2`

### Genuine Original Formats, Primitives & Empirical Findings

- **Zero-mean `__umul24` trellis codec families (`HI2 v6.2` / `v7.0`):**
  `u24_tri_*` and `u24_p3sum_*` on `16×16` tiles engineered strictly under a
  `<= 12 VALU/4w` RDNA2 ceiling using unsigned 24-bit `v_mul_u32_u24` (`0`
  `v_mul_lo_u32`, `0` `a_sum`, `0` LDS decode) — distinct from QTIP's bitshift
  table, EXLR8's `mcg`/`mul1` paths, and FITQ's `v_mul_lo_u32` multiply.
- **`HI2 v7.0` (`HI2BLOB7`) container & Tier-1/2 codec integration:**
  uniform-codec-per-tensor slim layout, pre-FWHT `K_out ∈ {0,4,8,16}` sparse
  column outlier stripping (plus `k_out == 0`-guarded `OUTER_SVH` on `w2`),
  probe-gated `u4` relative power-of-2 micro-exponents (`probeMicroExpGain`),
  and hardware-exact RDNA1/2/3 `6 VALU/4w` `v_perm_b32` LUT16 decode avoiding
  the `sel ∈ {13,14,15}` hardware trap.
- **Canonical Wave32 `HI4` W4A4 unification (in PR):** `midrise16` (`q + 0.5`)
  × `sym15` with `hi4_sumq` zero-point epilogue co-designed around RDNA2
  `v_dot8_i32_i4` and RDNA3 `v_wmma_i32_16x16x16_iu4`.
- **Empirical & calibration findings:** real-model ablations showing
  `auto_smooth = 0.25` regresses rotated layers (`-2.20 dB`), `damp = 1.00`
  beats `0.05` on heavy-tailed activations, dead-neuron nullspace preservation
  through live-only damping, `eval_v7` 6-pillar verification harness, and
  entropy-driven PPL-inversion / runtime-offset measurements vs BF16 teachers.
- **PLE / embedding `int8row` compression & Spotlight adapter toolkit:**
  practical per-row symmetric INT8 compression of Qwen4 PLE n-gram tables and
  zero-dependency `tools/spotlight/` training/calibration/packaging tooling.

### Engineering Synthesis (Built on Prior Art)

- Native Python-free **Zig `0.17.1`** quantizer integrating Metal 4
  (`fast_v4k8` Viterbi, FWHT, `heal_srow`), direct `/dev/kfd` AQL gfx1030
  dispatch, and Apple Accelerate IEEE FP64 Cholesky/LDLQ.
- **Two-sided Kronecker-Fisher (`H_out ⊗ H_in`) + frozen-code `row_scale` QAD**
  in `hi2_hessian.zig` / `hi2_v7.zig` — applies the established K-FAC / YAQA /
  KronQ principle with 2-draw centered Rademacher MC output Fisher, dead-neuron
  nullspace harvesting, and frozen-code `RFS-Act` / layerwise QAD.
- **Pure-Zig `FITQ 2.0` converter (`fitq2-convert`)** and **multi-family MoE
  QAD engines** (`qad-dsv41`, `qad-mistral5`, `qad-qwen4`, `qad-inkling2`).

### Direct Ports / Implementations of Prior Art

- Randomized sign-flipped **FWHT** (`QuIP#` / `QuaRot`), **LDLQ / GPTQ /
  GPTAQ / Qronos** error feedback, **tail-biting beam Viterbi** (`TCQ` /
  `QTIP`), **Lloyd–Max** codebooks, **RFS-Act** surrogate gradients,
  **`QuEST`** trust gradient estimator, **`CDQuant`** coordinate refinement,
  **`SignRot`**, **`APEX4`** mixed grouping, and **`OCP MX` / `NVFP4`** source
  decoders.
