# How hi2 works (HI2 v5.0, v6.0/v6.2 and legacy v4.1 architecture)

> **Scope:** the v4.1 stages below are retained as legacy architecture history.
> They are **not** the v6.2 QAD policy or the v6.2 pipeline. For v6.2, see
> [`format-spec-v6.md`](format-spec-v6.md) §9 and §9.2 and
> [`usage.md`](usage.md). The current CLI default is v6.1, not v4.1.

`hi2` converts an eligible Hugging Face checkpoint (`K % 128 == 0` on target linear
layers) into a compact HI2 checkpoint (`quant_method: "hi2"`). The v4.1 stages below
are legacy; `--format-version 5.0` emits **HI2 v5.0** (`hi2v5_*`), and
`--format-version 6.0`/`6.2` emits **HI2 v6.x** (`hi2v6_*`):

1. **Collect & Transform** (`transform.py`, `hessian.py`, `encode_v4.py`): apply
   `1D FWHT-128` (`SEED_COL = 0x12345678`) to every 128-wide column tile and, when
   calibrated, collect activation Hessians (`Sigma`) and inverse Cholesky factors.
2. **Allocate** (`encode_v4.py`): build per-row SSE tables across allowed bit
   widths (`bits=(3, 4)` at `>= 3.2 bpw`, else `(2, 3, 4)`) and solve a global
   allocation under `--target-bpw`, optionally weighted by Hessian diagonal
   sensitivity (`use_sensitivity`).
3. **Encode & Refine** (`encode_v4.py`): fit per-row `fp16` `row_scale` against
   the Gaussian Lloyd–Max (`gauss_lm`) or symmetric uniform (`uniform_sym`)
   codebook, run GPTQ error-compensated rounding when calibrated (nearest rounding
   when data-free), and run local coordinate refinement passes (`refine_passes`).
4. **Distill (QAD)** (`qad_v4.py`, `qad_looped_v4.py`): when calibrated and
   `--qad` is enabled, train fp32 latent weights together with per-tensor
   codebook tables (`cb2`, `cb3`, `cb4`) and post-transform column scales
   (`col_scale`) against the unquantized prefix output (layer-wise / looped-MoE),
   optionally followed by whole-network `final_kl_v4`.
5. **Export & Verify** (`export_v4.py`, `format_v4.py`, `checkpoint.py`): write
   compressed `hi2v4_*` safetensors (`codes`, `code_off`, `row_nbits`,
   `row_scale`, optional `cb{2,3,4}` / `col_scale`, and `2+1` INT3 planes),
   `config.json`, and `hi2v4_report.json`, then run structural and sampled
   dequantization verification (`verify_v4_checkpoint`).

```mermaid
flowchart TD
    M["HF checkpoint (K % 128 == 0)"] --> P1
    T["optional calibration text"] --> P1
    subgraph P1["1 Collect & Transform - hessian.py, transform.py"]
        S["1D FWHT-128 per 128-wide tile + optional Sigma & Hessian factors"]
    end
    P1 --> P2
    subgraph P2["2 Allocate & Encode - encode_v4.py"]
        A["global bit allocation (2/3/4b per row) under --target-bpw"]
        G["gauss_lm codebook + GPTQ / nearest rounding + refine_passes"]
        A --> G
    end
    P2 -->|"--qad (calibrated)"| P4
    subgraph P4["3 Distill - qad_v4.py, qad_looped_v4.py"]
        Q["layer-wise STE training of latents + cb2/cb3/cb4 + col_scale"]
        K["optional final_kl_v4 whole-network logit-KL pass"]
        Q --> K
    end
    P4 --> W["export_v4.py / checkpoint.py"]
    P2 -->|"--no-qad or data-free"| W
    W --> C["HI2 v4.1 checkpoint (hi2v4_*, quant_method: hi2)"]
```

## Module map

| Module | Job |
| --- | --- |
| `__main__.py` | CLI entry point (`quantize`, `quantize-v4` alias, `verify`, `eval`, `quality`, `export-dense`, `export-portable`, `restack`, `size`, `calib`, `cache`, `doctor`, `inspect`, `status`, `recipe`, `jobs`). |
| `service.py`, `workspace.py` | Shared configuration/recipe validation (`RunConfig`), artifact inspection, rooted paths, and operator-owned capabilities. |
| `runtime.py`, `jobs.py`, `job_worker.py` | Run/attempt identity, ownership locks (`hi2_run.json`), durable SQLite job registry, and process supervision. |
| `mcp_server.py`, `mcp_tasks.py` | Local stdio MCP server and optional Tasks extension (`mcp==2.3.0`). |
| `pipeline.py` | HI2 v4.1 orchestrator (`RunConfig`, `check_inputs`, `plan`, `run`). |
| `format_v4.py`, `transform.py` | HI2 v4.0/v4.1 storage container (`hi2v4_*`), `1D FWHT-128`, `gauss_lm`/`uniform_sym` codebooks, `2+1` split INT3 packing, and stacked MoE helpers (`build_stack_v4`, `split_stack_v4`). |
| `encode_v4.py`, `export_v4.py` | HI2 v4.1 GPTQ/nearest encoder, global bit allocator, `V41Config`, end-to-end exporter (`quant_method: "hi2"`), and validator. |
| `hessian.py`, `sensitivity.py` | Hessian second-moment accumulation, Cholesky inverse factors, and layer/row sensitivity helpers. |
| `layerwise.py`, `looped.py` | Layer-by-layer capture/execution and looped-architecture scheduling (`default_include`). |
| `qad.py`, `qad_v4.py`, `qad_looped_v4.py` | QAD trainer infrastructure (`QadConfig`, `StepBudget`), HI2 v4.1 `ScaleLinearV4`/`FakeQuantLinearV4`/`final_kl_v4`, and looped-MoE QAD adapter. |
| `moe.py`, `stack.py`, `datafree.py` | MoE unfusing/parts, `restack` container movement for `hi2v4_*` stacks, and data-free router/scale ranking. |
| `checkpoint.py`, `size.py` | Shard enumeration, `validate_checkpoint`, `verify_checkpoint`, `export_dense`, `export_portable`, and `hi2 size` byte accounting. |
| `inkling_source.py` | Optional reader for stock NVFP4/MXFP8 checkpoints via `checkpoint.source_map` / `open_source` ([inkling-source.md](inkling-source.md)). |
| `cache.py`, `executor.py`, `pinned.py` | Persistent cache identity, device placement, and pinned host staging. |
| `evalq.py`, `quality.py`, `calib.py` | Held-out dense perplexity/KLD evaluation, explicit acceptance gates, and `hi2 calib` domain mixing. |

## Boundaries & generations

- **Contract:** `hi2` writes `hi2v5_*` (current spec, `--format-version 5.0`), `hi2v6_*` (`--format-version 6.0`), or `hi2v4_*` (legacy, the CLI default) checkpoints (`quant_method: "hi2"`); [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) loads and runs them on `gfx1030` ([format-spec-v5.md](format-spec-v5.md), [format-spec-v6.md](format-spec-v6.md), [format-spec-v4.md](format-spec-v4.md)).
- **Tool-only training:** Calibration, GPTQ, and QAD live strictly inside `hi2`; the inference runtime contains no training logic.
- **Dense verification:** `eval` and `quality` dequantize weights into PyTorch modules to check dense numerical fidelity; native runtime verification runs separately inside the inference engine.
- **Current (`v5.0`):** [format-spec-v5.md](format-spec-v5.md) specifies `v5-A8` integer-native `sdot4`/`v_dot2`, `plain8`, row tables and wider rotations. Implemented in `hi2` and in `vllm-rdna` (`#265`, `#268`).
- **Ready (`v6.0`):** [format-spec-v6.md](format-spec-v6.md) specifies 16×16 `u24_trellis` tiles, `plain6`/`plain7`/`plain8` and `int8row` row tables. Implemented in `hi2` (`--format-version 6.0`) and `vllm-rdna` (`#270`).
