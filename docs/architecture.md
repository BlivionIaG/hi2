# How hi2 works (HI2 v5.0, v6.0 and v4.1 architecture)

`hi2` converts an eligible Hugging Face checkpoint (`K % 128 == 0` on target linear
layers) into a compact HI2 checkpoint (`quant_method: "hi2"`). The default CLI path
emits **HI2 v4.1** (`hi2v4_*`); `--format-version 5.0` emits the current **HI2 v5.0**
(`hi2v5_*`) format, and `--format-version 6.0` emits **HI2 v6.0** (`hi2v6_*`).
## Zig production architecture (HI2 v6.2/v6.3, `hi2-zig`)

The Rust/Python quantizer reference below is the source of truth for the
format. The `hi2-zig` path is the zero-ROCm production quantizer and must match
it exactly, especially QAD:

```mermaid
flowchart LR
    S["HF/MXFP4 source<br/>body-only view"] --> P["PTQ encode<br/>quantize-model --qad 0"]
    P --> C["HI2 v6.2 checkpoint<br/>expert 2.75, attn/shared plain8"]
    C --> Q["Layer-wise QAD<br/>qad-dsv41 (exact Python port)"]
    K["Calibration corpus<br/>>=524,288 MoE tokens"] --> Q
    Q --> R["QAD output + qad.json report"]
    R --> V["Verifier: tensor coverage,<br/>cid5/cid23, qad=true"]
```

| Zig module | Python reference | Role |
| --- | --- | --- |
| `zig/src/quantizer/port/qad_v6.zig` | `hi2/qad_v6.py` | Quantized linear/experts forward-backward, RFS-Act, row-scale and cb3 gradients. |
| `zig/src/quantizer/port/qad_layerwise.zig` | `hi2/streaming_v6.py` QAD block | Validation split, micro-batches, AdamW, cosine LR, clipping, rollback, accept/reject. |
| `zig/src/quantizer/port/qad_dsv41_layer.zig` | `hi2/streaming_v6.py` + DSV4 model | DSV4.1 layer bridge: sparse MLA, compressor/indexer, mHC seams, shared/routed experts. |
| `zig/src/quantizer/port/qad_dsv41_model.zig` | `hi2/model_loader.py` / DSV4 export | Checkpoint load/capture/export and teacher snapshots. |
| `zig/src/quantizer/port/qad_dsv41_run.zig` | `hi2/pipeline.py` / `streaming_v6.py` CLI | `qad-dsv41` orchestration, tokenized windows, layer loop, report. |
| `zig/src/quantizer/hi2_v62.zig` | `hi2/format_v6.py` | Codec words, dequant, row-scale storage. |

**Production QAD contract**

- `qad-dsv41` defaults: **200 steps/layer** (quality choice over the Python
  streaming default 64), `batch=4`, `val=8`, `seq_len=2048`, `lr_cb=1e-2`,
  RFS-Act `rfs_a=0.06`, `default_qad_lr_v6(target_bpw)`.
- `quantize-model --qad 1` is **only** `qadRefineRowScalesForCodec`, a
  closed-form row-scale polish. It is a PTQ finalizer, not layer-wise QAD.
- Production order: PTQ (`--qad 0 --allow-nonproduction`) then `qad-dsv41`.
- A QAD result requires the layer-wise `--report` JSON; no final checkpoint
  is accepted from `--qad 1`.
- Calibration floor: 524,288 MoE tokens; dense floor 262,144.
- Calibration data is real tokenized text, not generated tokens. For DSV4.1,
  `qad-dsv41 --calib ~/models/dsv41-calib/corpus-curated-real.txt` is the
  production input; its manifest records every real source file.
- MoE allocation: routing + sensitivity trace -> `tools/dsv41/expert_distribution.py`
  -> per-expert widths on `2.0, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0`
  (3.5 included; 6/8 opt-in) -> streaming encoder with one codec per
  expert matrix. Mean bpw and routing-weighted bpw are separate gates.

The v4.1 stages below also describe the shared pipeline:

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
