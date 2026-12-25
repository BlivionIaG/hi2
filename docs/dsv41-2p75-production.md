# DeepSeek-V4.1-Flash-1214 body-only HI2 v6.2 2.75 bpw recipe (M5U Metal)

> **Historical recipe.** This documents the 2.75 expert target; the current
> production target is file-level 2.80 bpw / 2.737 routed-expert mean. See
> [`rdna2-v62-production.md`](rdna2-v62-production.md).

Production recipe for quantizing the body-only DeepSeek-V4.1-Flash-1214
checkpoint to HI2 v6.2 with routed experts at **2.75 bpw**, attention / MLA /
indexer / compressor and the shared expert at **plain8 (8.0 bpw)**, BF16 static
and vision tensors retained, Engram deferred, MTP omitted by default, on Apple
M5U Metal. The PTQ encode is followed by the layer-wise `qad-dsv41` pass; the
`--qad 1` row-scale polish is not accepted as production QAD.

## Checkpoint and real cache snapshot

- Model: `deepseek-ai/DeepSeek-V4.1-Flash-1214`
- M5U HF cache snapshot (read-only, populated with body shards only):
  `/Users/kletorch/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522`
- Shards present: `model-00001-of-00048.safetensors` through
  `model-00046-of-00048.safetensors` (46 shards, 286.114 GiB / 307.213 GB
  tensor payload in the filtered body index).
- Excluded Engram shards (not in the M5U cache): `model-00047-of-00048.safetensors`
  and `model-00048-of-00048.safetensors`. The full upstream index has 96,085
  tensors (510.286 GB); the body view has 96,073 tensors (307.213 GB). The
  12 dropped tensors are the Engram tensors in shards 47/48 (203.073 GB in the
  full index).
- Config/tokenizer: `config.json`, `tokenizer.json`, `tokenizer_config.json`,
  `chat_template.jinja`.

The cache snapshot must never be modified. `prepare_body_source.py` only reads
it, writes a filtered index plus symlinks (default) or copies into a separate
body-source directory, and rejects destinations inside the HF cache.

## Expected rates and output size

Hi2 v6.2 codecs used by the PTQ encode (`--target-bpw 2.75 --qad 0 --blk-k 0`):

- Routed experts: `u24_tri_f1_k2p75_d4` (codec id 5, `n_words=22`, `ks=7`,
  `delta=4`), exactly 2.75 bits/weight in `hi2v6_codes`, plus per-row F32
  `hi2v6_row_scale` and per-16-row U8 `hi2v6_tile_code_id`.
- Attention / MLA / compressor / indexer / shared expert: `plain8` (codec id 23,
  `n_words=64`), exactly 8.0 bits/weight in `hi2v6_codes`, same scale/tile-id
  overhead.
- `blk_scale` is disabled (`--blk-k 0`; automatic block scales only turn on at
  >= 3.0 bpw).

| Component | Output lane | Quantized tensors | Weights | Code bytes | Total payload (codes + row scales + tile ids) |
| --- | --- | ---: | ---: | ---: | ---: |
| Routed experts (40 layers x 384 experts x w1/w2/w3) | 2.75 bpw, codec 5 | 46,080 | 543,581,798,400 (543.582B) | 186.856 GB | 187.463 GB |
| Attention / MLA / compressor / indexer | plain8, codec 23 | 227 | 5.126B | 5.126 GB | 5.134 GB |
| Shared expert (w1/w2/w3 per layer) | plain8, codec 23 | 120 | 1.416B | 1.416 GB | 1.417 GB |
| BF16 static + vision/aligner (raw copied) | source dtype | 0 encoded (837 raw tensors) | n/a | n/a | 3.934 GB |
| **Body output (MTP omitted)** | | **46,427** | **550,123,864,064** | **193.398 GB** | **197.949 GB** |

Exact body-output payload: **197,948,730,704 bytes = 197.949 GB = 184.354 GiB**
(plus small safetensors headers/index and the tokenizer/chat-template files;
directory size is about 198 GB). The output contains **140,118 tensor entries**:
46,427 x 3 (`hi2v6_codes`, `hi2v6_tile_code_id`, `hi2v6_row_scale`) plus 837
raw tensors.

Raw retained tensors (837, 3,933,883,840 bytes):

- `embed.weight` + `head.weight`: 2 tensors, 2,647,654,400 bytes (BF16).
- `vision.*`: 259 tensors, 823,685,120 bytes (BF16; `vision.blocks.*` included).
- `aligner.*`: 4 tensors, 146,821,120 bytes (BF16).
- Router `*.ffn.gate.*` weight/biases: 120 tensors, 157,409,280 bytes.
- `hc_*` (mHC) tensors: 240 tensors, 157,295,040 bytes (F32/BF16 as stored).
- Norms: 169 tensors, 977,920 bytes; attention sinks/extra: 40 tensors, 10,240
  bytes; image token scalars: 3 tensors, 30,720 bytes.

Config rate fields expected after a successful run:

- `quantization_config.quant_method = "hi2"`, `format_version = "6.2"`
- `low_code = "u24_tri_f1_k2p75_d4"`, `high_code = "plain8"`,
  `high_frac = 0.0`, `target_bpw = 2.75`
- `qad = true`, `weights = 550123864064`, `quantized_tensors = 46427`
- `actual_encoded_bpw = 2.812432930` over all quantized tensors (2.75 expert
  codec plus the 8-bit non-expert lane)
- `encoded_high_fraction = 0.011891987` (the plain8 attention/shared lane is
  ~1.19% of quantized weights; this is not a 2.75/3.0 expert mix)
- `exclude_tensors = "^mtp\\."`, `skipped_tensors = 2401`,
  `skipped_bytes = 7933129808`, `skipped_shards = 3` (MTP omitted default)

MTP is omitted by default via `--exclude-tensors '^mtp\.'`: 2,401 tensors /
7,932,874,632 bytes in shards 44-46. `--keep-mtp` retains MTP as raw copied
source tensors (not quantized; `cliMXSkipName` skips `mtp.`), increasing the
payload to 205,881,605,336 bytes (205.882 GB). Engram (12 tensors, 203.073 GB
in the full index) is deferred and never enters the body source view.

## Body source view

`tools/dsv41/prepare_body_source.py` builds or verifies the view:

```bash
python3 tools/dsv41/prepare_body_source.py \
  --source /Users/kletorch/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --dest /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-body-source \
  --mode symlink
```

What it does:

1. Parses `model.safetensors.index.json` in the source snapshot.
2. Drops every tensor whose name contains `engram` or `ngram` (real model: the
   12 `layers.*.engram.*` tensors) and any tensor mapped to shards 47/48
   (`model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors`).
3. Reads every remaining shard header, fails on any missing/truncated shard or
   shard/index mismatch, and writes a filtered `model.safetensors.index.json`
   with updated `metadata.total_size`.
4. Creates a destination directory containing symlinks (default) or copies
   (`--mode copy`) of the remaining shards plus `config.json` and the tokenizer
   files. `--mode symlink` adds only ~6.6 MB for the filtered index and links.
5. Preserves all vision/aligner tensors and every non-Engram BF16/F32 tensor,
   including `embed.weight`, `head.weight`, router gates, norms, mHC tensors,
   and attention sinks.

Verification (idempotent; also run automatically by the recipe):

```bash
python3 tools/dsv41/prepare_body_source.py \
  --source /Users/kletorch/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --dest /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-body-source \
  --verify
```

The verifier checks the filtered index contains no Engram/ngram tensors or
shards 47/48, every referenced shard exists and its header tensor set matches
the index exactly, symlink targets/copy sizes match the source, and `config.json`
plus tokenizer files are present. A rerun without `--force` verifies an existing
destination and leaves it untouched if valid.

Note: `config.json` is copied/symlinked verbatim as requested, so it still
contains the model's Engram metadata (`engram_layer_ids` etc.) while the index
has no Engram tensors. A runtime must run with Engram deferred/disabled, or a
later config-rewrite step must strip those fields.

## M5U run recipe

Prerequisites on the M5U (Zig 0.17.1, Darwin arm64). Build the quantizer binary
once:

```bash
cd /Users/kletorch/Projects/infrastructure/gfx1030_optimized/hi2-zig-migration/zig/tools/quantizer
/Users/kletorch/Apps/zig-aarch64-macos-0.17.1/zig build
```

Run the recipe (defaults already point at the real snapshot and `~/models`):

```bash
cd /Users/kletorch/Projects/infrastructure/gfx1030_optimized/hi2-zig-migration
tools/dsv41/run_2p75_m5u.sh
```

Explicit equivalent:

```bash
tools/dsv41/run_2p75_m5u.sh \
  --snapshot /Users/kletorch/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --body-source /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-body-source \
  --output /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U \
  --shard-bytes 8589934592
```

The underlying encode command (Metal batch shaders selected explicitly; the
quantizer is invoked from `zig/tools/quantizer` so the generic plain8 shader
also resolves from the repo):

```bash
cd /Users/kletorch/Projects/infrastructure/gfx1030_optimized/hi2-zig-migration/zig/tools/quantizer
HI2_METAL=1 \
HI2_METAL_MSL=../../kernels/metal/quant/viterbi_u24_f1_k2p75.metal \
HI2_METAL_PREPROCESS_MSL=../../kernels/metal/quant/preprocess_rows.metal \
./zig-out/bin/hi2-zig quantize-model \
  /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-body-source \
  /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-body-source/config.json \
  /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U.partial \
  /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U.partial/config.json \
  --format v6.2 --target-bpw 2.75 --qad 0 --allow-nonproduction --blk-k 0 \
  --eight-bit-roles --shard-bytes 8589934592 --exclude-tensors '^mtp\.'
```

Then the script copies tokenizer/chat-template files into the staging directory,
verifies it, and atomically renames `*.partial` to the final output directory.
The final output is self-contained: `config.json`, `model.safetensors.index.json`,
sharded `model-*.safetensors`, and tokenizer files.

After PTQ, run the exact layer-wise QAD on the PTQ checkpoint:

```bash
cd /Users/kletorch/Projects/infrastructure/gfx1030_optimized/hi2-zig-migration/zig/tools/quantizer
./zig-out/bin/hi2-zig qad-dsv41 \
  /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U \
  /Users/kletorch/models/dsv41-calib/corpus.txt \
  /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U-qad \
  --steps 200 --seq-len 2048 --eval-seqs 8 --target-bpw 2.75 \
  --report /Users/kletorch/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U-qad/qad.json
```

The encode command above is the **PTQ stage only**. A checkpoint produced by
`--qad 1` is a row-scale-polish artifact, not the accepted production result.

Verify an existing source view and output without encoding:

```bash
tools/dsv41/run_2p75_m5u.sh --verify-only
```

## Disk plan and resume/verify semantics

M5U volume state at recipe time (2026-12-16): `/System/Volumes/Data` has
240.05 GB (223.6 GiB) free; the HF cache snapshot is 286.114 GiB.

- **No second 198 GB copy:** keep `--mode symlink` (default) for the body source
  view (~6.6 MB filtered index + symlinks). Do not use `--mode copy` on M5U.
  The quantizer writes directly to
  `~/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U.partial` on the same
  filesystem; after verification, `mv` renames that directory to the final
  path with no data copy. There is never a backup output or duplicated 198 GB
  payload.
- **Space budget:** output payload 197.949 GB; the script preflight adds a 5%
  safety margin (minimum 1 GiB), requiring about 207.85 GB free. Measured free
  space leaves ~32 GB headroom after the run. If `--keep-mtp` is used, budget
  +7.933 GB (~205.9 GB payload). Engram (~203 GB) remains undownloaded and
  deferred until explicitly restored later.
- **Resume:** re-run the same command. If the final output exists, it is fully
  verified first and exits `0` without re-encoding. If an interrupted run left
  `<output>.partial`, the next run removes that staging directory and restarts.
  `quantize-model` has no tensor-level checkpoint/resume and only writes output
  at the end of encoding, so an interrupted/oom encode restarts from the
  beginning but never corrupts the final directory. On failure/exit the script's
  trap removes the partial directory to release space.
- **Verify:** source verification checks index/headers/symlink integrity as
  above. Output verification checks config rate/qad fields, shard/index
  consistency, the exact output tensor set (no Engram, no MTP unless
  `--keep-mtp`), every raw tensor's dtype/shape/bytes, every encoded tensor's
  codes shape, row scales, and that all `hi2v6_tile_code_id` bytes are codec 5
  for experts and codec 23 for attention/compressor/indexer/shared, plus the
  exact payload total and expected `actual_encoded_bpw` /
  `encoded_high_fraction`.
- **Memory caveat:** the current quantizer accumulates all encoded fields and
  raw copies in memory before writing (~184 GiB for this output). On a 256 GiB
  M5U that is tight; the script prints a warning above 70% of physical RAM.
  If the process is killed/OOM, no final output is published and the staging
  directory is removed; rerun after freeing memory. Streaming/tensor-level
  checkpointing is an architecture follow-up, not part of this recipe.

## QAD: exact Zig port is mandatory

`quantize-model --qad 1` is **not** the production QAD implementation. It runs
only the closed-form row-scale polish (`qadRefineRowScalesForCodec`). That is a
useful PTQ finalizer, but it is not the layer-wise QAD implementation we shipped
in Python and it is not accepted as production QAD for this recipe.

Production is two stages:

1. **PTQ encode** with `--qad 0 --allow-nonproduction` (the production policy
   requires the explicit escape because QAD is applied later).
2. **Layer-wise QAD** with `hi2-zig qad-dsv41`, which ports the Python reference
   in `hi2-v6/hi2/streaming_v6.py` (QAD block around lines 2865-3303) through
   `qad_dsv41_run.zig`, `qad_dsv41_layer.zig`, `qad_layerwise.zig`, and
   `qad_v6.zig`.

The release defaults are quality-first: **200 steps/layer**, `batch=4`,
`val=8`, `seq_len=2048`, `lr_cb=1e-2`, RFS-Act `rfs_a=0.06`, and
`default_qad_lr_v6(target_bpw)` (5e-4 at 2.75). `200` is the quality choice over
the streaming reference default of 64; both are the same arithmetic loop.

The existing `hi2-zig qad-model` is LFM3-only. `qad-dsv41` is the DeepSeek-V4.1
entry point and uses the DeepSeek model/layer bridge. It requires:

- the PTQ HI2 v6 checkpoint directory,
- a real calibration corpus (MoE floor 524,288 tokens; the M5U corpus is
  `~/models/dsv41-calib/corpus.txt`),
- enough disk for the PTQ checkpoint and the QAD output.

No final checkpoint is accepted from `quantize-model --qad 1`. The layer-wise
runner writes a `--report` JSON; `qad-dsv41` does not emit
`hi2v6_qad_manifest.json` yet, so do not claim that file.

---

## HI2 v7.0 Note

This runbook remains authoritative for HI2 v6.2 (`hi2v6`) DSV4.1 checkpoints.
When targeting **HI2 v7.0** (`"HI2BLOB7"`, uniform codec per tensor,
`<= 12 VALU/4w`, `plain5`/`plain6`/`plain7` removed — `plain8` only for
promoted outlier experts and protected projections), follow
[`docs/specs/hi2-v7.md`](specs/hi2-v7.md):

- Enforce real-text provenance (`real_text_calib == true`, zero synthetic QAD)
  and the `>= 524,288`-token MoE calibration floor (`>= 262,144` dense).
- Keep the optional `hi2v7_qad_delta.safetensors` overlay separate (`0` extra
  bytes in `HI2BLOB7`) and keep zero-byte frozen-code KL calibration **opt-in**
  until executed at or above the `>= 262,144` / `>= 524,288`-token floor.
- Gate releases on the normative **6-pillar verification suite** in
  [`docs/specs/hi2-v7.md` §9](specs/hi2-v7.md#9-normative-6-pillar-verification-suite)
  (including Pillar 3 MoE router top-k agreement & gate KL vs BF16).
