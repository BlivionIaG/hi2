# HI2 v6.0 / v6.1 (`hi2v6`) Normative Specification

**Status:** Normative for `BlivionIaG/hix2` (`feat/hi2-v6-spec`, Track 3 of `#57` + `#71` item 2, extended with HI2 v6.1 `blk_scale`)
**Primary Reference Checkpoint:** `BlivionIaG/Qwen4-35B-A3B-HI2-v6-4bpw` (`/home/chenco_adm/models/Qwen4-35B-A3B-hi2-v6-4bpw/`)
**Reference Software:** `vllm-hi2v6` (`hi2_v6_utils.py`, `hi2_v6_linear.py`, `hi2_v6_moe.py`, `csrc/rocm/hi2_v6_rdna2.cu`, `tests/quantization/test_hi2_v6_rdna2.py`)

---

## 1. Overview

HI2 v6.0 / v6.1 (`hi2v6`) is a `16 x 16` tiled weight-quantization format designed for Wave32 RDNA2 (`gfx1030`) and RDNA3 (`gfx1100`) GPUs with `0B` register-spill scratch and 100% coalesced SoA memory access for uniform-codec layers.

Key differences from HI2 v5.0 (`hi2v5`):

1. **16x16 tiles (`TILE_H_V6 = 16`, `TILE_W_V6 = 16`, 256 weights/tile)** replacing v5.0's 64-row scalar/LUT block layout (`ROW_GROUP_V5 = 64`).
2. **33 normative tile codecs (`code_id` 0..32)** spanning 1.50 to 8.00 bpw across two main classes:
   - **Trellis / `u24` families (`fam` 0..4):** 24-bit sliding coarse bit-stream mixed via 32-bit Galois/LCG multipliers (`__umul24` mod $2^{32}$) plus optional per-weight LSB-first fine bits (`f_bits` in `0..5`). Primary 4.00 bpw checkpoint codec is `cid = 9` (`u24_tri_f2_k4_d2`, 32 `int32` words/tile).
   - **Plain integer families (`fam` 5, 6, 7):** `plain6` (`cid = 22`, 48 words/tile, `[-31, +31]`), `plain8` (`cid = 23`, 64 words/tile, `[-127, +127]`, `-128` forbidden), `plain7` (`cid = 32`, 56 words/tile, `[-63, +63]`).
3. **`outer_svh` scale ordering & `SEED_ROW_V6`:**
   - Default `SEED_COL = 0x12345678` (`305419896`), `SEED_ROW_V6 = 0x9E3779B9` (`2654435769`) — note that v5.0 used `0x87654321`, whereas v6.0 adopts `0x9E3779B9` (matching `HIX2_SEED_ROW` in `abi/hix2_quant_abi.h`).
   - When `outer_svh = true` (default in v6.0), output Hadamard rotation `unrot_output_1d` runs **before** multiplying by `row_scale` (so in forward execution `row_scale` is applied *after* `unrot_output_1d`, whereas when `outer_svh = false`, `row_scale` is folded inside the GEMV/GEMM kernel before `unrot_output_1d`).
4. **Optional per-`(row, blk_k)` block scales in HI2 v6.1 (`format_version: "6.1"`):**
   - `hi2v6` linear and stacked MoE containers may carry an optional `<prefix>.hi2v6_blk_scale` (`float16`, shape `[R_total, K / blk_k]`) tensor, where `blk_k > 0`, `blk_k % rot_in == 0`, `K % blk_k == 0` (typically `blk_k = 128`), and every entry is a strictly positive finite FP16 multiplier.
   - Inside the K-loop, for block index `b = k / blk_k`, decoded `int8` weights `q_i8[r, k]` (and `int32` `sdot4`/`wmma` block accumulators) are multiplied by `half2float(blk_scale[r, b])` **before** applying `x_sc`, optional `rot_out` (`unrot_output_1d`), and `row_scale[r]`. When `blk_scale` is absent (`blk_scale_va == 0`), v6.0 kernels execute the zero-overhead fast path.
5. **Embedding / PLE row tables unchanged:** `embed_tokens` and `ple.ple_embedding.ngram_embedding` continue to use `hi2v5_row_i8` (`int8`) + `hi2v5_row_scale` (`float16`).

---

## 2. Configuration (`config.json`) Metadata

A valid HI2 v6.0 checkpoint declares inside `quantization_config`:

| Field | Required / Observed Value | Notes |
|---|---|---|
| `quant_method` | `"hi2"` | Must be `"hi2"`. |
| `format_version` | `"6.0"` (or `6`) / `"6.1"` | Older versions: `"4.0"`/`"4.1"` -> `.hi2_v4_1`, `"5.0"`/`5` -> `.hi2_v5_0`. **Any unknown version MUST fail with an explicit error (no silent downgrade).** |
| `blk_k` | positive integer, multiple of `rot_in` (e.g. `128`) | Optional in v6.1; when present, validates `hi2v6_blk_scale` block width `blk_k` (otherwise inferred from `K / blk_scale.shape[1]`). |
| `codebook` | `"u24_trellis"` | Normative codebook family for v6.0. |
| `requires` | array of codec names (e.g. `["plain8", "u24_tri_f2_k4_d2"]`) | Optional capability list; every named codec must belong to the 33 normative v6.0 codecs (`CODES_V6`). |
| `outer_svh` | `true` / `false` (default `true` for v6.0) | Controls whether `row_scale` sits outside (`true`) or inside (`false`) `unrot_output_1d` when `rot_out > 1`. |
| `profile` | string (e.g. `"quality"`) | Optional metadata preserved in config/pack. |
| `rot_in` | `128`, `256`, or `512` (default `128`) | Input FWHT tile size. |
| `rot_out` | `1` or `128` (default `1`) | Output FWHT tile size (`1` disables output rotation). |
| `col_seed` | `u32` (default `0x12345678` = `305419896`) | Sign-flip PRNG seed on input columns `K`. |
| `row_seed` | `u32` (default `0x9E3779B9` = `2654435769`) | Sign-flip PRNG seed on output rows `R`. |
| `transform` | `"fwht_1d"` | 1D Fast Walsh-Hadamard Transform. |
| `activation_quant` | `"pertok_sym_int8"` | Per-token symmetric `int8` activation quantization. |
| `row_table_quant` | `"int8row"` | Row-wise `int8` + `float16` scale for embedding/PLE tables. |
| `tile` | `[16, 16]` | Fixed `16 x 16` tile geometry. |
| `moe_layout` | `"stacked"` | Stacked expert tensors (`gate_up`, `down`). |
| `moe_stacks` | `{"down": ["down_proj"], "gate_up": ["gate_proj", "up_proj"]}` | Stacked MoE suffix mapping (`parts=2` for `gate_up`, `parts=1` for `down`). |

---

## 3. Safetensors Tensor Inventory

### 3.1 Dense Linear Layers (`[R, K]`, with `R % 16 == 0`, `K % 16 == 0`, `K % rot_in == 0`)

Let `n_rt = R / 16`, `n_kt = K / 16`, `n_tiles = n_rt * n_kt`. Tiles are ordered **row-major in tile coordinates** `(rt, kt)` where `rt in 0..n_rt`, `kt in 0..n_kt`, flat tile index `tid = rt * n_kt + kt`.

| Tensor Key Suffix | Dtype | Shape | Description |
|---|---|---|---|
| `<prefix>.hi2v6_codes` | `int32` | `[total_words]` | Concatenated little-endian 32-bit words for tiles `0..n_tiles-1`. |
| `<prefix>.hi2v6_tile_off` | `int32` | `[n_tiles + 1]` | Cumulative word offsets into `codes` (`tile_off[0] == 0`, `tile_off[n_tiles] == total_words`). |
| `<prefix>.hi2v6_tile_code_id` | `uint8` | `[n_tiles]` | Codec ID (`0..32`) for each tile `(rt, kt)`. |
| `<prefix>.hi2v6_row_scale` | `float32` | `[R]` | Per-output-row scale factor. |
| `<prefix>.hi2v6_cb3_a` | `int8` | `[8]` (optional) | Custom CB3_A table for `fam == 3` (`u24_p3sum`) tiles. |
| `<prefix>.hi2v6_cb3_b` | `int8` | `[8]` (optional) | Custom CB3_B table for `fam == 3` (`u24_p3sum`) tiles. |
| `<prefix>.hi2v6_blk_scale` | `float16` | `[R, K / blk_k]` (optional, v6.1) | Per-`(row, blk_k)` strictly positive finite FP16 block scales (`blk_k % rot_in == 0`, `K % blk_k == 0`). |

### 3.2 Stacked MoE Experts (`[E, parts, R_part, K]`)

In `Qwen4-35B-A3B-HI2-v6-4bpw`:
- `<layer>.mlp.experts.gate_up.hi2v6_*`: `parts = 2` (`part 0 = gate_proj`, `part 1 = up_proj`), `R_part = moe_intermediate_size` (e.g. `512`), `K = hidden_size` (`2048`).
- `<layer>.mlp.experts.down.hi2v6_*`: `parts = 1` (`down_proj`), `R_part = hidden_size` (`2048`), `K = moe_intermediate_size` (`512`).

Slice order is `(expert e in 0..E, part p in 0..parts)` -> `slice_idx = e * parts + p`:

| Tensor Key Suffix | Dtype | Shape | Description |
|---|---|---|---|
| `<prefix>.hi2v6_codes` | `int32` | `[total_words]` | Tile words across all `E * parts * n_rt * n_kt` tiles. |
| `<prefix>.hi2v6_tile_off` | `int32` | `[E * parts * n_rt * n_kt + 1]` | Cumulative word offsets into `codes`. |
| `<prefix>.hi2v6_tile_code_id` | `uint8` | `[E * parts * n_rt * n_kt]` | Codec ID (`0..32`) per tile. |
| `<prefix>.hi2v6_row_scale` | `float32` | `[E * parts * R_part]` | Row scales laid out `[E, parts, R_part]`. |
| `<prefix>.hi2v6_part_off` | `int32` | `[E * parts + 1]` | Cumulative row offsets (`slice_idx * R_part` when uniform). |
| `<prefix>.hi2v6_cb3_a` / `hi2v6_cb3_b` | `int8` | `[8]` or `[E * parts, 8]` (optional) | Custom CB3 tables. |
| `<prefix>.hi2v6_blk_scale` | `float16` | `[E * parts * R_part, K / blk_k]` (optional, v6.1) | Stacked per-`(row, blk_k)` positive finite FP16 block scales. |

### 3.3 Observed `Qwen4-35B-A3B-HI2-v6-4bpw` Codec Distribution

Auditing all 2,668 tensors across the 11 shards (`model-00001..00011.safetensors`) yields:
- **Dense linear & attention & shared-expert & `lm_head` layers:** `7,475,200` tiles, 100% `cid = 23` (`plain8`).
- **MoE `gate_up` and `down` stacked experts:** `125,829,120` tiles, 100% `cid = 9` (`u24_tri_f2_k4_d2`).
- **Embedding & PLE tables (`embed_tokens`, `ple_embedding.ngram_embedding.shard_k`):** `hi2v5_row_i8` (`int8`) + `hi2v5_row_scale` (`float16`).
- **Unquantized tensors (`bfloat16`/`float32`):** layer norms, `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `conv1d`, `A_log`, `dt_bias`, router weights, HC weights, and `mtp.*`.

---

## 4. Normative Codec Registry (33 Codecs, `cid` 0..32)

### 4.1 Family Identifiers

| `fam` | Name | Description |
|---|---|---|
| `0` | `u24_tri` | Triangular difference `(hi - lo) + fine_term` from 4-bit nibbles of `a = umul24(x, K0[p])`. |
| `1` | `u24_ih4s` | Two-stream sum-of-nibbles `pos(a) - neg(b) + fine_term` using `K0[p]` and `K1[p]`. |
| `2` | `u24_q2z` | Sum-of-nibbles `c(a) + (fw << 2) - 0x15` (`delta = 4`). |
| `3` | `u24_p3sum` | Two 3-bit SGPR codebook lookup sums `CB3_A[(bk>>5)&7] + CB3_B[(bk>>1)&7] + fine`. |
| `4` | `u24_p4sum` | Two 4-bit LUT codebook sums `CB4_A[(bk>>4)&15] + CB4_B[bk&15] + fine`. |
| `5` | `plain6` | Unpacked 6-bit biased (`+32`) integers in `[-31, +31]`, 48 words/tile (`-32` forbidden). |
| `6` | `plain8` | Raw signed `int8` integers in `[-127, +127]`, 64 words/tile (`-128` forbidden). |
| `7` | `plain7` | Unpacked 7-bit biased (`+64`) integers in `[-63, +63]`, 56 words/tile (`-64` forbidden). |

### 4.2 Complete Codec Table

| `cid` | Name | `n_words` | `ks_c` | `f_bits` | `fam` | `delta` | `bpw` | `sigma_c` | `default_g` | `hip_mode_id` | `cb_pct` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `u24_tri_k1p5` | 12 | 6 | 0 | 0 | 0 | 1.50 | 5.196 | 1.00 | 11 | 100 |
| 1 | `u24_tri_k2` | 16 | 8 | 0 | 0 | 0 | 2.00 | 5.196 | 1.00 | 1 | 100 |
| 2 | `u24_tri_k2p5` | 20 | 10 | 0 | 0 | 0 | 2.50 | 5.196 | 1.00 | 2 | 100 |
| 3 | `u24_tri_f1_k2p5` | 20 | 6 | 1 | 0 | 4 | 2.50 | 6.557 | 1.15 | 6 | 100 |
| 4 | `u24_tri_f1_k2p5_d6` | 20 | 6 | 1 | 0 | 6 | 2.50 | 7.937 | 1.15 | 8 | 100 |
| 5 | `u24_tri_f1_k2p75_d4` | 22 | 7 | 1 | 0 | 4 | 2.75 | 6.557 | 1.15 | 12 | 100 |
| 6 | `u24_tri_f1_k3_d3` | 24 | 8 | 1 | 0 | 3 | 3.00 | 6.000 | 1.15 | 7 | 100 |
| 7 | `u24_tri_f1_k3` | 24 | 8 | 1 | 0 | 6 | 3.00 | 7.937 | 1.15 | 3 | 100 |
| 8 | `u24_tri_k3` | 24 | 12 | 0 | 0 | 0 | 3.00 | 5.196 | 1.00 | 0 | 100 |
| 9 | `u24_tri_f2_k4_d2` | 32 | 8 | 2 | 0 | 2 | 4.00 | 6.856 | 1.25 | 13 | 100 |
| 10 | `u24_tri_f2_k4p25_d2` | 34 | 9 | 2 | 0 | 2 | 4.25 | 6.856 | 1.25 | 14 | 100 |
| 11 | `u24_ih4s_k3p5_d3` | 28 | 6 | 2 | 1 | 3 | 3.50 | 11.445 | 1.15 | 15 | 100 |
| 12 | `u24_ih4s_k3p5` | 28 | 6 | 2 | 1 | 4 | 3.50 | 12.649 | 1.15 | 4 | 100 |
| 13 | `u24_q2z_k4` | 32 | 8 | 2 | 2 | 4 | 4.00 | 7.681 | 1.20 | 5 | 100 |
| 14 | `u24_p3sum_k2` | 16 | 8 | 0 | 3 | 0 | 2.00 | 26.749 | 1.05 | 9 | 100 |
| 15 | `u24_p3sum_k2p75` | 22 | 7 | 1 | 3 | 16 | 2.75 | 31.169 | 1.15 | 16 | 100 |
| 16 | `u24_p3sum_k3` | 24 | 8 | 1 | 3 | 20 | 3.00 | 33.399 | 1.15 | 10 | 100 |
| 17 | `u24_p3sum_k3p25` | 26 | 9 | 1 | 3 | 16 | 3.25 | 31.169 | 1.20 | 17 | 100 |
| 18 | `u24_p3sum_k3p75` | 30 | 7 | 2 | 3 | 10 | 3.75 | 34.864 | 1.25 | 18 | 100 |
| 19 | `u24_p4sum_k3` | 24 | 8 | 1 | 4 | 20 | 3.00 | 37.901 | 1.15 | 19 | 100 |
| 20 | `u24_p4sum_k3p25` | 26 | 9 | 1 | 4 | 16 | 3.25 | 35.951 | 1.20 | 20 | 100 |
| 21 | `u24_p4sum_k4p25` | 34 | 9 | 2 | 4 | 10 | 4.25 | 39.205 | 1.30 | 21 | 100 |
| 22 | `plain6` | 48 | 0 | 0 | 5 | 0 | 6.00 | 17.900 | 1.00 | 0 | 100 |
| 23 | `plain8` | 64 | 0 | 0 | 6 | 0 | 8.00 | 73.320 | 1.00 | 0 | 100 |
| 24 | `u24_p3sum_f3` | 40 | 8 | 3 | 3 | 6 | 5.00 | 28.866 | 1.35 | 22 | 100 |
| 25 | `u24_p4sum_f3` | 40 | 8 | 3 | 4 | 8 | 5.00 | 36.447 | 1.25 | 23 | 100 |
| 26 | `u24_p3sum_f3_k5p25` | 42 | 9 | 3 | 3 | 6 | 5.25 | 34.605 | 1.40 | 24 | 125 |
| 27 | `u24_p4sum_f3_k5p25` | 42 | 9 | 3 | 4 | 8 | 5.25 | 36.447 | 1.30 | 25 | 100 |
| 28 | `u24_p3sum_f4` | 48 | 8 | 4 | 3 | 3 | 6.00 | 28.788 | 1.45 | 26 | 100 |
| 29 | `u24_p4sum_f4` | 48 | 8 | 4 | 4 | 4 | 6.00 | 36.337 | 1.35 | 27 | 100 |
| 30 | `u24_p3sum_f5` | 56 | 8 | 5 | 3 | 2 | 7.00 | 42.149 | 1.50 | 28 | 150 |
| 31 | `u24_p4sum_f5` | 56 | 8 | 5 | 4 | 2 | 7.00 | 36.309 | 1.40 | 29 | 100 |
| 32 | `plain7` | 56 | 0 | 0 | 7 | 0 | 7.00 | 36.660 | 1.00 | 0 | 100 |

### 4.3 Codebook & Multiplier Constants

```text
U24_K0 = (0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED)
U24_K1 = (0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3)

DEFAULT_CB3_A = (-38, -20, -10, -3,  3, 10, 20, 38)
DEFAULT_CB3_B = (-21, -11,  -5, -1,  1,  5, 11, 21)
DEFAULT_CB4_A = (-54, -40, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 40, 54)
DEFAULT_CB4_B = (-26, -18, -14, -10,  -7,  -5, -3, -1, 1, 3,  5,  7, 10, 14, 18, 26)
```

For `cb_pct != 100` (used by `cid=26` with `125` and `cid=30` with `150` when custom `cb3_a`/`cb3_b` are omitted), default CB3 tables scale as:
`scaled[i] = clamp(round(default[i] * (cb_pct / 100.0)), -127, 127)` using Python round-to-even (`round`).

---

## 5. Bit-Level Tile Decoding Specification

Each `16 x 16` tile holds 256 `int8` weights in row-major order `w[r, c]` (`r in 0..16`, `c in 0..16`), organized into `64` 4-element steps `t = 0..63`:
- Step `t` decodes 4 consecutive columns `[w[r, 4*p + 0], w[r, 4*p + 1], w[r, 4*p + 2], w[r, 4*p + 3]]` packed little-endian across byte lanes `lane = 0..3` of a `u32` word, where `r = t >> 2` and `p = t & 3`.

### 5.1 Plain Codecs (`fam` 5, 6, 7)

- **`plain8` (`fam == 6`, `n_words = 64`):**
  Word `t` (`0..63`) stores 4 raw signed `int8` lanes directly in `[-127, +127]`. Byte `-128` (`0x80`) is invalid in strict mode (`max(-127, v)` clamped when non-strict).
- **`plain6` (`fam == 5`, `n_words = 48`):**
  16 groups `g = 0..15` (one per tile row `g = r`) of 3 `u32` words `(w0, w1, w2)`. Unsigned biased-by-`+32` 6-bit lanes `u0..u3` (4 byte-lanes per phase `p=0..3`) unpack as:
  - `u0 = w0 & 0x3F3F3F3F`
  - `u1 = ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2)`
  - `u2 = ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4)`
  - `u3 = (w2 >> 2) & 0x3F3F3F3F`
  - Signed word: `q_w = (((u | 0x80808080) - 0x20202020) & 0xFFFFFFFF) ^ 0x80808080` (`-32` / `0xE0` is invalid).
- **`plain7` (`fam == 7`, `n_words = 56`):**
  8 groups `g = 0..7` (2 tile rows per group) of 7 `u32` words `ws[0..6]`. Biased-by-`+64` 7-bit lanes `u0..u7` unpack across `ws[0..6]` similarly and convert via `(((u | 0x80808080) - 0x40404040) & 0xFFFFFFFF) ^ 0x80808080` (`-64` / `0xC0` is invalid).

### 5.2 Trellis `u24` Codecs (`fam` 0..4)

Let `wc = (64 * ks_c + 31) // 32` be the number of coarse `u32` words, `bc = 64 * ks_c` be total coarse bits, and `wf = words[wc:]` be the fine words (`n_words - wc` words = `8 * f_bits` words).

1. **Coarse 24-bit sliding window (`x`):**
   Bits inside `words[0..wc]` are indexed **big-endian within each 32-bit word**:
   `stream_bit(pos) = (words[idx >> 5] >> (31 - (idx & 31))) & 1`, where `idx = pos mod bc` (wrapping around `0..bc-1`, so `t = 0` wraps into the tail of `words[0..wc]`).
   For step `t`, the 24-bit unsigned state `x` (`0 <= x < 2^24`) ends at bit `end_pos = (t + 1) * ks_c`:
   $$x_t = \sum_{j=0}^{23} \text{stream\_bit}(\text{end\_pos} - 24 + j) \cdot 2^{23 - j}$$
   Note that when `ks_c == 8` (including `cid = 9`), `wc = 16` (`1` word per row `r`, shift-register `prev` initialized to `words[15]`), and every phase `p = 0..3` simply shifts in the next MSB byte of `words[r]` via `v_perm_b32`.

2. **Fine bits (`fw`):**
   Fine bits are packed **per-byte-lane LSB-first** across consecutive bytes of `wf`. For step `t` (`bit_pos = t * f_bits`, `wi = bit_pos >> 3`, `sb = bit_pos & 7`, `lo_b = min(f_bits, 8 - sb)`):
   $$fw_t = \left((wf[\text{wi}] \gg \text{sb}) \,\&\, \text{mask}(\text{lo\_b})\right) \;\big|\; \left((wf[\text{wi}+1] \ll \text{lo\_b}) \,\&\, (\text{mask}(f\_bits - \text{lo\_b}) \ll \text{lo\_b})\right)$$
   where `mask(b) = ((1 << b) - 1) * 0x01010101`.
   When `f_bits = 2` (as in `cid = 9`), `wf` has 16 words (`1` per row `r`), and `fw_t = (wf[r] >> (2 * p)) & 0x03030303`.

3. **24-bit Trellis Mixing & Per-Family Reconstruction:**
   With phase `p = t & 3`, let:
   $$a = (x_t \cdot U24\_K0[p]) \bmod 2^{32}, \qquad sym = (1 \ll f\_bits) - 1, \qquad bias\_asym = 1 \ll (f\_bits - 1) \text{ if } f\_bits \ge 3$$
   - **`fam == 0` (`u24_tri`, e.g., `cid = 9`):**
     - `hi = (a >> 4) & 0x0F0F0F0F`, `lo = a & 0x0F0F0F0F`
     - `hi_t = (hi + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF`
     - `lo_t = (lo + (delta * sym) * 0x01010101) & 0xFFFFFFFF`
     - `qw = (hi_t - lo_t) ^ 0x80808080` (4 packed `int8` lanes)
     - **Fast algebraic identity for `cid = 9` (`delta = 2`, `f_bits = 2`, `2*delta = 4`, `delta*sym = 6`):**
       `qw = ((hi + (fw << 2) + 0x7A7A7A7A) - lo) ^ 0x80808080` (exactly 5 ALU instructions for 4 `int8` weights).
   - **`fam == 1` (`u24_ih4s`):**
     - `b = (x_t * U24_K1[p]) & 0xFFFFFFFF`
     - `pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)`
     - `neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)`
     - `qw = ((pos + fw * (2 * delta) + 0x80808080) - (neg + (delta * sym) * 0x01010101)) ^ 0x80808080`
   - **`fam == 2` (`u24_q2z`, `cid = 13`):**
     - `c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)`
     - `r_w = (c + (fw << 2)) & 0xFFFFFFFF`
     - `qw = ((r_w | 0x80808080) - 0x15151515) ^ 0x80808080`
   - **`fam == 3` (`u24_p3sum`) and `fam == 4` (`u24_p4sum`):**
     For each byte lane `l in 0..3`, `bk = (a >> (8*l)) & 0xFF`, `f_l = (fw >> (8*l)) & 0xFF`:
     - `fam == 3`: `base = CB3_A[(bk >> 5) & 7] + CB3_B[(bk >> 1) & 7]`
     - `fam == 4`: `base = DEFAULT_CB4_A[(bk >> 4) & 15] + DEFAULT_CB4_B[bk & 15]`
     - If `f_bits >= 3`: `val = base + delta * (f_l - bias_asym)`
     - Else if `f_bits > 0`: `val = base + delta * (2 * f_l - sym)`
     - Output clamped to `[-127, 127]`.

---

## 6. Exact FP64 Dequantization & Forward Semantics

### 6.1 Dequantization Equation (`dequantize_linear_v6`)

Given integer decoded matrix $Q \in [-127, 127]^{R \times K}$ (converted to `float64`) and `row_scale` $s \in \mathbb{R}^R$ (converted to `float64`):

1. **Row scale & optional `rot_out` (`rot_out in {1, 128}`):**
   Let $\mathrm{UnrotOut}(M)$ apply normalized `rot_out`-sized FWHT across the row dimension (acting on $M^T$ then transposing back) followed by elementwise multiplication by row sign vector $\mathrm{sgn}(R, \text{row\_seed}, \text{row\_off})$.
   - If `outer_svh == true`:
     $$W_1 = \begin{cases} \mathrm{UnrotOut}(Q) & \text{if } \text{rot\_out} > 1 \\ Q & \text{otherwise} \end{cases}, \qquad W_2 = W_1 \odot s[:, \text{None}]$$
   - If `outer_svh == false`:
     $$W_1 = Q \odot s[:, \text{None}], \qquad W_2 = \begin{cases} \mathrm{UnrotOut}(W_1) & \text{if } \text{rot\_out} > 1 \\ W_1 & \text{otherwise} \end{cases}$$

2. **Input FWHT & Column Sign Flips (`rot_in in {128, 256, 512}`):**
   $$W = \mathrm{FWHT}_{\text{rot\_in}}(W_2) \odot \mathrm{sgn}(K, \text{col\_seed}, \text{col\_off})[\text{None}, :]$$
   where:
   $$\mathrm{sgn}(L, \text{seed}, \text{off})[j] = \begin{cases} -1.0 & \text{if } (((\text{seed} \oplus (j + \text{off})) \cdot 2654435761) \gg 31) \neq 0 \\ +1.0 & \text{otherwise} \end{cases}$$
   and $\mathrm{FWHT}_T(Z)$ applies the orthogonal Walsh-Hadamard transform scaled by $1/\sqrt{T}$ along contiguous blocks of size $T$.

### 6.2 Forward Pass Equivalence ($y = x W^T$)

Because $\mathrm{FWHT}$ and $\mathrm{sgn}$ are orthogonal and symmetric:
1. Rotate & quantize input activation $x \in \mathbb{R}^{M \times K}$:
   - $x_{\text{rot}} = \mathrm{FWHT}_{\text{rot\_in}}\!\left(x \odot \mathrm{sgn}(K, \text{col\_seed}, \text{col\_off})\right)$
   - Per-token symmetric `int8` (`a8_pertok`): $a_m = \max_k |x_{\text{rot}}[m, k]|$, $sc_m = a_m / 127.0$, $q_x[m, k] = \mathrm{clamp}(\mathrm{round}(x_{\text{rot}}[m, k] / sc_m), -127, 127)$.
2. Integer tiled GEMV/GEMM (`sdot4_i8` / `v_dot4_i32_i8`):
   - Compute $acc[m, r] = \sum_{k=0}^{K-1} q_x[m, k] \cdot Q[r, k]$ in `int32`.
   - **Row-scale placement:**
     - If `rot_out == 1` **or** `outer_svh == false`: fold $y_{\text{pre}}[m, r] = acc[m, r] \cdot sc_m \cdot s[r]$ inside the GEMV/GEMM epilogue; then apply $\mathrm{UnrotOut}(y_{\text{pre}})$ if `rot_out > 1`.
     - If `rot_out > 1` **and** `outer_svh == true`: write $y_{\text{pre}}[m, r] = acc[m, r] \cdot sc_m$ (skip `row_scale` in GEMV/GEMM), apply $\mathrm{UnrotOut}$, and multiply by $s[r]$ after unrotation!

---

## 7. `.hix2pack` v6 & `HI2BLOB3` Binary Layout

### 7.1 `.hix2pack` Flags & Tensor Naming

- `src/loader/hix2pack.zig`: add `PACK_FLAG_HI2_V6: u32 = 128`.
- Model-level metadata (`metadata_json` in `.hix2pack`) records `format_version="6.0"`, `outer_svh`, `codebook`, `rot_in`, `rot_out`, `col_seed`, `row_seed`, `profile`.
- Quantized matrix entries in `.hix2pack` for HI2 v6.0 layers carry suffix `.hi2v6blob` (replacing `.hi2v5blob`).
- **TP / EP Slicing Rules:**
  - Linear row slicing `[r_lo, r_hi)` MUST align to `TILE_H_V6 = 16`. If `rot_out > 1`, `r_lo` and `r_hi` must also align to `rot_out` (`128`), and `row_off = r_lo` is preserved in the descriptor.
  - Linear & MoE `w2` K-slicing `[k_lo, k_hi)` MUST align to `rot_in` (`128`/`256`/`512`), which is always a multiple of `TILE_W_V6 = 16`, with `col_off = k_lo`.
  - MoE `w13` row slicing slices each part (`gate`, `up`) over `[lo, hi)` aligned to `16` (`parts = 2`).
  - Merged/fused row-partitioned projections (`qkv_proj`, `gate_up_proj`, GDN `in_proj_*`) concatenate per-part tile spans along `rt` and `row_scale`.

### 7.2 `HI2BLOB3` Device Blob Format

Magic: `"HI2BLOB3"` (8 bytes). Fixed 128-byte header (`Hi2V6BlobHeader` in `src/loader/hi2_v6.zig`), with 64-byte aligned slabs:

| Offset | Type | Field | Description |
|---:|---|---|---|
| `0` | `[8]u8` | `magic` | `"HI2BLOB3"` |
| `8` | `u32` | `num_slices` | Number of slices (`1` for dense, `E * parts` for stacked MoE). |
| `12` | `u32` | `r_slice` | Output rows per slice (`R` for dense, `R_part` for MoE). |
| `16` | `u32` | `k_pad` | Input dimension `K` (multiple of `16` and `rot_in`). |
| `20` | `i32` | `uniform_cid` | Common codec ID (`0..32`) if all tiles across all slices share one codec; `-1` if mixed. |
| `24` | `u32` | `n_words` | `spec.n_words` if `uniform_cid >= 0`; `0` if mixed. |
| `28` | `u32` | `flags` | Bit `0`: `1` = SoA (`uniform_cid >= 0`), `0` = AoS; Bit `1`: `has_cb3`; Bit `2`: `outer_svh`; Bit `4` (`0x10`): `has_blk_scale` (v6.1). |
| `32` | `u64` | `codes_off` | Byte offset to weight code slab (`64B`-aligned). |
| `40` | `u64` | `tile_off_off` | Byte offset to `tile_off` slab (`0` in SoA mode). |
| `48` | `u64` | `tile_cid_off` | Byte offset to `tile_code_id` slab (`0` in SoA mode). |
| `56` | `u64` | `row_scale_off` | Byte offset to `float32[num_slices * r_slice]` row scales. |
| `64` | `u64` | `cb3_words_off` | Byte offset to `cb3_words` (`0` when `flags & 2 == 0`). |
| `72` | `u64` | `slice_codes_off_off` | Byte offset to `uint64[num_slices]` AoS per-slice base word offsets (`0` in SoA). |
| `80` | `u64` | `total_words` | Total `uint32` words across `codes` slab. |
| `88` | `u16` | `rot_in` | Input FWHT block size (`128`/`256`/`512`). |
| `90` | `u16` | `rot_out` | Output FWHT block size (`1` or `128`). |
| `92` | `u32` | `col_seed` | Input sign-flip PRNG seed (default `0x12345678`). |
| `96` | `u32` | `row_seed` | Output sign-flip PRNG seed (default `0x9E3779B9`). |
| `100` | `u32` | `col_off` | Global K-shard offset for `col_seed`. |
| `104` | `u32` | `row_off` | Global R-shard offset for `row_seed`. |
| `108` | `u32` | `blk_k` | Block-scale width (`0` when `flags & 0x10 == 0`). |
| `112` | `u64` | `blk_scale_off` | Byte offset to `float16[num_slices, r_slice, k_pad / blk_k]` (`0` when `flags & 0x10 == 0`). |
| `120` | `[8]u8` | `_pad` | Zero padding to `128` bytes. |

Payload slabs (`64B`-aligned):
- **Uniform SoA (`flags & 1 != 0`):**
  - `codes`: `uint32[num_slices, n_rt, n_words, n_kt]` (each `k`-tile word `w` across `kt = 0..n_kt-1` is contiguous!).
  - `row_scale`: `float32[num_slices, r_slice]`.
  - Optional `cb3_words`: `uint32[num_slices, 4]` (`cb3_a[0..7]` in words `0..1`, `cb3_b[0..7]` in words `2..3`) when `flags & 2 != 0`.
- **Mixed AoS Fallback (`flags & 1 == 0`):**
  - `codes`: `uint32[total_words]`
  - `tile_off`: `uint32[num_slices * n_rt * n_kt + 1]`
  - `tile_code_id`: `uint8[num_slices * n_rt * n_kt]`
  - `slice_codes_off`: `uint64[num_slices]`
  - `row_scale`: `float32[num_slices, r_slice]`
  - Optional `cb3_words`: `uint32[num_slices, 4]`.

---

## 8. RDNA2 / RDNA3 Wave32 Kernel Contract

1. **ISA & Portability Rules:**
   - Must compile cleanly to both `gfx1030` (RDNA2) and `gfx1100` (RDNA3) via `hix2_rdna.h` (`sdot4_i8` abstracting `__builtin_amdgcn_sdot4` on `gfx1030` vs `__builtin_amdgcn_sudot4` / `sdot4_i8` on `gfx1100`) and `hix2_wmma.h` (`hix2_wmma_i32_s8` for `16x16x16` Wave32 WMMA on `gfx1100` GEMM/grouped-GEMM).
   - Must pass `zig build isa-audit -Doptimize=ReleaseFast -Dgpu-arch=both`:
     - **`0B` scratch (`sgpr` / `vgpr` spill = 0)** on every kernel.
     - **Zero `flat_load_` / `flat_store_`** instructions (use `G_PTR` / `G_CPTR` global address-space pointers).
   - Wavefront size: Wave32 (`32` threads/wave; `32` threads/block for GEMV, `64` threads/block = 2 waves for GEMM).

2. **Decode GEMV (`M <= 8`):**
   - **Uniform `u24` `vec4_soa` fast path (`ks_c == 8`, `f_bits <= 2`, including `cid=9` `u24_tri_f2_k4_d2`):**
     Zero LDS weight tables; coalesced `n_kt`-strided `uint32` weight word loads across threads; shifts `prev` across `r` via `v_perm_b32`; 4x `sdot4_i8` per phase.
   - **Uniform `plain8` (`cid=23`) path:**
     Zero-overhead `int8` byte loads + `sdot4_i8` (prequantized W8A8 path).
   - **Uniform `u24` general SoA & Mixed-codec generic fallbacks:**
     Full 33-codec device decoder covering all `fam in 0..7` (`plain6/7/8`, `u24_tri`, `u24_ih4s`, `u24_q2z`, `u24_p3sum`, `u24_p4sum`).

3. **Prefill & MoE Grouped GEMM (`M > 8`):**
   - `BM = 32` (`hix2_v6_gemm_a8`) and `BM = 16` (`hix2_v6_gemm_a8_bm16`) x `BN = 64` output rows (`4 rt`) x `BK = 256` (`16 kt`) LDS-tiled GEMM for both uniform SoA and mixed-codec generic paths, using `sdot4_i8` on `gfx1030` and `hix2_wmma_i32_s8` (`16x16x16` Wave32 `iu8`) under `#if defined(HIX2_RDNA3)` on `gfx1100`.
   - MoE routed decode and prefill reuse `hix2_moe_sort_tiles_prefill` (`sorted_ids` + `cta_info`), `hix2_v5_fwht_quant_i8` (`pertok_sym_int8` + FWHT-`{128,256,512}`), and `hix2_v5_unrot_out_128` (plus optional post-unrot `row_scale` multiplication via `hix2_v6_mul_row_scale` when `outer_svh && rot_out > 1`).
