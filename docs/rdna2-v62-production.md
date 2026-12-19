# HI2 v6.2 Production Specification

Status: **normative**. This file replaces the previous production notes.
Format: **HI2 v6.2 only**. HI2 v5.0, v6.0 and v6.1 are legacy/read-only.

## 1. Objective

HI2 exists to minimize **decode cost** at a fixed quality and size.

- Encode time is not a constraint.
- Decode cost is measured in **VALU per 4 weights**.
- The maximum allowed decode cost is **12 VALU/4w**.
- 17-VALU codecs are not used.
- A codec is never selected because it encodes faster.

## 2. Wire and decode rules

- Production checkpoints use `format_version: "6.2"`.
- One tensor uses **one codec id**; no intra-tensor codec mixing.
- Exact widths only. Fractional widths are not encoded inside a tensor.
- Each 4-weight group decodes with one codec lookup and one `__umul24`-class path; no per-weight branch.
- Slim container is normative:
  - `hi2v6_tile_off` absent;
  - one `hi2v6_tile_code_id` per 16-row strip;
  - readers must still accept the full layout.
- `blk_scale` is **not emitted** in this revision. Decode uses `row_scale` only.
- Readers may read legacy `blk_scale` checkpoints, but writers must not produce them under this spec.

### Writer rules

A conforming writer MUST:

1. Emit `format_version: "6.2"` and the slim layout.
2. Select the codec id from the table in Section 3 by exact width; never by
   name, encoder speed, nearest-neighbour lookup, or runtime cost above 12 VALU.
3. Refuse unsupported widths, including 5.50, 5.75, 7.00 and 6.25–7.75.
4. Write exactly one `hi2v6_tile_code_id` per 16-row strip, and every strip of
   a tensor MUST contain the same codec id.
5. Write `hi2v6_tile_off` as absent.
6. Write `row_scale` for every row and MUST NOT write `blk_scale`.
7. Write code words only in the layout and width defined by the selected codec;
   `sum(n_words)` across strips MUST equal the tensor code size.
8. Refuse any tensor with mixed codec ids, a fractional width, an unknown codec
   id, or a codec above 12 VALU/4w.
9. Emit no `v6_profile`, `fast`, `quality`, or equivalent selection field.
10. Run QAD before publishing; the published `row_scale`, LUTs and
    `scale_mult` MUST be the post-QAD values, while every trellis code word
    remains byte-identical to the PTQ encoding.
11. Publish a QAD report covering every quantized tensor.
12. Keep Engram and MTP tensors out of the body checkpoint.

A file that violates any rule above is invalid, even if it decodes.

## 3. Codec table

Exactly one codec per width. No alternatives and no fast/quality profile.

| bpw | Codec | VALU/4w |
|---:|---|---:|
| 2.00 | `u24_tri_k2` | 7 |
| 2.25 | `u24_tri_k2p25` | 7 |
| 2.50 | `u24_tri_k2p5` | 7 |
| 2.75 | `u24_tri_f1_k2p75_d4` | 10 |
| 3.00 | `u24_tri_f1_k3_d3` | 10 |
| 3.25 | `u24_p3sum_k3p25` | 12 |
| 3.50 | `u24_p3sum_k3p5` | 10 |
| 3.75 | `u24_p3sum_k3p75` | 10 |
| 4.00 | `u24_tri_f2_k4_d2` | 10 |
| 4.25 | `u24_tri_f2_k4p25_d2` | 10 |
| 4.50 | `u24_tri_f2_k4p5_d2` | 10 |
| 4.75 | `u24_tri_f2_k4p75_d2` | 10 |
| 5.00 | `u24_p3sum_f3` | 12 |
| 5.25 | `u24_p3sum_f3_k5p25` | 12 |
| 6.00 | `u24_p3sum_f4` | 12 |
| 8.00 | `plain8` | 0 |

Not supported in this revision:

- 5.50, 5.75 and 7.00;
- 6.25 through 7.75;
- `plain5`, `plain6`, `plain7` as production codecs;
- any 17-VALU codec.

`3.25`, `3.50` and `3.75` are single-family anchors. They exist because no
same-size alternative is registered. Replacing one requires a new revision and
a measured receipt.

## 4. Encoder and QAD

- Encoder time is unconstrained.
- Full QAD is mandatory for every quantized tensor.
- `--no-qad`, `--qad` fast presets, short calibration and data-free nearest
  quantization are forbidden for production.
- QAD may train row scales, codebook LUTs and `scale_mult`; these do not add
  decode work.
- No `fast`/`quality` profile switch exists. There is one production path.
- Any encoder-side quality lever is allowed if decode cost and wire format stay
  unchanged: larger Viterbi beams, full candidate search, scale search,
  activation-weighted objectives and additional QAD steps.

## 5. Production package: DSV4.1-Flash-1214 at 2.8 bpw

- File target: **2.80 ± 0.005 bpw**.
- Routed-expert mean: **2.737 bpw**.
- Routing-weighted expert width: **≤ 2.89 bpw**.

Non-expert policy:

| Part | Policy |
|---|---|
| Attention / shared projections | `plain8` |
| Embedding / LM head | BF16 |
| Norms / router / gates | BF16 |
| Vision / aligner | BF16, unchanged |
| MTP | Excluded from this run |
| Engram / ngram | Excluded from this run |

Expert policy:

- Every expert gets one exact codec from the table above.
- Edge layers (first and last two) use **3.50 bpw**.
- Middle layers are allocated by measured routing mass and sensitivity.
- No expert uses a fractional width.
- The 2.8 average comes from mixing exact widths across experts, not from
  mixing codecs inside a tensor.

## 6. Execution order

1. Build the body-only source view; exclude Engram and MTP.
2. Quantize the body with the table and the expert allocation.
3. Verify tensor coverage, codec ids, widths and A8 decode dispatch.
4. Copy tokenizer, config and vision assets; checksum them.
5. Delete the source body weights.
6. Run full QAD from the PTQ checkpoint and the full calibration corpus.
7. Run final quality, coverage and no-Engram/no-MTP checks.

## 7. Acceptance

A production checkpoint is valid only if all are true:

- `format_version: "6.2"`;
- every quantized tensor uses exactly one codec id from the table and has no
  intra-tensor mix;
- maximum decode cost is `≤ 12` VALU/4w and no selected codec is 17 VALU;
- file bpw is `2.80 ± 0.005`;
- routed-expert mean is `2.737` and routing-weighted width is `≤ 2.89`;
- every quantized tensor has a QAD report;
- Engram and MTP tensors are absent from the body checkpoint;
- attention/shared use `plain8`, embeddings/head/vision/static use BF16;
- no source-body weights are required to load or run QAD;
- no `fast`/`quality` profile field is emitted or consumed.

## 8. Production package: Mistral-5-Nano (NemoChonk-95B-A7B) at 3.90 bpw

- **Target body quantized rate**: **3.90 ± 0.01 bpw** (`plain8` non-expert linear projections at `8.00 bpw` / `0 VALU/4w` + `u24_p3sum_k3p75` routed MXFP4 experts at `3.75 bpw` / `10 VALU/4w`).
- **Source format**: `consolidated.safetensors.index.json`, `params.json`, `tekken.json` (Tekken v15).
- **Scale hygiene**: source `*.qscale_weight` metadata describes already-unscaled BF16 weights (`max/448`) and is dropped without scaling.
- **MTP separation (Rule 12)**: `mtp_*` tensors are excluded from main shards and written to companion `mtp.safetensors`.
- **Execution**: Stage 1 PTQ via `hi2-zig quantize-model ... --target-bpw 3.75 --eight-bit-roles --blk-k 0 --gpus 0..7 --qad 0 --allow-nonproduction`, followed by Stage 2 QAD via `hi2-zig qad-mistral5` over `>= 524,288` real Tekken-tokenized calibration tokens.
