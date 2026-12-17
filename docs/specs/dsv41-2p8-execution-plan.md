# DSV4.1-Flash-1214 HI2 v6.2 2.8 bpw execution plan

Status: **planning / measurement in progress**. No production PTQ or QAD is
running. This file is an execution plan, not the final normative codec table.
The final table is frozen only after the tri-vs-p3sum measurement matrix lands
at `docs/tri-vs-p3sum-matrix-2026-12-16.md`.

This plan covers:

1. the measurement gate;
2. the exact production codec-spec freeze;
3. the per-expert 2.8 bpw distribution;
4. body-only PTQ;
5. source-weight deletion;
6. QAD from the PTQ checkpoint with the full 67 MB corpus;
7. final verification and commit.

## 0. Non-negotiable rules

- **No codec decision before the matrix.** PPL is the veto metric at PTQ; KL ranks
  codecs that pass PTQ PPL; Top-1 is a guard; SQNR is diagnostic.
- **No PTQ before the final table is frozen.**
- **No source deletion before PTQ verification.**
- **No QAD without the full calibration corpus.**
- **No production checkpoint without a QAD report.**
- **No fractional production width.** Every tensor uses one exact anchor
  codec. A 2.8 file average is produced by different experts using different
  exact widths, not by a fractional codec inside a tensor.
- **No intra-tensor codec mixing.** One codec id per tensor; the current wire
  format cannot decode mixed codecs inside one tensor.
- **No engram in this run.** Engram/ngram tensors are excluded from the body
  source view and are not quantized here.
- **No MTP in the core run.** MTP is excluded. It can be added only as a
  separate, measured lane.
- **No original BF16 body is required for QAD.** QAD trains against the dense
  snapshot of the current PTQ layer; source weights are deleted first.
- **No stage mixing in reports.** PTQ, QAD, and A16 numbers must be labeled and
  must never be compared as if they were the same measurement.
- **Encoder speed is not a codec-selection criterion.** The only cost axis is
  **decode VALU per 4 weights**. A codec is never chosen, or rejected, because
  its encoder is faster. Encoder time may be spent freely on larger Viterbi
  beams, codec searches, scale/LUT search, and full QAD.
- **The retired `fast` / `quality` v6 profile split is invalid.** `fast` meant
  faster *encoding*, not faster decoding, and is not a production profile.
  There is one production quality path.
- **QAD is decoder-neutral.** Row scales, codebook LUTs and `scale_mult` may be
  trained heavily at encode time because they do not add decode work. Full QAD
  is mandatory; no `fast` QAD preset, no `--no-qad`.

## 1. Measurement gate

Input: the subagent matrix at
`docs/tri-vs-p3sum-matrix-2026-12-16.md` and its JSON.

Required rows:

- every exact width from 2.00 to 6.00 in 0.25 steps, plus 8.00;
- current selected codec and every same-size tri/p3sum variant under
  17 VALU/4w;
- **PTQ-only**, A8 pertok, same LFM3-1.7B protocol; QAD is applied after selection, not per codec;
- SQNR mean/1%-tile/error kurtosis/coordinate spread, KL, PPL, Top-1, VALU, explicitly `stage=PTQ/A8`.

Acceptance:

- Every cell is either measured or explicitly `blocked`.
- No estimated or interpolated quality values.
- The final codec at each exact width is the candidate that passes the PTQ
  PPL veto and has the best KL; Top-1 must not contradict the choice without a
  written exception.
- If no candidate passes, the width is not used in the distribution.

Output: a frozen anchor table with one codec id, codec name, VALU, and measured
quality per exact width. The table is copied into the final spec.

## 2. Final production spec freeze

Create or replace the normative production spec at
`docs/rdna2-v62-production.md` after the matrix. It MUST contain, with no
“profile”, “mode”, or optional interpretation:

- exact anchor table (bpw, codec name, codec id, words/tile, VALU/4w);
- exact anchor-selection rule;
- one-codec-per-tensor rule;
- per-expert allocation formula and budget accounting;
- PTQ, source-deletion, and QAD order;
- QAD corpus path and coverage;
- accepted non-expert lanes;
- file-level rate and route-weighted rate definitions;
- rejection rules for missing widths or missing measurements;
- commit and verification requirements.

The final spec is committed only after the table and all sections are
unambiguous. Codec code, tests, and spec go in the same reviewed commit when
possible; model weights are never committed.

## 3. Per-expert 2.8 bpw distribution

Target: **file-level 2.80 bpw** with the routed-expert mean at **2.737 bpw**
and the routing-weighted expert width at **≤ 2.89 bpw**. The exact numbers are
recomputed from the final non-expert lanes and printed by the allocator; the
plan is valid only if the computed file level is 2.80 ± 0.005 bpw.

### 3.1 Fixed non-expert lanes

These are not part of the expert allocator and MUST NOT be lowered to buy
expert budget:

| Part | Lane |
|---|---|
| Attention / MLA / indexer / compressor | `plain8` (8.0 bpw) |
| Shared expert | `plain8` (8.0 bpw) |
| Embedding and lm_head | BF16 |
| Router, gate, norms, biases, hc, attention sinks | BF16 or source dtype |
| Vision and aligner | BF16, retained |
| MTP | excluded |
| Engram / ngram | excluded |

Rationale: attention and the always-on shared expert are quality-critical and
small relative to the expert body; embeddings/head and static tensors are tiny.
Lowering them saves little and increases visible damage.

### 3.2 Expert ladder

The ladder is exactly the measured exact anchors from Section 1. No codec is
added or removed by an external script.

Allocator floor: the cheapest measured codec that passes the quality gate at
the lowest acceptable width, normally **2.00 or 2.50**. Ceiling: **5.00** for
the general middle layers. **6.00/8.00 are not default expert widths**; they
are allowed only for explicitly listed, measured exceptions.

Quality tiers:

- **Edge layers 0–1 and 38–39:** **3.50 bpw** exact, unless the matrix rejects
  the 3.50 codec; then use the nearest measured anchor above it.
- **Middle layers 2–37:** allocator-selected exact widths.
- **Sensitive experts:** higher width only when the sensitivity trace supports
  it and the route-weighted cap is not exceeded.
- **Cold experts:** may fall to the floor, but only after the route-weighted
  cap is satisfied and the held-out quality gate passes.

### 3.3 Inputs

The allocator MUST consume:

- per-layer, per-expert routing mass from a real calibration trace;
- per-layer, per-expert sensitivity (output MSE/KL increase under expert
  perturbation, or a documented equivalent);
- the final codec table;
- the non-expert lane sizes.

The score is `routing_i * sensitivity_i`, as in the native allocator. Raw
routing alone is not a quality signal and MUST NOT be used as the sole score.

### 3.4 Allocator procedure

1. Start every expert at the floor.
2. Greedily buy the next exact width step with the best marginal quality gain
   per byte.
3. Enforce `route_cap = target_expert_mean + 0.15`; downgrade the expert with
   the smallest quality loss per route-weighted bit saved.
4. Re-spend freed budget only on low-routing experts.
5. Emit `expert_plan.json` and the `name=width` bpw map.
6. Recompute and print:
   - unweighted expert mean;
   - routing-weighted expert width;
   - full file bpw including non-expert lanes;
   - share and routing share per width.

The plan is rejected if the computed file bpw is not 2.80 ± 0.005, if any
expert width is not an exact measured anchor, or if the route-weighted width
exceeds 2.89.

### 3.5 Distribution acceptance

Before PTQ, the plan must report:

- held-out KL/Top-1 on code, tools, multilingual, math, and science;
- decode ITL and prefill TTFT versus a uniform-width control;
- route-shift check on a second calibration domain;
- per-width share and routing share.

No PTQ is started until these are recorded.

## 4. PTQ

### 4.1 Source view

Build a body-only source view from the read-only HF snapshot:

- include all body tensors: routed experts, attention/MLA/indexer/compressor,
  shared expert, router, norms, hc, embeddings, head, vision, aligner;
- exclude Engram/ngram tensors;
- exclude MTP;
- copy `config.json`, tokenizer files, chat template, and generation config;
- never modify the HF cache snapshot.

### 4.2 Encode

Run PTQ with:

- the frozen codec table;
- the per-expert `bpw_map`/plan;
- attention/shared `plain8`;
- embeddings/head/static/vision raw BF16;
- `blk_scale` per the final codec rule (off below 3.0; on only where the spec
  enables it);
- no QAD during PTQ;
- no engram;
- no MTP.

### 4.3 PTQ verification

PTQ is accepted only if all are checked and stored:

- every quantized tensor has codes, tile ids, and row scale;
- tensor count and source-tensor coverage match the body view;
- no `engram` or `ngram` tensor exists in the output;
- every expert width is an exact anchor from the plan;
- the actual encoded bpw matches the allocator’s prediction;
- the output loads and produces finite logits for a smoke prompt;
- tokenizer/config/vision files are present;
- a PTQ manifest records commands, code commit, plan hash, and coverage.

## 5. Source deletion

Source weights may be deleted only after Section 4.3 passes and the output
checkpoint has been backed up on a different filesystem.

Delete:

- the writable body-source copy;
- any intermediate shards or symlinks created only for PTQ;
- the HF source snapshot only if it is a private copy owned by this run and
  the user has approved deleting it.

Never delete:

- the finished PTQ checkpoint;
- config/tokenizer/vision files;
- the QAD calibration corpus;
- the QAD report path;
- the plan/manifest.

After deletion, the QAD pass MUST be able to run with **no original body
weights present**.

## 6. QAD

Run QAD on every quantized tensor from the PTQ checkpoint:

```bash
qad-dsv41 \
  --checkpoint <PTQ checkpoint> \
  --calib ~/models/dsv41-calib/corpus-curated-real.txt \
  --heldout <disjoint held-out slice> \
  --report <QAD report JSON>
```

Rules:

- full `corpus-curated-real.txt` (67,171,655 bytes) or a superset preserving
  all categories;
- no short calibration, no synthetic activations, no `--no-qad`;
- teacher targets from the dense snapshot of the current PTQ layer;
- only `row_scale`, `scale_mult`, norms, and enabled `cb3` LUTs are trained;
- trellis codes are frozen;
- all quantized tensors are covered;
- the report includes per-tensor coverage, bpw, stage, calibration hash, and
  held-out metrics.

QAD is rejected if coverage is incomplete, if any tensor was skipped, or if
the report lacks the held-out metrics.

## 7. Final verification and commit

Acceptance:

- final checkpoint loads on the target runtime;
- file bpw is 2.80 ± 0.005;
- routed-expert mean and routing-weighted width match the plan;
- held-out PPL, KL, and Top-1 are recorded after QAD;
- greedy smoke prompts are coherent;
- prefix caching, concurrency, and MTP-off serving probes pass;
- no source weights remain;
- no Engram/MTP tensors are present unless separately specified.

Commit:

- final production spec;
- frozen codec table;
- allocator/plan changes;
- tests covering codec ids, exact-width rejection, no intra-tensor mixing,
  and source-deletion/QAD order;
- measurement and QAD manifests (not model weights).

Commit message must state the measured file bpw, routed-expert mean,
routing-weighted width, QAD corpus hash, and the fact that the source weights
were deleted before QAD.

## 8. Current status

- Subagent `MeasureTriP3sum` is running the measurement matrix.
- Production PTQ/QAD are stopped.
- The current table is provisional; no 2.8 PTQ may start until the matrix and
  distribution gate are complete.
