# DSV4.1-Flash-1214 HI2 v6.2 delivery checklist

Status: active. Every item is a gate; do not mark a later phase complete while an
earlier gate is red.

## 0. Fixed decisions

- Quantization host: **M5U**, 4 parallel PTQ workers, Metal.
- Serving target: **A8 on RDNA2 / gfx1030**.
- Body target: **2.80 ± 0.005 bpw**, routed-expert mean **2.737**, route-weighted cap
  **≤ 2.89**.
- Body scope: **no Engram, no MTP**. Engram is a separate **plain8** add-on.
- One exact codec per tensor. No fractional width, no intra-tensor codec mixing.
- Selected codecs:
  - 2.00 `u24_tri_k2`
  - 2.25 `u24_tri_k2p25`
  - 2.50 `u24_tri_k2p5`
  - 2.75 `u24_tri_f1_k2p75_d4` (id 5)
  - 3.00 `u24_tri_f1_k3_d3` (id 6)
  - 3.25 `u24_p3sum_k3p25`
  - 3.50 `u24_p3sum_k3p5` (id 38)
  - 3.75 `u24_p3sum_k3p75`
  - 4.00-4.75 `u24_tri_f2_k*_d2`
  - 5.00/5.25 `u24_p3sum_f3*`
  - 6.00 `u24_p3sum_f4`
  - 8.00 `plain8`

## 1. PTQ gate

Run output: `~/models/DeepSeek-V4.1-Flash-1214-HI2-2.8-M5U-parallel`

- [ ] PTQ script exit `0` and `merge_parallel_output.py verify` passes.
- [ ] Tensor coverage: 46,427 quantized tensors; raw BF16/static/vision preserved.
- [ ] `config.json`: `format_version: "6.2"`, `quant_method: "hi2"`, `qad: false`.
- [ ] Every quantized tensor has `hi2v6_codes`, `hi2v6_tile_code_id`,
      `hi2v6_row_scale`.
- [ ] No `hi2v6_tile_off` in any tensor (slim container).
- [ ] No `hi2v6_blk_scale` in any tensor.
- [ ] Every tensor has exactly one codec id; no mixed strips.
- [ ] Expert widths exactly match the `gate-bpw-map-2p8-native.txt` map.
- [ ] File bpw = **2.80 ± 0.005**; route mean = **2.737**; route-weighted
      **≤ 2.89**. If file bpw is outside tolerance, regenerate the map and rerun
      PTQ; do not relabel it.
- [ ] No tensor name contains `engram` or `ngram`.
- [ ] No tensor name contains `mtp.`.
- [ ] Tokenizer, chat template, `config.json`, vision/aligner files present.
- [ ] Greedy smoke prompt produces finite, coherent tokens.
- [ ] Write a PTQ receipt: command, code SHA, map SHA-256, corpus SHA-256,
      tensor counts, per-width counts, actual bpw.

## 2. QAD code gate

- [ ] `qad-dsv41` loads `model.safetensors.index.json` + 48 shards.
- [ ] `qad-dsv41` handles `u24_p3sum_k3p5` expert tensors.
- [ ] QAD memory is layer-streaming and fits the selected host. Do not load all
      f32 expert weights (about 2 TB) at once.
- [ ] QAD reads each tensor's exact codec and applies the matching LR policy;
      no global 2.8 width rewrites.
- [ ] Codes are frozen; only row scales, `scale_mult`, norms and enabled `cb3`
      LUTs train.
- [ ] Every quantized tensor is covered; zero skipped tensors.
- [ ] Output config is patched to `qad: true`; output report is
      `<out>/qad.json`.

## 3. QAD data gate

- [ ] Corpus: `~/models/dsv41-calib/corpus-curated-real.txt`,
      **67,171,655 bytes**, 1,780,704 lines, 15 real categories.
- [ ] `--full-corpus --epochs 1`; `steps = ceil(train_windows / batch)`.
- [ ] Record corpus SHA-256, token count, window count, train/eval split.
- [ ] No synthetic data, no short calibration, no `qad-model`.
- [ ] Only reduce epochs if the per-layer report shows overtraining; record the
      evidence.
- [ ] `qad.json` contains per-layer `base_val_mse`, `post_val_mse`, accepted,
      skipped steps, step count, codec, and coverage.
- [ ] Final QAD/PTQ quality report: PPL, KL, Top-1 on held-out code, tools,
      multilingual, math, science; greedy smoke.

## 4. Source deletion gate

- [ ] PTQ gate green.
- [ ] QAD code gate green.
- [ ] PTQ checkpoint verified and backed up outside the M5U data volume.
- [ ] QAD can run with no original body weights.
- [ ] Delete body source and HF body snapshot only then.
- [ ] Never delete PTQ checkpoint, QAD checkpoint, corpus, report or manifests.

## 5. A8 RDNA2 gate

- [ ] Serve the final checkpoint on `BlivionIaG/hix2` (hix2-kir) / gfx1030 with A8 activation
      dispatch; record the exact flags and code SHA.
- [ ] No `blk_scale`; selected codecs ≤12 VALU/4w.
- [ ] Greedy smoke prompts coherent.
- [ ] Prefix-cache probe passes.
- [ ] Concurrency probe passes at c=1 and c=8.
- [ ] No MTP.
- [ ] Record TTFT, ITL, decode/prefill throughput, memory, faults.

## 6. HF gate

Repo: `BlivionIaG/DeepSeek-V4.1-Flash-1214-HI2-2.8bpw`

- [ ] Model card `docs/hf/dsv41-flash-1214-hi2-2.8bpw.md` filled from final
      receipts; no pending/TBD fields.
- [ ] Body-only checkpoint uploaded and remote file sizes/SHA-256 verified.
- [ ] HF config has `qad: true`, correct bpw and no Engram/MTP.
- [ ] Engram plain8 shards downloaded from the source snapshot, quantized
      separately, uploaded to the same repo, and listed in the card.
- [ ] Engram files are not counted in the 2.8 body bpw.
- [ ] Repository created only after the card and checkpoint are ready.

## 7. Commit gate

- [ ] Quantizer tests pass.
- [ ] Delivery checklist, spec, card and receipts updated.
- [ ] Commit contains code/docs/tests only, never weights.
- [ ] Commit message includes measured file bpw, route mean, route cap, corpus
      SHA-256, and source-deletion status.
