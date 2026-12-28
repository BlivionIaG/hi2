# Agent Instructions — hi2 Zig quantizer

Operational rules for `hi2-zig-migration`. These override convenience paths in
older notes.

## Production invariants

1. **Exact QAD port, not a lookalike.** The production QAD reference is the
   Python layer-wise implementation in `../hi2-v6/hi2/streaming_v6.py` (QAD
   block around lines 2865-3303), surfaced through
   `zig/src/quantizer/port/qad_dsv41_run.zig`.
   - `quantize-model --qad 1` is only
     `qadRefineRowScalesForCodec`, a closed-form row-scale polish. It is a PTQ
     finalizer and a smoke-test path, **never** an accepted production QAD.
   - Production order is PTQ first (`--qad 0 --allow-nonproduction`), then
     `hi2-zig qad-dsv41` on the PTQ checkpoint.
   - A QAD receipt must include the layer-wise `--report` JSON. A
     `hi2v6_qad_manifest.json` is not emitted by `qad-dsv41` yet; do not claim
     one. `qad: true` in a `quantize-model` config is not sufficient evidence.
2. **Quality-first defaults.** `qad-dsv41` uses 200 steps/layer (quality choice
   over the Python streaming default 64), batch 4, held-out 8, window 2048,
   `lr_cb=1e-2`, RFS-Act `rfs_a=0.06`, and
   `default_qad_lr_v6(target_bpw)` (5e-4 at 2.75). Do not lower these to make a
   run finish without an explicit user decision and a recorded quality delta.
3. **Calibration floor.** MoE QAD requires >=524,288 tokens; dense >=262,144.
   `--allow-short-calib` is a research escape, not production.
4. **Rate plan.** For DeepSeek-V4.1-Flash-1214 2.75 body:
   - routed experts: **discovered per-expert distribution**, not a uniform codec;
   - attention/MLA/indexer/compressor/shared expert: plain8 cid 23;
   - embed/head/router/norms/hc/vision/aligner: BF16 raw;
   - Engram deferred; MTP excluded unless explicitly requested.
5. **MoE distribution is a first-class gate.** The default ladder is
   `2.0, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0` at a 2.75 mean; 3.5 is included,
   6/8 are opt-in. The allocator is `tools/dsv41/expert_distribution.py`;
   it must constrain **routing-weighted bpw** separately from mean bpw.
   Do not call a uniform 2.75 encode the default. `quantize-model --bpw-map`
   now streams one codec per tensor and emits every used codec in `requires`;
   the parallel merge still assumes a uniform actual bpw and must be updated
   before a 543 GB production claim.
6. **QAD is mandatory at every width and uses real calibration text.**
   A production checkpoint runs
   `qad-dsv41` over every quantized matrix; there is no PTQ-only exception for
   `>= 3.0` bpw. High-codec layers use the low-LR (`<= 1e-4`)
   `scale_mult + norm` heal; low-codec layers use the full `5e-4` pass.
   `--qad 0` is only the PTQ stage before that pass. QAD calibration must be
   real tokenized text, never generated tokens or synthetic activations;
   the DSV4.1 corpus is `~/models/dsv41-calib/corpus-curated-real.txt`
   (67.2 MB, 1,780,704 lines; real local text/source, Tatoeba, real chat and
   tool traces, Wikipedia long-form, and public science/security feeds, above
   the 524,288-token MoE floor). The provenance manifest is
   `~/models/dsv41-calib/categories/manifest.json`; do not substitute generated
   text.
7. **No fabricated production claim.** A run is qualified only after the
   verifier checks tensor coverage, cid5/cid23, `qad=true` from the layer-wise
   runner, and the report. Partial worker logs are not a receipt.

## Toolchain

- Local source of truth: this tree.
- Apple M5U: `ssh kletorch@192.168.1.51`; Zig at
  `/Users/kletorch/Apps/zig-aarch64-macos-0.17.1/zig`;
  build `zig/tools/quantizer`, binary `zig-out/bin/hi2-zig`.
- `par1-cs25` (`192.168.1.84`, key `~/.ssh/id_ed25519_ansible`) is the
  gfx1030 qualification host; never `192.168.1.176`.
- Never store run logs in `/tmp` on the remote; use `~/w4a8_runs/…`.
- Never run `pkill -f` with a pattern that is present in your own SSH command.

## Verification

```bash
cd zig/tools/quantizer
zig build
zig build test --summary all
./zig-out/bin/hi2-zig qad-dsv41 --help
./zig-out/bin/hi2-zig qad-mistral5 --help
./zig-out/bin/hi2-zig qad-inkling2 --help
```

- Multi-GPU KFD quantization (`--gpus 0,1,...,7`) strictly filters KFD nodes by `arch_filter = "gfx1030"` so Radeon PRO V620 runs never touch co-hosted `gfx1100` (W7800) devices on `par1-cs25`.
- On Mistral-5-Nano (`params.json` + `tekken.json`), `quantize-model` drops `*.qscale_weight` without scaling, splits `mtp_*` into `mtp.safetensors`, synthesizes HF `config.json`, and seeds Stage 2 `hi2-zig qad-mistral5`.

When changing QAD, `--final-kl`, or DSV4.1 recipe behavior or flags, update all of:

- `docs/architecture.md` (module and data flow),
- `docs/qad.md` (authoritative QAD behavior),
- `docs/dsv41-2p75-production.md` and `docs/dsv41-2p75-parallel.md`
  (operational recipe),
- this file when rules or hardware change.

Do not edit `../hi2-v6` Python reference code to make parity tests pass.
