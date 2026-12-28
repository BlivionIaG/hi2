# DeepSeek-V4.1-Flash-1214 parallel HI2 v6.2 2.75 bpw recipe (M5U Metal)

> **Historical recipe.** This documents the 2.75 expert target; the current
> production target is file-level 2.80 bpw / 2.737 routed-expert mean. See
> [`rdna2-v62-production.md`](rdna2-v62-production.md).

Parallel production recipe for quantizing the body-only
DeepSeek-V4.1-Flash-1214 checkpoint to HI2 v6.2 at **2.75 bpw** on M5U Metal.
It runs the same **PTQ** configuration as the first stage of
`run_2p75_m5u.sh` (`--format v6.2 --target-bpw 2.75 --qad 0
--allow-nonproduction --blk-k 0 --eight-bit-roles --exclude-tensors '^mtp\.'`),
split across `N` independent `quantize-model` processes (default `N = 4`), then
move-merges the group outputs into one verified checkpoint without copying the
~198 GB payload. The merged checkpoint is then refined by the exact layer-wise
 `qad-dsv41` runner; `--qad 1` row-scale polish is not accepted as production.
 The merge verifier in this doc checks the PTQ stage (`qad=false`); the QAD
 stage is checked by its own `--report` JSON.

## Files

- `tools/dsv41/run_parallel_2p75_m5u.sh` — orchestrator: body source
  check/build, split, disk/memory preflight, concurrent worker launch,
  move-merge, verification, atomic publication, resume/verify-only, cleanup.
- `tools/dsv41/split_body_source.py` — validates the body-only source view and
  creates N group source directories (symlinks + filtered index + config/aux).
- `tools/dsv41/merge_parallel_output.py` — validates worker outputs, moves
  group shards with `rename(2)` (same filesystem, no copy), writes one merged
  `model.safetensors.index.json` and `config.json`, copies tokenizer files,
  and verifies the final checkpoint. `verify` subcommand verifies an existing
  output without encoding.

The single-process recipe (`tools/dsv41/run_2p75_m5u.sh`), `main.zig`,
`build.zig`, and the production doc are unchanged. The parallel recipe's
default output is `~/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U-parallel`,
distinct from the running single-process output.

## Shard-atomic split (why groups are whole shards)

The body source view prepared by `prepare_body_source.py` has 46 shards
(shards 1-46; Engram shards 47/48 are dropped). `quantize-model`'s
`SourceReader` opens each shard referenced by the filtered index and enforces
`IndexShardMismatch` unless the shard header tensor set is **exactly** the set
mapped to that shard in the index. A filtered index containing only a tensor
subset of an original shard therefore fails at load time while the group
directory still symlinks the original shard file.

To keep the body source zero-copy (symlinks only, no second 286 GiB copy), the
split is shard-atomic:

1. `split_body_source.py` validates the body source index and every shard
   header: missing shards/tensors, index/shard tensor mismatches, duplicate
   JSON keys/tensor names, Engram/ngram names, Engram shards 47/48, and
   missing config/tokenizer files are rejected.
2. Whole shards (or shards coupled by a packed-weight scale companion) are
   assigned to N groups with greedy LPT balancing by source shard payload
   bytes. With the 46 body shards and the default 4 workers each group gets
   11-12 shards (~71-77 GB source bytes before MTP exclusion).
3. Every group directory contains symlinks to all original source shards,
   symlinks to `config.json` and the tokenizer/auxiliary files, and its own
   filtered `model.safetensors.index.json` (metadata `total_size` updated for
   the group). The original body source is never modified.
4. `manifest.json` records per-group shards, tensor counts, source bytes,
   quantizable/raw counts, omitted-MTP counts, estimated output bytes,
   estimated actual bpw/high fraction, and a per-worker peak memory estimate.

If `--workers` exceeds the number of splittable shards/units, the splitter
fails clearly rather than duplicating a shard payload.

## Running the parallel recipe

Prerequisites on the M5U (Zig 0.17.1, Darwin arm64):

```bash
cd <repo>/zig/tools/quantizer
zig build
```

Prepare the body source view (same as the production recipe; done once):

```bash
python3 tools/dsv41/prepare_body_source.py \
  --source <hf-snapshot> \
  --dest <models>/DeepSeek-V4.1-Flash-1214-body-source \
  --mode symlink
```

Run with defaults (snapshot/body-source under `~/models`, 4 workers, 8 GiB
output shard budget, output `...-M5U-parallel`):

```bash
cd <repo>
tools/dsv41/run_parallel_2p75_m5u.sh
```

Explicit equivalent:

```bash
tools/dsv41/run_parallel_2p75_m5u.sh \
  --snapshot <hf-snapshot> \
  --body-source <models>/DeepSeek-V4.1-Flash-1214-body-source \
  --output <models>/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U-parallel \
  --workers 4 \
  --shard-bytes 8589934592
```

If `--body-source` does not exist and the snapshot is available, the script
builds the symlink body source view with `prepare_body_source.py`. If the
body source already exists it is validated by the splitter.

For each group `group-000..group-00N-1`, the script launches concurrently from
`zig/tools/quantizer`:

```bash
HI2_METAL=1 \
HI2_METAL_MSL=../../kernels/metal/quant/viterbi_u24_f1_k2p75.metal \
HI2_METAL_PREPROCESS_MSL=../../kernels/metal/quant/preprocess_rows.metal \
./zig-out/bin/hi2-zig quantize-model \
  <work>/split/group-000 <work>/split/group-000/config.json \
  <work>/encode/group-000 <work>/encode/group-000/config.json \
  --format v6.2 --target-bpw 2.75 --qad 0 --allow-nonproduction --blk-k 0 \
  --eight-bit-roles --shard-bytes 8589934592 --exclude-tensors '^mtp\.'
```

Logs are written to `<work>/logs/group-000.log` etc.; each worker summary
line is printed when it finishes, and a failing worker's log tail is printed
before cleanup.

## Work layout and move-merge

All work lives next to `--output` on the same filesystem:

```text
<output>.parallel-work/
  split/
    manifest.json
    group-000/  (symlinks to all source shards + config/tokenizer, filtered index)
    group-001/
    ...
  encode/
    group-000/  (worker shards, worker index, config.json)
    ...
  logs/group-000.log ...
<output>.partial/   (merged staging; renamed atomically to <output>)
```

`merge_parallel_output.py merge`:

1. Re-validates the split manifest/group symlink views and every worker output
   (worker config, worker index, shard headers, tensor set, payload, no
   duplicates/MTP/Engram).
2. Checks the group output and final output directories share a device, then
   moves every worker shard with `os.rename` into `<output>.partial` using
   global names `model-00001-of-NNNNN.safetensors` (same filesystem, atomic
   rename, **no shard payload copy**). A cross-device case fails rather than
   falling back to a copy.
3. Rebuilds one `model.safetensors.index.json` from the moved shard headers
   (`metadata.total_size` = exact payload sum) and writes one merged
   `config.json`, preserving all body source top-level config fields
   (`vision_config` etc.) and aggregating the worker quantization configs:
   - `quant_method = "hi2"`, `format_version = "6.2"`,
     `low_code = "u24_tri_f1_k2p75_d4"`, `high_code = "plain8"`,
     `high_frac = 0.0`, `target_bpw = 2.75`, `qad = false` (PTQ),
     `exclude_tensors = "^mtp\\."`, `blk_k` absent/0,
   - `quantized_tensors`, `weights`, `output_bytes_written`,
     `source_*_bytes_read`, `skipped_tensors/bytes/shards` summed across
     workers (skipped stats are cross-checked against the source),
   - `actual_encoded_bpw = total_code_words * 32 / total_weights` and
     `encoded_high_fraction = plain8_role_weights / total_weights` computed
     from the full checkpoint (overriding per-worker partial values; the
     worker binary reports a partial/zero high fraction for its group),
   - `requires = ["u24_tri_f1_k2p75_d4", "plain8"]`.
4. Copies the small tokenizer/chat-template/generation-config files from the
   body source into `<output>.partial` so the output is self-contained.
5. Runs full verification against the body source. On success the script
   atomically `mv`s `<output>.partial` to `--output`. On any error the EXIT
   trap removes both `<output>.partial` and `<output>.parallel-work`.

## Verification checks

`merge_parallel_output.py verify --body-source SRC --output OUT` (also run
automatically by `merge`) checks:

- Body source validity: no Engram/ngram tensors or shards 47/48, no
  duplicate/missing tensors, shard/index exact match, valid config/tokenizer.
 - Output config: rate fields (`low_code`, `high_code=plain8`,
   `high_frac=0.0`, `target_bpw=2.75`), `qad=false` for this PTQ stage,
   `blk_k=0`/absent,
  `exclude_tensors="^mtp\\."`, exact `quantized_tensors`/`weights`,
  `actual_encoded_bpw`, `encoded_high_fraction`, `output_bytes_written`,
  aggregated skipped stats, preserved top-level source config fields
  including `vision_config`, and tokenizer/aux file sizes.
- Output index/shards: no duplicate or unexpected tensors/shard files; shards
  are moved regular files (not symlinks); every shard header tensor set
  equals the index mapping; `metadata.total_size` equals payload sum; total
  payload equals the exact expected body payload.
- Every tensor appears **exactly once**: for every quantized source tensor,
  the three `hi2v6_codes` (I32) / `hi2v6_tile_code_id` (U8) /
  `hi2v6_row_scale` (F32) tensors have exact shapes/byte sizes and every
  byte of `hi2v6_tile_code_id` is:
  - codec id **5** (`u24_tri_f1_k2p75_d4`) for routed experts,
  - codec id **23** (`plain8`) for attention/MLA/indexer/compressor and the
    shared expert.
  Raw tensors (BF16/F32 static, vision/aligner, norms, gates, etc.) match
  source dtype/shape/bytes. Engram and MTP tensors are absent from output.

## Disk, memory, and preflight

- **Disk:** estimated output payload is computed from the validated source
  (same rules as `run_2p75_m5u.sh`: 2.75 experts cid5 = 22 words/tile,
  attention/shared plain8 cid23 = 64 words/tile, raw copies byte-exact; MTP
  omitted). Preflight requires payload + 5% margin (minimum 1 GiB) free on
  the output parent filesystem; `--skip-disk-check` bypasses the hard fail.
  Group split dirs are symlinks plus filtered JSON indexes (a few MB). Worker
  outputs are moved into the final staging dir with rename, so there is never
  a second ~198 GB payload copy; disk demand is one output payload plus small
  metadata/log overhead.
- **Memory:** each worker buffers its group's encoded fields plus raw copies
  in memory before writing. The script prints a per-worker estimate
  `estimated_output_bytes + peak_extra_bytes` (group output estimate plus
  the largest one-tensor source/F32 transient scratch) from the split
  manifest. It also prints the aggregate peak estimate across workers and
  the physical RAM; if the aggregate exceeds 70% of RAM it warns (same
  buffer-in-memory caveat as the single-process recipe). Note that parallel
  encoding reduces wall time but **does not reduce aggregate memory**: N
  workers together buffer roughly the full output payload plus scratch. On a
  256 GiB M5U the 4-worker aggregate is still near the same ~198 GB payload
  as the single-process run, so no final output is published if workers
  OOM/fail.

## Resume, verify-only, and failure cleanup

- `--verify-only` verifies the body source view and an existing final output
  against it; exits 0 on success, 1 if missing/invalid. No encode or work
  directories are created.
- Re-running without `--verify-only` is resume: if `--output` exists and
  passes full verification, the script prints `resume: output already
  complete and verified` and exits 0. If an interrupted run left
  `<output>.partial` or `<output>.parallel-work`, they are removed and the
  run restarts cleanly (quantize-model has no tensor-level checkpoint).
- On any failure (preflight, split, worker failure, merge/verification
  failure), the EXIT trap removes `<output>.partial` and
  `<output>.parallel-work` and the final `--output` path is never published
  partial.

## Synthetic end-to-end test (tiny source, 2 workers)

The end-to-end check builds a 4-shard synthetic body source (attention,
expert, shared expert, vision raw, norm raw, one MTP-only shard), splits it
into 2 shard-balanced groups, runs 2 concurrent `quantize-model` workers with
the production flags, move-merges into one output, and verifies it. Command
used and observed:

```bash
ROOT=<repo>
T=$(mktemp -d /tmp/dsv41-parallel-e2e.XXXXXX)
python3 - "$T" <<'PY'
import array, json, os, struct, sys
root = sys.argv[1]
src = os.path.join(root, "body")
os.makedirs(src)
def f32(vals):
    return array.array("f", vals).tobytes()
def vals(n, seed):
    return [((i * 7 + seed * 13) % 19 - 9) / 8.0 for i in range(n)]
shards = {
    "model-00001-of-00004.safetensors": [
        ("model.layers.0.self_attn.q_proj.weight", "F32", [32, 128], f32(vals(32 * 128, 1))),
        ("model.norm.weight", "F32", [128], f32([1.0] * 128)),
    ],
    "model-00002-of-00004.safetensors": [
        ("model.layers.0.ffn.experts.0.w1.weight", "F32", [32, 128], f32(vals(32 * 128, 2))),
    ],
    "model-00003-of-00004.safetensors": [
        ("model.layers.0.ffn.shared_expert.w1.weight", "F32", [32, 128], f32(vals(32 * 128, 3))),
        ("vision.patch_embed.weight", "F32", [64, 64], f32(vals(64 * 64, 4))),
    ],
    "model-00004-of-00004.safetensors": [
        ("mtp.0.attn.q_proj.weight", "F32", [32, 128], f32(vals(32 * 128, 5))),
    ],
}
wm, total = {}, 0
for shard, tensors in shards.items():
    hdr, blob = {}, bytearray()
    for name, dtype, shape, data in tensors:
        off = len(blob)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        blob += data
        wm[name] = shard
        total += len(data)
    hraw = json.dumps(hdr, separators=(",", ":")).encode()
    with open(os.path.join(src, shard), "wb") as f:
        f.write(struct.pack("<Q", len(hraw)))
        f.write(hraw)
        f.write(blob)
with open(os.path.join(src, "model.safetensors.index.json"), "w") as f:
    json.dump({"metadata": {"total_size": total}, "weight_map": wm}, f)
with open(os.path.join(src, "config.json"), "w") as f:
    json.dump({"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"],
               "hidden_size": 128, "num_hidden_layers": 1,
               "vision_config": {"hidden_size": 16}}, f)
for name, text in (("tokenizer.json", "{}\n"),
                   ("tokenizer_config.json", "{}\n"),
                   ("chat_template.jinja", "{{ messages }}\n")):
    with open(os.path.join(src, name), "w") as f:
        f.write(text)
PY

PYTHONDONTWRITEBYTECODE=1 "$ROOT/tools/dsv41/run_parallel_2p75_m5u.sh" \
  --body-source "$T/body" \
  --output "$T/out" \
  --quantizer "$ROOT/zig/tools/quantizer/zig-out/bin/hi2-zig" \
  --workers 2 --shard-bytes 20000
# exit status: 0
 # verified: shards=3 quantized_tensors=3 raw_tensors=2 entries=11 payload=26886 bytes;
 # target=2.75 experts=cid5 attn/shared=cid23 plain8 qad=off (PTQ)
PYTHONDONTWRITEBYTECODE=1 "$ROOT/tools/dsv41/run_parallel_2p75_m5u.sh" \
  --body-source "$T/body" --output "$T/out" \
  --quantizer "$ROOT/zig/tools/quantizer/zig-out/bin/hi2-zig" --workers 2 --verify-only
```

Observed exit status for both the encode run and `--verify-only` is `0`; the
output contains `model-00001-of-00003.safetensors` through
`model-00003-of-00003.safetensors`, merged `config.json`,
`model.safetensors.index.json`, and tokenizer/chat-template files. Failure
tests (synthetic worker exit 7, corrupted `hi2v6_tile_code_id` byte, missing
tensor, duplicate JSON key, extra header tensor, Engram tensor) all exit
non-zero and leave no `.partial`/`.parallel-work`/output directories.

---

## HI2 v7.0 Note

The parallel launcher above targets HI2 v6.2 (`hi2v6`) PTQ checkpoints only.
For **HI2 v7.0** (`"HI2BLOB7"`, uniform codec per tensor, `input_major` tile
order, `plain5`/`plain6`/`plain7` removed), follow
[`docs/specs/hi2-v7.md`](specs/hi2-v7.md):

- Use real tokenized calibration text only (`real_text_calib == true`, zero
  synthetic QAD or tuning) at `>= 524,288` MoE tokens / `>= 262,144` dense
  tokens.
- Any optional `hi2v7_qad_delta.safetensors` overlay (`§8`) must leave
  `HI2BLOB7` unchanged (`0` extra bytes). Final-KL / frozen-code KL
  calibration (`--final-kl`, `final_kl`, `--kfc-kl-steps`) is **disabled by
  default (`false` / `0`) and not recommended** across `qad-qwen4`,
  `pipeline.zig`, and `eval-v7`; explicit opt-in emits a shared warning
  (`qad_eval.warnFinalKlOptIn`; see [`docs/qad.md`](qad.md)).
- **`qad-inkling2` (intermediate HI2 v7.0 export):** uses 48-visit looped
  calibration (`qad_pool`) with streaming disk-backed pooled `row_scale` QAD
  (`<= 128 MiB` Hessian chunks, `InklingQadWorkspace` with `2 GiB` `w13` cache
  or per-microbatch `qad_pool` fallback, orthogonal `w2` `OUTER_SVH` target
  transform, optional Metal offload via `qad_qwen4_metal.zig`, and
  `hessian_s`/`viterbi_s`/`qad_s`/`export_s` telemetry), `plain8` core
  dense/`lm_head`, and preserves `vision.safetensors` and standalone
  `mtp.safetensors` (excluded from `model.safetensors.index.json`). Emits
  intermediate HI2 v7.0 artifacts pending the companion runtime Inkling HI2 v7
  serving loader; `--final-kl` fails closed with
  `error.FinalKlNotSupportedForInkling2`.
- Qualify final checkpoints with the normative **6-pillar verification suite**
  in [`docs/specs/hi2-v7.md` §9](specs/hi2-v7.md#9-normative-6-pillar-verification-suite).
- The shared Qwen4/Inkling-2 routed MoE QAD path (`qad_qwen4_layer.zig`) uses
  frozen `w13` `gu_raw` caching (`2 GiB` cap with `x_q`/on-the-fly fallback),
  the persistent `qad_pool.zig` worker pool, and optional macOS Metal offload
  (`HI2_QAD_METAL=auto|0|1`, clean CPU fallback); see [`docs/qad.md`](qad.md).

## HI4 (W4A4) Note

For **HI4** W4A4 checkpoints ([`docs/specs/hi4.md`](specs/hi4.md)), real-text
joint `(s2, sa, zp)` QAD is mandatory before production release (see
[`docs/qad.md`](qad.md#hi4-w4a4-mandatory-joint-qad-gate)); PTQ-only outputs
from parallel launchers are not release-qualified.
