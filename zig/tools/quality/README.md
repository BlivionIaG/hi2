# LFM3-1.7B quality-proof runtime (V620 / gfx1030)

This directory prepares the persistent runtime for the base-vs-quant LFM3-1.7B
quality gate. It does not modify model source and does not run the PPL gate yet
(`dequant-model` / `hix2 quality` are landing in parallel). All artifacts below
live in persistent storage under `/home/chenco_adm`, never `/tmp` only.

## Prepared runtime on par1-cs25

| Item | Path / status |
|---|---|
| Synced worktree | `/home/chenco_adm/hix2-quality` |
| `hix2` binary | `/home/chenco_adm/hix2-quality/zig-out/bin/hix2` (`39,149,304` bytes, sha256 `f7a7324723e58bdbbe9d80b5a90dd393bb4c5f8d260fc7cc22e446a310b7d05c`; `hix2 quality --help` works) |
| HSACO dir | `/home/chenco_adm/hix2-quality/zig-out/hsaco` (`35` `.hsaco` files, `6.1M`); required text kernels present: `lfm3_block.hsaco` (`221,208` B, sha256 `16a45f1503d3da77fddf334647b8f89926b1b6544857c52fbe4d8160af5d5ea1`), `common_ops.hsaco` (`72,896` B, sha256 `d51798011357beaab43b90ff954a3b549a1bf019eabdf51788493f3efcf56823`), `dense_gemm.hsaco` (`117,392` B, sha256 `96eff6eff3fd60468de94b09b6b011f18d2fb7cd4d0695fc00f16d6489260240`) |
| Base LFM3-1.7B pack | `/home/chenco_adm/w4a8_runs/quality-proof/lfm3-1.7b-base.hix2pack` (`3,457,646,080` bytes, `289` entries, payload `3,457,605,120` bytes / `3.22 GiB`, sha256 `e115671dfa4c861b73db8cca5db4daf841e9ea541dcc5bac4bdb31b8a27394b5`) |
| Base HF source dir | `/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/f382538cba9c99c6706a608e91c567c7b530b751` |
| Tokenizer | `<base HF source dir>/tokenizer.json` (`17,908,635` B, sha256 `7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701`) |
| Quality work dir | `/home/chenco_adm/w4a8_runs/quality-proof` (`logs/pack-base.log`, quant packs under `quant/`, `logs/pack-quant.log`, `logs/quality.log`) |
| Report output | `tools/quality/report.json` inside the worktree (written by the script) |

The pre-existing main-checkout binary/HSACO at `/home/chenco_adm/hix2/zig-out/bin/hix2`
and `/home/chenco_adm/hix2/zig-out/hsaco` (Dec 12) is still present, but the
runtime above uses the green `~/hix2-quality` tree built from the synced
source, which includes the quality CLI, PPL core, and text-only `.lfm3`
pack/config support.

Status at preparation time (15:03 CET):

- `hix2` build and offline kernel ISA audits are green in `~/hix2-quality`
  (`hix2 quality --help` printed the approved CLI interface).
- LFM3-1.7B flat keys (`model.embed_tokens.weight`, `model.layers.N.*`) are
  remapped by `src/model/lfm3/pack.zig` to `model.language_model.*` for the
  runner; the rebuilt base pack contains entries such as
  `model.language_model.embed_tokens.weight` and
  `model.language_model.layers.0.conv.in_proj.weight`.
- Base LFM3-1.7B pack built successfully with the `~/hix2-quality` binary
  (`[PASS] pack_lfm3_checkpoint`, 286 tensors / 289 entries).
- `tools/quality/prepare_runtime.sh --status` from `~/hix2-quality` reports
  `status=ok` for tokenizer, corpus, binary, HSACO, base pack, and
  `quality_cli=present`.
- The PPL gate has **not** been run yet; quantized checkpoints still need
  dequantization and a final gate run.

### Exact build commands

Sync the worktree (excluding caches, `zig-out`, and `.git`) into the runtime
tree:

```bash
rsync -avz --delete \
  --exclude='.git/' --exclude='.zig-cache/' --exclude='zig-out/' \
  --exclude='tools/quantizer/.zig-cache/' --exclude='tools/quantizer/zig-out/' \
  -e "ssh -i ~/.ssh/id_ed25519_ansible -o BatchMode=yes" \
  <local-hix2-wt-quantizer>/ \
  chenco_adm@par1-cs25:/home/chenco_adm/hix2-quality/
```

Build command used for the `~/hix2-quality` `hix2` binary + offline HSACO set
(Zig `0.17.1`, ROCm 7.2.0 offline llvm tools):

```bash
ssh -i ~/.ssh/id_ed25519_ansible chenco_adm@par1-cs25 '
  cd /home/chenco_adm/hix2-quality
  PATH=/opt/rocm-7.2.0/llvm/bin:/home/chenco_adm/Apps/zig/0.17.1:$PATH \
  /home/chenco_adm/Apps/zig/0.17.1/zig build \
    -Doptimize=ReleaseFast \
    -Dgpu-arch=gfx1030 \
    -Drocm-path=/opt/rocm-7.2.0 \
    -Dllvm-bin=/opt/rocm-7.2.0/llvm/bin
'
```

`-Dgpu-arch=gfx1030` builds an HSACO set and runtime filter for the eight V620s
only, so hix2's GPU indices are the 8 gfx1030 devices and never include the
gfx1100 W7800.

### Base LFM3-1.7B pack

The original HF directory is the full `LiquidAI/LFM3-1.7B` snapshot on
par1-cs25. Its `config.json` (sha256 `8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d`),
`model.safetensors` (sha256 `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`),
and `tokenizer.json` (sha256 `7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701`)
are byte-identical to the copies on the M5 box (`/Users/kletorch/Models/LFM3-1.7B`
for config/model, `/Users/kletorch/Models/LFM3-1.7B-HI2-2.75/tokenizer.json`
for the tokenizer) and the local M4 checkout (`/Users/kletorch/Projects/zml-work/models/LFM3-1.7B`).
Only the par1-cs25 snapshot was packed; the Omni-2B model was not packed.

```bash
ssh -i ~/.ssh/id_ed25519_ansible chenco_adm@par1-cs25 '
  cd /home/chenco_adm/hix2-quality
  SRC=/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/f382538cba9c99c6706a608e91c567c7b530b751
  OUT=/home/chenco_adm/w4a8_runs/quality-proof/lfm3-1.7b-base.hix2pack
  mkdir -p /home/chenco_adm/w4a8_runs/quality-proof/logs
  ./zig-out/bin/hix2 pack "$SRC" "$OUT" \
    2>&1 | tee /home/chenco_adm/w4a8_runs/quality-proof/logs/pack-base.log
'
```

Observed output: `286` tensors, `289` entries (including config/generation metadata),
`payload=3.22 GiB`, `payload_bytes=3457605120`, `flags=0x40`, exit `0`.
This is the remapped pack used by the runtime; an earlier pack built before the
flat-key remap is superseded.

### Quantized HI2 v6.2 checkpoints on the M5 box

These are the quantized inputs for the next dequantize + gate run (not packed
directly; dequantize to a model dir first):

| Checkpoint | Path on M5 | `model.safetensors` | Notes |
|---|---|---|---|
| 2.75 bpw sigma | `/Users/kletorch/Models/LFM3-1.7B-HI2-2.75-sigma/` | `1,031,521,603` B, sha256 `fff9952bb7d894634594e45939bfe5292138079041cd987bb856aa4b0f5f37d0` | includes `/Users/kletorch/Models/LFM3-1.7B-HI2-2.75-sigma/tokenizer.json` (sha256 `7e226e34...`) |
| 3.0 bpw sigma | `/Users/kletorch/Models/LFM3-1.7B-HI2-3.0-sigma/` | `1,100,271,599` B, sha256 `9ed4ac9f405eef7e3a56314fc034a790bf3c65e125abeb1d25cd80c46fde043e` | has `blk_scale`; only `config.json` + `model.safetensors`, use the shared LFM3-1.7B tokenizer |

The tree contains `tools/quantizer` with the `dequant-model` CLI:
`hi2-zig dequant-model <quant-dir>/model.safetensors <out-dir>` writes FP16
`model.safetensors` plus copies of the sidecar files present beside the
checkpoint (`config.json`, `generation_config.json`, `tokenizer*`). The
pre-existing `hi2-zig` on M5 predates `dequant-model` (`usage: hi2-zig selftest`),
so rebuild `tools/quantizer` from the synced tree before dequantizing. Run it
where the quantized checkpoints live (M5), then place each resulting model dir
on par1-cs25 under a persistent path before invoking `prepare_runtime.sh`.
The dequantized `config.json` still carries `quantization_config`; `hix2 pack`
parses it as HI2 v6.2 metadata for the `.lfm3` pack and the quality runner loads
the emitted FP16 weights.

## Held-out corpus and tokenizer

[`tools/quality/heldout_corpus.txt`](heldout_corpus.txt) is a deterministic,
checked-in `9,900`-byte / `142`-line / `1,281`-word file (sha256
`89d7684a3c46515806b0a7a106014b956438a3ab9e92aa0b3bb69c31b12c3b72`). It is
composed from repo-authored prose and code kept in this repository
(`README.md`, `docs/ARCHITECTURE.md`, `src/model/lfm3/config.zig`, and
tokenizer/quantizer notes); it is not sampled from model training data and
requires no random seed.

Tokenizer identity and paths (`tokenizer.json`, vocab size 128,000 with
124,893 base entries plus 140 added special tokens):

- par1-cs25 (runtime): `/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/f382538cba9c99c6706a608e91c567c7b530b751/tokenizer.json` (sha256 `7e226e34...`)
- M5 box: `/Users/kletorch/Models/LFM3-1.7B-HI2-2.75/tokenizer.json` (same sha256)
- local M4: `/Users/kletorch/Projects/zml-work/models/LFM3-1.7B/tokenizer.json` (same sha256)

The Omni-2B `tokenizer.json` has a different sha256
(`41927bd314d17d7d7fadb44e10cd0919f7b71528d7741596d8cbd15c6945ec44`) and is
not used. The script verifies the LFM3-1.7B tokenizer sha256 unless
`HIX2_ALLOW_TOKENIZER_MISMATCH=1` is set explicitly.

`hix2 quality` tokenizes the corpus itself with the existing Zig `BpeTokenizer`
in `src/loader/tokenizer.zig`; no pre-tokenized file is needed. The CLI calls
`BpeTokenizer.loadFromFile` and `encode(allocator, text, true)` (adds BOS when
present) before touching the GPU. To tokenize the same file from Zig directly:

```zig
const std = @import("std");
const BpeTokenizer = @import("src/loader/tokenizer.zig").BpeTokenizer;

var tok = try BpeTokenizer.loadFromFile(allocator, "/path/to/tokenizer.json");
defer tok.deinit();

const text = try std.Io.Dir.cwd().readFileAlloc(
    io,
    "tools/quality/heldout_corpus.txt",
    allocator,
    .limited(256 * 1024 * 1024),
);
defer allocator.free(text);

const ids = try tok.encode(allocator, text, true);
defer allocator.free(ids);
// ids is []u32; pass to ppl.evaluate or write newline/JSON ids for offline analysis.
```

`BpeTokenizer.encode` is byte-level BPE over `model.vocab` plus the model's
added tokens; `decode` reverses an id slice. For raw next-token PPL on the
corpus, the CLI's `add_bos=true` behavior is what the quality gate measures.

## Script: `tools/quality/prepare_runtime.sh`

Single bash entry point. It fails fast (`set -euo pipefail`) and uses no
`/tmp`-only state.

```bash
# Inspect prepared runtime (no mutation):
tools/quality/prepare_runtime.sh --status

# Build the base pack if missing, then print status:
tools/quality/prepare_runtime.sh --prepare

# Given a dequantized HI2 v6.2 model dir, build the quant pack, run the quality
# CLI, and write tools/quality/report.json:
tools/quality/prepare_runtime.sh /home/chenco_adm/w4a8_runs/quality-proof/lfm3-1.7b-quant-2.75-dequant
```

In gate mode the script runs the approved interface:

```bash
hix2 quality \
  --base  /home/chenco_adm/w4a8_runs/quality-proof/lfm3-1.7b-base.hix2pack \
  --quant <quant.hix2pack> \
  --tokenizer <tokenizer.json> \
  --text  tools/quality/heldout_corpus.txt \
  --gpus  <N> \
  --out   tools/quality/report.json
```

`report.json` contains `ppl_base`, `ppl_quant`, `ppl_ratio`, `mean_kl`,
`top1_agree`, `n_tokens`, and `pass`; the CLI gate thresholds are
`ppl_ratio <= 1.05`, `mean_kl <= 0.02`, and `top1_agree >= 0.95`.

Environment overrides (all optional):

| Variable | Default |
|---|---|
| `HIX2_QUALITY_WORKDIR` | `/home/chenco_adm/w4a8_runs/quality-proof` when `/home/chenco_adm/w4a8_runs` exists, else `<repo>/zig-out/quality-proof` |
| `HIX2_BASE_MODEL_DIR` | par1-cs25 LFM3-1.7B HF snapshot above |
| `HIX2_BASE_PACK` | `<workdir>/lfm3-1.7b-base.hix2pack` |
| `HIX2_TOKENIZER` | `<base model dir>/tokenizer.json` |
| `HIX2_QUANT_PACK` | `<workdir>/quant/<dequant-dir-basename>.hix2pack` |
| `HIX2_BIN` | `<repo>/zig-out/bin/hix2` |
| `HIX2_HSACO_DIR` | `<repo>/zig-out/hsaco` |
| `HIX2_GPU` | `2` |
| `HIX2_QUALITY_CORPUS` | `<repo>/tools/quality/heldout_corpus.txt` |
| `HIX2_QUALITY_REPORT` | `<repo>/tools/quality/report.json` |

### GPU selection on par1-cs25

The box has one gfx1100 W7800 (`rocm-smi GPU[0]`, PCI `03:00.0`, KFD node 9)
and eight gfx1030 V620s (`rocm-smi GPU[1..8]`, PCI `CF..E6`, KFD nodes 1..8,
`drm_render_minor` 128..135). With `-Dgpu-arch=gfx1030`, hix2 enumerates only
the V620s:

| hix2 `--gpus` | KFD node | gpu_id | render node | rocm-smi |
|---:|---:|---:|---|---|
| 0 | 1 | 19007 | renderD128 | GPU[1] |
| 1 | 2 | 5110 | renderD129 | GPU[2] |
| **2 (default)** | **3** | **8628** | **renderD130** | **GPU[3]** |
| 3 | 4 | 46192 | renderD131 | GPU[4] |
| 4 | 5 | 59315 | renderD132 | GPU[5] |
| 5 | 6 | 26211 | renderD133 | GPU[6] |
| 6 | 7 | 38691 | renderD134 | GPU[7] |
| 7 | 8 | 50400 | renderD135 | GPU[8] |

The script rejects `HIX2_GPU=0` and `HIX2_GPU=5` per `AGENTS.md` and uses
`1..4,6,7`; default `2` is an idle V620. It exports `HIX2_GPUS`, passes
`--gpus`, and exports `HIP_VISIBLE_DEVICES` to the same V620 slot for any HIP
helper (`hix2` KFD itself uses `--gpus`/`HIX2_GPUS`).

## Next steps (not run yet)

1. Rebuild `hi2-zig` on M5 from the synced `tools/quantizer` tree and dequantize
   the M5 2.75-sigma and 3.0-sigma checkpoints into persistent model dirs, e.g.
   `/Users/kletorch/Models/LFM3-1.7B-HI2-2.75-sigma-dequant/` and
   `/Users/kletorch/Models/LFM3-1.7B-HI2-3.0-sigma-dequant/`. Copy the dequant
   dirs to par1-cs25 (e.g. `/home/chenco_adm/w4a8_runs/quality-proof/quant/`).
2. Run `tools/quality/prepare_runtime.sh <dequant-dir>` from
   `/home/chenco_adm/hix2-quality` for each checkpoint and inspect
   `tools/quality/report.json`.

## Large held-out corpus (`heldout_corpus_50k.txt`)

[`tools/quality/heldout_corpus_50k.txt`](heldout_corpus_50k.txt) is a larger
deterministic, checked-in held-out corpus built by
[`tools/quality/build_corpus.sh`](build_corpus.sh). Regenerate it with:

```bash
bash tools/quality/build_corpus.sh
sh tools/quality/build_corpus.sh   # POSIX form; byte-identical output
```

The builder is deterministic: no random seed, `LC_ALL=C` path sorting, and a
stable first-occurrence deduplication pass produce the same bytes and sha256 on
every run.

### Source set and exclusions

- **Included:** repository documentation and C sources/headers with suffixes
  `.md`, `.h`, `.hpp`, `.c`, and `.cpp` across the repository (`README.md`,
  `AGENTS.md`, `CONTRIBUTING.md`, `docs/`, `abi/`, `kernels/`,
  `specs/`, `tools/` documentation, etc.).
- **Path ordering:** files are sorted lexicographically by repository-relative
  path (`LC_ALL=C`).
- **Exclusion rule:** exclude VCS/cache/build artifacts (`.git`,
  `.zig-cache`, `zig-out`, `tools/quantizer/.zig-cache`,
  `tools/quantizer/zig-out`, `__pycache__`), `ebpf/` (which holds GPL-2.0-only
  eBPF source in `hix2`), and the entire `tools/quality/` directory so quality
  reports, the legacy corpus, and this generated corpus never feed into
  themselves. No quantizer calibration data, model snapshots, or generated
  binary artifacts are used.
- **Per-file cap:** at most `16 KiB` (`16,384` bytes) is taken from each file
  at a line boundary, keeping broad coverage across the repository and a
  `500–700 KiB` total. Each file is wrapped in explicit
  `===== BEGIN <path> =====` / `===== END <path> =====` separators.
- **Deduplication:** exact duplicate blank-line-separated text blocks are
  removed globally, keeping the first occurrence in sorted path order.

This corpus is source text only (no model training samples) and contains no
random sampling.

### Tokenizer and token count

Tokenize with the LFM3-1.7B tokenizer
`LiquidAI/LFM3-1.7B/tokenizer.json` (vocab 128,000; sha256
`7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701`), located at:

- par1-cs25: `/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/f382538cba9c99c6706a608e91c567c7b530b751/tokenizer.json`
- M5 box: `/Users/kletorch/Models/LFM3-1.7B-HI2-2.75/tokenizer.json`
- local M4: `/Users/kletorch/Projects/zml-work/models/LFM3-1.7B/tokenizer.json`

The corpus is ~`540 KiB` of deduplicated text, so after tokenization it is
expected to exceed `50,000` tokens (roughly `130k–180k` tokens at typical
`3–4 bytes/token` for this source mix; exact count depends on BPE merges and
the BOS token added by `BpeTokenizer.encode(..., true)`). The quality gate must
report the actual token count as `n_tokens` in `report.json`; the acceptance
requirement is `n_tokens >= 50000`. Do not treat the estimate as a substitute
for the gate's reported value, and point `HIX2_QUALITY_CORPUS` or `--text` at
`tools/quality/heldout_corpus_50k.txt` when running the large-corpus gate.
