# hix2

Bare-metal Zig 0.17.1 inference engine for AMD RDNA2 and RDNA3 GPUs — no ROCm runtime required.

Serves **Inkling-2-Mini**, **Qwen4**, and **LFM3-Omni** over OpenAI- and Anthropic-compatible HTTP/SSE APIs.

## Highlights

- **No ROCm runtime:** Talks directly to Linux `/dev/kfd`. Ships as a `17MB` static binary or `28.9MB` distroless container.
- **Fast RDNA2/RDNA3 execution:** Ahead-of-time Wave32 kernels, persistent decode megakernels, AQL graph cache, and peer-to-peer `TP=1, 2, 4`.
- **Multimodal & batching:** Linux `io_uring` server, RadixTree prefix caching, memory offload, and hardware VCN 3.0/4.0 JPEG/MJPEG decode.
- **CPU backend:** Built-in x86_64 AVX2 / AVX-512 backend (`--backend cpu`) for GPU-free tests and benchmarks.

## Architecture

![hix2 architecture: OpenAI/Anthropic clients reach the io_uring HTTP server and continuous batch engine, which own the RadixTree and paged KV caches, DSpark speculator, P2P TP group and eBPF KFD watchdog before the KFD AQL device HAL dispatches Wave32 .hsaco kernels and VCN media decode in one process without ROCm](docs/assets/hix2-architecture-light.svg#gh-light-mode-only)
![hix2 architecture: OpenAI/Anthropic clients reach the io_uring HTTP server and continuous batch engine, which own the RadixTree and paged KV caches, DSpark speculator, P2P TP group and eBPF KFD watchdog before the KFD AQL device HAL dispatches Wave32 .hsaco kernels and VCN media decode in one process without ROCm](docs/assets/hix2-architecture-dark.svg#gh-dark-mode-only)

The full component map, including the eBPF watchdog, weight loader, prefix and KV caches, speculator and media path. Execution sequences are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Supported Models & Hardware

| Model | Modalities | GPU Serve | CPU Diagnostics |
|---|---|---|---|
| **Inkling-2-Mini** (`HI2 v4.1` + DSpark) | Text, Image, MJPEG | 1–8 GPUs (`TP=1, 2, 4` P2P) | — |
| **Qwen4** (`HI2 v5` / `v6.0` / `v6.1` + MTP / DFlash2 + Vision) | Text, Image, MJPEG | 1, 2, or 4 GPUs | — |
| **LFM3-Omni** | Text, Image, Video, Audio, Speech | 1 GPU | `test` / `bench` |
| **Vektor-1** | Text self-test | — | `test vektor1` |

- **RDNA2 (qualified):** `gfx1030`–`gfx1036` — verified on Radeon PRO V620 (`TP=1, 2, 4`, VCN 3.0).
- **RDNA3 (qualified):** `gfx1100`–`gfx1103` — verified on RX 7900 XTX (WMMA prefill/ViT, L3 RAST, VCN 4.0).
- **Observability:** Opt-in `--profile <step|phase|full>` + `/debug/profile` JSON telemetry and 13-probe zero-overhead eBPF KFD/vmscan watchdog (`0.00%` impact when `off`).
- **Host OS:** Linux `x86_64` with `/dev/kfd`, `/dev/dri`, and `RLIMIT_MEMLOCK=unlimited`.
- **Build deps:** Zig `0.17.1`, AMDGPU LLVM/clang toolchain, Python 3.

## Quick Start

### Container

```bash
KFD_GID="$(stat -c '%g' /dev/kfd)"
DRI_GID="$(stat -c '%g' /dev/dri/renderD128)"
docker run --rm -p 8000:8000 \
  --user "$(id -u):$(id -g)" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$KFD_GID" --group-add "$DRI_GID" \
  --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -v "$HOME/.cache/huggingface:/cache/huggingface" \
  ghcr.io/blivioniag/hix2:latest \
  serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors \
  --gpus 0,1 --kv-cache int8
```

`:latest` targets `gfx1030`. For RDNA3, build with `--build-arg GPU_ARCH=gfx1100` or `both`.

### Build from Source

```bash
zig build -Doptimize=ReleaseFast                 # auto-detect arch, or -Dgpu-arch=both
zig build isa-audit && zig build cpu-isa-audit
zig build test --summary all
```

### Serve & Query

```bash
# Direct from HuggingFace Hub (auto-packs .hix2pack)
./zig-out/bin/hix2 serve BlivionIaG/Inkling-2-Mini-HI2-3.5bpw --prune-safetensors --gpus 0

# Or pre-pack locally
./zig-out/bin/hix2 pack /path/to/checkpoint /tmp/model.hix2pack --prune-safetensors
./zig-out/bin/hix2 serve /tmp/model.hix2pack --gpus 0 --kv-cache int8 --port 8000
```

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"BlivionIaG/Inkling-2-Mini-HI2-3.5bpw","max_tokens":64,"messages":[{"role":"user","content":"Hello hix2"}]}'
```

Subcommands: `serve`, `pack`, `test`, `bench`. CLI flags override env vars; see [docs/MANUAL.md](docs/MANUAL.md).

## Measured Performance

Verified with `0B` register scratch, `0 ms` KFD evictions, and no ROCm libraries loaded.

| Workload | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---|
| **Qwen3.8-Flash-Next (`HI2 v6.1 3.9bpw`, `TP=4`)** cold prefill `64K / 128K / 256K` | **`5,003 / 4,870 / 4,592 tok/s`** GPU (`4,772 / 4,668 / 4,421` wall `0,1,2,3`; `4,947 / 4,805 / 4,533` GPU `0,2,6,7`) | — | `PRs #119–#135`, 4× V620, `int8` KV, exact `64K`/`128K`/`256K` needle, `evicted=0 ms` |
| **Qwen3.8-Flash-Next (`HI2 v6.1 3.9bpw`, `TP=4`)** decode `c=1 / c=4 / c=8` (`T=0`) | **`138.1–180.7`** pure dec `c=1` (`135.2–165.9` e2e `0,1,2,3`; `137.5–179.6` pure dec `0,2,6,7`) / **`140.2`** `c=4` / **`219.6 tok/s`** `c=8` agg | — | `PRs #121–#142`, persistent verify+MTP mega (`144`-CTA GDN/MoE/LM, `22.51 ms/step` mean GPU, `M6->M7` fused P2P, CTA-0 VRAM PLE staging, `c=4/8` `HIX2_MTP_BATCH_SPEC=0`), `evicted=0 ms` |
| **Qwen4-35B-A3B (`HI2 v5 4bpw`)** decode `c=1` (`T=0`) | **`87.9 tok/s`** (`11.38 ms/tok`; `14.18 ms/tok` `NO_MEGA`) | **`160.4 tok/s`** (`6.23 ms/tok`; `8.51 ms/tok` `NO_MEGA`) | `PR #95` ABBA, `0/34` diffs, `evicted=0 ms` |
| **Qwen4-35B-A3B** MTP Spec Decode (`v5` / `v6.0`) | **`113.18 tok/s`** `K=2` (`8.84 ms/tok`, `1.31x`) / **`74.92 tok/s`** `v6.0` | **`212.58 tok/s`** `K=3` (`4.70 ms/tok`, `1.30x`; `K=2` `211.7`) | `PR #90` (`7265c5d`), `64/64` exact greedy, `0 ms` evict |
| **Qwen4-35B-A3B (`4bpw`)** cold prefill `4K / 16K / 32K` | **`2,910 / 2,744 / 2,712 tok/s`** (`1.37s / 5.79s / 11.73s` TTFT) | **`6,531 / 5,913 / 5,673 tok/s`** (`0.63s / 2.75s / 5.73s` TTFT) | `PR #95` ABBA, `int8` KV, `evicted=0 ms` |
| **Qwen4-35B-A3B (`4bpw`)** warm Radix `16K` | **`0.148s` TTFT** (`108,685 tok/s` eff) | **`0.085s` TTFT** (`190,845 tok/s` eff) | `15,872+256` tokens, `int8` KV |
| **Qwen4-35B-A3B (`4bpw`)** serve `warm4k c=2 / c=4` agg | **`109.6 / 185.6 tok/s`** (`18.65 / 36.56 ms` p95) | **`185.8 / 342.6 tok/s`** (`10.84 ms` p95 `c=2`) | `PR #95` ABBA, `int8` KV; mixed `1dec/2dec` ITL `17.20 / 19.90 ms`, `1.24s / 1.28s` `4K` TTFT |
| **Inkling-2-Mini (`3.5bpw`)** decode `L=512` `T=0.7` | `56.71 tok/s` | `97.75 tok/s` | `42.03` / `64.04 tok/s` at `98K` `int8` KV |
| **Inkling-2-Mini (`3.5bpw`)** `TP=1 / 2 / 4` `2K` | `44.2` / `52.1` / `57.8 tok/s` | — | `24.1` / `13.0` / `7.4 GiB` per GPU |
| **Inkling-2-Mini** `128K` shared-prefix `c=8` | **`87.91 tok/s`** `fp16` (`1.56x`) / **`87.91`** `i8` (`1.61x`) | `75.77 tok/s` `fp16` / `74.55` `i8` | `PR #83` (`637a582`) L3 MQ; `c=4`: `65.23 / 63.38 tok/s` (`1.57x`); `16K dspark` `1.74–2.41x` |
| **Inkling-2-Mini (`3.5bpw`)** `--moe-act a16` cold prefill | **`1,206.6 / 1,184.8 tok/s`** (`4K / 16K`) | — | `PR #82` (`08774f5`) tiled `W3.5A16` MoE GEMM, `3.12–3.14x` vs batched A16 (`72–73%` of `W3.5A8`) |
| **Prefill / Attention** `128K` attn & 48v prefill | `38.265 ms`; `1,990.6 tok/s` (`1K`) | `28.365 ms` (`29.02 TF`); `2,741.5 tok/s` (`16K`) | `fp16` |
| **LFM3-Omni** `1K` ctx & serving | **`7,815 tok/s`** pf; **`99.0 tok/s`** dec (`97.3` `c=1`) | **`23,304 tok/s`** pf; **`234.6 tok/s`** dec (`230.3` `c=1`; **`957.3`** `c=8` agg) | `PR #92` (`d2ab1d9`), speech `3.11x` V620 / `5.47x` XTX, `0 ms` evict |
| **DSpark Speculative Draft** `32K` vocab `K=2..7` | `2.774–3.199 ms` (`2K`) / `8.621–9.028 ms` (`128K`) | — | Lossless greedy |
| **Vision & VCN 3.0** `640×640` JPEG + 23L ViT | `0.64 ms` VCN (`2.79x` vs PNG); `52.48 ms` ViT | Qwen4 ViT `cos=0.999994` | Zero-copy `dma-buf` |
| **CPU SIMD (`AVX2`)** `Vektor-1-132M` | `209.17 tok/s` (EPYC) / `216.29 tok/s` (5800X3D, 8T) | — | No GPU |

Full receipts and methodology: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Docs

- [docs/MANUAL.md](docs/MANUAL.md) — CLI flags, env vars, API endpoints, metrics, troubleshooting
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — HAL, `/dev/kfd` AQL, HI2 layout, megakernel, P2P TP
- [docs/KIR_SPEC.md](docs/KIR_SPEC.md) — HIX2-KIR specification, 3-tier verification (CFG/HB, CompileIQ autotune, Lean 4 proofs), and Pure-Zig build/runtime architecture
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full benchmark matrices and parity receipts
- [docs/DFLASH2_FEASIBILITY.md](docs/DFLASH2_FEASIBILITY.md) — Qwen4 MTP & DFlash2 speculative decoding architecture and tradeoffs
- [docs/LFM3_OMNI.md](docs/LFM3_OMNI.md) — LFM3-Omni multimodal and speech pipeline
- [docs/RDNA1_ISA_QUICKREF.md](docs/RDNA1_ISA_QUICKREF.md) · [RDNA2](docs/RDNA2_ISA_QUICKREF.md) · [RDNA3](docs/RDNA3_ISA_QUICKREF.md) · [RDNA3.5](docs/RDNA35_ISA_QUICKREF.md) — ISA quick references
- [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md)

## License

[Apache 2.0](LICENSE), except [`ebpf/kfd_watch.bpf.c`](ebpf/kfd_watch.bpf.c) (`GPL-2.0-only`).
