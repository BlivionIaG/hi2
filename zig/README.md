# hi2 — Native Zig Quantizer (`zig/`)

This directory contains the native **Zig 0.17.1** HI2 quantizer, calibration/QAD tooling, and supporting loaders/ABI headers for **`BlivionIaG/hi2`**.

> **Looking for the `hix2` inference engine / `hix2 serve`?**
> The bare-metal `hix2` runtime and serving engine live in [`BlivionIaG/hix2`](https://github.com/BlivionIaG/hix2). This repository is the quantizer only — `zig build` here does **not** produce `./zig-out/bin/hix2`.

## Build & Test

`zig/build.zig` is a thin wrapper delegating to [`tools/quantizer/`](tools/quantizer/):

```bash
# From zig/ (forwards -Doptimize, --release, -Dtarget, -Dcpu, -Dofmt, -Ddynamic-linker, -Dmetal)
zig build
zig build -Doptimize=ReleaseFast
zig build test
```

Or build directly inside `tools/quantizer/`:

```bash
cd tools/quantizer
zig build
zig build test --summary all
./zig-out/bin/hi2-zig --help
```

The built binary is written to `zig/tools/quantizer/zig-out/bin/hi2-zig`.

## Key Subdirectories

- [`tools/quantizer/`](tools/quantizer/README.md) — `hi2-zig` CLI, MCP server (`hi2-zig mcp`), eval tools, and build definition
- [`tools/kir-metal/`](tools/kir-metal/README.md) — Metal kernel build tooling for macOS quantizer paths
- [`tools/quality/`](tools/quality/README.md) — Quality harness helpers targeting a separate `BlivionIaG/hix2` checkout
- `src/quantizer/` — Quantizer, Viterbi/FWHT, calibration, and QAD implementation
- `src/loader/` — Safetensors, tokenizer, and HI2 v5/v6/v7/HI4 loader helpers
- `src/hal/` & `kernels/` — Minimal KFD/Metal/HIP kernels and headers retained for quantizer builds and verification
- `abi/` & `formal/` — Shared ABI headers and formal artifacts
- `docs/` — Archived reference docs from the original `hix2` mirror (see [`BlivionIaG/hix2`](https://github.com/BlivionIaG/hix2) for current serving docs)

## License

[Apache 2.0](LICENSE).
