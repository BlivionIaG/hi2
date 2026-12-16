# HI2 is Zig-only

The canonical HI2 quantizer is the Zig/HIX2-KIR implementation under `zig/`.
The Python `hi2` package, Python tests, benchmarks and packaging have been removed.

Build:
```sh
make zig
```
Run:
```sh
bin/hi2 quantize-model --help
bin/hi2-mcp
```
The quantizer supports v6.2 as the default and hi4 as an explicit W4A4 format.
