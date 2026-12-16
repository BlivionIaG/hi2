#!/usr/bin/env bash
# Build and run the HIX2-KIR-METAL Hessian/GEMM Objective-C host harness.
#
# No Python. The harness compiles kernels/metal/quant/hessian_gemm.metal via
# Metal's runtime compiler, caches the fallback and NAX pipelines, and checks
# 16x16x16 NN/TN and accumulate parity for the fallback path and, when the
# device exposes a Metal 4 tensor pipeline, the NAX path.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MSL_PATH="${KIR_HESSIAN_MSL:-$ROOT/kernels/metal/quant/hessian_gemm.metal}"
HOST_SRC="$SCRIPT_DIR/metal_hessian.m"
OUT_DIR="${KIR_HESSIAN_OUT_DIR:-$SCRIPT_DIR/zig-out/kir-metal-hessian}"
SDK="macosx"

CLANG=(xcrun -sdk "$SDK" clang)
CFLAGS=(-fobjc-arc -fblocks -O2 -Wall -Wextra -Werror)

usage() {
    cat <<'EOF'
Usage: tools/kir-metal/build_hessian.sh [build|run|compile-msl|all]

  build        Compile the Objective-C host object and C harness.
  run          Build and run the 16x16x16 fallback/NAX parity harness (default).
  compile-msl  Compile kernels/metal/quant/hessian_gemm.metal with xcrun metal
               (requires the Xcode Metal Toolchain component).
  all          compile-msl, then build and run the harness.

Environment:
  KIR_HESSIAN_MSL      Override the MSL path passed to the harness.
  KIR_HESSIAN_OUT_DIR  Override the build output directory.
EOF
}

build_host() {
    if [[ ! -f "$HOST_SRC" ]]; then
        echo "build_hessian.sh: missing host source: $HOST_SRC" >&2
        exit 1
    fi
    mkdir -p "$OUT_DIR/obj" "$OUT_DIR/bin"
    "${CLANG[@]}" "${CFLAGS[@]}" -c "$HOST_SRC" -o "$OUT_DIR/obj/metal_hessian.o"
    "${CLANG[@]}" "${CFLAGS[@]}" -DKIR_METAL_HESSIAN_HARNESS=1 \
        -framework Foundation -framework Metal -framework QuartzCore \
        "$HOST_SRC" -o "$OUT_DIR/bin/kir-metal-hessian-harness"
    echo "built host object: $OUT_DIR/obj/metal_hessian.o"
    echo "built harness:     $OUT_DIR/bin/kir-metal-hessian-harness"
}

compile_msl() {
    if [[ ! -f "$MSL_PATH" ]]; then
        echo "build_hessian.sh: missing MSL source: $MSL_PATH" >&2
        exit 1
    fi
    mkdir -p "$OUT_DIR/msl"
    xcrun -sdk "$SDK" metal -c "$MSL_PATH" -o "$OUT_DIR/msl/hessian_gemm.air"
    xcrun -sdk "$SDK" metallib "$OUT_DIR/msl/hessian_gemm.air" \
        -o "$OUT_DIR/msl/hessian_gemm.metallib"
    echo "compiled MSL: $OUT_DIR/msl/hessian_gemm.metallib"
}

run_harness() {
    build_host
    "$OUT_DIR/bin/kir-metal-hessian-harness" "$MSL_PATH"
}

case "${1:-run}" in
    build)
        build_host
        ;;
    run)
        run_harness
        ;;
    compile-msl)
        compile_msl
        ;;
    all)
        compile_msl
        run_harness
        ;;
    -h|--help)
        usage
        ;;
    *)
        echo "build_hessian.sh: unknown action: $1" >&2
        usage >&2
        exit 2
        ;;
esac
