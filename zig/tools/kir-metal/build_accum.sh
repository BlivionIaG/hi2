#!/usr/bin/env bash
# Build and run the HIX2-KIR-METAL Hessian accumulation Objective-C host harness.
#
# No Python. The harness runtime-compiles kernels/metal/quant/hessian_accum.metal
# via Metal's runtime compiler, caches the fallback and Metal 4 NAX pipelines,
# and checks H += X^T X for small m,k with accumulate=true (and accumulate=false)
# against a CPU reference for the fallback path and, when the device exposes a
# Metal 4 tensor pipeline, the NAX path.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MSL_PATH="${KIR_HESSIAN_ACCUM_MSL:-$ROOT/kernels/metal/quant/hessian_accum.metal}"
HOST_SRC="$SCRIPT_DIR/metal_hessian_accum.m"
OUT_DIR="${KIR_HESSIAN_ACCUM_OUT_DIR:-$SCRIPT_DIR/zig-out/kir-metal-hessian-accum}"
SDK="macosx"

CLANG=(xcrun -sdk "$SDK" clang)
CFLAGS=(-fobjc-arc -fblocks -O2 -Wall -Wextra -Werror)

usage() {
    cat <<'EOF'
Usage: tools/kir-metal/build_accum.sh [build|run|compile-msl|all]

  build        Compile the Objective-C host object and C harness.
  run          Build and run the small-shape fallback/NAX parity harness (default).
  compile-msl  Compile kernels/metal/quant/hessian_accum.metal with xcrun metal
               (requires the Xcode Metal Toolchain component).
  all          compile-msl, then build and run the harness.

Environment:
  KIR_HESSIAN_ACCUM_MSL      Override the MSL path passed to the harness.
  KIR_HESSIAN_ACCUM_OUT_DIR  Override the build output directory.
EOF
}

build_host() {
    if [[ ! -f "$HOST_SRC" ]]; then
        echo "build_accum.sh: missing host source: $HOST_SRC" >&2
        exit 1
    fi
    mkdir -p "$OUT_DIR/obj" "$OUT_DIR/bin"
    "${CLANG[@]}" "${CFLAGS[@]}" -c "$HOST_SRC" -o "$OUT_DIR/obj/metal_hessian_accum.o"
    "${CLANG[@]}" "${CFLAGS[@]}" -DKIR_METAL_HESSIAN_ACCUM_HARNESS=1 \
        -framework Foundation -framework Metal -framework QuartzCore \
        "$HOST_SRC" -o "$OUT_DIR/bin/kir-metal-hessian-accum-harness"
    echo "built host object: $OUT_DIR/obj/metal_hessian_accum.o"
    echo "built harness:     $OUT_DIR/bin/kir-metal-hessian-accum-harness"
}

compile_msl() {
    if [[ ! -f "$MSL_PATH" ]]; then
        echo "build_accum.sh: missing MSL source: $MSL_PATH" >&2
        exit 1
    fi
    mkdir -p "$OUT_DIR/msl"
    xcrun -sdk "$SDK" metal -c "$MSL_PATH" -o "$OUT_DIR/msl/hessian_accum.air"
    xcrun -sdk "$SDK" metallib "$OUT_DIR/msl/hessian_accum.air" \
        -o "$OUT_DIR/msl/hessian_accum.metallib"
    echo "compiled MSL: $OUT_DIR/msl/hessian_accum.metallib"
}

run_harness() {
    build_host
    "$OUT_DIR/bin/kir-metal-hessian-accum-harness" "$MSL_PATH"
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
        echo "build_accum.sh: unknown action: $1" >&2
        usage >&2
        exit 2
        ;;
esac
