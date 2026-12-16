#!/usr/bin/env bash
# Build libkir_metal_batch.dylib and the C batch harness (Metal, C/ObjC only).
set -euo pipefail

cd "$(dirname "$0")"

SDK_PATH="$(xcrun --sdk macosx --show-sdk-path)"
CC="${CC:-clang}"

"$CC" -O2 -isysroot "$SDK_PATH" \
  -fobjc-arc -fblocks -dynamiclib \
  -install_name "@rpath/libkir_metal_batch.dylib" \
  -framework Foundation -framework Metal -framework QuartzCore \
  metal_batch.m -o libkir_metal_batch.dylib

"$CC" -O2 -isysroot "$SDK_PATH" \
  batch_test.c -L. -lkir_metal_batch \
  -Wl,-rpath,@loader_path \
  -o batch_test

echo "built $(pwd)/libkir_metal_batch.dylib and $(pwd)/batch_test"
