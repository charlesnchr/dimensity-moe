#!/usr/bin/env bash
# Build the phone programs. NDK must point at an Android NDK root.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NDK:?Set NDK to the Android NDK root}"
sdk=$(echo .venv/lib/python3*/site-packages/ai_edge_litert_sdk_mediatek/data/v9_0_3)
mkdir -p build/npu/push build/npu/work
jobs=()
for name in run selection chain layer flash full chat patch race fetch launch solve; do
  TMPDIR="$PWD/build/npu/work" "$NDK"/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang++ \
    -std=c++20 -Wall -Wextra -O2 -march=armv8.2-a+fp16+fp16fml+dotprod -static-libstdc++ -I"$sdk/usdk/include" "npu/$name.cpp" \
    "$sdk/usdk/lib64/libneuronusdk_adapter.so" -landroid -o "build/npu/push/$name" &
  jobs+=($!)
done
for job in "${jobs[@]}"; do wait "$job"; done
