#!/usr/bin/env bash
# Build layer.cpp for this machine, to compile networks with the host SDK. It cannot run them.
set -euo pipefail
cd "$(dirname "$0")/../.."
sdk=$(realpath .venv/lib/python3*/site-packages/ai_edge_litert_sdk_mediatek/data/v9_0_3)
out=build/npu/host
mkdir -p "$out/libs"
ln -sf "$sdk/host/lib/libneuron_adapter.so" "$out/libs/libneuron_adapter.so.9"
sed 's/TRY(NeuronMemory_createFromAHardwareBuffer(raw, &memory));/_exit(3);/' npu/graph.h > "$out/graph.h"
cp npu/session.h "$out/session.h"
# The CPU's state update needs Arm instructions.
sed -e '/arm_neon.h/d' -e '/^\/\/ S = S \* exp/,/^int main/{/^int main/!d}' -e 's/^        commit(.*/        ;/' npu/layer.cpp > "$out/layer.cpp"
g++ -std=c++20 -O2 -w -D__fp16=_Float16 -I"$out" -Inpu/host -I"$sdk/usdk/include" "$out/layer.cpp" \
  "$sdk"/host/lib/{libneuron_adapter.so,libc++.so.1,libunwind.so.1} -Wl,--allow-shlib-undefined -o "$out/layer"
