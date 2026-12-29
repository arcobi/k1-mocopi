#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "$0")/env.sh"
cd "$K1_MOCAP_ROOT"
[[ $(uname -m) == aarch64 ]] || { echo 'Native accelerator SDK is pinned for aarch64.' >&2; exit 2; }
sdk="$K1_MOCAP_ROOT/vendor/onnxruntime-linux-aarch64-1.30.0"
[[ -f $sdk/lib/libonnxruntime.so ]] || { echo "Unpack the pinned ONNX Runtime 1.30.0 Linux aarch64 SDK into vendor/." >&2; exit 2; }
mkdir -p artifacts/native
g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared native/policy.cpp -I"$sdk/include" -L"$sdk/lib" -lonnxruntime -Wl,-rpath,"$sdk/lib" -o artifacts/native/libk1_policy.so
