#!/usr/bin/env bash
# Project-local ARM64 SDKs; vendor services and the system Python remain unchanged.
set -eo pipefail
source "$(dirname -- "$0")/env.sh"
cd "$K1_MOCAP_ROOT"
[[ $(uname -m) == aarch64 ]] || { echo 'This SDK installation requires ARM64.' >&2; exit 2; }
mkdir -p vendor/.downloads vendor/qnn
curl -fLsS -o vendor/.downloads/ort.tgz https://github.com/microsoft/onnxruntime/releases/download/v1.30.0/onnxruntime-linux-aarch64-1.30.0.tgz
curl -fLsS -o vendor/.downloads/qnn.tgz https://github.com/onnxruntime/onnxruntime-qnn/releases/download/v2.6.0/onnxruntime-qnn-2.6.0-linux-aarch64.tgz
sha256sum --check <<'SUMS'
e16a27a8ed330bbc698df7330b0cf56e722f354e3bcc92118682c74ef3c3e3da  vendor/.downloads/ort.tgz
c61507ec7f9fa0eb2c0c1cefe5a0e8bdf48f185504de224917b23a389f362b38  vendor/.downloads/qnn.tgz
SUMS
tar -xzf vendor/.downloads/ort.tgz -C vendor
tar -xzf vendor/.downloads/qnn.tgz -C vendor/qnn
rm vendor/.downloads/ort.tgz vendor/.downloads/qnn.tgz
rmdir vendor/.downloads
bash scripts/build_native.sh
