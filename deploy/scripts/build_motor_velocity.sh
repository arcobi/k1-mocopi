#!/usr/bin/env bash
set -euo pipefail
k1_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
output=${1:-"$k1_root/artifacts/native/libk1_motor_velocity.so"}
mkdir -p -- "$(dirname -- "$output")"
temporary=$(mktemp "${output}.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
"${CXX:-g++}" -O3 -DNDEBUG -std=c++17 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fPIC -shared \
    "$k1_root/native/motor_velocity.cpp" -o "$temporary"
mv -f -- "$temporary" "$output"
