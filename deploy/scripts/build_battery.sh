#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "$0")/env.sh"
cd "$K1_MOCAP_ROOT"
mkdir -p artifacts/native
if [[ -n ${K1_BOOSTER_SDK_ROOT:-} ]]; then
    sdk_arch=$(uname -m)
    mkdir -p artifacts/native/sdk-lib
    for library in "$K1_BOOSTER_SDK_ROOT/third_party/lib/$sdk_arch"/*.so; do
        soname=$(readelf -d "$library" | sed -n 's/.*(SONAME).*\[\(.*\)\].*/\1/p')
        [[ -z $soname ]] || ln -sfn "$library" "artifacts/native/sdk-lib/$soname"
    done
    export LD_LIBRARY_PATH="$K1_MOCAP_ROOT/artifacts/native/sdk-lib:${LD_LIBRARY_PATH:-}"
    sdk_flags=(-I"$K1_BOOSTER_SDK_ROOT/include" -I"$K1_BOOSTER_SDK_ROOT/third_party/include"
        -L"$K1_BOOSTER_SDK_ROOT/lib/$sdk_arch" -L"$K1_BOOSTER_SDK_ROOT/third_party/lib/$sdk_arch"
        -Wl,-rpath,"$K1_BOOSTER_SDK_ROOT/third_party/lib/$sdk_arch")
else
    sdk_flags=(-I/usr/local/include -L/usr/local/lib -Wl,-rpath,/usr/local/lib)
fi
g++ -O2 -std=c++17 "${sdk_flags[@]}" native/battery.cpp \
    -lbooster_robotics_sdk -lfastrtps -lfastcdr \
    -lfoonathan_memory-0.7.3 -lpthread -ldl -o artifacts/native/k1_battery
