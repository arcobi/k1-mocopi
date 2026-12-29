#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "$0")/env.sh"
cd "$K1_MOCAP_ROOT"
role=${1:-laptop}
[[ $role == laptop || $role == robot ]] || { echo 'Usage: bootstrap.sh laptop|robot' >&2; exit 2; }
/usr/bin/python3 -m venv --system-site-packages "${K1_MOCAP_VENV:-.venv}"
if [[ $role == laptop ]]; then
    ort_version=1.30.0
    if [[ $(/usr/bin/python3 -c 'import sys; print(sys.version_info.minor)') == 10 ]]; then ort_version=1.23.2; fi
    "$K1_MOCAP_PYTHON" -m pip install 'numpy==1.26.4' "onnxruntime==$ort_version" 'PyYAML>=6' 'mujoco==3.10.0' 'mink==0.0.13' daqp 'scipy==1.15.3' rich Pillow 'pytest>=8,<9'
else
    "$K1_MOCAP_PYTHON" -m pip install 'numpy==1.26.4' 'onnxruntime==1.23.2' 'PyYAML>=6'
fi
colcon --log-base "${K1_MOCAP_LOG:-log}" build --base-paths src --build-base "${K1_MOCAP_BUILD:-build}" --install-base "${K1_MOCAP_INSTALL:-install}" --symlink-install --packages-select k1_mocap_interfaces k1_mocap --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
bash scripts/build_motor_velocity.sh
if [[ $role == robot ]]; then
    bash scripts/build_battery.sh
fi

