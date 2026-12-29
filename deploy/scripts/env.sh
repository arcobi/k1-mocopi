#!/usr/bin/env bash
# Source this file before calling ROS tools directly.
export K1_MOCAP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n ${ROS_DISTRO:-} && -f /opt/ros/$ROS_DISTRO/setup.bash ]]; then
    source "/opt/ros/$ROS_DISTRO/setup.bash"
elif [[ -z ${ROS_DISTRO:-} ]]; then
    if [[ -f /opt/ros/jazzy/setup.bash ]]; then
        source /opt/ros/jazzy/setup.bash
    elif [[ -f /opt/ros/humble/setup.bash ]]; then
        source /opt/ros/humble/setup.bash
    else
        echo 'Install ROS 2 Jazzy (laptop) or Humble (robot) first.' >&2
        return 1
    fi
fi
if [[ -f /opt/booster/BoosterRos2Interface/install/setup.bash ]]; then
    source /opt/booster/BoosterRos2Interface/install/setup.bash
fi
export K1_MOCAP_PYTHON="${K1_MOCAP_VENV:-$K1_MOCAP_ROOT/.venv}/bin/python"
if [[ -f "$K1_MOCAP_ROOT/${K1_MOCAP_INSTALL:-install}/setup.bash" ]]; then
    source "$K1_MOCAP_ROOT/${K1_MOCAP_INSTALL:-install}/setup.bash"
fi
export PYTHONPATH="$K1_MOCAP_ROOT/src/k1_mocap:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
if [[ -d "$K1_MOCAP_ROOT/vendor/qnn" ]]; then
    export LD_LIBRARY_PATH="$K1_MOCAP_ROOT/vendor/qnn:${LD_LIBRARY_PATH:-}"
fi

