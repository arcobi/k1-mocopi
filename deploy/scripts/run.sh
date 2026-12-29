#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "$0")/env.sh"
cd "$K1_MOCAP_ROOT"
role=${1:-preview}
shift || true
managed() {
    local key=$1
    shift
    if [[ ${K1_HOST_MANAGED:-0} == 1 ]]; then exec "$@"; fi
    exec "$K1_MOCAP_PYTHON" -m k1_mocap.launcher --key "$key" -- "$@"
}
case "$role" in
    gmr-preview) managed input "$K1_MOCAP_PYTHON" -m k1_mocap.gmr_preview "$@" ;;
    preview|neutral-preview) export ROS_DOMAIN_ID="${K1_PREVIEW_DOMAIN:-74}" ROS_LOCALHOST_ONLY=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
             unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
             launch_file=preview.launch.py
             [[ $role != neutral-preview ]] || launch_file=neutral.launch.py
             managed input ros2 launch k1_mocap "$launch_file" "$@" ;;
    laptop) managed input ros2 launch k1_mocap laptop.launch.py "$@" ;;
    robot) managed "robot-${ROS_DOMAIN_ID:-0}" "$K1_MOCAP_PYTHON" -c 'from k1_mocap.robot_node import main; main()' "$@" ;;
    viewer) managed "viewer-${ROS_DOMAIN_ID:-0}" "$K1_MOCAP_PYTHON" -c 'from k1_mocap.viewer import main; main()' "$@" ;;
    gui) managed "gui-${ROS_DOMAIN_ID:-0}" "$K1_MOCAP_PYTHON" -c 'from k1_mocap.gui import main; main()' "$@" ;;
    stop) exec "$K1_MOCAP_PYTHON" -m k1_mocap.launcher --stop ;;
    test) export QT_QPA_PLATFORM=offscreen ROS_DOMAIN_ID="${K1_TEST_DOMAIN:-75}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
          export ROS_LOCALHOST_ONLY=1
          unset K1_TEST_REMOTE FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
          "$K1_MOCAP_PYTHON" scripts/validate_features.py
          exec "$K1_MOCAP_PYTHON" -m pytest "$@" ;;
    distributed-test) export K1_TEST_REMOTE=1 QT_QPA_PLATFORM=offscreen
                      exec "$K1_MOCAP_PYTHON" -m pytest tests/test_ros_roundtrip.py -q ;;
    benchmark) exec "$K1_MOCAP_PYTHON" scripts/benchmark.py "$@" ;;
    *) echo 'Usage: run.sh gmr-preview|preview|neutral-preview|laptop|robot|viewer|gui|test|distributed-test|benchmark|stop [arguments]' >&2; exit 2 ;;
esac
