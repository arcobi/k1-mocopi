#!/usr/bin/env bash
# Keep the laptop's robot-facing ROS distribution identical to the robot.
set -eo pipefail
k1_root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
docker_args=(--rm --init --network host --ipc host --user "$(id -u):$(id -g)"
    --volume "$k1_root:$k1_root" --workdir "$k1_root"
    --env K1_MOCAP_VENV="$k1_root/.venv-humble" --env K1_MOCAP_INSTALL=install-humble
    --env K1_MOCAP_BUILD=build-humble --env K1_MOCAP_LOG=log-humble
    --env ROS_LOG_DIR="$k1_root/log-humble/ros"
    --env K1_HOST_MANAGED=1
    --env ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" --env QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}")
if [[ -n ${FASTRTPS_DEFAULT_PROFILES_FILE:-} ]]; then
    docker_args+=(--env FASTRTPS_DEFAULT_PROFILES_FILE)
fi
if [[ -n ${DISPLAY:-} ]]; then
    docker_args+=(--env DISPLAY --volume /tmp/.X11-unix:/tmp/.X11-unix:ro)
fi
if [[ -n ${XAUTHORITY:-} && -f $XAUTHORITY ]]; then
    docker_args+=(--env XAUTHORITY --volume "$XAUTHORITY:$XAUTHORITY:ro")
fi
if [[ ${1:-} == bootstrap ]]; then
    exec docker run "${docker_args[@]}" --entrypoint /bin/bash "${K1_HUMBLE_IMAGE:-k1-mocap-humble:local}" scripts/bootstrap.sh laptop
fi
export K1_MOCAP_ROOT="$k1_root" PYTHONPATH="$k1_root/src/k1_mocap:${PYTHONPATH:-}"
role=${1:-preview}
case "$role" in
    preview|neutral-preview|laptop|gmr-preview) key=input ;;
    robot|viewer|gui) key="$role-${ROS_DOMAIN_ID:-0}" ;;
    stop) exec /usr/bin/python3 -m k1_mocap.launcher --stop ;;
    *) exec docker run "${docker_args[@]}" --entrypoint /bin/bash "${K1_HUMBLE_IMAGE:-k1-mocap-humble:local}" scripts/run.sh "$@" ;;
esac
exec /usr/bin/python3 -m k1_mocap.launcher --key "$key" --container -- \
    docker run "${docker_args[@]}" --entrypoint /bin/bash "${K1_HUMBLE_IMAGE:-k1-mocap-humble:local}" scripts/run.sh "$@"
