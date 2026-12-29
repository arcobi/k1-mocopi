"""Policy action settings decoupled from the pinned K1 kinematic/limit model."""

import numpy as np

ABSOLUTE_POSITION = "absolute-joint-position-v1"


def action_mode(settings):
    if settings is not None and not isinstance(settings, dict):
        raise ValueError("Policy action settings must be a dictionary")
    mode = (settings or {}).get("action_mode", ABSOLUTE_POSITION)
    if mode != ABSOLUTE_POSITION:
        raise ValueError(f"Unsupported policy action mode: {mode}")
    return mode


def default_action_settings():
    return {"action_mode": ABSOLUTE_POSITION, "actuator_profile": "booster-train-k1-actuator-v1"}


def action_settings(robot, settings=None):
    action_mode(settings)
    values = {"command_velocity_limit": robot.velocity_limit.tolist()}
    allowed = {
        "action_mode",
        "actuator_profile",
        "gain_profile",
        "actuator_delay_profile",
        "kp_scale",
        "kd_scale",
        "command_velocity_limit",
        "operating_speed_guard",
    }
    if settings is not None:
        if not isinstance(settings, dict) or set(settings) - allowed:
            raise ValueError("Unknown policy action settings")
        if settings.get("operating_speed_guard", False) or not np.array_equal(
            np.broadcast_to(settings.get("command_velocity_limit", robot.velocity_limit), (22,)),
            robot.velocity_limit,
        ):
            raise ValueError("Absolute position actions require physical joint velocity limits")
        values.update(settings)
    for name, value in values.items():
        if name == "action_mode":
            action_mode(values)
        elif name == "gain_profile":
            from .actuators import GAIN_PROFILE

            if value != GAIN_PROFILE:
                raise ValueError(f"Unknown gain profile: {value}")
        elif name == "actuator_delay_profile":
            from .command_delay import DELAY_PROFILE

            if value != DELAY_PROFILE:
                raise ValueError(f"Unknown actuator delay profile: {value}")
        elif name == "actuator_profile":
            from .actuators import ACTUATOR_PROFILE

            if value != ACTUATOR_PROFILE:
                raise ValueError(f"Unknown actuator profile: {value}")
        elif name == "operating_speed_guard":
            if not isinstance(value, bool):
                raise ValueError("operating_speed_guard must be a boolean")
        elif name in ("kp_scale", "kd_scale", "command_velocity_limit"):
            arr = np.asarray(value, dtype=float)
            if arr.shape not in ((), (22,)) or not np.isfinite(arr).all() or np.any(arr <= 0):
                raise ValueError(f"Policy {name} must be a finite positive scalar or 22-vector")
            values[name] = float(arr) if arr.ndim == 0 else arr.tolist()
    return values


def command_velocity_limits(robot, settings):
    return np.minimum(robot.velocity_limit, settings["command_velocity_limit"])
