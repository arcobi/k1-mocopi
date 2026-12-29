"""Keep trained serial-joint gains separate from hardware motor damping."""

import numpy as np


ANKLE_INDICES = (14, 15, 20, 21)
ANKLE_NAMES = (
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)


def command_gains(config, *, hardware, ankle_kd_scale=1.0):
    """Keep original numeric damping as the uncommissioned comparison baseline.

    Serial position stiffness remains unchanged. Booster's parallel actuators
    accept motor-side Kd; an explicit scale allows commissioned firmware values.
    The learned manifest and simulator gain arrays are never modified.
    """
    if not np.isfinite(ankle_kd_scale) or ankle_kd_scale <= 0:
        raise ValueError("Hardware ankle damping scale must be positive and finite")
    kp, kd = (np.array(config[key], dtype=float, copy=True) for key in ("kp", "kd"))
    if (
        kp.shape != (22,)
        or kd.shape != (22,)
        or not np.isfinite(kp).all()
        or not np.isfinite(kd).all()
        or (kp < 0).any()
        or (kd < 0).any()
    ):
        raise ValueError("Command gains require 22 finite nonnegative values")
    if hardware:
        if tuple(config["joint_names"][i] for i in ANKLE_INDICES) != ANKLE_NAMES:
            raise ValueError("Hardware ankle gain conversion requires the verified K1 joint order")
        kd[list(ANKLE_INDICES)] *= ankle_kd_scale
    return kp, kd
