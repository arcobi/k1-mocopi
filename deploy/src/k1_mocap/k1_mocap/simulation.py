"""The MuJoCo preview's shared serial-motor PD and torque/speed limits."""

import mujoco
import numpy as np


def step_pd(model, data, target, active, kp, kd, effort, speed, knee):
    dq = data.qvel[6:]
    torque = (kp * (target - data.qpos[7:]) if active else 0.0) - kd * dq
    span = speed - knee
    scale = np.where(
        span > 1e-8, (speed - np.abs(dq)) / np.maximum(span, 1e-8), (np.abs(dq) <= speed).astype(float)
    )
    data.qfrc_applied[6:] = np.clip(torque, -effort * np.clip(scale, 0, 1), effort * np.clip(scale, 0, 1))
    mujoco.mj_step(model, data)
