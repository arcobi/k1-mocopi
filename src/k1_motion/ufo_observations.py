"""Pinned UFO proprioception, max-local-self link features and causal history."""

import numpy as np
import torch

from .math3d import quat_apply, quat_inv

SIZES = {"state": 50, "privileged_state": 343, "last_action": 22}
FRAME_SIZE = 72
HISTORY_SLICES = ((50, 72), (47, 50), (0, 22), (22, 44), (44, 47))


def full_observation(state, neutral, last_action, *, noise=False, default_offset=0):
    from humanoidverse.envs.motion_observations import compute_humanoid_observations_max

    orientation = state["orientation"].float()
    gravity = torch.zeros_like(state["omega"])
    gravity[:, 2] = -1
    values = [
        state["omega"].float(),
        state["q"].float() - neutral - default_offset,
        state["dq"].float(),
        quat_apply(quat_inv(orientation), gravity),
    ]
    if noise:
        values = [
            value + (torch.rand_like(value) * 2 - 1) * scale
            for value, scale in zip(values, (0.2, 0.01, 0.5, 0.05))
        ]
    angular, q, dq, gravity = values
    privileged = compute_humanoid_observations_max(
        state["body_position"],
        state["body_orientation"][..., [1, 2, 3, 0]],
        state["body_velocity"],
        state["body_angular_velocity"],
        True,
        True,
    )
    return dict(
        state=torch.cat((q, dq, gravity, angular * 0.25), -1),
        privileged_state=torch.cat(list(privileged.values()), -1),
        last_action=last_action.float().clone(),
    )


def observation_space(history=4):
    from gymnasium import spaces

    if history < 1:
        raise ValueError("Observation history must be positive")
    return spaces.Dict(
        {
            k: spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)
            for k, n in dict(SIZES, history_actor=history * FRAME_SIZE).items()
        }
    )


def history_features(frames):
    return torch.cat([frames[:, :, start:end].flatten(1) for start, end in HISTORY_SLICES], -1)


class ObservationHistory:
    def __init__(self, num_envs, history, device):
        self.frames = torch.zeros(num_envs, history, FRAME_SIZE, device=device)

    def reset(self, ids):
        self.frames[ids] = 0

    def push(self, observation, *, ids=None):
        history = history_features(self.frames).clone()
        frame = torch.cat((observation["state"], observation["last_action"]), -1)
        if ids is None:
            self.frames[:, 1:] = self.frames[:, :-1].clone()
            self.frames[:, 0] = frame
        else:
            self.frames[ids, 1:] = self.frames[ids, :-1].clone()
            self.frames[ids, 0] = frame[ids]
        return dict(observation, history_actor=history)
