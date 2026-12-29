"""Booster Train command latency, applied before PD at each physics step.

The source samples independently for each actuator group and environment at
reset. It delays command positions/velocities, while using current measured
joint velocity for torque-speed clipping. This is separate from packet latency.
"""

import math

import torch

DELAY_PROFILE = "booster-train-k1-delay-v1"
SOURCE_DT = 0.005
SOURCE_STEPS = tuple(range(2, 9))
# Source group order: legs, feet, arms, head; fixed K1 joint order.
JOINT_GROUPS = [3] * 2 + [2] * 8 + [0] * 4 + [1] * 2 + [0] * 4 + [1] * 2


def local_delay_steps(physics_dt):
    if not math.isfinite(physics_dt) or physics_dt <= 0:
        raise ValueError("Actuator delay requires a positive finite physics timestep")
    return tuple(math.ceil(step * SOURCE_DT / physics_dt - 1e-10) for step in SOURCE_STEPS)


def delay_contract(physics_dt):
    steps = local_delay_steps(physics_dt)
    return dict(
        actuator_delay_profile=DELAY_PROFILE,
        command_delay_physics_steps=list(steps),
        command_delay_seconds=[step * physics_dt for step in steps],
        manufacturer_random_delay_imported=True,
        delay_source_physics_dt=SOURCE_DT,
        delay_source_steps=list(SOURCE_STEPS),
        delay_sampling="uniform source ticks; independent per environment and actuator group at reset",
        delay_groups=["legs", "feet", "arms", "head"],
        delay_startup="repeat first command until history is available",
        delay_quantization="ceil to local physics step; exact at source timestep",
        delay_feedback="commands delayed; measured position/velocity and torque envelope remain current",
    )


def reset_actuator_delay(robot):
    delay = getattr(robot, "_actuator_delay", None)
    if delay is not None:
        delay.reset()


class ActuatorCommandDelay:
    """Batched positions/velocities ring buffer, with isolated partial resets."""

    def __init__(self, num_envs, device, physics_dt, settings=None, dtype=torch.float32):
        profile = (settings or {}).get("actuator_delay_profile")
        if profile not in (None, DELAY_PROFILE):
            raise ValueError(f"Unknown actuator delay profile: {profile}")
        self.enabled = profile is not None
        self.num_envs, self.device = num_envs, torch.device(device)
        self.steps = torch.tensor(
            local_delay_steps(physics_dt) if self.enabled else [0], device=self.device, dtype=torch.long
        )
        self.length = max(local_delay_steps(physics_dt)) + 1 if self.enabled else 1
        self.history = torch.zeros((self.length, num_envs, 22, 2), device=self.device, dtype=dtype)
        self.count = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.lags = torch.zeros((num_envs, 4), device=self.device, dtype=torch.long)
        self.groups = torch.tensor(JOINT_GROUPS, device=self.device)
        self.rows = torch.arange(num_envs, device=self.device)[:, None]
        self.joints = torch.arange(22, device=self.device)[None, :]
        self.pointer = -1
        self.reset()

    def reset(self, ids=None):
        indices = (
            torch.arange(self.num_envs, device=self.device)
            if ids is None
            else torch.as_tensor(ids, device=self.device, dtype=torch.long)
        )
        if (
            indices.ndim != 1
            or len(indices.unique()) != len(indices)
            or ((indices < 0).any() or (indices >= self.num_envs).any())
        ):
            raise ValueError("Delay reset IDs must be unique valid environment indices")
        self.count[indices] = 0
        self.history[:, indices] = 0
        if self.enabled:
            draws = torch.randint(len(self.steps), (len(indices), 4), device=self.device)
            self.lags[indices] = self.steps[draws]

    def compute(self, targets, velocities):
        if targets.shape != (self.num_envs, 22) or velocities.shape != targets.shape:
            raise ValueError("Actuator delay requires positions and velocities shaped (num_envs, 22)")
        if not self.enabled:
            return targets, velocities
        self.pointer = (self.pointer + 1) % self.length
        self.history[self.pointer, :, :, 0] = targets
        self.history[self.pointer, :, :, 1] = velocities
        # Restrict retrieval to commands received since each environment's reset.
        # This repeats its first command without host-side GPU synchronization.
        lag = torch.minimum(self.lags[:, self.groups], self.count[:, None])
        index = (self.pointer - lag) % self.length
        result = self.history[index, self.rows, self.joints]
        self.count.add_(1).clamp_(max=self.length)
        return result[:, :, 0], result[:, :, 1]
