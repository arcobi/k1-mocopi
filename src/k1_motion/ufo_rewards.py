"""Default pinned UFO FB auxiliary terms over measured K1 state, in SI units."""

import torch

from .math3d import quat_apply, quat_inv
from .ufo_agent import upstream_path

upstream_path()
from humanoidverse.agents.presets.fb import build_fb_agent

_PRESET = build_fb_agent()
AUX_NAMES = tuple(_PRESET.aux_rewards)
AUX_WEIGHTS = dict(_PRESET.aux_rewards_scaling)
del _PRESET


def auxiliary_rewards(
    *,
    q,
    limits,
    torques,
    effort_limits,
    action,
    last_action,
    undesired_contact,
    foot_forces,
    foot_orientation,
    foot_velocity,
    ankle_roll_indices,
):
    foot_contact = foot_forces[:, :, 2] > 1.0
    gravity = torch.zeros_like(foot_forces)
    gravity[:, :, 2] = -1.0
    projected = quat_apply(quat_inv(foot_orientation), gravity)
    return dict(
        penalty_torques=torques.square().sum(-1),
        penalty_action_rate=(last_action - action).square().sum(-1),
        limits_dof_pos=(-(q - limits[:, 0])).clamp_min(0).sum(-1) + (q - limits[:, 1]).clamp_min(0).sum(-1),
        limits_torque=(torques.abs() - effort_limits * 0.95).clamp_min(0).sum(-1),
        penalty_undesired_contact=undesired_contact,
        penalty_ankle_roll=q[:, ankle_roll_indices].square().sum(-1),
        penalty_feet_ori=(projected[:, :, :2].square().sum(-1).sqrt() * foot_contact).sum(-1),
        penalty_slippage=(foot_velocity.norm(dim=-1) * (foot_forces.norm(dim=-1) > 1.0)).sum(-1),
    )
