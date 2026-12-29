"""GPU-resident composed reference chains and a single fractional-query kernel."""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .joint_reference import DT


@triton.jit
def _interpolate(POSES, env, tick, column, valid, FRAMES: tl.constexpr):
    lo = tl.floor(tick).to(tl.int32)
    hi = tl.minimum(lo + 1, FRAMES - 1)
    fraction = tick - lo
    mask = valid[:, None] & (column[None, :] < 29)
    a = tl.load(POSES + (env[:, None] * FRAMES + lo[:, None]) * 29 + column[None, :], mask, 0.0)
    b = tl.load(POSES + (env[:, None] * FRAMES + hi[:, None]) * 29 + column[None, :], mask, 0.0)
    pose = a * (1.0 - fraction[:, None]) + b * fraction[:, None]
    is_quat = (column >= 3) & (column < 7)
    norm = tl.sqrt(tl.sum(tl.where(is_quat[None, :], pose * pose, 0.0), axis=1))
    return tl.where(is_quat[None, :], pose / tl.maximum(norm[:, None], 1.0e-20), pose)


@triton.jit
def _reference(
    POSES, IDS, TICKS, INITIALIZED, OUT, N: tl.constexpr, ENVS: tl.constexpr, FRAMES: tl.constexpr
):
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    col = tl.arange(0, 32)
    env = tl.load(IDS + row, row < N, 0)
    tick = tl.load(TICKS + row, row < N, 0).to(tl.float32)
    valid = (row < N) & (env >= 0) & (env < ENVS) & (tick >= 0.0) & (tick <= FRAMES - 1)
    valid = valid & tl.load(INITIALIZED + env, valid, 0)
    pose = _interpolate(POSES, env, tick, col, valid, FRAMES)
    before = _interpolate(POSES, env, tl.where(tick < 1.0, tick, tick - 1.0), col, valid, FRAMES)
    after = _interpolate(POSES, env, tl.where(tick < 1.0, tick + 1.0, tick), col, valid, FRAMES)
    velocity = (after - before) * 50.0
    aw = tl.sum(tl.where(col[None, :] == 3, after, 0.0), axis=1)
    ax = tl.sum(tl.where(col[None, :] == 4, after, 0.0), axis=1)
    ay = tl.sum(tl.where(col[None, :] == 5, after, 0.0), axis=1)
    az = tl.sum(tl.where(col[None, :] == 6, after, 0.0), axis=1)
    bw = tl.sum(tl.where(col[None, :] == 3, before, 0.0), axis=1)
    bx = -tl.sum(tl.where(col[None, :] == 4, before, 0.0), axis=1)
    by = -tl.sum(tl.where(col[None, :] == 5, before, 0.0), axis=1)
    bz = -tl.sum(tl.where(col[None, :] == 6, before, 0.0), axis=1)
    dw = aw * bw - ax * bx - ay * by - az * bz
    dx = aw * bx + ax * bw + ay * bz - az * by
    dy = aw * by - ax * bz + ay * bw + az * bx
    dz = aw * bz + ax * by - ay * bx + az * bw
    sign = tl.where(dw < 0.0, -1.0, 1.0)
    sine = tl.sqrt(dx * dx + dy * dy + dz * dz)
    angle = 2.0 * libdevice.atan2(sine, tl.maximum(dw * sign, 0.0))
    factor = sign * angle * 50.0 / tl.maximum(sine, 1.0e-12)
    angular = (
        tl.where(col[None, :] == 0, dx[:, None], tl.where(col[None, :] == 1, dy[:, None], dz[:, None]))
        * factor[:, None]
    )
    nan = float("nan")
    tl.store(
        OUT + row[:, None] * 57 + col[None, :],
        tl.where(valid[:, None], pose, nan),
        (row[:, None] < N) & (col[None, :] < 29),
    )
    tl.store(
        OUT + row[:, None] * 57 + 29 + col[None, :],
        tl.where(valid[:, None], velocity, nan),
        (row[:, None] < N) & (col[None, :] < 3),
    )
    tl.store(
        OUT + row[:, None] * 57 + 32 + col[None, :],
        tl.where(valid[:, None], angular, nan),
        (row[:, None] < N) & (col[None, :] < 3),
    )
    tl.store(
        OUT + row[:, None] * 57 + 28 + col[None, :],
        tl.where(valid[:, None], velocity, nan),
        (row[:, None] < N) & (col[None, :] >= 7) & (col[None, :] < 29),
    )


def _pose_torch(poses, ids, ticks):
    lo = ticks.floor().long()
    hi = (lo + 1).clamp_max(poses.shape[1] - 1)
    fraction = (ticks - lo)[:, None]
    value = poses[ids, lo] * (1.0 - fraction) + poses[ids, hi] * fraction
    return torch.cat(
        (value[:, :3], torch.nn.functional.normalize(value[:, 3:7], dim=-1), value[:, 7:]), dim=-1
    )


def _frames_torch(poses, ids, ticks):
    pose = _pose_torch(poses, ids, ticks)
    before = _pose_torch(poses, ids, torch.where(ticks < 1.0, ticks, ticks - 1.0))
    after = _pose_torch(poses, ids, torch.where(ticks < 1.0, ticks + 1.0, ticks))
    aw, ax, ay, az = after[:, 3:7].unbind(-1)
    bw, bx, by, bz = (before[:, 3:7] * before.new_tensor([1.0, -1.0, -1.0, -1.0])).unbind(-1)
    delta = torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )
    delta = delta * torch.where(delta[:, :1] < 0.0, -1.0, 1.0)
    sine = torch.linalg.vector_norm(delta[:, 1:], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sine, delta[:, :1].clamp_min(0.0))
    angular = delta[:, 1:] * (angle / sine.clamp_min(1.0e-12)) / DT
    return torch.cat(
        (pose, (after[:, :3] - before[:, :3]) / DT, angular, (after[:, 7:] - before[:, 7:]) / DT), dim=-1
    )


class DeviceJointReference:
    """One transfer at episode reset; all tick queries stay on the device.

    Query indices/times are an internal environment contract. Invalid GPU entries
    produce NaN instead of an unsafe load; the trainer's numeric guard reports it.
    CPU execution is the small-test oracle, never an automatic runtime fallback.
    """

    def __init__(self, library, device):
        self.library = library
        self.device = torch.device(device)
        self.poses = torch.empty(library.poses.shape, device=device, dtype=torch.float32)
        self.initialized = torch.empty(library.num_envs, device=device, dtype=torch.bool)
        self.sync()

    def sync(self, ids=None):
        if ids is not None:
            ids = np.asarray(ids, dtype=np.int64)
            if len(ids) == self.library.num_envs and np.array_equal(ids, np.arange(self.library.num_envs)):
                ids = None
        if ids is None:
            self.poses.copy_(torch.from_numpy(self.library.poses))
            self.initialized.copy_(torch.from_numpy(self.library.initialized))
        else:
            ids = np.asarray(ids, dtype=np.int64)
            selected = torch.as_tensor(ids, device=self.device)
            self.poses.index_copy_(0, selected, torch.as_tensor(self.library.poses[ids], device=self.device))
            self.initialized.index_copy_(
                0, selected, torch.as_tensor(self.library.initialized[ids], device=self.device)
            )

    def frames(self, ids, ticks):
        if not isinstance(ids, torch.Tensor) or not isinstance(ticks, torch.Tensor):
            raise TypeError("Device reference ids and ticks must be device tensors")
        if ids.device != self.device or ticks.device != self.device:
            raise ValueError("Device reference indices and times must share the pose device")
        ids, ticks = torch.broadcast_tensors(ids, ticks)
        ids, ticks = ids.reshape(-1).contiguous(), ticks.reshape(-1).contiguous()
        if self.device.type == "cuda":
            out = torch.empty((ids.numel(), 57), dtype=torch.float32, device=self.device)
            _reference[(triton.cdiv(ids.numel(), 4),)](
                self.poses,
                ids,
                ticks,
                self.initialized,
                out,
                ids.numel(),
                self.library.num_envs,
                self.library.chain_frames,
                num_warps=4,
                enable_fp_fusion=False,
            )
        else:
            out = _frames_torch(self.poses, ids.long(), ticks.float())
        return dict(
            root_position=out[:, :3],
            root_orientation=out[:, 3:7],
            joint_position=out[:, 7:29],
            root_velocity=out[:, 29:35],
            joint_velocity=out[:, 35:57],
        )
