"""All K1 link frames and exact hinge velocities; GPU compilation is mandatory."""

import torch
import numpy as np
import triton
import triton.language as tl
from .math3d import quat_apply, quat_mul
from .joint_tracking_kernels import _rotate


@triton.jit
def _multiply(aw, ax, ay, az, bw, bx, by, bz):
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


@triton.jit
def _cross(ax, ay, az, bx, by, bz):
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


@triton.jit
def _body_frames(
    POSE,
    VELOCITY,
    GEOMETRY,
    OUT,
    N: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    DEPTH: tl.constexpr,
):
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    body = tl.arange(0, 32)
    valid = (row[:, None] < N) & (body[None, :] < 23)
    pbase = row[:, None] * PS0
    vbase = row[:, None] * VS0
    px = tl.full((4, 32), 0.0, tl.float32)
    py = px
    pz = px
    vx = px
    vy = px
    vz = px
    wx = px
    wy = px
    wz = px
    qw = tl.full((4, 32), 1.0, tl.float32)
    qx = px
    qy = px
    qz = px
    for depth in tl.static_range(DEPTH):
        entry = (body * DEPTH + depth) * 16
        tx = tl.load(GEOMETRY + entry, body < 23, 0.0)[None, :]
        ty = tl.load(GEOMETRY + entry + 1, body < 23, 0.0)[None, :]
        tz = tl.load(GEOMETRY + entry + 2, body < 23, 0.0)[None, :]
        bw = tl.load(GEOMETRY + entry + 3, body < 23, 1.0)[None, :]
        bx = tl.load(GEOMETRY + entry + 4, body < 23, 0.0)[None, :]
        by = tl.load(GEOMETRY + entry + 5, body < 23, 0.0)[None, :]
        bz = tl.load(GEOMETRY + entry + 6, body < 23, 0.0)[None, :]
        ax = tl.load(GEOMETRY + entry + 7, body < 23, 0.0)[None, :]
        ay = tl.load(GEOMETRY + entry + 8, body < 23, 0.0)[None, :]
        az = tl.load(GEOMETRY + entry + 9, body < 23, 0.0)[None, :]
        jx = tl.load(GEOMETRY + entry + 10, body < 23, 0.0)[None, :]
        jy = tl.load(GEOMETRY + entry + 11, body < 23, 0.0)[None, :]
        jz = tl.load(GEOMETRY + entry + 12, body < 23, 0.0)[None, :]
        address = tl.load(GEOMETRY + entry + 13, body < 23, -1.0).to(tl.int32)[None, :]
        reference = tl.load(GEOMETRY + entry + 14, body < 23, 0.0)[None, :]
        va = tl.load(GEOMETRY + entry + 15, body < 23, -1.0).to(tl.int32)[None, :]
        angle = (tl.load(POSE + pbase + address * PS1, valid & (address >= 0), 0.0) - reference) * 0.5
        rate = tl.load(VELOCITY + vbase + va * VS1, valid & (va >= 0), 0.0)
        hw = tl.cos(angle)
        sine = tl.sin(angle)
        hx = ax * sine
        hy = ay * sine
        hz = az * sine
        rx, ry, rz = _rotate(hw, hx, hy, hz, px - jx, py - jy, pz - jz)
        vx, vy, vz = _rotate(hw, hx, hy, hz, vx, vy, vz)
        cx, cy, cz = _cross(ax * rate, ay * rate, az * rate, rx, ry, rz)
        vx, vy, vz = vx + cx, vy + cy, vz + cz
        wx, wy, wz = _rotate(hw, hx, hy, hz, wx, wy, wz)
        wx, wy, wz = wx + ax * rate, wy + ay * rate, wz + az * rate
        px, py, pz = _rotate(bw, bx, by, bz, rx + jx, ry + jy, rz + jz)
        px, py, pz = px + tx, py + ty, pz + tz
        vx, vy, vz = _rotate(bw, bx, by, bz, vx, vy, vz)
        wx, wy, wz = _rotate(bw, bx, by, bz, wx, wy, wz)
        qw, qx, qy, qz = _multiply(hw, hx, hy, hz, qw, qx, qy, qz)
        qw, qx, qy, qz = _multiply(bw, bx, by, bz, qw, qx, qy, qz)
    rw = tl.load(POSE + pbase + 3 * PS1, row[:, None] < N, 1.0)
    rx = tl.load(POSE + pbase + 4 * PS1, row[:, None] < N, 0.0)
    ry = tl.load(POSE + pbase + 5 * PS1, row[:, None] < N, 0.0)
    rz = tl.load(POSE + pbase + 6 * PS1, row[:, None] < N, 0.0)
    norm = tl.rsqrt(rw * rw + rx * rx + ry * ry + rz * rz)
    rw, rx, ry, rz = rw * norm, rx * norm, ry * norm, rz * norm
    px, py, pz = _rotate(rw, rx, ry, rz, px, py, pz)
    vx, vy, vz = _rotate(rw, rx, ry, rz, vx, vy, vz)
    wx, wy, wz = _rotate(rw, rx, ry, rz, wx, wy, wz)
    ox = tl.load(VELOCITY + vbase + 3 * VS1, row[:, None] < N, 0.0)
    oy = tl.load(VELOCITY + vbase + 4 * VS1, row[:, None] < N, 0.0)
    oz = tl.load(VELOCITY + vbase + 5 * VS1, row[:, None] < N, 0.0)
    ox, oy, oz = _rotate(rw, rx, ry, rz, ox, oy, oz)
    cx, cy, cz = _cross(ox, oy, oz, px, py, pz)
    vx = vx + cx + tl.load(VELOCITY + vbase, row[:, None] < N, 0.0)
    vy = vy + cy + tl.load(VELOCITY + vbase + VS1, row[:, None] < N, 0.0)
    vz = vz + cz + tl.load(VELOCITY + vbase + 2 * VS1, row[:, None] < N, 0.0)
    wx, wy, wz = wx + ox, wy + oy, wz + oz
    px = px + tl.load(POSE + pbase, row[:, None] < N, 0.0)
    py = py + tl.load(POSE + pbase + PS1, row[:, None] < N, 0.0)
    pz = pz + tl.load(POSE + pbase + 2 * PS1, row[:, None] < N, 0.0)
    qw, qx, qy, qz = _multiply(rw, rx, ry, rz, qw, qx, qy, qz)
    out = (row[:, None] * 23 + body[None, :]) * 13
    tl.store(OUT + out, px, valid)
    tl.store(OUT + out + 1, py, valid)
    tl.store(OUT + out + 2, pz, valid)
    tl.store(OUT + out + 3, qw, valid)
    tl.store(OUT + out + 4, qx, valid)
    tl.store(OUT + out + 5, qy, valid)
    tl.store(OUT + out + 6, qz, valid)
    tl.store(OUT + out + 7, vx, valid)
    tl.store(OUT + out + 8, vy, valid)
    tl.store(OUT + out + 9, vz, valid)
    tl.store(OUT + out + 10, wx, valid)
    tl.store(OUT + out + 11, wy, valid)
    tl.store(OUT + out + 12, wz, valid)


class BodyKinematics:
    def __init__(self, robot, device):
        model = robot.model
        self.device = torch.device(device)
        self.body_ids = [i for i in range(1, model.nbody) if model.body_jntnum[i]]
        if (len(self.body_ids), model.nq, model.nv) != (23, 29, 28):
            raise ValueError("Full UFO K1 observations require 23 robot bodies")
        self.parents = [
            self.body_ids.index(int(model.body_parentid[i])) if int(model.body_parentid[i]) else -1
            for i in self.body_ids
        ]
        self.joints = []
        for body in self.body_ids:
            joint = int(model.body_jntadr[body]) if model.body_jntnum[body] else -1
            self.joints.append(joint)
        self.pos = torch.tensor(model.body_pos[self.body_ids], device=device, dtype=torch.float32)
        self.rot = torch.tensor(model.body_quat[self.body_ids], device=device, dtype=torch.float32)
        self.axis = torch.tensor(model.jnt_axis, device=device, dtype=torch.float32)
        self.pivot = torch.tensor(model.jnt_pos, device=device, dtype=torch.float32)
        self.reference = torch.tensor(model.qpos0, device=device, dtype=torch.float32)
        self.addresses = [int(v) for v in model.jnt_qposadr]
        self.vel_addresses = [int(v) for v in model.jnt_dofadr]
        chains = []
        root = self.body_ids[0]
        for source_body in self.body_ids:
            body = source_body
            chain = []
            while body != root:
                entry = np.zeros(16, np.float32)
                entry[:3] = model.body_pos[body]
                entry[3:7] = model.body_quat[body]
                entry[13] = entry[15] = -1
                if model.body_jntnum[body]:
                    joint = int(model.body_jntadr[body])
                    address = int(model.jnt_qposadr[joint])
                    entry[7:10] = model.jnt_axis[joint]
                    entry[10:13] = model.jnt_pos[joint]
                    entry[13] = address
                    entry[14] = model.qpos0[address]
                    entry[15] = model.jnt_dofadr[joint]
                chain.append(entry)
                body = int(model.body_parentid[body])
            chains.append(chain)
        self.depth = max(map(len, chains))
        geometry = np.zeros((23, self.depth, 16), np.float32)
        geometry[:, :, 3] = 1.0
        geometry[:, :, 13] = geometry[:, :, 15] = -1
        for index, chain in enumerate(chains):
            if chain:
                geometry[index, : len(chain)] = chain
        self.geometry = torch.tensor(geometry, device=device)

    def _compute(self, pose, velocity):
        root = torch.nn.functional.normalize(pose[:, 3:7], dim=-1)
        positions = [pose[:, :3]]
        rotations = [root]
        linear = [velocity[:, :3]]
        angular = [quat_apply(root, velocity[:, 3:6])]
        for body in range(1, 23):
            parent = self.parents[body]
            joint = self.joints[body]
            pre = quat_mul(rotations[parent], self.rot[body].expand_as(root))
            origin = positions[parent] + quat_apply(
                rotations[parent], self.pos[body].expand_as(positions[parent])
            )
            if joint >= 0:
                angle = (pose[:, self.addresses[joint]] - self.reference[self.addresses[joint]]) * 0.5
                hinge = torch.cat((angle.cos()[:, None], angle.sin()[:, None] * self.axis[joint]), -1)
                rotation = quat_mul(pre, hinge)
                origin = (
                    origin
                    + quat_apply(pre, self.pivot[joint].expand_as(origin))
                    - quat_apply(rotation, self.pivot[joint].expand_as(origin))
                )
                added = (
                    quat_apply(pre, self.axis[joint].expand_as(origin))
                    * velocity[:, self.vel_addresses[joint], None]
                )
                spin = angular[parent] + added
                speed = linear[parent] + torch.linalg.cross(angular[parent], origin - positions[parent])
                speed = speed + torch.linalg.cross(
                    added, -quat_apply(rotation, self.pivot[joint].expand_as(origin))
                )
            else:
                rotation = pre
                spin = angular[parent]
                speed = linear[parent] + torch.linalg.cross(spin, origin - positions[parent])
            positions.append(origin)
            rotations.append(rotation)
            linear.append(speed)
            angular.append(spin)
        return dict(
            body_position=torch.stack(positions, 1),
            body_orientation=torch.stack(rotations, 1),
            body_velocity=torch.stack(linear, 1),
            body_angular_velocity=torch.stack(angular, 1),
        )

    def __call__(self, pose, velocity):
        if (
            pose.shape != (len(pose), 29)
            or velocity.shape != (len(pose), 28)
            or pose.device != self.device
            or velocity.device != self.device
            or pose.dtype != torch.float32
            or velocity.dtype != torch.float32
        ):
            raise ValueError("Body FK requires matching FP32 qpos/qvel on its device")
        if self.device.type == "cpu":
            return self._compute(pose, velocity)
        out = torch.empty(len(pose), 23, 13, device=self.device)
        _body_frames[(triton.cdiv(len(pose), 4),)](
            pose,
            velocity,
            self.geometry,
            out,
            len(pose),
            *pose.stride(),
            *velocity.stride(),
            self.depth,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return dict(
            body_position=out[:, :, :3],
            body_orientation=out[:, :, 3:7],
            body_velocity=out[:, :, 7:10],
            body_angular_velocity=out[:, :, 10:13],
        )
