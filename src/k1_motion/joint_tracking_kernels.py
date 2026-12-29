"""Single-launch world joint-anchor FK derived from the native MuJoCo model.

Each lane follows one joint's chain to the floating root. This repeats a few
ancestor rotations but avoids inter-block dependencies and per-link launches.
Static geometry is uploaded once; neither reference nor simulated poses leave
the device during rollout.
"""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(w, x, y, z, vx, vy, vz):
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx


@triton.jit
def _joint_anchors(
    POSE, GEOMETRY, OUT, N: tl.constexpr, PS0: tl.constexpr, PS1: tl.constexpr, DEPTH: tl.constexpr
):
    env = tl.program_id(0) * 4 + tl.arange(0, 4)
    joint = tl.arange(0, 32)
    valid = (env[:, None] < N) & (joint[None, :] < 22)
    base = env[:, None] * PS0
    # Geometry columns: body xyz, body wxyz, joint axis xyz, joint pivot xyz,
    # qpos address, qpos reference; the final row stores the target local pivot.
    initial = (joint * (DEPTH + 1) + DEPTH) * 15
    vx = tl.broadcast_to(tl.load(GEOMETRY + initial + 10, joint < 22, 0.0)[None, :], (4, 32))
    vy = tl.broadcast_to(tl.load(GEOMETRY + initial + 11, joint < 22, 0.0)[None, :], (4, 32))
    vz = tl.broadcast_to(tl.load(GEOMETRY + initial + 12, joint < 22, 0.0)[None, :], (4, 32))
    for depth in tl.static_range(DEPTH):
        step = (joint * (DEPTH + 1) + depth) * 15
        px = tl.load(GEOMETRY + step + 10, joint < 22, 0.0)[None, :]
        py = tl.load(GEOMETRY + step + 11, joint < 22, 0.0)[None, :]
        pz = tl.load(GEOMETRY + step + 12, joint < 22, 0.0)[None, :]
        address = tl.load(GEOMETRY + step + 13, joint < 22, -1.0).to(tl.int32)[None, :]
        reference = tl.load(GEOMETRY + step + 14, joint < 22, 0.0)[None, :]
        angle = (tl.load(POSE + base + address * PS1, valid & (address >= 0), 0.0) - reference) * 0.5
        sine = tl.sin(angle)
        qw = tl.cos(angle)
        qx = tl.load(GEOMETRY + step + 7, joint < 22, 0.0)[None, :] * sine
        qy = tl.load(GEOMETRY + step + 8, joint < 22, 0.0)[None, :] * sine
        qz = tl.load(GEOMETRY + step + 9, joint < 22, 0.0)[None, :] * sine
        vx, vy, vz = _rotate(qw, qx, qy, qz, vx - px, vy - py, vz - pz)
        vx, vy, vz = vx + px, vy + py, vz + pz
        qw = tl.load(GEOMETRY + step + 3, joint < 22, 1.0)[None, :]
        qx = tl.load(GEOMETRY + step + 4, joint < 22, 0.0)[None, :]
        qy = tl.load(GEOMETRY + step + 5, joint < 22, 0.0)[None, :]
        qz = tl.load(GEOMETRY + step + 6, joint < 22, 0.0)[None, :]
        vx, vy, vz = _rotate(qw, qx, qy, qz, vx, vy, vz)
        vx += tl.load(GEOMETRY + step, joint < 22, 0.0)[None, :]
        vy += tl.load(GEOMETRY + step + 1, joint < 22, 0.0)[None, :]
        vz += tl.load(GEOMETRY + step + 2, joint < 22, 0.0)[None, :]
    qw = tl.load(POSE + base + 3 * PS1, env[:, None] < N, 1.0)
    qx = tl.load(POSE + base + 4 * PS1, env[:, None] < N, 0.0)
    qy = tl.load(POSE + base + 5 * PS1, env[:, None] < N, 0.0)
    qz = tl.load(POSE + base + 6 * PS1, env[:, None] < N, 0.0)
    inverse = tl.rsqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    vx, vy, vz = _rotate(qw * inverse, qx * inverse, qy * inverse, qz * inverse, vx, vy, vz)
    vx += tl.load(POSE + base, env[:, None] < N, 0.0)
    vy += tl.load(POSE + base + PS1, env[:, None] < N, 0.0)
    vz += tl.load(POSE + base + 2 * PS1, env[:, None] < N, 0.0)
    out = (env[:, None] * 22 + joint[None, :]) * 3
    tl.store(OUT + out, vx, valid)
    tl.store(OUT + out + 1, vy, valid)
    tl.store(OUT + out + 2, vz, valid)


def _rotate_torch(quat, vector):
    xyz = quat[..., 1:]
    cross = 2.0 * torch.linalg.cross(xyz.expand_as(vector), vector)
    return vector + quat[..., :1] * cross + torch.linalg.cross(xyz.expand_as(vector), cross)


class JointAnchorKinematics:
    """Compute MuJoCo xanchor[1:23] from N x 29 qpos using immutable geometry."""

    def __init__(self, robot, device):
        model = robot.model
        self.device = torch.device(device)
        if (model.nq, model.nv, model.njnt) != (29, 28, 23):
            raise ValueError("Joint-anchor FK requires the 22-hinge K1 model")
        root = int(model.jnt_bodyid[0])
        if model.jnt_type[0] != 0 or model.body_parentid[root] != 0:
            raise ValueError("Joint-anchor FK requires one world-parented floating root")
        chains = []
        for joint in range(1, 23):
            body, chain = int(model.jnt_bodyid[joint]), []
            while body != root:
                if body == 0:
                    raise ValueError("Joint-anchor FK joint is outside the floating root")
                entry = np.zeros(15, np.float32)
                entry[:3], entry[3:7] = model.body_pos[body], model.body_quat[body]
                entry[13] = -1
                if model.body_jntnum[body]:
                    source = int(model.body_jntadr[body])
                    if model.body_jntnum[body] != 1 or model.jnt_type[source] != 3:
                        raise ValueError("Joint-anchor FK supports one hinge per articulated body")
                    address = int(model.jnt_qposadr[source])
                    entry[7:10], entry[10:13] = model.jnt_axis[source], model.jnt_pos[source]
                    entry[13], entry[14] = address, model.qpos0[address]
                chain.append(entry)
                body = int(model.body_parentid[body])
            chains.append(chain)
        self.depth = max(map(len, chains))
        geometry = np.zeros((22, self.depth + 1, 15), dtype=np.float32)
        geometry[:, :, 3], geometry[:, :, 13] = 1.0, -1.0
        for joint, chain in enumerate(chains):
            geometry[joint, : len(chain)] = chain
            geometry[joint, self.depth, 10:13] = model.jnt_pos[joint + 1]
        self.geometry = torch.as_tensor(geometry, device=device)

    def __call__(self, qpos):
        if qpos.ndim != 2 or qpos.shape[1] != 29 or qpos.dtype != torch.float32:
            raise ValueError("Joint-anchor FK requires FP32 N x 29 qpos")
        if qpos.device != self.device:
            raise ValueError("Joint-anchor FK pose and geometry devices differ")
        if self.device.type == "cuda":
            result = torch.empty((len(qpos), 22, 3), device=self.device, dtype=torch.float32)
            _joint_anchors[(triton.cdiv(len(qpos), 4),)](
                qpos,
                self.geometry,
                result,
                len(qpos),
                *qpos.stride(),
                self.depth,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return result
        value = self.geometry[:, self.depth, 10:13].expand(len(qpos), -1, -1)
        for depth in range(self.depth):
            geometry = self.geometry[:, depth]
            address = geometry[:, 13].long()
            angle = torch.where(address[None] >= 0, qpos[:, address.clamp_min(0)], 0.0)
            angle = (angle - geometry[None, :, 14]) * 0.5
            quat = torch.cat((angle.cos()[..., None], angle.sin()[..., None] * geometry[None, :, 7:10]), -1)
            pivot = geometry[None, :, 10:13]
            value = _rotate_torch(quat, value - pivot) + pivot
            value = _rotate_torch(geometry[None, :, 3:7], value) + geometry[None, :, :3]
        root = torch.nn.functional.normalize(qpos[:, None, 3:7], dim=-1)
        return _rotate_torch(root, value) + qpos[:, None, :3]
