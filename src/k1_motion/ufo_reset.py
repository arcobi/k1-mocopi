"""Place reset poses above the floor using the qualified native collision model."""

from itertools import product
from types import SimpleNamespace
import mujoco
import numpy as np
import torch
import triton
import triton.language as tl
from .ufo_kinematics import BodyKinematics
from .math3d import quat_apply, quat_inv

RESET_GEOMETRY_CONTRACT = dict(
    version="native-reference-reset-geometry-v1",
    minimum_ground_gap_m=0.0005,
    geometry="all active qualified native collision shapes",
    lie_down_velocity="rotate world linear and angular velocity with the root",
    pose_repair="upward root translation only; joint positions and velocities unchanged",
)


@triton.jit
def _bottom(
    POS,
    ROT,
    POINTS,
    COUNT,
    CYLINDERS,
    CYLCOUNT,
    OUT,
    N: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
    POINT_BLOCK: tl.constexpr,
    CYL_BLOCK: tl.constexpr,
):
    world = tl.program_id(0)
    body = tl.program_id(1)
    base = world * RS0 + body * RS1
    w = tl.load(ROT + base)
    x = tl.load(ROT + base + 1)
    y = tl.load(ROT + base + 2)
    z = tl.load(ROT + base + 3)
    norm = tl.rsqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w * norm, x * norm, y * norm, z * norm
    ux = 2 * (x * z - w * y)
    uy = 2 * (y * z + w * x)
    uz = 1 - 2 * (x * x + y * y)
    point = tl.arange(0, POINT_BLOCK)
    valid = point < tl.load(COUNT + body)
    address = (body * POINT_BLOCK + point) * 3
    px = tl.load(POINTS + address, valid, 0.0)
    py = tl.load(POINTS + address + 1, valid, 0.0)
    pz = tl.load(POINTS + address + 2, valid, 0.0)
    minimum = tl.min(tl.where(valid, ux * px + uy * py + uz * pz, float("inf")), 0)
    cylinder = tl.arange(0, CYL_BLOCK)
    valid = cylinder < tl.load(CYLCOUNT + body)
    address = (body * CYL_BLOCK + cylinder) * 8
    cx = tl.load(CYLINDERS + address, valid, 0.0)
    cy = tl.load(CYLINDERS + address + 1, valid, 0.0)
    cz = tl.load(CYLINDERS + address + 2, valid, 0.0)
    ax = tl.load(CYLINDERS + address + 3, valid, 0.0)
    ay = tl.load(CYLINDERS + address + 4, valid, 0.0)
    az = tl.load(CYLINDERS + address + 5, valid, 1.0)
    radius = tl.load(CYLINDERS + address + 6, valid, 0.0)
    half = tl.load(CYLINDERS + address + 7, valid, 0.0)
    dot = ux * ax + uy * ay + uz * az
    support = radius * tl.sqrt(tl.maximum(0.0, 1 - dot * dot)) + half * tl.abs(dot)
    minimum = tl.minimum(
        minimum, tl.min(tl.where(valid, ux * cx + uy * cy + uz * cz - support, float("inf")), 0)
    )
    height = tl.load(POS + world * PS0 + body * PS1 + 2)
    tl.store(OUT + world * 23 + body, height + minimum)


class NativeResetGeometry:
    def __init__(self, model, device):
        self.device = torch.device(device)
        self.kinematics = BodyKinematics(SimpleNamespace(model=model), self.device)
        points = [[] for _ in range(23)]
        cylinders = [[] for _ in range(23)]
        body_index = {body: i for i, body in enumerate(self.kinematics.body_ids)}
        corners = np.asarray(list(product((-1.0, 1.0), repeat=3)))
        for geom in np.flatnonzero(
            (model.geom_bodyid > 0) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        ):
            body = body_index[int(model.geom_bodyid[geom])]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
            rotation = rotation.reshape(3, 3)
            kind = model.geom_type[geom]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                vertices = corners * model.geom_size[geom]
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                cylinders[body].append(np.r_[model.geom_pos[geom], rotation[:, 2], model.geom_size[geom, :2]])
                continue
            else:
                raise ValueError("Reset floor support requires an explicit native shape implementation")
            points[body].extend(vertices @ rotation.T + model.geom_pos[geom])
        self.point_block = triton.next_power_of_2(max(map(len, points)))
        self.cylinder_block = triton.next_power_of_2(max(1, max(map(len, cylinders))))
        vertices = np.zeros((23, self.point_block, 3), np.float32)
        analytic = np.zeros((23, self.cylinder_block, 8), np.float32)
        for body in range(23):
            if points[body]:
                vertices[body, : len(points[body])] = points[body]
            if cylinders[body]:
                analytic[body, : len(cylinders[body])] = cylinders[body]
        self.points = torch.tensor(vertices, device=self.device)
        self.count = torch.tensor(list(map(len, points)), device=self.device, dtype=torch.int32)
        self.cylinders = torch.tensor(analytic, device=self.device)
        self.cylinder_count = torch.tensor(list(map(len, cylinders)), device=self.device, dtype=torch.int32)
        if self.device.type == "cpu":
            self.flat_points = torch.tensor(
                np.concatenate([np.asarray(p).reshape(-1, 3) for p in points]), dtype=torch.float32
            )
            self.point_bodies = torch.tensor(
                np.repeat(np.arange(23), list(map(len, points))), dtype=torch.long
            )

    def minimum_height(self, pose):
        if self.device.type == "cpu" and len(pose) > 32:
            return torch.cat(
                [self.minimum_height(pose[start : start + 32]) for start in range(0, len(pose), 32)]
            )
        frames = self.kinematics(pose, torch.zeros(len(pose), 28, device=self.device))
        positions, rotations = frames["body_position"], frames["body_orientation"]
        if self.device.type == "cuda":
            result = torch.empty(len(pose), 23, device=self.device)
            _bottom[(len(pose), 23)](
                positions,
                rotations,
                self.points,
                self.count,
                self.cylinders,
                self.cylinder_count,
                result,
                len(pose),
                *positions.stride()[:2],
                *rotations.stride()[:2],
                self.point_block,
                self.cylinder_block,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return result.amin(1)
        rotations = torch.nn.functional.normalize(rotations, dim=-1)
        up = torch.zeros_like(positions)
        up[:, :, 2] = 1
        local_up = quat_apply(quat_inv(rotations), up)
        heights = (local_up[:, self.point_bodies] * self.flat_points[None]).sum(-1) + positions[
            :, self.point_bodies, 2
        ]
        minimum = heights.amin(1)
        center = (local_up[:, :, None, :] * self.cylinders[None, :, :, :3]).sum(-1)
        dot = (local_up[:, :, None, :] * self.cylinders[None, :, :, 3:6]).sum(-1)
        support = (
            self.cylinders[None, :, :, 6] * (1 - dot.square()).clamp_min(0).sqrt()
            + self.cylinders[None, :, :, 7] * dot.abs()
        )
        cylinder_mask = (
            torch.arange(self.cylinder_block, device=self.device)[None, :] < self.cylinder_count[:, None]
        )
        analytic_bottom = (
            (positions[:, :, 2, None] + center - support)
            .masked_fill(~cylinder_mask[None], torch.inf)
            .amin((1, 2))
        )
        return torch.minimum(minimum, analytic_bottom)

    def project(self, reference):
        pose = torch.cat(
            (reference["root_position"], reference["root_orientation"], reference["joint_position"]), -1
        )
        lift = (RESET_GEOMETRY_CONTRACT["minimum_ground_gap_m"] - self.minimum_height(pose)).clamp_min(0)
        result = dict(reference)
        result["root_position"] = reference["root_position"].clone()
        result["root_position"][:, 2] += lift
        return result
