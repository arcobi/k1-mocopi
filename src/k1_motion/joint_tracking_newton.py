"""Device-resident joint tracking using the qualified native MuJoCo-Warp solver.

Load the exact qualified Newton conversion and its per-world parameters.
Native stepping retains the validated solver equations and FP64 positions.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

from .fall import HEAD_BODIES, SHOULDER_BODIES
from .joint_tracking_kernels import JointAnchorKinematics
from .math3d import quat_apply, quat_inv
from .newton_training_contract import (
    load_runtime_identity,
    validate_device_identity,
    validate_resident_snapshot,
    check_training_admission,
    validate_module_origins,
)


@wp.kernel(enable_backward=False)
def _native_pd(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    target: wp.array2d[float],
    kp: wp.array[float],
    kd: wp.array[float],
    effort: wp.array[float],
    nominal: wp.array[float],
    knee: wp.array[float],
    limits: wp.array2d[float],
    forces: wp.array2d[float],
    saturated: wp.array2d[float],
    normalized: wp.array2d[float],
):
    world, joint = wp.tid()
    speed = qvel[world, joint + 6]
    requested = (
        kp[joint]
        * (wp.clamp(target[world, joint], limits[joint, 0], limits[joint, 1]) - qpos[world, joint + 7])
        - kd[joint] * speed
    )
    width = wp.max(nominal[joint] - wp.clamp(knee[joint], 0.0, nominal[joint]), 1.0e-6)
    available = effort[joint] * wp.clamp((nominal[joint] - wp.abs(speed)) / width, 0.0, 1.0)
    applied = wp.clamp(requested, -available, available)
    forces[world, joint + 6] = applied
    saturated[world, joint] = float(wp.abs(requested) > available)
    normalized[world, joint] = wp.abs(applied) / effort[joint]


@wp.kernel(enable_backward=False)
def _contacts(
    count: wp.array[int],
    worldid: wp.array[int],
    geom: wp.array[wp.vec2i],
    distance: wp.array[float],
    body: wp.array[int],
    category: wp.array[int],
    self_hit: wp.array[int],
    torso: wp.array[int],
    head: wp.array[int],
    shoulder: wp.array[int],
):
    row = wp.tid()
    if row < count[0] and distance[row] <= 0.0:
        world = worldid[row]
        first, second = geom[row][0], geom[row][1]
        b1, b2 = body[first], body[second]
        if b1 != 0 and b2 != 0:
            wp.atomic_max(self_hit, world, 1)
        elif b1 == 0 or b2 == 0:
            other = second
            if b2 == 0:
                other = first
            kind = category[other]
            if kind == 1:
                wp.atomic_max(torso, world, 1)
            elif kind == 2:
                wp.atomic_max(head, world, 1)
            elif kind == 3:
                wp.atomic_max(shoulder, world, 1)


@wp.kernel(enable_backward=False)
def _body_contact_forces(
    count: wp.array[int],
    worldid: wp.array[int],
    geom: wp.array[wp.vec2i],
    body: wp.array[int],
    frames: wp.array[wp.mat33],
    friction: wp.array[vec5],
    dimensions: wp.array[int],
    addresses: wp.array2d[int],
    forces: wp.array2d[float],
    cone: int,
    njmax: int,
    result: wp.array2d[wp.vec3],
):
    row = wp.tid()
    if row >= count[0] or addresses[row, 0] < 0:
        return
    first, second = geom[row][0], geom[row][1]
    if first < 0 or second < 0:
        return
    world = worldid[row]
    force = wp.spatial_top(
        contact_force_fn(
            cone, frames, friction, dimensions, addresses, forces, njmax, count, world, row, True
        )
    )
    b1, b2 = body[first], body[second]
    if b1 != 0:
        wp.atomic_add(result, world, b1, -force)
    if b2 != 0:
        wp.atomic_add(result, world, b2, force)


class _NewtonWorldBatch:
    """One qualified native batch, resident on the shared Torch/Warp stream."""

    def __init__(
        self,
        spec,
        num_envs,
        device,
        action_settings=None,
        *,
        require_training_admission=True,
        measure_ufo_contact=False,
        ufo_domain_randomization=False,
        ufo_seed=73,
    ):
        self.device, self.num_envs = torch.device(device), num_envs
        self.ufo_domain_randomization = bool(ufo_domain_randomization)
        if self.device.type != "cuda":
            raise RuntimeError("Newton native physics requires a manifest-qualified GPU device")
        self.runtime = Path(os.environ["K1_NEWTON_RUNTIME"]).resolve()
        identity = load_runtime_identity(self.runtime, os.environ["K1_NEWTON_RUNTIME_MANIFEST_SHA256"])
        training_admitted = check_training_admission(
            identity, require_training_admission=require_training_admission
        )
        role = os.environ.get("K1_NEWTON_DEVICE_ROLE", "primary")
        from newton.solvers import SolverMuJoCo

        validate_module_origins(
            self.runtime,
            dict(
                mujoco_warp=mjw.__file__,
                warp=wp.__file__,
                newton=sys.modules[SolverMuJoCo.__module__].__file__,
            ),
        )
        wp.config.mode = "release"
        wp.init()
        self.wp_device = wp.get_device(str(self.device))
        validate_device_identity(
            identity,
            role,
            architecture=self.wp_device.arch_str,
            pci_components=[int(part, 16) for part in self.wp_device.pci_bus_id.split(":")],
            name=self.wp_device.name,
            is_hip=self.wp_device.is_hip,
        )
        self.stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        self.asset_contract = json.loads((self.runtime / "assets/booster/contract.json").read_text())
        if action_settings != self.asset_contract["action_settings"]:
            raise RuntimeError("Retain the qualified manufacturer actuator contract")
        for name, digest in self.asset_contract["files_sha256"].items():
            if hashlib.sha256((self.runtime / "assets/booster" / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError("Qualified cooked geometry changed: " + name)
        self.source_model = mujoco.MjModel.from_binary_path(str(self.runtime / identity["native_model"]))
        if (self.source_model.nq, self.source_model.nv, self.source_model.ngeom) != (29, 28, 565):
            raise RuntimeError("Newton requires all 564 cooked robot shapes and the plane")
        self.substeps, self.physics_dt, self.steps = spec.substeps, spec.model.opt.timestep, 0
        if self.physics_dt != 0.002 or self.substeps != 10:
            raise RuntimeError("Retain 2 ms physics and 50 Hz control")
        os.environ["MJW_LS_ITERS_HIP_CAP"] = str(self.source_model.opt.ls_iterations)
        no_reset = int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
        self.source_model.opt.disableflags |= no_reset
        with wp.ScopedStream(self.stream):
            self.source_model.opt.disableflags &= ~no_reset
            try:
                self.model = mjw.put_model(self.source_model)
            finally:
                self.source_model.opt.disableflags |= no_reset
            self.model.opt.disableflags |= no_reset
            SolverMuJoCo._expand_model_fields(None, self.model, num_envs)
            with np.load(self.runtime / "assets/booster/qualified-world-parameters.npz") as values:
                for prefix, owner in [("model", self.model), ("opt", self.model.opt)]:
                    for name in owner.__dataclass_fields__:
                        key = prefix + "." + name
                        value = getattr(owner, name)
                        if (
                            key in values
                            and isinstance(value, wp.array)
                            and value.shape[0] == num_envs
                            and value.numpy().shape[1:] == values[key].shape[1:]
                        ):
                            value.assign(np.repeat(values[key], num_envs, axis=0))
            self.data = mjw.make_data(self.source_model, nworld=num_envs, nconmax=512, njmax=16384)
            wp.to_torch(self.data.qpos).copy_(
                torch.tensor(self.asset_contract["initial_qpos"], device=self.device)
            )
            self.data.qvel.zero_()
            self.data.time.zero_()
            self.precision = mjw.enable_position_precision(self.model, self.data)
            self.ordering = mjw.enable_contact_ordering(self.model, self.data)
            if identity["body_broadphase"]:
                with wp.ScopedStream(self.data._stream_collision):
                    mjw.enable_body_broadphase(self.model, self.data)
            self.pd = {
                name: wp.array(self.asset_contract[name], dtype=wp.float32, device=self.wp_device)
                for name in ("kp", "kd", "effort", "velocity", "knee")
            }
            self.limits = wp.array(self.source_model.jnt_range[1:], dtype=wp.float32, device=self.wp_device)
            self.contact_body = wp.array(self.source_model.geom_bodyid, dtype=wp.int32, device=self.wp_device)
            kinds = np.zeros(self.source_model.ngeom, np.int32)
            for names, category in [(("trunk",), 1), (HEAD_BODIES, 2), (SHOULDER_BODIES, 3)]:
                ids = []
                for name in names:
                    matches = [
                        i
                        for i in range(1, self.source_model.nbody)
                        if self.source_model.body(i).name == name
                        or self.source_model.body(i).name.endswith("_" + name)
                    ]
                    if len(matches) != 1:
                        raise RuntimeError("Ambiguous qualified body mapping: " + name)
                    ids.extend(matches)
                kinds[np.isin(self.source_model.geom_bodyid, ids)] = category
            self.contact_category = wp.array(kinds, dtype=wp.int32, device=self.wp_device)
            self.self_hit = wp.zeros(num_envs, dtype=wp.int32, device=self.wp_device)
            self.torso = wp.zeros(num_envs, dtype=wp.int32, device=self.wp_device)
            self.head = wp.zeros(num_envs, dtype=wp.int32, device=self.wp_device)
            self.shoulder = wp.zeros(num_envs, dtype=wp.int32, device=self.wp_device)
            self.saturated = wp.zeros((num_envs, 22), dtype=wp.float32, device=self.wp_device)
            self.normalized = wp.zeros((num_envs, 22), dtype=wp.float32, device=self.wp_device)
            self.qpos, self.qvel = wp.to_torch(self.data.qpos), wp.to_torch(self.data.qvel)
            self.native_time = wp.to_torch(self.data.time)
            self.qpos.copy_(torch.tensor(self.asset_contract["initial_qpos"], device=self.device))
            self.qvel.zero_()
            self.data.time.zero_()
            mjw.invalidate_position_precision(self.model, self.data)
            mjw.forward(self.model, self.data)
            if self.ufo_domain_randomization:
                generator = torch.Generator(device=self.device).manual_seed(ufo_seed)
                mass = wp.to_torch(self.model.body_mass)
                mass[:, 1:] *= (
                    torch.rand(
                        (num_envs, self.source_model.nbody - 1), device=self.device, generator=generator
                    )
                    * 0.1
                    + 0.95
                )
                com = wp.to_torch(self.model.body_ipos)
                com[:, 1] += (
                    torch.rand((num_envs, 3), device=self.device, generator=generator) * 2 - 1
                ) * 0.02
                friction = wp.to_torch(self.model.geom_friction)
                robot_geoms = torch.tensor(self.source_model.geom_bodyid > 0, device=self.device)
                friction[:, robot_geoms, 0] = (
                    torch.rand(
                        (num_envs, int((self.source_model.geom_bodyid > 0).sum())),
                        device=self.device,
                        generator=generator,
                    )
                    * 0.75
                    + 0.5
                )
                mjw.set_const(self.model, self.data)
                mjw.invalidate_position_precision(self.model, self.data)
                mjw.forward(self.model, self.data)
        self.kinematics = JointAnchorKinematics(spec, self.device)
        self.expected_time = torch.zeros(num_envs, device=self.device)
        self.self_fraction = torch.zeros(num_envs, device=self.device)
        self.saturation = torch.zeros((), device=self.device)
        self.effort_per_env = torch.zeros(num_envs, device=self.device)
        self.saturation_per_env = torch.zeros(num_envs, device=self.device)
        self.penalty_undesired_contact = torch.zeros(num_envs, device=self.device)
        self.torques = torch.zeros(num_envs, 22, device=self.device)
        self.foot_contact_forces = torch.zeros(num_envs, 2, 3, device=self.device)
        self.foot_orientation = torch.zeros(num_envs, 2, 4, device=self.device)
        self.foot_orientation[:, :, 0] = 1.0
        self.foot_velocity = torch.zeros(num_envs, 2, 3, device=self.device)
        self.measure_ufo_contact = bool(measure_ufo_contact)
        if self.measure_ufo_contact:
            from .ufo_contact import contact_contract

            self.ufo_contact_contract = contact_contract(
                [self.source_model.body(i).name for i in range(self.source_model.nbody)],
                original_body_names=[spec.model.body(i).name for i in range(spec.model.nbody)],
            )
            self.ufo_contact_indices = torch.tensor(
                self.ufo_contact_contract["body_indices"], device=self.device, dtype=torch.long
            )
            self.body_contact_forces = wp.zeros(
                (num_envs, self.source_model.nbody), dtype=wp.vec3, device=self.wp_device
            )
            feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
            foot_ids = []
            for name in feet:
                matches = [
                    i
                    for i in range(self.source_model.nbody)
                    if self.source_model.body(i).name == name
                    or self.source_model.body(i).name.endswith("_" + name)
                ]
                if len(matches) != 1:
                    raise ValueError("Ambiguous UFO foot mapping: " + name)
                foot_ids.extend(matches)
            self.foot_indices = torch.tensor(foot_ids, device=self.device, dtype=torch.long)
            self.foot_roots = torch.tensor(
                self.source_model.body_rootid[foot_ids], device=self.device, dtype=torch.long
            )
            from .contracts import JOINT_NAMES

            self.ufo_reward_inputs = dict(
                feet=feet,
                foot_indices=foot_ids,
                ankle_roll_indices=[
                    JOINT_NAMES.index(name) for name in ("left_ankle_roll_joint", "right_ankle_roll_joint")
                ],
                effort_limits=self.asset_contract["effort"],
                torques="final manufacturer PD applied joint torque in Nm",
                foot_velocity="world link-origin linear velocity from native cvel, subtree COM and xpos",
                foot_orientation="native world link quaternion in wxyz order",
            )
        self.execution = dict(
            cpu_workers=0,
            physics="native MuJoCo-Warp " + identity.get("native_build", {}).get("backend", "hip").upper(),
            stream="shared Torch/Warp stream",
            position_precision="FP64 retained positions/FK; FP32 dynamics and public state",
            model="exact qualified Newton conversion; native stepping",
            diagnostic_only=not require_training_admission,
            training_admitted=training_admitted,
        )
        self.contract = dict(
            version="newton-mujoco-warp-global-joints-v1",
            physics_dt=0.002,
            control_dt=0.02,
            substeps=10,
            shapes_per_robot=564,
            nconmax=512,
            njmax=16384,
            iterations=self.source_model.opt.iterations,
            ls_iterations=self.source_model.opt.ls_iterations,
            ccd_iterations=self.source_model.opt.ccd_iterations,
            impratio=self.source_model.opt.impratio,
            autoreset=False,
            source_geometry_sha256=self.asset_contract["source_geometry_sha256"],
            contact_order="native stable pair order; fixed hinge/contact rows and changed constraint IDs",
            runtime_identity=identity,
            diagnostic_only=not require_training_admission,
            training_admitted=training_admitted,
            snapshot="retained FP64 positions, coordinates, time and acceleration warmstart; contacts rebuilt",
        )
        if self.measure_ufo_contact:
            self.contract["ufo_contact"] = self.ufo_contact_contract
            self.contract["ufo_reward_inputs"] = self.ufo_reward_inputs
        if self.ufo_domain_randomization:
            self.contract["ufo_domain_randomization"] = dict(
                base_com_range=[-0.02, 0.02],
                link_mass_range=[0.95, 1.05],
                friction_range=[0.5, 1.25],
                inertia_scaled=False,
                startup_only=True,
                recompute="native set_const",
            )

    @property
    def torso_ground_contact_per_env(self):
        return wp.to_torch(self.torso)

    @property
    def head_ground_contact_per_env(self):
        return wp.to_torch(self.head)

    @property
    def shoulder_ground_contact_per_env(self):
        return wp.to_torch(self.shoulder)

    def reset(self, ids, reference):
        ids = ids.to(self.device)
        with wp.ScopedStream(self.stream):
            self.qpos[ids] = torch.cat(
                (reference["root_position"], reference["root_orientation"], reference["joint_position"]), -1
            )
            omega = quat_apply(quat_inv(reference["root_orientation"]), reference["root_velocity"][:, 3:])
            self.qvel[ids] = torch.cat(
                (reference["root_velocity"][:, :3], omega, reference["joint_velocity"]), -1
            )
            self.native_time[ids] = 0.0
            self.expected_time[ids] = 0.0
            for field in ("qacc", "qacc_warmstart", "qfrc_applied", "xfrc_applied", "ctrl"):
                wp.to_torch(getattr(self.data, field))[ids] = 0.0
            mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            mask[ids] = True
            mjw.invalidate_position_precision(self.model, self.data, wp.from_torch(mask, dtype=wp.bool))
            mjw.forward(self.model, self.data)
            for detector in (self.self_hit, self.torso, self.head, self.shoulder):
                wp.to_torch(detector)[ids] = 0
            self.self_fraction[ids] = 0
            self.penalty_undesired_contact[ids] = 0
            self.torques[ids] = 0
            self.foot_contact_forces[ids] = 0
            self.foot_velocity[ids] = 0

    def push(self, velocity):
        with wp.ScopedStream(self.stream):
            self.qvel[:, :3] += velocity[:, :3]
            self.qvel[:, 3:6] += quat_apply(quat_inv(self.qpos[:, 3:7]), velocity[:, 3:6])
            mjw.forward(self.model, self.data)

    def step(self, target):
        self.self_fraction.zero_()
        self.effort_per_env.zero_()
        self.saturation.zero_()
        self.saturation_per_env.zero_()
        with wp.ScopedStream(self.stream):
            for detector in (self.self_hit, self.torso, self.head, self.shoulder):
                detector.zero_()
            targets = wp.from_torch(target.contiguous(), dtype=wp.float32)
            for _ in range(self.substeps):
                wp.launch(
                    _native_pd,
                    dim=(self.num_envs, 22),
                    inputs=[
                        self.data.qpos,
                        self.data.qvel,
                        targets,
                        *(self.pd[name] for name in ("kp", "kd", "effort", "velocity", "knee")),
                        self.limits,
                    ],
                    outputs=[self.data.qfrc_applied, self.saturated, self.normalized],
                    device=self.wp_device,
                )
                self.saturation.add_(wp.to_torch(self.saturated).mean() / self.substeps)
                self.saturation_per_env.add_(wp.to_torch(self.saturated).mean(-1) / self.substeps)
                self.effort_per_env.add_(wp.to_torch(self.normalized).mean(-1) / self.substeps)
                mjw.step(self.model, self.data)
                self.self_hit.zero_()
                wp.launch(
                    _contacts,
                    dim=self.data.naconmax,
                    inputs=[
                        self.data.nacon,
                        self.data.contact.worldid,
                        self.data.contact.geom,
                        self.data.contact.dist,
                        self.contact_body,
                        self.contact_category,
                    ],
                    outputs=[self.self_hit, self.torso, self.head, self.shoulder],
                    device=self.wp_device,
                )
                self.self_fraction.add_(wp.to_torch(self.self_hit).float() / self.substeps)
            if self.measure_ufo_contact:
                from .ufo_contact import undesired_contact

                self.body_contact_forces.zero_()
                wp.launch(
                    _body_contact_forces,
                    dim=self.data.naconmax,
                    inputs=[
                        self.data.nacon,
                        self.data.contact.worldid,
                        self.data.contact.geom,
                        self.contact_body,
                        self.data.contact.frame,
                        self.data.contact.friction,
                        self.data.contact.dim,
                        self.data.contact.efc_address,
                        self.data.efc.force,
                        self.model.opt.cone,
                        self.data.njmax,
                    ],
                    outputs=[self.body_contact_forces],
                    device=self.wp_device,
                )
                self.penalty_undesired_contact.copy_(
                    undesired_contact(wp.to_torch(self.body_contact_forces), self.ufo_contact_indices)
                )
                self.torques.copy_(wp.to_torch(self.data.qfrc_applied)[:, 6:])
                self.foot_contact_forces.copy_(wp.to_torch(self.body_contact_forces)[:, self.foot_indices])
                self.foot_orientation.copy_(wp.to_torch(self.data.xquat)[:, self.foot_indices])
                cvel = wp.to_torch(self.data.cvel)[:, self.foot_indices]
                offset = (
                    wp.to_torch(self.data.subtree_com)[:, self.foot_roots]
                    - wp.to_torch(self.data.xpos)[:, self.foot_indices]
                )
                self.foot_velocity.copy_(cvel[:, :, 3:] - torch.linalg.cross(cvel[:, :, :3], offset))
        self.expected_time.add_(0.02)
        self.steps += 1

    def state(self):
        cvel = wp.to_torch(self.data.cvel)[:, 1:]
        offset = (
            wp.to_torch(self.data.subtree_com)[:, self.source_model.body_rootid[1:]]
            - wp.to_torch(self.data.xpos)[:, 1:]
        )
        return dict(
            position=self.qpos[:, :3],
            orientation=self.qpos[:, 3:7],
            velocity=self.qvel[:, :3],
            omega=self.qvel[:, 3:6],
            q=self.qpos[:, 7:],
            dq=self.qvel[:, 6:],
            joint_points=self.kinematics(self.qpos),
            body_position=wp.to_torch(self.data.xpos)[:, 1:],
            body_orientation=wp.to_torch(self.data.xquat)[:, 1:],
            body_velocity=cvel[:, :, 3:] - torch.linalg.cross(cvel[:, :, :3], offset),
            body_angular_velocity=cvel[:, :, :3],
        )

    def joint_forward_kinematics(self, qpos):
        return self.kinematics(torch.as_tensor(qpos, dtype=torch.float32, device=self.device))

    def interval_measurements(self):
        return dict(
            self_contact_fraction=self.self_fraction,
            normalized_applied_effort=self.effort_per_env,
            penalty_undesired_contact=self.penalty_undesired_contact,
            torques=self.torques,
            foot_contact_forces=self.foot_contact_forces,
            foot_orientation=self.foot_orientation,
            foot_velocity=self.foot_velocity,
        )

    def validate(self):
        if self.contract["runtime_identity"]["body_broadphase"]:
            with wp.ScopedStream(self.stream):
                mjw.check_body_broadphase(self.model, self.data)
        torch._assert_async(
            (wp.to_torch(self.ordering.status) == 0).all()
            & (wp.to_torch(self.ordering.sort_context.flags) == 0).all(),
            "Newton contact/constraint ordering rejected state",
        )
        torch._assert_async(
            torch.isfinite(self.qpos).all() & torch.isfinite(self.qvel).all(), "Nonfinite Newton state"
        )
        torch._assert_async(
            (self.native_time - self.expected_time).abs().max() < 0.001, "Newton time changed unexpectedly"
        )
        for field, limit in [
            ("nacon", self.data.naconmax),
            ("ncollision", self.data.naccdmax),
            ("nefc", self.data.njmax),
        ]:
            counter = wp.to_torch(getattr(self.data, field))
            torch._assert_async(
                ((counter >= 0) & (counter <= limit)).all(), "Newton native capacity exceeded: " + field
            )

    def state_dict(self):
        with wp.ScopedStream(self.stream):
            mjw.check_contact_ordering(self.model, self.data)
        fields = {
            name: wp.to_torch(getattr(self.data, name)).clone()
            for name in ("qpos", "qvel", "time", "qacc_warmstart")
        }
        precision = {
            name: wp.to_torch(getattr(self.precision, name)).clone()
            for name in ("qpos64", "mirror", "observed_time", "initialized", "reset_epoch")
        }
        randomized = (
            {
                name: wp.to_torch(getattr(self.model, name)).clone()
                for name in ("body_mass", "body_ipos", "geom_friction")
            }
            if self.ufo_domain_randomization
            else None
        )
        return dict(
            version="newton-control-tick-v1",
            fields=fields,
            precision=precision,
            randomized=randomized,
            expected_time=self.expected_time.clone(),
            steps=self.steps,
        )

    def load_state_dict(self, state):
        if state["version"] != "newton-control-tick-v1":
            raise ValueError("Newton coordinate snapshot differs")
        with wp.ScopedStream(self.stream):
            if self.ufo_domain_randomization != (state.get("randomized") is not None):
                raise ValueError("Newton randomization snapshot differs")
            if self.ufo_domain_randomization:
                for name, value in state["randomized"].items():
                    wp.to_torch(getattr(self.model, name)).copy_(value.to(self.device))
                mjw.set_const(self.model, self.data)
            for name, value in state["fields"].items():
                wp.to_torch(getattr(self.data, name)).copy_(value.to(self.device))
            for name, value in state["precision"].items():
                wp.to_torch(getattr(self.precision, name)).copy_(value.to(self.device))
            warmstart = state["fields"]["qacc_warmstart"].to(self.device)
            mjw.forward(self.model, self.data)
            wp.to_torch(self.data.qacc_warmstart).copy_(warmstart)
        self.expected_time.copy_(state["expected_time"].to(self.device))
        self.steps = state["steps"]

    def close(self):
        torch.cuda.synchronize(self.device)


class JointTrackingNewton:
    """Retain worlds on one manifest-qualified GPU and bound native storage.

    Independent worlds advance in batches of at most 1,024. Their native state,
    contacts and warmstarts stay on the GPU, and PPO still sees the full batch.
    """

    def __init__(
        self,
        spec,
        num_envs,
        device,
        action_settings=None,
        *,
        require_training_admission=True,
        measure_ufo_contact=False,
        ufo_domain_randomization=False,
        ufo_seed=73,
    ):
        self.device, self.num_envs = torch.device(device), num_envs
        self.batches = []
        for start in range(0, num_envs, 1024):
            count = min(1024, num_envs - start)
            self.batches.append(
                (
                    start,
                    _NewtonWorldBatch(
                        spec,
                        count,
                        device,
                        action_settings,
                        require_training_admission=require_training_admission,
                        measure_ufo_contact=measure_ufo_contact,
                        ufo_domain_randomization=ufo_domain_randomization,
                        ufo_seed=ufo_seed + start,
                    ),
                )
            )
        first = self.batches[0][1]
        self.source_model, self.asset_contract = first.source_model, first.asset_contract
        self.kinematics = first.kinematics
        self.execution = dict(first.execution, world_batch_size=1024, world_batches=len(self.batches))
        self.contract = dict(
            first.contract,
            world_batch_size=1024,
            world_batch_counts=[batch.num_envs for _, batch in self.batches],
            world_batching="independent resident GPU worlds; shared transient allocator",
        )
        self.steps = 0

    def _concatenate(self, name):
        values = [getattr(batch, name) for _, batch in self.batches]
        return values[0] if len(values) == 1 else torch.cat(values)

    @property
    def native_time(self):
        return self._concatenate("native_time")

    @property
    def torso_ground_contact_per_env(self):
        return self._concatenate("torso_ground_contact_per_env")

    @property
    def head_ground_contact_per_env(self):
        return self._concatenate("head_ground_contact_per_env")

    @property
    def shoulder_ground_contact_per_env(self):
        return self._concatenate("shoulder_ground_contact_per_env")

    @property
    def saturation(self):
        return sum(batch.saturation * (batch.num_envs / self.num_envs) for _, batch in self.batches)

    @property
    def saturation_per_env(self):
        return self._concatenate("saturation_per_env")

    @property
    def effort_per_env(self):
        return self._concatenate("effort_per_env")

    def reset(self, ids, reference):
        ids = ids.to(self.device)
        for start, batch in self.batches:
            selected = (ids >= start) & (ids < start + batch.num_envs)
            local_ids = ids[selected] - start
            if local_ids.numel():
                batch.reset(local_ids, {key: value[selected] for key, value in reference.items()})

    def step(self, target):
        for start, batch in self.batches:
            batch.step(target[start : start + batch.num_envs])
            batch.validate()
        self.steps += 1

    def push(self, velocity):
        for start, batch in self.batches:
            batch.push(velocity[start : start + batch.num_envs])

    def state(self):
        states = [batch.state() for _, batch in self.batches]
        return (
            states[0]
            if len(states) == 1
            else {key: torch.cat([state[key] for state in states]) for key in states[0]}
        )

    def joint_forward_kinematics(self, qpos):
        return self.kinematics(torch.as_tensor(qpos, dtype=torch.float32, device=self.device))

    def interval_measurements(self):
        return dict(
            self_contact_fraction=self._concatenate("self_fraction"),
            normalized_applied_effort=self._concatenate("effort_per_env"),
            penalty_undesired_contact=self._concatenate("penalty_undesired_contact"),
            **{
                key: self._concatenate(key)
                for key in ("torques", "foot_contact_forces", "foot_orientation", "foot_velocity")
            },
        )

    @property
    def penalty_undesired_contact(self):
        return self._concatenate("penalty_undesired_contact")

    @property
    def torques(self):
        return self._concatenate("torques")

    @property
    def foot_contact_forces(self):
        return self._concatenate("foot_contact_forces")

    @property
    def foot_orientation(self):
        return self._concatenate("foot_orientation")

    @property
    def foot_velocity(self):
        return self._concatenate("foot_velocity")

    def validate(self):
        for _, batch in self.batches:
            batch.validate()

    def state_dict(self):
        return dict(
            version="newton-resident-world-batches-v1",
            steps=self.steps,
            batches=[batch.state_dict() for _, batch in self.batches],
        )

    def load_state_dict(self, state):
        validate_resident_snapshot(state, self.num_envs)
        for (_, batch), saved in zip(self.batches, state["batches"]):
            batch.load_state_dict(saved)
        self.steps = state["steps"]

    def close(self):
        torch.cuda.synchronize(self.device)
