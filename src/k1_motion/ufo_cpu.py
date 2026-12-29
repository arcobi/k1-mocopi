"""Stock official Booster MJCF stepped by CPU MuJoCo with a frozen UFO policy."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np


class OfficialMujocoBatch:
    def __init__(self, model_path, worlds, kp, kd, *, workers=6, scenario="nominal", seed=100073):
        from .contracts import JOINT_NAMES
        from .actuators import manufacturer_parameters

        self.model_path = Path(model_path)
        if scenario not in ("nominal", "pushes", "terrain"):
            raise ValueError("Unknown CPU replay scenario")
        self.scenario = scenario
        if scenario == "terrain":
            from scipy.ndimage import gaussian_filter

            spec = mujoco.MjSpec.from_file(str(self.model_path))
            size, cells = 6.0, 241
            noise = gaussian_filter(np.random.default_rng(seed).normal(size=(cells, cells)), 3.0)
            noise = (noise - noise.min()) / (noise.max() - noise.min())
            axis = np.linspace(-size, size, cells)
            x, y = np.meshgrid(axis, axis)
            ramp = np.clip((np.hypot(x, y) - 0.30) / 0.20, 0, 1)
            heights = noise * ramp * ramp * (3 - 2 * ramp)
            heights /= heights.max()
            spec.add_hfield(
                name="replay_terrain",
                nrow=cells,
                ncol=cells,
                size=[size, size, 0.04, 0.10],
                userdata=heights.ravel(),
            )
            ground = spec.geom("ground")
            ground.type = mujoco.mjtGeom.mjGEOM_HFIELD
            ground.hfieldname = "replay_terrain"
            self.model = spec.compile()
        else:
            self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        if tuple(self.model.joint(i).name for i in range(1, self.model.njnt)) != JOINT_NAMES:
            raise ValueError("Official model joint order differs from checkpoint")
        if tuple(self.model.actuator(i).name for i in range(self.model.nu)) != JOINT_NAMES:
            raise ValueError("Official model motor order differs from checkpoint")
        self.substeps = round(0.02 / self.model.opt.timestep)
        if not np.isclose(self.substeps * self.model.opt.timestep, 0.02):
            raise ValueError("Official physics does not divide the checkpoint control clock")
        self.kp, self.kd = np.asarray(kp), np.asarray(kd)
        self.parameters = manufacturer_parameters()
        self.limits = self.model.jnt_range[1:].copy()
        self.data = [mujoco.MjData(self.model) for _ in range(worlds)]
        self.pool = ThreadPoolExecutor(max_workers=min(worlds, workers))
        self.ground_contacts = np.zeros((worlds, 3), dtype=bool)
        self.applied_force = np.zeros((worlds, 3))
        self.rough_contact = np.zeros(worlds, dtype=bool)
        self.torque_saturation = np.zeros(worlds)

    def force_at_tick(self, tick):
        force = np.zeros(3)
        if self.scenario == "pushes":
            for start, direction in ((100, (1, 0)), (200, (0, 1)), (300, (-1, 0)), (400, (0, -1))):
                if start <= tick < start + 10:
                    force[:2] = np.asarray(direction) * 30
        return force

    def terrain_height(self, x, y):
        if self.scenario != "terrain":
            return 0.0
        size = self.model.hfield_size[0]
        rows, cols = self.model.hfield_nrow[0], self.model.hfield_ncol[0]
        data = self.model.hfield_data.reshape(rows, cols)
        col = np.clip((x / size[0] + 1) * (cols - 1) / 2, 0, cols - 1)
        row = np.clip((y / size[1] + 1) * (rows - 1) / 2, 0, rows - 1)
        i, j = min(int(row), rows - 2), min(int(col), cols - 2)
        a, b = row - i, col - j
        return float(
            (
                (1 - a) * ((1 - b) * data[i, j] + b * data[i, j + 1])
                + a * ((1 - b) * data[i + 1, j] + b * data[i + 1, j + 1])
            )
            * size[2]
        )

    def reset(self, poses, velocities):
        for data, pose, velocity in zip(self.data, poses, velocities):
            mujoco.mj_resetData(self.model, data)
            data.qpos[:] = pose
            data.qvel[:] = velocity
            mujoco.mj_forward(self.model, data)

    def step(self, targets):
        from .actuators import torque_envelope
        from .fall import fall_contact_flags

        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (len(self.data), 22) or not np.isfinite(targets).all():
            raise ValueError("Invalid CPU motor targets")
        targets = targets.clip(self.limits[:, 0], self.limits[:, 1])

        def advance(world):
            data = self.data[world]
            flags = np.zeros(3, dtype=bool)
            data.xfrc_applied[:] = 0
            force = self.force_at_tick(round(data.time / 0.02))
            data.xfrc_applied[self.model.body("trunk").id, :3] = force
            self.applied_force[world] = force
            rough, saturation = False, 0.0
            for _ in range(self.substeps):
                torque = self.kp * (targets[world] - data.qpos[7:]) - self.kd * data.qvel[6:]
                envelope = torque_envelope(
                    data.qvel[6:],
                    self.parameters["effort"],
                    self.parameters["velocity"],
                    self.parameters["knee"],
                )
                data.ctrl[:] = np.clip(torque, -envelope, envelope)
                saturation += np.mean(np.abs(torque) > envelope)
                mujoco.mj_step(self.model, data)
                flags |= fall_contact_flags(self.model, data)
                if self.scenario == "terrain":
                    ground = self.model.geom("ground").id
                    rough |= any(
                        c.dist <= 0 and ground in (c.geom1, c.geom2) and c.pos[2] > 0.001
                        for c in data.contact[: data.ncon]
                    )
            mujoco.mj_forward(self.model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise FloatingPointError("Nonfinite CPU MuJoCo state")
            self.ground_contacts[world] = flags
            self.rough_contact[world] = rough
            self.torque_saturation[world] = saturation / self.substeps

        list(self.pool.map(advance, range(len(self.data))))

    def tensors(self, device):
        import torch
        from .ufo_kinematics import BodyKinematics

        pose = torch.tensor(np.stack([d.qpos for d in self.data]), device=device, dtype=torch.float32)
        velocity = torch.tensor(np.stack([d.qvel for d in self.data]), device=device, dtype=torch.float32)
        if not hasattr(self, "kinematics"):
            self.kinematics = BodyKinematics(SimpleNamespace(model=self.model), device)
        return dict(
            position=pose[:, :3],
            orientation=pose[:, 3:7],
            q=pose[:, 7:],
            velocity=velocity[:, :3],
            omega=velocity[:, 3:6],
            dq=velocity[:, 6:],
            **self.kinematics(pose, velocity),
        )

    def close(self):
        self.pool.shutdown(wait=True)


def replay_official_cpu(saved, library, selected, args, robot):
    import torch
    from .actuators import GAIN_PROFILE
    from .ufo_agent import build_inference_model
    from .ufo_observations import full_observation, ObservationHistory
    from .ufo_kinematics import BodyKinematics
    from .math3d import quat_apply, quat_inv
    from .servo import gains

    contract = saved["contract"]["environment"]
    n, ticks = len(selected), contract["episode_ticks"]
    profile = contract["physics"]["runtime_identity"].get("gain_adaptation", {}).get("profile")
    if profile not in (None, GAIN_PROFILE):
        raise ValueError("Unknown checkpoint gain contract")
    kp, kd = gains(robot, {"gain_profile": GAIN_PROFILE} if profile else None)
    scenario = getattr(args, "scenario", "nominal")
    physics = OfficialMujocoBatch(robot.model_path, n, kp, kd, workers=n, scenario=scenario, seed=args.seed)
    try:
        if not np.array_equal(
            physics.limits.astype(np.float32), np.asarray(contract["action"]["limits"], dtype=np.float32)
        ):
            raise ValueError("Official joint limits differ from the learned action contract")
        library.sample(np.arange(n))
        reference = library.frames(np.tile(np.arange(n), ticks + 1), np.repeat(np.arange(ticks + 1), n))
        device = torch.device("cuda:0")
        tensor = {k: torch.as_tensor(v, device=device, dtype=torch.float32) for k, v in reference.items()}
        desired = torch.cat([tensor[k] for k in ("root_position", "root_orientation", "joint_position")], -1)
        velocity = torch.cat(
            (
                tensor["root_velocity"][:, :3],
                quat_apply(quat_inv(tensor["root_orientation"]), tensor["root_velocity"][:, 3:]),
                tensor["joint_velocity"],
            ),
            -1,
        )
        kinematics = BodyKinematics(SimpleNamespace(model=physics.model), device)
        neutral = torch.tensor(contract["action"]["neutral"], device=device, dtype=torch.float32)
        features = full_observation(
            dict(
                position=tensor["root_position"],
                orientation=tensor["root_orientation"],
                q=tensor["joint_position"],
                dq=tensor["joint_velocity"],
                velocity=tensor["root_velocity"][:, :3],
                omega=velocity[:, 3:6],
                **kinematics(desired, velocity),
            ),
            neutral,
            torch.zeros((ticks + 1) * n, 22, device=device),
        )
        model = build_inference_model(saved, compile=True)
        history = ObservationHistory(n, contract["observation"]["history"], device)
        actions = torch.zeros(n, 22, device=device)
        initial = desired.reshape(ticks + 1, n, 29)[0].cpu().numpy()
        initial_velocity = velocity.reshape(ticks + 1, n, 28)[0].cpu().numpy()
        physics.reset(initial, initial_velocity)
        obs = history.push(full_observation(physics.tensors(device), neutral, actions))
        poses = np.empty((ticks + 1, n, 29), dtype=np.float64)
        contacts = np.zeros((ticks, n, 3), dtype=bool)
        velocities = np.empty((ticks + 1, n, 28))
        policy_actions = np.empty((ticks, n, 22))
        motor_targets = np.empty_like(policy_actions)
        forces = np.zeros((ticks, n, 3))
        rough_contacts = np.zeros((ticks, n), dtype=bool)
        saturations = np.zeros((ticks, n))
        poses[0] = np.stack([d.qpos for d in physics.data])
        velocities[0] = np.stack([d.qvel for d in physics.data])
        with torch.inference_mode():
            contexts = model.project_z(model.backward_map(features)).reshape(ticks + 1, n, -1)
            model.act(obs, contexts[1], mean=True)
            torch.cuda.synchronize()
            began = time.monotonic()
            for tick in range(ticks):
                actions = (model.act(obs, contexts[tick + 1], mean=True) * 5).clamp(-5, 5)
                targets = neutral + contract["action"]["scale"] * actions
                physics.step(targets.cpu().numpy())
                poses[tick + 1] = np.stack([d.qpos for d in physics.data])
                velocities[tick + 1] = np.stack([d.qvel for d in physics.data])
                policy_actions[tick] = actions.cpu().numpy()
                motor_targets[tick] = targets.cpu().numpy().clip(physics.limits[:, 0], physics.limits[:, 1])
                forces[tick] = physics.applied_force
                rough_contacts[tick] = physics.rough_contact
                saturations[tick] = physics.torque_saturation
                contacts[tick] = physics.ground_contacts
                obs = history.push(full_observation(physics.tensors(device), neutral, actions))
                if (tick + 1) % 100 == 0:
                    print(
                        f"CPU MuJoCo: {tick + 1}/{ticks} ticks, {time.monotonic() - began:.1f}s", flush=True
                    )
            elapsed = time.monotonic() - began
        desired = desired.reshape(ticks + 1, n, 29).cpu().numpy()
        point_error = np.empty((ticks, n))
        target_data = mujoco.MjData(physics.model)
        for tick in range(ticks):
            for world in range(n):
                target_data.qpos[:] = desired[tick + 1, world]
                mujoco.mj_kinematics(physics.model, target_data)
                requested = target_data.xanchor[1:].copy()
                target_data.qpos[:] = poses[tick + 1, world]
                mujoco.mj_kinematics(physics.model, target_data)
                point_error[tick, world] = np.linalg.norm(target_data.xanchor[1:] - requested, axis=-1).mean()
        trial_rows = []
        for world, row in enumerate(selected):
            hit = np.flatnonzero(contacts[:, world].any(-1))
            source = library.rows[row["clip"]]
            trial_rows.append(
                dict(
                    world=world,
                    reference_id=row["id"],
                    family=row["family"],
                    dataset=source["dataset"],
                    capture_group=source["capture_group"],
                    source_start_tick=row["starts"][0][0],
                    first_ground_fall_seconds=float((hit[0] + 1) * 0.02) if len(hit) else None,
                    ground_fall_occupancy=float(contacts[:, world].any(-1).mean()),
                    mean_world_joint_distance_m=float(point_error[:, world].mean()),
                    mean_joint_rmse_rad=float(
                        np.sqrt(np.mean((poses[1:, world, 7:] - desired[1:, world, 7:]) ** 2, -1)).mean()
                    ),
                    final_root_error_m=float(np.linalg.norm(poses[-1, world, :3] - desired[-1, world, :3])),
                    min_root_height_m=float(poses[:, world, 2].min()),
                    final_root_height_m=float(poses[-1, world, 2]),
                )
            )
            trial_rows[-1].update(
                rough_terrain_contact_ticks=int(rough_contacts[:, world].sum()),
                mean_torque_saturation_fraction=float(saturations[:, world].mean()),
            )
            if row["family"] == "run" and source["capture_group"].startswith("bones_seed/jog"):
                trial_rows[-1]["display_name"] = "Jog"
            if row["family"] == "squat" and "bow_bend" in (source.get("movement_tags") or []):
                trial_rows[-1]["display_name"] = "Bow / bend (squat label)"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        model_path = args.output.parent / "official-k1.mjb"
        if model_path.exists():
            raise FileExistsError(model_path)
        mujoco.mj_saveModel(physics.model, str(model_path))
        source_assets = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [physics.model_path, *sorted((physics.model_path.parent / "meshes").glob("*.STL"))]
        }
        report = dict(
            schema="ufo-official-cpu-mujoco-replay-v1",
            checkpoint_steps=saved["steps"],
            checkpoint_updates=saved["updates"],
            checkpoint_sha256=args.checkpoint_sha256,
            source_checkpoint=saved.get("derivation"),
            control_ticks=ticks,
            control_dt=0.02,
            trials=trial_rows,
            reference_articulation=args.reference_articulation,
            physics_device="CPU",
            physics_engine=f"MuJoCo {mujoco.__version__}",
            policy_device=torch.cuda.get_device_name(),
            render_model=dict(
                path=str(model_path),
                sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                official_xml=str(physics.model_path),
                official_xml_sha256=source_assets[physics.model_path.name],
            ),
            official_assets_sha256=source_assets,
            simulation=dict(
                physics_dt=physics.model.opt.timestep,
                substeps=physics.substeps,
                solver=int(physics.model.opt.solver),
                integrator=int(physics.model.opt.integrator),
                geometry=(
                    "Official Booster robot with seeded heightfield ground"
                    if scenario == "terrain"
                    else "Untouched Booster K1_22dof.xml, official visual meshes and collision shapes"
                ),
                pd_kp=kp.tolist(),
                pd_kd=kd.tolist(),
                actuator="Checkpoint PD/torque-speed envelope applied through official motor actuators; official force limits retained",
                randomization=False,
                joint_offset=0,
                external_pushes=scenario == "pushes",
                observation_noise=False,
            ),
            scenario=scenario,
            scenario_seed=args.seed,
            perturbation=dict(
                force_newtons=30 if scenario == "pushes" else 0,
                starts_seconds=[2, 4, 6, 8] if scenario == "pushes" else [],
                duration_seconds=0.2,
                directions_xy=[[1, 0], [0, 1], [-1, 0], [0, -1]],
                application="Trunk center of mass; world-frame force; no torque",
            ),
            terrain=(
                dict(
                    size_metres=[12, 12],
                    grid=[241, 241],
                    spacing_metres=0.05,
                    peak_height_metres=0.04,
                    start_pad_radius_metres=0.30,
                    transition_end_radius_metres=0.50,
                    generator="Seeded Gaussian noise filtered at sigma=3 cells, nonnegative; flat start pad",
                    data_sha256=hashlib.sha256(physics.model.hfield_data.tobytes()).hexdigest(),
                )
                if scenario == "terrain"
                else None
            ),
            rollout_wall_seconds=elapsed,
            actor_compile=True,
            policy_precision="bf16" if model.cfg.amp else "fp32",
            ground_fall_definition="Any trunk/head/shoulder geometry touching floor, latched across all CPU substeps",
            protocol="Deterministic actor, next-frame backward embedding; same admitted windows; declared CPU replay scenario",
            scope="CPU sim-to-sim checkpoint diagnostic with stock official geometry/settings; separate from native GPU results",
            hardware_verified=False,
        )
        np.savez_compressed(
            args.output.with_suffix(".npz"),
            qpos=poses,
            reference=desired,
            ground_contacts=contacts,
            world_joint_distance_m=point_error,
            qvel=velocities,
            policy_actions=policy_actions,
            motor_targets=motor_targets,
            external_force=forces,
            rough_terrain_contacts=rough_contacts,
            torque_saturation_fraction=saturations,
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(dict(trials=trial_rows, rollout_wall_seconds=elapsed), indent=2))
    finally:
        physics.close()
