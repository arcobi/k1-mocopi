"""Reference-free UFO actions over the existing qualified K1 native physics."""

import json
from pathlib import Path

import numpy as np
import torch

from .math3d import quat_apply, quat_inv, quat_mul
from .ufo_observations import ObservationHistory, full_observation
from .ufo_rewards import AUX_NAMES, AUX_WEIGHTS, auxiliary_rewards


def control_settings(spec, gain_profile="htwk"):
    from .actuators import GAIN_PROFILE, fixed_walk_pd_settings

    settings, _ = fixed_walk_pd_settings(spec)
    if gain_profile == "booster-train":
        settings.pop("kp_scale", None)
        settings.pop("kd_scale", None)
        settings["gain_profile"] = GAIN_PROFILE
    elif gain_profile != "htwk":
        raise ValueError("Unknown UFO K1 gain profile: " + gain_profile)
    return settings


class K1UfoEnv:
    def __init__(
        self,
        physics,
        library,
        neutral,
        limits,
        *,
        history=4,
        episode_ticks=500,
        action_scale=0.25,
        terminate_on_fall=False,
        evaluating=False,
    ):
        from .ufo_agent import upstream_path

        upstream_path()
        if episode_ticks < 1 or not np.isfinite(action_scale) or action_scale <= 0:
            raise ValueError("Invalid UFO control period or action scale")
        self.physics, self.library = physics, library
        self.num_envs, self.device = physics.num_envs, torch.device(physics.device)
        self.neutral = torch.as_tensor(neutral, device=self.device, dtype=torch.float32)
        self.limits = torch.as_tensor(limits, device=self.device, dtype=torch.float32)
        self.action_scale, self.episode_ticks = float(action_scale), episode_ticks
        self.terminate_on_fall = bool(terminate_on_fall)
        self.evaluating = bool(evaluating)
        self.reset_sampler = None
        from .ufo_reset import NativeResetGeometry, RESET_GEOMETRY_CONTRACT

        geometry_model = getattr(physics, "source_model", None)
        if geometry_model is None and hasattr(physics, "batches"):
            geometry_model = physics.batches[0][1].source_model
        if geometry_model is None:
            raise ValueError("UFO resets require the qualified native collision model")
        self.reset_geometry = NativeResetGeometry(geometry_model, self.device)
        self.default_offset = torch.zeros(self.num_envs, 22, device=self.device)
        self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.motion_times = torch.zeros(self.num_envs, device=self.device)
        self.push_remaining = torch.rand(self.num_envs, device=self.device) * 2 + 1
        inputs = physics.contract["ufo_reward_inputs"]
        self.ankle_roll_indices = inputs["ankle_roll_indices"]
        self.effort_limits = torch.tensor(inputs["effort_limits"], device=self.device, dtype=torch.float32)
        center = self.limits.mean(-1)
        radius = (self.limits[:, 1] - self.limits[:, 0]) * 0.5 * 0.95
        self.reward_limits = torch.stack((center - radius, center + radius), -1)
        self.history = ObservationHistory(self.num_envs, history, self.device)
        self.last_action = torch.zeros(self.num_envs, 22, device=self.device)
        self.ticks = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.fall_latched = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.observation = None
        self.contract = dict(
            version="k1-ufo-native-env-v3",
            physics=physics.contract,
            reference_manifest=library.manifest_sha256,
            reference_admission=library.admission_sha256,
            observation=dict(
                state=50,
                privileged_state=343,
                history=history,
                frame=72,
                history_order="sorted fields, newest first, queried before current frame",
                body_order="23 articulated K1 links; fixed camera frames excluded",
                noise=dict(base_ang_vel=0.2, projected_gravity=0.05, dof_pos=0.01, dof_vel=0.5),
                scales=dict(base_ang_vel=0.25, dof_vel=1),
            ),
            action=dict(
                version="ufo-normalized-position-k1-v2",
                scale=self.action_scale,
                normalize_to=5.0,
                normalize_from=1.0,
                clip=5.0,
                neutral=self.neutral.cpu().tolist(),
                limits=self.limits.cpu().tolist(),
            ),
            episode_ticks=episode_ticks,
            control_dt=0.02,
            terminate_on_fall=self.terminate_on_fall,
            contact=physics.contract["ufo_contact"],
            objective="upstream FB + motion discriminator + default UFO FB auxiliary bundle",
            auxiliary=dict(
                names=list(AUX_NAMES), weights=AUX_WEIGHTS, soft_dof_pos_limit=0.95, soft_torque_limit=0.95
            ),
            reference_feedforward=False,
            reset=dict(
                sampler="uniform admitted 10-second windows; dataset shares from window counts",
                lie_down_probability=0.3,
                lie_down_height=0.5,
                initial_pose_noise=0,
                default_dof_offset_range=[-0.02, 0.02],
                geometry=RESET_GEOMETRY_CONTRACT,
            ),
            pushes=dict(interval_seconds=[1.0, 3.0], linear_xy=[-0.5, 0.5], angular_xyz=[-0.5, 0.5]),
            hardware_verified=False,
        )

    def _reset(self, ids):
        if self.reset_sampler is None:
            if not self.evaluating:
                raise RuntimeError("Full FB training requires the expert reset sampler")
            host_ids = ids.detach().cpu().numpy()
            self.library.sample(host_ids)
            ref = {
                k: torch.as_tensor(v, device=self.device, dtype=torch.float32)
                for k, v in self.library.frames(host_ids, np.zeros(len(host_ids))).items()
            }
        else:
            ref, motions, times = self.reset_sampler.sample_resets(len(ids))
            self.motion_ids[ids] = motions
            self.motion_times[ids] = times
        self.default_offset[ids] = torch.rand(len(ids), 22, device=self.device) * 0.04 - 0.02
        if not self.evaluating:
            import random

            down = torch.rand(len(ids), device=self.device) < 0.3
            if bool(down.any()):
                ref["root_position"] = ref["root_position"].clone()
                ref["root_orientation"] = ref["root_orientation"].clone()
                ref["root_velocity"] = ref["root_velocity"].clone()
                ref["root_position"][down, 2] = 0.5
                sign = 1 if random.random() < 0.5 else -1
                rot = torch.tensor([2**-0.5, sign * (-(2**-0.5)), 0.0, 0.0], device=self.device)
                ref["root_orientation"][down] = quat_mul(
                    rot.expand_as(ref["root_orientation"][down]), ref["root_orientation"][down]
                )
                ref["root_velocity"][down, :3] = quat_apply(
                    rot.expand_as(ref["root_orientation"][down]), ref["root_velocity"][down, :3]
                )
                ref["root_velocity"][down, 3:] = quat_apply(
                    rot.expand_as(ref["root_orientation"][down]), ref["root_velocity"][down, 3:]
                )
        ref = self.reset_geometry.project(ref)
        self.physics.reset(ids, ref)
        self.ticks[ids] = 0
        self.last_action[ids] = 0
        self.fall_latched[ids] = False
        self.history.reset(ids)

    def _compact(self):
        return full_observation(
            self.physics.state(),
            self.neutral,
            self.last_action,
            noise=not self.evaluating,
            default_offset=self.default_offset,
        )

    def reset(self):
        self._reset(torch.arange(self.num_envs, device=self.device))
        self.observation = self.history.push(self._compact())
        return self.observation

    def step(self, action, *, auto_reset=True):
        if action.shape != (self.num_envs, 22) or action.device != self.device:
            raise ValueError("UFO actions require matching K1 world/device layout")
        if self.device.type == "cpu":
            if not bool(torch.isfinite(action).all()):
                raise ValueError("Nonfinite UFO action")
        else:
            torch._assert_async(torch.isfinite(action).all(), "Nonfinite UFO action")
        action = (action.float() * 5).clamp(-5, 5)
        target = (self.neutral + self.default_offset + self.action_scale * action).clamp(
            self.limits[:, 0], self.limits[:, 1]
        )
        self.physics.step(target)
        if not self.evaluating:
            self.push_remaining.sub_(0.02)
            due = self.push_remaining <= 0
            if bool(due.any()):
                velocity = torch.zeros(self.num_envs, 6, device=self.device)
                velocity[due, :2] = torch.rand(int(due.sum()), 2, device=self.device) - 0.5
                velocity[due, 3:] = torch.rand(int(due.sum()), 3, device=self.device) - 0.5
                self.physics.push(velocity)
                self.push_remaining[due] = torch.rand(int(due.sum()), device=self.device) * 2 + 1
        self.physics.validate()
        self.ticks.add_(1)
        measurements = self.physics.interval_measurements()
        contact = measurements["self_contact_fraction"].clone()
        undesired = measurements["penalty_undesired_contact"].clone()
        aux = auxiliary_rewards(
            q=self.physics.state()["q"],
            limits=self.reward_limits,
            torques=measurements["torques"],
            effort_limits=self.effort_limits,
            action=action,
            last_action=self.last_action,
            undesired_contact=undesired,
            foot_forces=measurements["foot_contact_forces"],
            foot_orientation=measurements["foot_orientation"],
            foot_velocity=measurements["foot_velocity"],
            ankle_roll_indices=self.ankle_roll_indices,
        )
        reward = sum(AUX_WEIGHTS[key] * aux[key] for key in AUX_NAMES)
        self.last_action.copy_(action)
        fallen = undesired > 0
        self.fall_latched |= fallen
        terminated = fallen if self.terminate_on_fall else torch.zeros_like(fallen)
        truncated = (self.ticks >= self.episode_ticks) & ~terminated
        info = dict(
            aux_rewards={key: value[:, None] for key, value in aux.items()},
            self_contact_fraction=contact,
            fallen=fallen.clone(),
            episode_fallen=self.fall_latched.clone(),
        )
        if auto_reset:
            ids = (terminated | truncated).nonzero().flatten()
            if len(ids):
                self._reset(ids)
        self.observation = self.history.push(self._compact())
        info["next_observation"] = self.observation
        return self.observation, reward, terminated[:, None], truncated[:, None], info

    def state_dict(self):
        return dict(
            contract=self.contract,
            physics=self.physics.state_dict(),
            library=self.library.state_dict(),
            ticks=self.ticks.clone(),
            last_action=self.last_action.clone(),
            history=self.history.frames.clone(),
            fall_latched=self.fall_latched.clone(),
            default_offset=self.default_offset.clone(),
            motion_ids=self.motion_ids.clone(),
            motion_times=self.motion_times.clone(),
            push_remaining=self.push_remaining.clone(),
            observation={k: v.clone() for k, v in self.observation.items()},
        )

    def load_state_dict(self, state):
        if state["contract"] != self.contract:
            raise ValueError("UFO environment contract mismatch")
        for name, target in [
            ("ticks", self.ticks),
            ("last_action", self.last_action),
            ("history", self.history.frames),
            ("fall_latched", self.fall_latched),
            ("default_offset", self.default_offset),
            ("motion_ids", self.motion_ids),
            ("motion_times", self.motion_times),
            ("push_remaining", self.push_remaining),
        ]:
            if state[name].shape != target.shape or state[name].dtype != target.dtype:
                raise ValueError("UFO environment snapshot field mismatch: " + name)
        self.library.load_state_dict(state["library"])
        self.physics.load_state_dict(state["physics"])
        self.ticks.copy_(state["ticks"])
        self.last_action.copy_(state["last_action"])
        self.history.frames.copy_(state["history"])
        self.fall_latched.copy_(state["fall_latched"])
        for name in ("default_offset", "motion_ids", "motion_times", "push_remaining"):
            getattr(self, name).copy_(state[name].to(self.device))
        self.observation = {k: v.to(self.device).clone() for k, v in state["observation"].items()}

    def close(self):
        try:
            self.physics.close()
        finally:
            self.library.close()


def create_env(
    library_path,
    admission_path,
    *,
    num_envs=1024,
    device="cuda:0",
    history=4,
    action_scale=0.25,
    secondary_device="cuda:1",
    episode_ticks=500,
    seed=73,
    require_training_admission=True,
    gain_profile="htwk",
):
    from .robot import K1Model
    from .joint_reference import JointReferenceLibrary
    from .joint_tracking_newton import JointTrackingNewton

    spec = K1Model()
    settings = control_settings(spec, gain_profile)
    inventory_path = Path(library_path) / "inventory.json"
    originals = json.loads(inventory_path.read_text())["originals"] if inventory_path.exists() else 18068
    if type(originals) is not int or originals < 1:
        raise ValueError("Invalid reference inventory count")
    library = JointReferenceLibrary(
        library_path,
        num_envs,
        expected_originals=originals,
        seed=seed,
        episode_ticks=episode_ticks,
        composition="contiguous",
        admission_path=admission_path,
    )
    qualification = {} if require_training_admission else {"require_training_admission": False}
    if secondary_device is None:
        physics = JointTrackingNewton(
            spec,
            num_envs,
            device,
            settings,
            **qualification,
            measure_ufo_contact=True,
            ufo_domain_randomization=True,
            ufo_seed=seed,
        )
    else:
        from .joint_tracking_multigpu import MultiGpuJointTrackingNewton

        physics = MultiGpuJointTrackingNewton(
            spec,
            num_envs,
            device,
            settings,
            secondary_device=secondary_device,
            secondary_fraction=1 / 3,
            **qualification,
            measure_ufo_contact=True,
            ufo_domain_randomization=True,
            ufo_seed=seed,
        )
    return K1UfoEnv(
        physics,
        library,
        spec.neutral,
        spec.limits,
        history=history,
        episode_ticks=episode_ticks,
        action_scale=action_scale,
    )


def expert_clips(env):
    """Convert only admitted training windows; evaluation clips cannot enter this path."""
    from .joint_reference import _transform, _heading

    clips = []
    from .ufo_kinematics import BodyKinematics
    from .robot import K1Model

    kinematics = BodyKinematics(K1Model(), env.device)
    library = env.library
    if not library.admitted_starts:
        raise ValueError("UFO experts require admitted training windows")
    for clip, intervals in library.admitted_starts.items():
        for lower, upper in intervals:
            for start in range(int(lower), int(upper)):
                source = library._source(clip, start)
                yaw = -_heading(source[0, 3:7])
                rotated = _transform(source[: library.chain_frames], yaw, np.zeros(3))
                shift = np.r_[-rotated[0, :2], 0.0].astype(np.float32)
                saved_pose = library.poses[0].copy()
                saved_initialized = library.initialized[0]
                try:
                    library.poses[0] = _transform(source[: library.chain_frames], yaw, shift)
                    library.initialized[0] = True
                    ref = {
                        k: torch.as_tensor(v, device=env.device, dtype=torch.float32)
                        for k, v in library.frames(
                            np.zeros(env.episode_ticks + 1, np.int64), np.arange(env.episode_ticks + 1)
                        ).items()
                    }
                finally:
                    library.poses[0] = saved_pose
                    library.initialized[0] = saved_initialized
                pose = torch.cat(
                    [ref[k] for k in ("root_position", "root_orientation", "joint_position")], -1
                )
                state = dict(
                    position=ref["root_position"],
                    orientation=ref["root_orientation"],
                    velocity=ref["root_velocity"][:, :3],
                    omega=quat_apply(quat_inv(ref["root_orientation"]), ref["root_velocity"][:, 3:]),
                    q=ref["joint_position"],
                    dq=ref["joint_velocity"],
                    **kinematics(
                        pose,
                        torch.cat(
                            (
                                ref["root_velocity"][:, :3],
                                quat_apply(quat_inv(ref["root_orientation"]), ref["root_velocity"][:, 3:]),
                                ref["joint_velocity"],
                            ),
                            -1,
                        ),
                    ),
                )
                obs = full_observation(state, env.neutral, torch.zeros(len(pose), 22, device=env.device))
                clips.append(
                    dict(
                        observation=obs,
                        reset_state=torch.cat((pose, ref["root_velocity"], ref["joint_velocity"]), -1),
                        source=int(library.rows[clip]["dataset"] != "lafan1"),
                        id=f"{library.rows[clip]['id']}:{start}",
                    )
                )
    return clips
