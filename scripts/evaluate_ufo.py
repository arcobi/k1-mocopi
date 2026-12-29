"""Replay a pinned UFO checkpoint on selected admitted windows with native GPU physics."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_relocated_physics(actual, trained):
    a, b = actual["runtime_identity"], trained["runtime_identity"]
    for key in ("schema", "sha256", "native_model", "solver_objective"):
        if a.get(key) != b.get(key):
            raise ValueError("Checkpoint native runtime differs: " + key)

    def build(value):
        return {k: v for k, v in value["native_build"].items() if k != "architectures"}

    if build(a) != build(b):
        raise ValueError("Checkpoint native compiler/dynamics settings differ")
    ignored = {
        "runtime_identity",
        "diagnostic_only",
        "training_admitted",
        "world_batch_size",
        "world_batch_counts",
        "world_batching",
    }
    if {k: v for k, v in actual.items() if k not in ignored} != {
        k: v for k, v in trained.items() if k not in ignored
    }:
        raise ValueError("Checkpoint physical contract differs")


def verify_relocated_data(local_admission, trained_admission, local_inventory, trained_inventory):
    def windows(value):
        return {k: v for k, v in value.items() if k != "manifest_sha256"}

    if windows(local_admission) != windows(trained_admission):
        raise ValueError("Checkpoint admitted pose arrays/windows differ")

    def sources(value):
        return [{k: row[k] for k in ("id", "frames", "family", "size", "sha256")} for row in value["sources"]]

    if sources(local_inventory) != sources(trained_inventory):
        raise ValueError("Checkpoint original source inventory differs")


def verify_reference_articulation(library, selected, *, allow_broken=False):
    from k1_motion.reference_articulation import rigid_runs

    audits = []
    for row in selected:
        pose = library._source(row["clip"], row["starts"][0][0])[: library.chain_frames]
        if len(pose) != library.chain_frames:
            raise ValueError("Admitted reference lost its preview tail")
        ranges = np.ptp(pose[:, 7:], axis=0)
        frozen = row["family"] in ("walk", "run") and float(ranges[10:].max()) < 1e-5
        _, runs = rigid_runs(
            pose[: library.episode_ticks + 1] if hasattr(library, "episode_ticks") else pose, slice(7, None)
        )
        audits.append(
            dict(
                reference_id=row["id"],
                max_joint_range_rad=float(ranges.max()),
                max_leg_range_rad=float(ranges[10:].max()),
                frozen_locomotion=frozen,
                rigid_puppet_runs=runs,
            )
        )
        if (frozen or runs) and not allow_broken:
            raise ValueError(
                "Frozen locomotion joints in reference "
                + row["id"]
                + "; root-only motion is not a walking/running reference. "
                "Use --allow-broken-references only to reproduce the defect."
            )
    return audits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "library", "panel", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--trained-admission", type=Path)
    p.add_argument("--trained-inventory", type=Path)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--references", nargs="+", help="Exact admitted reference IDs, in world order")
    p.add_argument(
        "--allow-broken-references",
        action="store_true",
        help="Explicit defect reproduction only; report frozen locomotion references",
    )
    p.add_argument("--seed", type=int, default=100073)
    p.add_argument(
        "--physics",
        choices=("cpu", "native"),
        default="cpu",
        help="Stock official CPU MuJoCo (default), or checkpoint native GPU physics",
    )
    p.add_argument(
        "--scenario",
        choices=("nominal", "pushes", "terrain"),
        default="nominal",
        help="CPU replay: flat nominal, four 30 N trunk pushes, or 0–4 cm seeded terrain",
    )
    args = p.parse_args()
    if args.physics != "cpu" and args.scenario != "nominal":
        p.error("Robustness scenarios require official CPU MuJoCo")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError("Keep previous UFO replay evidence")
    if sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Inference checkpoint SHA-256 differs")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    from k1_motion.ufo_agent import upstream_path
    from k1_motion.ufo_env import K1UfoEnv, control_settings
    from k1_motion.ufo_agent import build_inference_model
    from k1_motion.joint_reference import JointReferenceLibrary, _heading, _transform
    from k1_motion.robot import K1Model
    from k1_motion.ufo_kinematics import BodyKinematics
    from k1_motion.ufo_observations import full_observation
    from k1_motion.math3d import quat_apply, quat_inv

    package = Path(__file__).resolve().parents[1] / "src/k1_motion"
    for name, digest in saved["contract"]["sources"].items():
        if sha(package / name) != digest:
            raise ValueError("Checkpoint adapter source differs: " + name)
    if upstream_path()["revision"] != saved["contract"]["upstream_revision"]:
        raise ValueError("Checkpoint upstream changed")
    contract = saved["contract"]["environment"]
    admission = json.loads(args.panel.read_text())
    if args.trained_admission:
        if not args.trained_inventory:
            raise ValueError("Relocation requires the complete trained source inventory")
        if sha(args.trained_admission) != contract["reference_admission"]:
            raise ValueError("Trained admission differs from checkpoint")
        trained = json.loads(args.trained_admission.read_text())
        if trained["manifest_sha256"] != contract["reference_manifest"]:
            raise ValueError("Trained manifest differs from checkpoint")
        verify_relocated_data(
            admission,
            trained,
            json.loads((args.library / "inventory.json").read_text()),
            json.loads(args.trained_inventory.read_text()),
        )
    elif sha(args.panel) != contract["reference_admission"]:
        raise ValueError("Declare checkpoint data relocation explicitly")
    if sha(args.library / "poses.npy") != admission["pose_sha256"]:
        raise ValueError("Reference pose arrays changed")
    ids = args.references or [row["id"] for row in admission["evaluation_clips"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Select unique admitted reference IDs")
    selected = []
    for identifier in ids:
        row = next((r for r in admission["clips"] if r["id"] == identifier), None)
        if row is None:
            raise ValueError("Reference is outside checkpoint admission: " + identifier)
        selected.append(row)
    n, ticks = len(selected), contract["episode_ticks"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("high")

    class FixedLibrary(JointReferenceLibrary):
        def _compose(self, env, category):
            row = selected[env]
            source = self._source(row["clip"], row["starts"][0][0])[: self.chain_frames]
            if len(source) != self.chain_frames:
                raise ValueError("Admitted reference lost its preview tail")
            yaw = -_heading(source[0, 3:7])
            rotated = _transform(source, yaw, np.zeros(3))
            shift = np.r_[-rotated[0, :2], 0.0].astype(np.float32)
            self.poses[env] = _transform(source, yaw, shift)
            self.segments[env] = [
                dict(
                    clip=row["clip"],
                    source_start=row["starts"][0][0],
                    start_tick=0,
                    end_tick=self.chain_frames - 1,
                    transition_start=None,
                    transition_end=None,
                    yaw=float(yaw),
                    shift=shift.tolist(),
                )
            ]
            self.episode_is_walk[env] = row["family"] == "walk"
            self.initialized[env] = True

    count = json.loads((args.library / "inventory.json").read_text())["originals"]
    library = FixedLibrary(
        args.library,
        n,
        expected_originals=count,
        seed=args.seed,
        episode_ticks=ticks,
        composition="contiguous",
        admission_path=args.panel,
    )
    physics = None
    try:
        args.reference_articulation = verify_reference_articulation(
            library, selected, allow_broken=args.allow_broken_references
        )
        robot = K1Model()
        if args.physics == "cpu":
            from k1_motion.ufo_cpu import replay_official_cpu

            replay_official_cpu(saved, library, selected, args, robot)
            return
        from k1_motion.joint_tracking_newton import JointTrackingNewton
        from k1_motion.actuators import GAIN_PROFILE

        trained_profile = contract["physics"]["runtime_identity"].get("gain_adaptation", {}).get("profile")
        if trained_profile not in (None, GAIN_PROFILE):
            raise ValueError("Unknown checkpoint gain profile")
        physics = JointTrackingNewton(
            robot,
            n,
            "cuda:0",
            control_settings(robot, "booster-train" if trained_profile == GAIN_PROFILE else "htwk"),
            require_training_admission=False,
            measure_ufo_contact=True,
            ufo_domain_randomization=True,
            ufo_seed=args.seed,
        )
        verify_relocated_physics(physics.contract, contract["physics"])
        env = K1UfoEnv(
            physics,
            library,
            robot.neutral,
            robot.limits,
            history=contract["observation"]["history"],
            episode_ticks=ticks,
            action_scale=contract["action"]["scale"],
            terminate_on_fall=contract["terminate_on_fall"],
            evaluating=True,
        )
        for key in ("observation", "action", "contact"):
            if env.contract[key] != contract[key]:
                raise ValueError("Checkpoint environment differs: " + key)
        model = build_inference_model(saved, compile=True)
        obs = env.reset()
        ref = library.frames(np.tile(np.arange(n), ticks + 1), np.repeat(np.arange(ticks + 1), n))
        tensor = {k: torch.as_tensor(v, device=env.device, dtype=torch.float32) for k, v in ref.items()}
        desired = torch.cat([tensor[k] for k in ("root_position", "root_orientation", "joint_position")], -1)
        velocity = torch.cat(
            (
                tensor["root_velocity"][:, :3],
                quat_apply(quat_inv(tensor["root_orientation"]), tensor["root_velocity"][:, 3:]),
                tensor["joint_velocity"],
            ),
            -1,
        )
        bodies = BodyKinematics(robot, env.device)(desired, velocity)
        features = full_observation(
            dict(
                position=tensor["root_position"],
                orientation=tensor["root_orientation"],
                velocity=tensor["root_velocity"][:, :3],
                omega=velocity[:, 3:6],
                q=tensor["joint_position"],
                dq=tensor["joint_velocity"],
                **bodies,
            ),
            env.neutral,
            torch.zeros((ticks + 1) * n, 22, device=env.device),
        )
        with torch.inference_mode():
            contexts = model.project_z(model.backward_map(features)).reshape(ticks + 1, n, -1)
            poses = torch.empty(ticks + 1, n, 29, device=env.device)
            distances = torch.empty(ticks, n, device=env.device)
            joints = torch.empty_like(distances)
            contacts = torch.empty_like(distances)
            falls = torch.empty(ticks, n, dtype=torch.bool, device=env.device)

            def pose():
                state = physics.state()
                return torch.cat([state[k] for k in ("position", "orientation", "q")], -1)

            poses[0] = pose()
            model.act(obs, contexts[1], mean=True)
            torch.cuda.synchronize()
            started = time.monotonic()
            for tick in range(ticks):
                action = model.act(obs, contexts[tick + 1], mean=True)
                obs, _, terminated, truncated, info = env.step(action, auto_reset=False)
                poses[tick + 1] = pose()
                target = desired.reshape(ticks + 1, n, 29)[tick + 1]
                state = physics.state()
                distances[tick] = torch.linalg.vector_norm(
                    state["joint_points"] - physics.joint_forward_kinematics(target), dim=-1
                ).mean(-1)
                joints[tick] = (state["q"] - target[:, 7:]).square().mean(-1).sqrt()
                contacts[tick] = info["self_contact_fraction"]
                falls[tick] = info["fallen"]
                if bool(terminated.any()) or bool(truncated.any()) != (tick == ticks - 1):
                    raise RuntimeError("Unexpected checkpoint episode termination")
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
        actual = poses.cpu().numpy()
        desired = desired.reshape(ticks + 1, n, 29).cpu().numpy()
        arrays = dict(
            qpos=actual,
            reference=desired,
            world_joint_distance_m=distances.cpu().numpy(),
            joint_rmse_rad=joints.cpu().numpy(),
            self_contact_fraction=contacts.cpu().numpy(),
            undesired_body_contact=falls.cpu().numpy(),
        )
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise ValueError("Nonfinite replay trace")
        trials = []
        for world, row in enumerate(selected):
            source = library.rows[row["clip"]]
            hits = np.flatnonzero(arrays["undesired_body_contact"][:, world])
            trials.append(
                dict(
                    world=world,
                    reference_id=row["id"],
                    family=row["family"],
                    dataset=source["dataset"],
                    capture_group=source["capture_group"],
                    source_start_tick=row["starts"][0][0],
                    first_undesired_contact_seconds=float((hits[0] + 1) * 0.02) if len(hits) else None,
                    mean_world_joint_distance_m=float(arrays["world_joint_distance_m"][:, world].mean()),
                    mean_joint_rmse_rad=float(arrays["joint_rmse_rad"][:, world].mean()),
                    self_contact_fraction=float(arrays["self_contact_fraction"][:, world].mean()),
                    undesired_contact_occupancy=float(arrays["undesired_body_contact"][:, world].mean()),
                    final_root_error_m=float(np.linalg.norm(actual[-1, world, :3] - desired[-1, world, :3])),
                    min_root_height_m=float(actual[:, world, 2].min()),
                    final_root_height_m=float(actual[-1, world, 2]),
                    root_displacement_m=float(np.linalg.norm(actual[-1, world, :2] - actual[0, world, :2])),
                )
            )
        report = dict(
            schema="ufo-native-checkpoint-replay-v2",
            reference_articulation=args.reference_articulation,
            checkpoint_steps=saved["steps"],
            checkpoint_updates=saved["updates"],
            checkpoint_sha256=args.checkpoint_sha256,
            source_checkpoint=saved.get("derivation"),
            seed=args.seed,
            control_ticks=ticks,
            control_dt=0.02,
            trials=trials,
            physics_device=torch.cuda.get_device_name(),
            rollout_wall_seconds=elapsed,
            aggregate_world_ticks_per_second=n * ticks / elapsed,
            actor_compile=True,
            policy_precision="bf16" if model.cfg.amp else "fp32",
            inference_parameters=sum(v.numel() for v in model.parameters()),
            peak_torch_vram_bytes=torch.cuda.max_memory_allocated(),
            native_physics=physics.contract,
            trained_runtime=contract["physics"]["runtime_identity"],
            reference_manifest=library.manifest_sha256,
            reference_admission=library.admission_sha256,
            body_contact_flag="Inherited env fallen flag: trunk/shoulder/hip net force component >1N; "
            "includes self-contact and is not a strict ground-fall classifier",
            protocol="Deterministic actor, normalized next-frame backward embedding, fixed admitted starts; "
            "startup DR/default joint offsets retained; observation noise and pushes disabled",
            scope="Selected training-window simulation diagnostic; no held-out acceptance or hardware proof",
            hardware_verified=False,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {k: v for k, v in report.items() if k not in ("native_physics", "trained_runtime")}, indent=2
            )
        )
    finally:
        if physics is not None:
            physics.close()
        library.close()


if __name__ == "__main__":
    main()
