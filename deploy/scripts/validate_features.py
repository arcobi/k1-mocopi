#!/usr/bin/env python3
"""Generate upstream observations, or compare portable laptop features against them."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--training-root", type=Path)
    p.add_argument("--golden", default="config/upstream_features.npz")
    p.add_argument("--manifest", default="models/ufo/manifest.json")
    p.add_argument("--output", default="artifacts/features-parity.json")
    args = p.parse_args()
    if args.training_root:
        import torch

        src_dir = args.training_root / "src"
        if not src_dir.is_dir():
            src_dir = args.training_root / "k1-motion/src"
        sys.path.insert(0, str(src_dir))
        from k1_motion.ufo_agent import upstream_path

        upstream_path()
        from k1_motion.robot import K1Model
        from k1_motion.ufo_kinematics import BodyKinematics
        from k1_motion.ufo_observations import full_observation

        robot = K1Model()
        rng = np.random.default_rng(71)
        poses = np.tile(robot.neutral_qpos, (32, 1)).astype(np.float32)
        poses[:, :3] += rng.normal(0, 0.05, (32, 3))
        poses[:, 3:7] += rng.normal(0, 0.1, (32, 4))
        poses[:, 3:7] /= np.linalg.norm(poses[:, 3:7], axis=1)[:, None]
        poses[:, 7:] += rng.normal(0, 0.1, (32, 22))
        velocities = rng.normal(0, 0.3, (32, 28)).astype(np.float32)
        pose, velocity = torch.from_numpy(poses), torch.from_numpy(velocities)
        state = dict(
            q=pose[:, 7:],
            dq=velocity[:, 6:],
            orientation=pose[:, 3:7],
            omega=velocity[:, 3:6],
            **BodyKinematics(robot, "cpu")(pose, velocity),
        )
        expected = full_observation(
            state, torch.tensor(robot.neutral, dtype=torch.float32), torch.zeros(32, 22)
        )
        np.savez(
            args.golden,
            pose=poses,
            velocity=velocities,
            state=expected["state"].numpy(),
            privileged=expected["privileged_state"].numpy(),
        )
        print("Generated upstream observation fixture: " + args.golden)
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/k1_mocap"))
    from k1_mocap.features import ReferenceFeatures, load_manifest

    config, digest = load_manifest(args.manifest)
    features = ReferenceFeatures(config)
    golden = np.load(args.golden)
    actual = [features.compute(q, dq) for q, dq in zip(golden["pose"], golden["velocity"])]
    errors = {
        name: float(np.max(np.abs(np.stack([v[i] for v in actual]) - golden[name])))
        for i, name in enumerate(("state", "privileged"))
    }
    result = dict(
        contract_sha256=digest, samples=len(actual), max_abs_error=errors, passed=max(errors.values()) < 1e-4
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
