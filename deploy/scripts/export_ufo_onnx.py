#!/usr/bin/env python3
"""Export a pinned inference-only UFO save; compare learned ONNX outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--training-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import numpy as np
    import onnxruntime as ort

    if sha(args.source) != args.sha256:
        raise ValueError("Inference source SHA mismatch")
    src_dir = args.training_root / "src"
    if not src_dir.is_dir():
        src_dir = args.training_root / "k1-motion/src"
    sys.path.insert(0, str(src_dir))
    from k1_motion.ufo_agent import build_inference_model
    from k1_motion.robot import K1Model
    from k1_motion.actuators import manufacturer_parameters

    torch.set_num_threads(4)
    saved = torch.load(args.source, map_location="cpu", weights_only=True, mmap=True)
    model = build_inference_model(saved, device="cpu", compile=False)
    model.cfg = model.cfg.model_copy(update={"amp": False})
    robot = K1Model()
    args.output.mkdir(parents=True, exist_ok=True)

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, state, last_action, history, z):
            obs = dict(
                state=state,
                last_action=last_action,
                history_actor=history,
                privileged_state=torch.zeros(state.shape[0], 343),
            )
            return self.model._actor(self.model._normalize(obs), z, self.model.cfg.actor_std).mean

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, state, privileged):
            obs = dict(
                state=state,
                privileged_state=privileged,
                last_action=torch.zeros(8, 22),
                history_actor=torch.zeros(8, 288),
            )
            b = self.model._backward_map(self.model._normalize(obs))
            return self.model.project_z(b.mean(dim=0, keepdim=True))

    actor, encoder = Actor().eval(), Encoder().eval()
    actor_inputs = (torch.zeros(1, 50), torch.zeros(1, 22), torch.zeros(1, 288), torch.ones(1, 256))
    encoder_inputs = (torch.zeros(8, 50), torch.zeros(8, 343))
    for wrapper, inputs, filename, names, output in (
        (actor, actor_inputs, "actor.onnx", ["state", "last_action", "history", "latent"], "action"),
        (encoder, encoder_inputs, "encoder.onnx", ["state", "privileged"], "latent"),
    ):
        torch.onnx.export(
            wrapper,
            inputs,
            str(args.output / filename),
            input_names=names,
            output_names=[output],
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )

    sessions = {
        name: ort.InferenceSession(str(args.output / (name + ".onnx")), providers=["CPUExecutionProvider"])
        for name in ("actor", "encoder")
    }
    rng = np.random.default_rng(71)
    max_error = {"actor": 0.0, "encoder": 0.0}
    for _ in range(32):
        sample = {
            "state": rng.normal(0, 0.2, (1, 50)).astype(np.float32),
            "last_action": rng.normal(0, 0.1, (1, 22)).astype(np.float32),
            "history": rng.normal(0, 0.2, (1, 288)).astype(np.float32),
            "latent": rng.normal(0, 1, (1, 256)).astype(np.float32),
        }
        reference = actor(*(torch.from_numpy(v) for v in sample.values())).detach().numpy()
        actual = sessions["actor"].run(None, sample)[0]
        max_error["actor"] = max(max_error["actor"], float(np.max(np.abs(actual - reference))))
        sample = {
            "state": rng.normal(0, 0.2, (8, 50)).astype(np.float32),
            "privileged": rng.normal(0, 0.2, (8, 343)).astype(np.float32),
        }
        reference = encoder(*(torch.from_numpy(v) for v in sample.values())).detach().numpy()
        actual = sessions["encoder"].run(None, sample)[0]
        max_error["encoder"] = max(max_error["encoder"], float(np.max(np.abs(actual - reference))))
    if max(max_error.values()) > 1e-4:
        raise ValueError(f"ONNX parity failed: {max_error}")
    parameters = manufacturer_parameters()
    bodies = [i for i in range(1, robot.model.nbody) if robot.model.body_jntnum[i]]
    joints = [int(robot.model.body_jntadr[i]) for i in bodies]
    geometry = dict(
        body_ids=bodies,
        parents=[
            bodies.index(int(robot.model.body_parentid[i])) if int(robot.model.body_parentid[i]) else -1
            for i in bodies
        ],
        position=robot.model.body_pos[bodies].tolist(),
        orientation=robot.model.body_quat[bodies].tolist(),
        joint_axis=robot.model.jnt_axis[joints].tolist(),
        joint_pivot=robot.model.jnt_pos[joints].tolist(),
        qpos_address=robot.model.jnt_qposadr[joints].tolist(),
        qvel_address=robot.model.jnt_dofadr[joints].tolist(),
        qpos0=robot.model.qpos0.tolist(),
    )
    manifest = dict(
        schema_version=1,
        checkpoint_sha256=args.sha256,
        checkpoint_steps=saved["steps"],
        checkpoint_updates=saved["updates"],
        control_dt=0.02,
        reference_frames=8,
        buffer_s=0.160,
        history_frames=4,
        joint_names=[robot.model.joint(i).name for i in range(1, robot.model.njnt)],
        neutral=robot.neutral.tolist(),
        neutral_qpos=robot.neutral_qpos.tolist(),
        joint_limits=robot.limits.tolist(),
        kp=parameters["manufacturer_kp"].tolist(),
        kd=parameters["manufacturer_kd"].tolist(),
        effort=parameters["effort"].tolist(),
        nominal_velocity=parameters["velocity"].tolist(),
        knee_velocity=parameters["knee"].tolist(),
        action_scale=saved["contract"]["environment"]["action"]["scale"],
        normalize_to=saved["contract"]["environment"]["action"]["normalize_to"],
        geometry=geometry,
        export_precision="FP32",
        hardware_verified=False,
        parity=dict(samples=32, max_abs_error=max_error, comparison="Learned PyTorch FP32 versus ONNX CPU"),
        files={name: sha(args.output / name) for name in ("actor.onnx", "encoder.onnx")},
        provenance=dict(
            training_revision=subprocess.check_output(
                ["git", "-C", str(args.training_root), "rev-parse", "HEAD"], text=True
            ).strip(),
            model_xml_sha256=sha(robot.model_path),
            source=f"Pinned step {saved['steps']} inference export; not hardware qualified",
            inference_derivation=saved.get("derivation", {}),
        ),
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(parity=max_error, output=str(args.output)), indent=2))


if __name__ == "__main__":
    main()
