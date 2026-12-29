"""Pinned upstream UFO-FB construction and complete task-local checkpointing."""

import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import MethodType

import numpy as np
import torch

from .ufo_observations import observation_space


def upstream_path():
    default = Path(__file__).resolve().parents[2] / "vendor/ufo"
    root = Path(os.environ.get("K1_UFO_VENDOR", default)).resolve()
    manifest = json.loads((root / "provenance.json").read_text())
    for path, digest in manifest["files_sha256"].items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Pinned UFO source changed: " + path)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return manifest


def build_agent(
    device="cuda",
    compile=True,
    amp=False,
    width=2048,
    layers=6,
    batch_size=1024,
    history=4,
    z_dim=256,
    compile_mode="reduce-overhead",
):
    upstream_path()
    from humanoidverse.agents.presets.fb import build_fb_agent

    if z_dim != 256 or batch_size < 8 or batch_size % 8 or width < 16 or layers < 2:
        raise ValueError("K1 FB requires latent 256, sequence 8, valid residual width/layers and batch")
    cfg = build_fb_agent(device=device, compile=compile)
    values = cfg.model_dump()
    values["model"]["amp"] = amp
    values["train"]["batch_size"] = batch_size
    for name in ("f", "actor", "critic", "aux_critic"):
        arch = values["model"]["archi"][name]
        arch["hidden_dim"], arch["hidden_layers"] = width, layers
    values["model"]["archi"]["b"]["hidden_dim"] = min(width, 256)
    values["model"]["archi"]["discriminator"]["hidden_dim"] = min(width, 1024)
    cfg = type(cfg)(**values)
    agent = cfg.build(observation_space(history), 22)
    agent._sample_tracking_z = MethodType(sample_tracking_context, agent)
    if compile:
        compile_agent(agent, mode=compile_mode, backend="hip" if torch.version.hip else "cuda")
    for name in agent.optimizer_dict:
        optimizer = getattr(agent, name)
        if device == "cuda":
            for group in optimizer.param_groups:
                group["fused"] = True
    return agent


@torch.no_grad()
def sample_tracking_context(agent, replay_buffer, batch_dim, traj_length):
    batch = replay_buffer["expert_slicer"].sample(batch_dim * traj_length, seq_length=traj_length)
    observations = batch["next"]["observation"]
    rows = batch_dim * traj_length
    for start in range(0, rows, 1024):
        end = min(start + 1024, rows)
        chunk = {key: value[start:end] for key, value in observations.items()}
        encoded = agent._model.backward_map(chunk)
        if start == 0:
            flat = torch.empty((rows, encoded.shape[-1]), device=encoded.device, dtype=encoded.dtype)
        flat[start:end].copy_(encoded)
    del chunk, encoded, observations, batch
    z = flat.view(batch_dim, traj_length, flat.shape[-1])
    for step in range(traj_length):
        end = min(step + agent.cfg.model.seq_length, traj_length)
        z[:, step] = z[:, step:end].mean(dim=1)
    for start in range(0, rows, 1024):
        end = min(start + 1024, rows)
        flat[start:end].copy_(agent._model.project_z(flat[start:end]))
    return z


def compile_agent(agent, *, mode, backend):
    if mode not in ("reduce-overhead", "max-autotune"):
        raise ValueError("Unknown UFO compiler mode: " + mode)
    if backend == "hip":
        if mode != "reduce-overhead":
            raise ValueError("Max-autotune is qualified only for CUDA")
        options = {"options": {"triton.cudagraphs": False}}
        agent._ufo_compiler_options = options["options"]
    elif mode == "max-autotune":
        options = {"mode": mode}
        agent._ufo_compiler_options = options
    else:
        return
    for name in (
        "update_fb",
        "update_actor",
        "sample_mixed_z",
        "update_critic",
        "update_discriminator",
        "encode_expert",
        "update_aux_critic",
    ):
        original = getattr(agent, name)._torchdynamo_orig_callable
        setattr(
            agent,
            name,
            torch.compile(original, **options, fullgraph=name in ("sample_mixed_z", "encode_expert")),
        )


def _checkpoint_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _checkpoint_tree(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_checkpoint_tree(v) for v in value)
    if isinstance(value, list):
        return [_checkpoint_tree(v) for v in value]
    return value


def save_checkpoint(path, agent, replay, expert, contract, *, steps, updates, extra=None):
    zbuffer = agent.z_buffer
    state = dict(
        version="k1-ufo-fb-checkpoint-v1",
        contract=contract,
        config=agent.cfg.model_dump(),
        model=agent._model.state_dict(),
        optimizers=agent.optimizer_dict,
        replay=replay.state_dict(),
        expert=expert.state_dict(),
        rollout_context={k: getattr(agent, k, None) for k in ("tracking_z", "env_idx_with_expert_rollout")},
        zbuffer=dict(storage=zbuffer._storage, idx=zbuffer._idx, full=zbuffer._is_full),
        rng=dict(
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all() if agent.device == "cuda" else [],
            numpy=(np.random.get_state()[0], np.random.get_state()[1].tolist(), *np.random.get_state()[2:]),
            python=random.getstate(),
        ),
        steps=steps,
        updates=updates,
        extra=extra,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    try:
        with temporary.open("wb") as stream:
            torch.save(_checkpoint_tree(state), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path, agent, replay, expert, contract):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state.get("version") != "k1-ufo-fb-checkpoint-v1" or state["contract"] != contract:
        raise ValueError("UFO checkpoint task/physics contract differs")
    if state["config"] != agent.cfg.model_dump():
        raise ValueError("UFO learner contract differs")
    agent._model.load_state_dict(state["model"], strict=True)
    for name, optimizer in state["optimizers"].items():
        getattr(agent, name).load_state_dict(optimizer)
    replay.load_state_dict(state["replay"])
    expert.load_state_dict(state["expert"])
    agent.z_buffer._storage.copy_(state["zbuffer"]["storage"])
    agent.z_buffer._idx, agent.z_buffer._is_full = state["zbuffer"]["idx"], state["zbuffer"]["full"]
    for k, v in state["rollout_context"].items():
        setattr(agent, k, v.to(agent.device) if isinstance(v, torch.Tensor) else v)
    restore_rng(state["rng"])
    return dict(steps=state["steps"], updates=state["updates"], extra=state["extra"])


def restore_rng(rng):
    torch.set_rng_state(rng["torch"])
    if rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])
    npstate = rng["numpy"]
    np.random.set_state((npstate[0], np.array(npstate[1], dtype=np.uint32), *npstate[2:]))
    random.setstate(rng["python"])


def continue_checkpoint(path, agent, replay, expert, contract, *, parent_sha256):
    from .ufo_data_transition import validate_transition

    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != parent_sha256:
        raise ValueError("Continuation parent checkpoint differs")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state.get("version") != "k1-ufo-fb-checkpoint-v1":
        raise ValueError("Unknown parent checkpoint")
    validate_transition(state["contract"], contract)
    if state["config"] != agent.cfg.model_dump():
        raise ValueError("Continuation learner differs")
    if len(replay):
        raise ValueError("Data transition requires an empty new replay")
    agent._model.load_state_dict(state["model"], strict=True)
    if state["optimizers"].keys() != agent.optimizer_dict.keys():
        raise ValueError("Optimizer set differs")
    for name, value in state["optimizers"].items():
        getattr(agent, name).load_state_dict(value)
    if any(
        not torch.equal(value.detach().cpu(), state["model"][key])
        for key, value in agent._model.state_dict().items()
    ):
        raise ValueError("Loaded model differs from parent")
    for name, value in state["optimizers"].items():
        actual = getattr(agent, name).state_dict()
        if actual["param_groups"] != value["param_groups"]:
            raise ValueError("Loaded optimizer groups differ")
        for key, fields in value["state"].items():
            for field, expected in fields.items():
                loaded = actual["state"][key][field]
                equal = (
                    torch.equal(loaded.detach().cpu(), expected)
                    if isinstance(expected, torch.Tensor)
                    else loaded == expected
                )
                if not equal:
                    raise ValueError("Loaded optimizer state differs")
    agent.z_buffer._storage.zero_()
    agent.z_buffer._idx = 0
    agent.z_buffer._is_full = False
    for key in ("tracking_z", "env_idx_with_expert_rollout"):
        setattr(agent, key, None)
    restore_rng(state["rng"])
    receipt = dict(
        parent_sha256=digest,
        parent_steps=state["steps"],
        parent_updates=state["updates"],
        preserved=[
            "all model and target parameters",
            "observation normalizers",
            "all optimizer moments and steps",
            "global counters",
            "RNG",
        ],
        reset=[
            "experience replay",
            "expert sampler priorities",
            "latent buffer",
            "rollout contexts",
            "physical worlds",
        ],
        old_reference_manifest=state["contract"]["environment"]["reference_manifest"],
        new_reference_manifest=contract["environment"]["reference_manifest"],
        sampling=expert.sampling,
        new_replay_transitions=len(replay),
        loaded_model_bitwise_verified=True,
        loaded_optimizer_bitwise_verified=True,
        source_changes={
            k: dict(old=state["contract"]["sources"].get(k), new=v)
            for k, v in contract["sources"].items()
            if state["contract"]["sources"].get(k) != v
        },
    )
    return dict(steps=state["steps"], updates=state["updates"], extra=state["extra"], transition=receipt)


def build_inference_model(saved, device="cuda", compile=True):
    """Build actor, backward map, and observation normalizer from a UFO checkpoint."""
    upstream_path()
    from humanoidverse.agents.presets.fb import build_fb_agent

    config = saved["config"]
    cfg = build_fb_agent(device=device, compile=False)
    values = cfg.model_dump()
    values["model"]["amp"] = bool(config["amp"])
    values["model"]["archi"]["z_dim"] = int(config["z_dim"])
    for key in ("f", "b", "actor"):
        values["model"]["archi"][key]["hidden_dim"] = int(config["width"])
        values["model"]["archi"][key]["hidden_layers"] = int(config["layers"])
    model_cfg = type(cfg).model_validate(values).model

    class InferenceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = model_cfg
            self.obs_space = observation_space(history=int(config["history"]))
            self._actor = model_cfg.archi.actor.build(self.obs_space, model_cfg.archi.z_dim, 22)
            self._backward_map = model_cfg.archi.b.build(self.obs_space, model_cfg.archi.z_dim)
            self._obs_normalizer = model_cfg.obs_normalizer.build(self.obs_space)
            selected = {
                k: v
                for k, v in saved["model"].items()
                if k.startswith(("_actor.", "_backward_map.", "_obs_normalizer."))
            }
            if any(not bool(torch.isfinite(v).all()) for v in selected.values()):
                raise ValueError("Nonfinite UFO inference checkpoint")
            self.load_state_dict(selected, strict=True)
            self.eval().requires_grad_(False).to(device)
            if compile:
                self._actor.forward = torch.compile(
                    self._actor.forward, mode="reduce-overhead", fullgraph=True
                )

    return InferenceModel()
