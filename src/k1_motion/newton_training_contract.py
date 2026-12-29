"""Newton/MuJoCo-Warp runtime identity verification and checkpoint snapshot contracts."""

import hashlib
import json
import re
from pathlib import Path

import torch


def secondary_visibility(index, environment):
    mask = environment.get("HIP_VISIBLE_DEVICES", environment.get("CUDA_VISIBLE_DEVICES"))
    if mask is None:
        return str(index)
    devices = [value.strip() for value in mask.split(",")]
    if index < 0 or index >= len(devices) or not devices[index]:
        raise ValueError("Secondary device is outside the parent visible device mask")
    return devices[index]


def validate_module_origins(runtime, origins):
    runtime = Path(runtime).resolve()
    families = {"mujoco_warp", "warp", "newton"}
    if set(origins) != families:
        raise RuntimeError("Select all three frozen physics source families")
    for family, origin in origins.items():
        path = Path(origin).resolve()
        if not path.is_file() or not path.is_relative_to(runtime / "src" / family):
            raise RuntimeError("Select the frozen physics source: " + family)


def load_runtime_identity(runtime, expected_sha256):
    runtime = Path(runtime).resolve()
    raw = (runtime / "runtime-identity.json").read_bytes()
    if (
        not isinstance(expected_sha256, str)
        or re.fullmatch("[0-9a-f]{64}", expected_sha256) is None
        or hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise RuntimeError("Pinned Newton runtime manifest SHA-256 mismatch")
    identity = json.loads(raw)
    build = identity.get("native_build", {})
    backend = build.get("backend", "cuda")
    if (
        build.get("mode") != "release"
        or build.get("optimization") != "O3"
        or build.get("graphs") is not False
    ):
        raise RuntimeError("Newton requires a release/O3 native runtime")
    architectures = build.get("architectures", [])
    if backend == "hip":
        if not architectures or any(re.fullmatch(r"gfx[0-9a-z]+", x) is None for x in architectures):
            raise RuntimeError("Newton HIP requires explicit target architectures")
    elif backend == "cuda":
        if (
            not architectures
            or any(re.fullmatch(r"sm_[0-9]+", x) is None for x in architectures)
            or build.get("fast_math") is not False
        ):
            raise RuntimeError("Newton CUDA requires explicit SM architectures and fast_math=false")
    else:
        raise RuntimeError("Unsupported Newton native backend")
    if re.fullmatch("[0-9a-f]{40}", identity.get("qualified_project_commit", "")) is None:
        raise ValueError("Exact qualified project commit required")
    if not isinstance(identity.get("body_broadphase"), bool):
        raise ValueError("Explicit body broadphase selection required")
    roles = identity.get("devices", {})
    if "primary" not in roles or set(roles) - {"primary", "secondary"}:
        raise ValueError("Explicit primary and optional secondary runtime devices required")
    for role, device in roles.items():
        architecture = device.get("architecture")
        pci = device.get("pci_components")
        if (
            architecture not in architectures
            or not isinstance(pci, list)
            or len(pci) != 3
            or any(type(value) is not int or value < 0 for value in pci)
            or not isinstance(device.get("name_contains"), str)
            or not device["name_contains"]
        ):
            raise ValueError("Explicit Newton device identity required: " + role)
    hashes = identity.get("sha256")
    if not isinstance(hashes, dict) or not hashes or identity.get("native_model") not in hashes:
        raise ValueError("Qualified native model and frozen file hashes required")
    for name, digest in hashes.items():
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or not isinstance(digest, str)
            or re.fullmatch("[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("Invalid frozen Newton file identity")
        resolved = (runtime / path).resolve()
        if not resolved.is_relative_to(runtime) or not resolved.is_file():
            raise RuntimeError("Frozen Newton runtime file escaped or is absent: " + name)
        if hashlib.sha256(resolved.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Frozen Newton runtime changed: " + name)
    training_key = "cuda_training_admission" if backend == "cuda" else "two_device_training_admission"
    for name in ("numerical_accuracy_admission", "performance_admission", training_key):
        if not isinstance(identity.get(name), bool):
            raise ValueError("Explicit admission status required: " + name)
    return identity


def validate_device_identity(identity, role, *, architecture, pci_components, name, is_hip):
    if role not in identity["devices"]:
        raise RuntimeError("Newton runtime has no device role: " + role)
    expected = identity["devices"][role]
    backend = identity.get("native_build", {}).get("backend", "cuda")
    if (
        is_hip != (backend == "hip")
        or architecture != expected["architecture"]
        or list(pci_components) != expected["pci_components"]
        or expected["name_contains"] not in name
    ):
        raise RuntimeError("Newton device differs from configured runtime role: " + role)


def check_training_admission(identity, *, require_training_admission=True):
    if type(require_training_admission) is not bool:
        raise ValueError("Explicit boolean diagnostic/training construction required")
    backend = identity.get("native_build", {}).get("backend", "cuda")
    training_key = "cuda_training_admission" if backend == "cuda" else "two_device_training_admission"
    admitted = all(
        identity.get(name) is True
        for name in ("numerical_accuracy_admission", "performance_admission", training_key)
    )
    if require_training_admission and not admitted:
        raise RuntimeError("Newton training requires numerical, performance, and backend admission receipts")
    return require_training_admission and admitted


def secondary_environment(environment, index, *, backend="cuda"):
    child = environment.copy()
    if backend == "cuda":
        child.pop("HIP_VISIBLE_DEVICES", None)
        child["CUDA_VISIBLE_DEVICES"] = secondary_visibility(index, child)
    elif backend == "hip":
        child["HIP_VISIBLE_DEVICES"] = secondary_visibility(index, child)
        child.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        raise ValueError("Unknown GPU backend")
    child["K1_NEWTON_DEVICE_ROLE"] = "secondary"
    return child


def validate_resident_snapshot(state, count):
    counts = [min(1024, count - start) for start in range(0, count, 1024)]
    if (
        state.get("version") != "newton-resident-world-batches-v1"
        or not isinstance(state.get("steps"), int)
        or state["steps"] < 0
        or len(state.get("batches", [])) != len(counts)
    ):
        raise ValueError("Newton resident snapshot partition differs")
    for saved, worlds in zip(state["batches"], counts):
        if saved.get("version") != "newton-control-tick-v1" or saved.get("steps") != state["steps"]:
            raise ValueError("Newton snapshot control clocks differ")
        required = dict(
            fields=dict(
                qpos=((worlds, 29), torch.float32),
                qvel=((worlds, 28), torch.float32),
                time=((worlds,), torch.float32),
                qacc_warmstart=((worlds, 28), torch.float32),
            ),
            precision=dict(
                qpos64=((worlds, 29), torch.float64),
                mirror=((worlds, 29), torch.float32),
                observed_time=((worlds,), torch.float32),
                initialized=((worlds,), torch.int32),
                reset_epoch=((worlds,), torch.int32),
            ),
        )
        for group, fields in required.items():
            if set(saved.get(group, {})) != set(fields):
                raise ValueError("Newton snapshot fields differ: " + group)
            for name, (shape, dtype) in fields.items():
                value = saved[group][name]
                if (
                    not isinstance(value, torch.Tensor)
                    or tuple(value.shape) != shape
                    or value.dtype != dtype
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError(f"Newton snapshot tensor differs: {group}.{name}")
        expected = saved.get("expected_time")
        if (
            not isinstance(expected, torch.Tensor)
            or expected.shape != (worlds,)
            or expected.dtype != torch.float32
            or not torch.isfinite(expected).all()
        ):
            raise ValueError("Newton snapshot expected time differs")


def validate_sharded_snapshot(state, split, count):
    if (
        state.get("version") != "newton-shards-control-tick-v1"
        or state.get("split") != split
        or state.get("num_envs") != count
        or len(state.get("shards", [])) != 2
    ):
        raise ValueError("Newton snapshot global partition differs; explicit migration is required")
    for shard, worlds in zip(state["shards"], (split, count - split)):
        validate_resident_snapshot(shard, worlds)
    if state["shards"][0]["steps"] != state["shards"][1]["steps"]:
        raise ValueError("Newton snapshot shard control clocks differ")
