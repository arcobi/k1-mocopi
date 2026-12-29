"""Concurrent native MuJoCo-Warp/Newton physics shards with isolated kernels and GPU IPC."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from multiprocessing.connection import Connection

import numpy as np
import torch
import torch.multiprocessing as mp

from .gpu_ipc import export_cuda_tensor, import_cuda_tensor


STATE_SHAPES = dict(
    q=(22,),
    dq=(22,),
    position=(3,),
    orientation=(4,),
    velocity=(3,),
    omega=(3,),
    joint_points=(22, 3),
    body_position=(23, 3),
    body_orientation=(23, 4),
    body_velocity=(23, 3),
    body_angular_velocity=(23, 3),
)
METRIC_SHAPES = dict(
    torso_ground_contact_per_env=(),
    head_ground_contact_per_env=(),
    shoulder_ground_contact_per_env=(),
    effort_per_env=(),
    saturation_per_env=(),
    self_contact_fraction=(),
    native_time=(),
    penalty_undesired_contact=(),
    torques=(22,),
    foot_contact_forces=(2, 3),
    foot_orientation=(2, 4),
    foot_velocity=(2, 3),
)
REFERENCE_FIELDS = {
    "root_position": (0, 3),
    "root_orientation": (3, 7),
    "joint_position": (7, 29),
    "root_velocity": (29, 35),
    "joint_velocity": (35, 57),
}


def secondary_newton_options(options, split):
    result = dict(options)
    if result.get("ufo_domain_randomization"):
        result["ufo_seed"] = result.get("ufo_seed", 73) + split
    return result


def shard_counts(num_envs, secondary_fraction):
    if (
        not isinstance(num_envs, int)
        or num_envs < 2
        or not math.isfinite(secondary_fraction)
        or not 0.0 < secondary_fraction < 1.0
    ):
        raise ValueError(
            "Physics sharding requires at least two worlds and a fraction strictly between zero and one"
        )
    secondary = max(1, min(num_envs - 1, round(num_envs * secondary_fraction)))
    return num_envs - secondary, secondary


def partition_reset_ids(ids, split, count):
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    if len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= count):
        raise ValueError("Reset IDs must be unique valid environment indices")
    left, right = np.flatnonzero(ids < split), np.flatnonzero(ids >= split)
    return (ids[left], left), (ids[right] - split, right)


class WorkerProtocol:
    def __init__(self, connection, worker, timeout=300.0):
        self.connection, self.worker, self.timeout = connection, worker, float(timeout)
        self.sequence = 0

    def send(self, command, payload=None):
        self.sequence += 1
        try:
            self.connection.send((self.sequence, command, payload))
        except (BrokenPipeError, EOFError, OSError) as error:
            raise RuntimeError("Secondary physics control connection closed") from error
        return self.sequence

    def receive(self, expected, sequence):
        deadline = time.monotonic() + self.timeout
        while not self.connection.poll(min(0.1, max(0.0, deadline - time.monotonic()))):
            if not self.worker.is_alive():
                raise RuntimeError(f"Secondary physics worker exited with code {self.worker.exitcode}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Secondary physics timed out waiting for {expected} sequence {sequence}")
        try:
            kind, actual, payload = self.connection.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError("Secondary physics control connection closed") from error
        if kind == "error":
            raise RuntimeError("Secondary physics failed:\n" + str(payload))
        if kind != expected or actual != sequence:
            raise RuntimeError(
                f"Unexpected secondary physics response {kind}/{actual}; expected {expected}/{sequence}"
            )
        return payload


class NewtonPhysicsOutput:
    """Contiguous GPU IPC buffer with reusable views for per-world Newton outputs."""

    def __init__(self, count, device):
        width = sum(math.prod(shape) for shape in (*STATE_SHAPES.values(), *METRIC_SHAPES.values()))
        self.tensor = torch.empty((count, width), device=device, dtype=torch.float32)
        self.state, self.metrics = {}, {}
        offset = 0
        for fields, shapes in ((self.state, STATE_SHAPES), (self.metrics, METRIC_SHAPES)):
            for key, shape in shapes.items():
                size = math.prod(shape)
                fields[key] = self.tensor[:, offset : offset + size].view(count, *shape)
                offset += size

    def publish(self, physics):
        for key, value in physics.state().items():
            self.state[key].copy_(value)
        for key, value in self.metrics.items():
            source = (
                physics.interval_measurements()["self_contact_fraction"]
                if key == "self_contact_fraction"
                else getattr(physics, key)
            )
            value.copy_(source)


def _reference_views(packed):
    return {key: packed[:, begin:end] for key, (begin, end) in REFERENCE_FIELDS.items()}


def _cpu_snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_snapshot(item) for item in value]
    return value


def execute_worker_command(physics, command, payload, target, velocity, reset, output):
    if command == "step":
        physics.step(target)
        output.publish(physics)
    elif command == "reset":
        ids = torch.tensor(payload["ids"], device=target.device, dtype=torch.long)
        physics.reset(ids, _reference_views(reset[: len(ids)]))
        output.publish(physics)
    elif command == "validate":
        physics.validate()
    elif command == "push":
        physics.push(velocity[:, :6])
        output.publish(physics)
    elif command == "snapshot":
        return _cpu_snapshot(physics.state_dict())
    elif command == "restore":
        physics.load_state_dict(payload)
        output.publish(physics)
    else:
        raise ValueError("Unknown secondary physics command: " + command)
    return None


def _secondary_main(connection):
    physics, sequence = None, 0
    target = velocity = reset = output = None
    exported, close_sequence = False, None
    try:
        sequence, command, configuration = connection.recv()
        if sequence != 0 or command != "initialize":
            raise ValueError("Secondary physics requires initialization first")
        mp.current_process().authkey = configuration.pop("multiprocessing_authkey")
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        from .robot import K1Model
        from .joint_tracking_newton import JointTrackingNewton

        with tempfile.TemporaryDirectory(prefix="k1-shard-model-") as directory:
            config_path = Path(directory) / "k1.json"
            config_path.write_text(json.dumps(configuration["model_config"]))
            robot = K1Model(config_path)
        if robot.signature != configuration["model_signature"]:
            raise ValueError("Secondary physics model signature differs from primary")
        count = configuration["count"]
        physics = JointTrackingNewton(
            robot, count, "cuda:0", configuration["settings"], **configuration["options"]
        )
        target = torch.empty((count, 22), dtype=torch.float32, device="cuda:0")
        velocity = torch.empty_like(target)
        reset = torch.empty((count, 57), dtype=torch.float32, device="cuda:0")
        output = NewtonPhysicsOutput(count, "cuda:0")
        output.publish(physics)
        torch.cuda.synchronize(0)
        recipient = configuration["parent_device_index"]
        exported = True
        connection.send(
            (
                "ready",
                0,
                dict(
                    target=export_cuda_tensor(target, recipient),
                    velocity=export_cuda_tensor(velocity, recipient),
                    reset=export_cuda_tensor(reset, recipient),
                    output=export_cuda_tensor(output.tensor, recipient),
                    contract=physics.contract,
                    execution=physics.execution,
                    visible_devices=os.environ.get(
                        "HIP_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES")
                    ),
                ),
            )
        )
        while True:
            sequence, command, payload = connection.recv()
            if command == "close":
                physics.close()
                close_sequence = sequence
                break
            response = execute_worker_command(physics, command, payload, target, velocity, reset, output)
            torch.cuda.synchronize(0)
            connection.send(("ok", sequence, response))
    except BaseException:
        try:
            connection.send(("error", sequence, traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
        if physics is not None:
            physics.closed = True
        try:
            if connection.poll(60.0):
                sequence, command, _ = connection.recv()
                if command == "close":
                    close_sequence = sequence
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        try:
            target = velocity = reset = output = None
            gc.collect()
            if exported:
                torch.cuda.ipc_collect()
            if close_sequence is not None:
                connection.send(("ok", close_sequence, None))
        except BaseException:
            try:
                connection.send(("error", sequence, traceback.format_exc()))
            except (BrokenPipeError, EOFError, OSError):
                pass
        finally:
            connection.close()


class _ChildProcess:
    def __init__(self, process):
        self.process = process

    @property
    def exitcode(self):
        return self.process.poll()

    def is_alive(self):
        return self.process.poll() is None

    def terminate(self):
        self.process.terminate()

    def join(self, timeout):
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            pass


class MultiGpuJointTrackingNewton:
    """Two-GPU MuJoCo-Warp/Newton physics shards communicating via persistent GPU IPC."""

    def __init__(
        self,
        spec,
        num_envs,
        device,
        action_settings=None,
        *,
        secondary_device="cuda:1",
        secondary_fraction=1 / 3,
        secondary_runtime=None,
        worker_timeout=300.0,
        require_training_admission=True,
        **options,
    ):
        self.spec, self.num_envs = spec, num_envs
        self.device, self.secondary_device = torch.device(device), torch.device(secondary_device)
        if (
            self.device.type != "cuda"
            or self.secondary_device.type != "cuda"
            or self.device.index is None
            or self.secondary_device.index is None
            or self.device == self.secondary_device
        ):
            raise ValueError("Physics sharding requires two distinct explicit CUDA device indices")
        self.split, self.secondary_count = shard_counts(num_envs, secondary_fraction)
        options = dict(options, require_training_admission=require_training_admission)
        environment = os.environ.copy()
        from .newton_training_contract import (
            secondary_environment,
            load_runtime_identity,
            check_training_admission,
        )

        runtime = Path(environment["K1_NEWTON_RUNTIME"]).resolve()
        identity = load_runtime_identity(runtime, environment["K1_NEWTON_RUNTIME_MANIFEST_SHA256"])
        check_training_admission(identity, require_training_admission=require_training_admission)
        if secondary_runtime is not None and Path(secondary_runtime).resolve() != runtime:
            raise ValueError("Both Newton shards require the same frozen runtime")
        environment = secondary_environment(
            environment,
            self.secondary_device.index,
            backend=identity.get("native_build", {}).get("backend", "hip"),
        )
        if not torch.cuda.can_device_access_peer(self.device.index, self.secondary_device.index):
            raise RuntimeError("Physics sharding requires direct GPU peer access")
        source_root = str(Path(__file__).resolve().parents[1])
        environment["PYTHONPATH"] = os.pathsep.join([source_root, environment.get("PYTHONPATH", "")])
        context = mp.get_context("spawn")
        self.connection, child = context.Pipe()
        self.worker = _ChildProcess(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "k1_motion.joint_tracking_multigpu",
                    "--worker-fd",
                    str(child.fileno()),
                ],
                env=environment,
                pass_fds=(child.fileno(),),
            )
        )
        child.close()
        self.client = WorkerProtocol(self.connection, self.worker, worker_timeout)
        self.closed, self._broken, self.local = False, False, None
        self.remote_target = self.remote_velocity = self.remote_reset = self.remote_output = None
        try:
            self.connection.send(
                (
                    0,
                    "initialize",
                    dict(
                        model_config=spec.config,
                        model_signature=spec.signature,
                        count=self.secondary_count,
                        settings=action_settings,
                        options=secondary_newton_options(options, self.split),
                        multiprocessing_authkey=bytes(mp.current_process().authkey),
                        parent_device_index=self.secondary_device.index,
                    ),
                )
            )
            torch.cuda.set_device(self.device)
            from .joint_tracking_newton import JointTrackingNewton

            self.local = JointTrackingNewton(spec, self.split, self.device, action_settings, **options)
            ready = self.client.receive("ready", 0)
            for name in ("target", "velocity", "reset", "output"):
                setattr(self, "remote_" + name, import_cuda_tensor(ready[name]))
            self.output = NewtonPhysicsOutput(num_envs, self.device)
            self.local_output = NewtonPhysicsOutput(self.split, self.device)
            self.reference_kinematics = self.local.kinematics
            self.source_model, self.asset_contract = self.local.source_model, self.local.asset_contract
            if ready["contract"]["runtime_identity"] != self.local.contract["runtime_identity"]:
                raise RuntimeError("Newton shard runtime identities differ")
            for key, value in self.output.metrics.items():
                setattr(self, key, value)
            self.execution = dict(
                self.local.execution,
                process_isolated_physics=True,
                shard_counts=[self.split, self.secondary_count],
                secondary_execution=ready["execution"],
                state_transport="persistent contiguous FP32 GPU IPC with peer copies",
            )
            self.contract = dict(
                self.local.contract,
                backend="native-" + ("hip" if torch.version.hip else "cuda") + "-newton-two-process-v1",
                shards=[
                    dict(device=str(self.device), worlds=self.split, contract=self.local.contract),
                    dict(
                        device=str(self.secondary_device),
                        worlds=self.secondary_count,
                        contract=ready["contract"],
                    ),
                ],
                secondary_runtime=str(runtime),
                snapshot="full retained Newton FP64 positions/epochs/time/acceleration warmstart in global shard order",
            )
            self._gather()
        except BaseException:
            self._broken = True
            self.close()
            raise

    @property
    def steps(self):
        return self.local.steps

    def _require_open(self):
        if self.closed or self._broken:
            raise RuntimeError("Two-process physics is closed or failed")

    def _gather(self):
        self.local_output.publish(self.local)
        self.output.tensor[: self.split].copy_(self.local_output.tensor)
        self.output.tensor[self.split :].copy_(self.remote_output, non_blocking=True)
        self.effort = self.effort_per_env.mean()
        self.saturation = self.saturation_per_env.mean()

    def step(self, target, velocity=None):
        self._require_open()
        if velocity is not None:
            raise ValueError("Newton preserves position PD without reference velocity feedforward")
        if (
            target.shape != (self.num_envs, 22)
            or target.device != self.device
            or target.dtype != torch.float32
        ):
            raise ValueError("Sharded physics target must be FP32 N x 22 on the primary GPU")
        try:
            self.remote_target.copy_(target[self.split :].detach().contiguous(), non_blocking=True)
            torch.cuda.synchronize(self.secondary_device)
            sequence = self.client.send("step")
            self.local.step(target[: self.split])
            self.client.receive("ok", sequence)
            self._gather()
        except BaseException:
            self._broken = True
            raise

    def reset(self, ids, reference):
        self._require_open()
        indices = ids.detach().cpu().numpy() if isinstance(ids, torch.Tensor) else np.asarray(ids)
        local, remote = partition_reset_ids(indices, self.split, self.num_envs)
        for key, (begin, end) in REFERENCE_FIELDS.items():
            value = reference[key]
            if (
                value.shape != (len(indices), end - begin)
                or value.device != self.device
                or value.dtype != torch.float32
            ):
                raise ValueError(
                    "Shard reset reference requires FP32 primary-device tensors with matching rows"
                )
        sequence = None
        try:
            if len(remote[0]):
                selected = torch.as_tensor(remote[1], device=self.device)
                packed = torch.cat([reference[key][selected] for key in REFERENCE_FIELDS], -1)
                self.remote_reset[: len(remote[0])].copy_(packed, non_blocking=True)
                torch.cuda.synchronize(self.secondary_device)
                sequence = self.client.send("reset", dict(ids=remote[0].tolist()))
            if len(local[0]):
                selected = torch.as_tensor(local[1], device=self.device)
                self.local.reset(
                    torch.as_tensor(local[0], device=self.device),
                    {key: value[selected] for key, value in reference.items()},
                )
            if sequence is not None:
                self.client.receive("ok", sequence)
            self._gather()
        except BaseException:
            self._broken = True
            raise

    def push(self, velocity):
        self._require_open()
        if velocity.shape != (self.num_envs, 6) or velocity.device != self.device:
            raise ValueError("UFO pushes require world-frame velocity increments on the primary GPU")
        try:
            self.remote_velocity.zero_()
            self.remote_velocity[:, :6].copy_(velocity[self.split :].contiguous(), non_blocking=True)
            torch.cuda.synchronize(self.secondary_device)
            sequence = self.client.send("push")
            self.local.push(velocity[: self.split])
            self.client.receive("ok", sequence)
            self._gather()
        except BaseException:
            self._broken = True
            raise

    def state(self):
        self._require_open()
        return self.output.state

    def joint_forward_kinematics(self, qpos):
        return self.reference_kinematics(torch.as_tensor(qpos, device=self.device, dtype=torch.float32))

    def interval_measurements(self):
        values = dict(
            self_contact_fraction=self.self_contact_fraction,
            normalized_applied_effort=self.effort_per_env,
            penalty_undesired_contact=self.penalty_undesired_contact,
        )
        for key in ("torques", "foot_contact_forces", "foot_orientation", "foot_velocity"):
            values[key] = getattr(self, key)
        return values

    def validate(self):
        self._require_open()
        try:
            sequence = self.client.send("validate")
            self.local.validate()
            self.client.receive("ok", sequence)
            if not torch.isfinite(self.output.tensor).all():
                raise FloatingPointError("Nonfinite combined physics output")
        except BaseException:
            self._broken = True
            raise

    def state_dict(self):
        self._require_open()
        from .newton_training_contract import validate_sharded_snapshot

        try:
            sequence = self.client.send("snapshot")
            local = _cpu_snapshot(self.local.state_dict())
            remote = self.client.receive("ok", sequence)
            state = dict(
                version="newton-shards-control-tick-v1",
                split=self.split,
                num_envs=self.num_envs,
                shards=[local, remote],
            )
            validate_sharded_snapshot(state, self.split, self.num_envs)
        except BaseException:
            self._broken = True
            raise
        return state

    def load_state_dict(self, state):
        self._require_open()
        from .newton_training_contract import validate_sharded_snapshot

        validate_sharded_snapshot(state, self.split, self.num_envs)
        try:
            sequence = self.client.send("restore", _cpu_snapshot(state["shards"][1]))
            self.local.load_state_dict(state["shards"][0])
            self.client.receive("ok", sequence)
            self._gather()
        except BaseException:
            self._broken = True
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self._broken or sys.exc_info()[0] is not None:
            self.remote_target = self.remote_velocity = self.remote_reset = self.remote_output = None
            gc.collect()
            if self.worker.is_alive():
                try:
                    self.client.timeout = min(self.client.timeout, 5.0)
                    sequence = self.client.send("close")
                    self.client.receive("ok", sequence)
                except (RuntimeError, TimeoutError, OSError):
                    pass
            if self.worker.is_alive():
                self.worker.terminate()
            self.worker.join(10)
            self.connection.close()
            if self.local is not None:
                self.local.closed = True
            return
        try:
            torch.cuda.synchronize(self.device)
            torch.cuda.synchronize(self.secondary_device)
            self.remote_target = self.remote_velocity = self.remote_reset = self.remote_output = None
            gc.collect()
            sequence = self.client.send("close")
            self.client.receive("ok", sequence)
        finally:
            self.worker.join(10)
            if self.worker.is_alive():
                self.worker.terminate()
                self.worker.join(10)
            self.connection.close()
            if self.local is not None:
                self.local.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-fd", type=int, required=True)
    args = parser.parse_args()
    _secondary_main(Connection(args.worker_fd))


if __name__ == "__main__":
    main()
