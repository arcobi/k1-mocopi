"""Validated ONNX execution, with explicit provider selection and no hidden QNN fallback."""

import hashlib
import json
from pathlib import Path
import time
import os
import platform
import numpy as np
import onnxruntime as ort
from .core import CONTROL_PERIOD_S, GPU_POLICY_TIMEOUT_S, validate_vector
from .features import load_manifest

_registered_plugins = set()
MIN_GUARDED_TRIAL_CALLS = 1000


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def device_identity():
    machine = Path("/etc/machine-id").read_text().strip()
    return dict(
        machine_id_sha256=hashlib.sha256(machine.encode()).hexdigest(),
        architecture=platform.machine(),
        ort_version=ort.__version__,
    )


def direct_qnn_paths(bundle, contract):
    bundle = Path(bundle).expanduser().resolve()
    receipt = json.loads(bundle.read_text())
    if receipt.get("schema_version") != 1 or receipt.get("contract_sha256") != contract:
        raise ValueError("Direct QNN bundle belongs to another policy or schema")
    paths = {}
    for name in ("libk1_policy_qnn.so", "libactor.so", "libencoder.so", "libQnnGpu.so"):
        entry = receipt["files"][name]
        path = (bundle.parent / entry["path"]).resolve()
        if path.name != name or file_sha(path) != entry["sha256"]:
            raise ValueError(f"{name} differs from the direct QNN bundle")
        paths[name] = path
    return paths


def guarded_trial_qualified(timing, iterations):
    return (
        isinstance(iterations, int)
        and iterations >= MIN_GUARDED_TRIAL_CALLS
        and timing.get("fault") == ""
        and timing.get("attempted") == iterations
        and 0 < timing.get("accepted", 0) <= iterations
        and timing.get("held") == iterations - timing["accepted"]
        and 0 <= timing.get("p95_ms", float("inf")) <= CONTROL_PERIOD_S * 1000
        and timing["p95_ms"] <= timing.get("max_ms", float("inf")) < float("inf")
        and 0 <= timing.get("max_target_age_ms", float("inf")) <= GPU_POLICY_TIMEOUT_S * 1000
    )


class PolicyRuntime:
    def __init__(
        self,
        manifest,
        *,
        provider="CPUExecutionProvider",
        provider_options=None,
        threads=1,
        plugin=None,
        native_library=None,
        qnn_enumerate_cpu=False,
        direct_qnn_bundle=None,
    ):
        self.config, self.contract_sha = load_manifest(manifest)
        self.directory = Path(manifest).expanduser().resolve().parent
        self.native = None
        self.allow_isolated_spikes = False
        self.provider, self.threads = provider, threads
        if direct_qnn_bundle:
            from .native_runtime import NativeGraphs

            if provider != "QNNExecutionProvider" or any(
                (plugin, native_library, provider_options, qnn_enumerate_cpu)
            ):
                raise ValueError("Direct QNN GPU takes only the explicit bundle")
            paths = direct_qnn_paths(direct_qnn_bundle, self.contract_sha)
            backend = str(paths["libQnnGpu.so"])
            self.native = NativeGraphs(
                str(paths["libk1_policy_qnn.so"]),
                self.directory,
                None,
                backend,
                threads,
                graph_paths=(paths["libactor.so"], paths["libencoder.so"]),
            )
            self.backend = f"QNNExecutionProvider:direct-{self.native.version}:{backend}"
            return
        if qnn_enumerate_cpu and provider == "QNNExecutionProvider":
            os.environ["ORT_QNN_ENABLE_CPU_BACKEND"] = "1"
        if native_library:
            from .native_runtime import NativeGraphs

            for name in ("actor.onnx", "encoder.onnx"):
                if file_sha(self.directory / name) != self.config["files"][name]:
                    raise ValueError(f"{name} differs from its manifest")
            if provider == "QNNExecutionProvider" and not plugin:
                raise ValueError("Native QNN execution requires an explicit plugin")
            if provider not in {"CPUExecutionProvider", "QNNExecutionProvider"}:
                raise ValueError("Unsupported native execution provider")
            self.native = NativeGraphs(
                native_library, self.directory, plugin, (provider_options or {}).get("backend_path"), threads
            )
            self.backend = (
                provider
                + ":native-"
                + self.native.version
                + ":"
                + str((provider_options or {}).get("backend_path", "CPU"))
            )
            return
        self.plugin_devices = None
        if plugin and provider == "QNNExecutionProvider":
            location = str(Path(plugin).resolve())
            if location not in _registered_plugins:
                ort.register_execution_provider_library("QNNExecutionProvider", location)
                _registered_plugins.add(location)
            self.plugin_devices = [device for device in ort.get_ep_devices() if device.ep_name == provider]
            if not self.plugin_devices:
                raise RuntimeError("QNN plugin registered but exposed no execution devices")
        if self.plugin_devices is None and provider not in ort.get_available_providers():
            raise RuntimeError(
                f"{provider} is unavailable; installed providers: {ort.get_available_providers()}"
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if provider == "CPUExecutionProvider":
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if provider != "CPUExecutionProvider":
            opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [(provider, provider_options or {})]
        if self.plugin_devices is not None:
            opts.add_provider_for_devices(self.plugin_devices, provider_options or {})
            providers = None
        self.actor, self.encoder = [self._load(name, opts, providers) for name in ("actor", "encoder")]
        self.backend = provider + (
            ":" + str((provider_options or {}).get("backend_path")) if provider_options else ""
        )

    def _load(self, name, opts, providers):
        path = self.directory / (name + ".onnx")
        digest = file_sha(path)
        if digest != self.config["files"][path.name]:
            raise ValueError(f"{path.name} differs from its manifest")
        session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        session.disable_fallback()
        if session.get_providers()[0] != self.provider:
            raise RuntimeError("ORT silently fell back from the requested execution provider")
        return session

    def infer(self, state, previous, history, reference_state, reference_privileged):
        """Return joint targets, training-scaled action feedback, and graph time.

        ``previous`` and history action fields use the executed action in [-5,5],
        matching K1UfoEnv.step, rather than the network output in [-1,1].
        """
        ref_state, ref_priv = (
            np.asarray(reference_state, np.float32),
            np.asarray(reference_privileged, np.float32),
        )
        if (
            ref_state.shape != (8, 50)
            or ref_priv.shape != (8, 343)
            or not np.isfinite(ref_state).all()
            or not np.isfinite(ref_priv).all()
        ):
            raise ValueError("Invalid eight-frame reference")
        start = time.perf_counter()
        state, previous, history = (
            validate_vector(state, 50),
            validate_vector(previous, 22),
            validate_vector(history, 288),
        )
        if self.native is not None:
            output = self.native.infer(state, previous, history, ref_state, ref_priv)
        else:
            reference_key = (ref_state.tobytes(), ref_priv.tobytes())
            if reference_key != getattr(self, "_reference_key", None):
                latent = self.encoder.run(None, {"state": ref_state, "privileged": ref_priv})[0]
                self._reference_key, self._reference_latent = reference_key, latent
            latent = self._reference_latent
            output = self.actor.run(
                None,
                {
                    "state": state[None],
                    "last_action": previous[None],
                    "history": history[None],
                    "latent": latent,
                },
            )[0]
        raw_action = validate_vector(output.reshape(-1), 22)
        action = np.clip(raw_action * self.config["normalize_to"], -5, 5)
        if not hasattr(self, "_neutral"):
            self._neutral = np.array(self.config["neutral"])
            self._limits = np.array(self.config["joint_limits"])
        neutral, limits = self._neutral, self._limits
        # UFO acts in [-1,1], maps to [-5,5], then applies scale .25.
        target = neutral + action * self.config["action_scale"]
        return (
            np.clip(target, limits[:, 0], limits[:, 1]).astype(np.float32),
            action,
            time.perf_counter() - start,
        )


def select_runtime(manifest, report):
    receipt = json.loads(Path(report).read_text())
    _, digest = load_manifest(manifest)
    if receipt.get("contract_sha256") != digest:
        raise ValueError("Backend selection was benchmarked against another policy")
    if receipt.get("device") != device_identity():
        raise ValueError("Backend report belongs to another machine or ONNX Runtime version")
    selected = receipt.get("selected")
    if not selected:
        raise RuntimeError("No backend qualified for the 20 ms deadline")
    direct = selected.get("direct_qnn_bundle")
    allow_spikes = selected.get("allow_isolated_spikes", False)
    if type(allow_spikes) is not bool or (allow_spikes and not direct):
        raise ValueError("The isolated-spike profile requires a direct GPU bundle")
    if not (
        0 <= selected["p99_ms"] <= selected["max_ms"] < float("inf") and selected["parity_passed"] is True
    ):
        raise RuntimeError("Selected backend is not deadline/output qualified")
    if not allow_spikes and selected["max_ms"] >= CONTROL_PERIOD_S * 1000:
        raise RuntimeError("Selected backend is not deadline/output qualified")
    if direct:
        if file_sha(direct) != selected.get("direct_qnn_sha256"):
            raise ValueError("Direct QNN bundle changed since the backend benchmark")
        for reference in ("moving_reference_50hz", "fixed_reference_50hz"):
            timing = selected.get(reference, {})
            if allow_spikes:
                if not guarded_trial_qualified(timing, receipt.get("iterations")):
                    raise RuntimeError("Direct QNN GPU did not qualify in the isolated-spike trial")
            elif not 0 <= timing.get("max_ms", float("inf")) < 20 or timing.get("skipped_ticks") != 0:
                raise RuntimeError("Direct QNN GPU did not qualify at 50 Hz")
    if selected.get("affinity"):
        os.sched_setaffinity(0, selected["affinity"])
    plugin = selected.get("plugin")
    if plugin and file_sha(plugin) != selected.get("plugin_sha256"):
        raise ValueError("QNN plugin changed since the backend benchmark")
    native = selected.get("native_library")
    if native and (
        file_sha(native) != selected.get("native_sha256")
        or file_sha(selected["native_ort_library"]) != selected.get("native_ort_sha256")
    ):
        raise ValueError("Native runtime changed since the backend benchmark")
    runtime = PolicyRuntime(
        manifest,
        provider=selected["provider"],
        provider_options=selected["options"],
        threads=selected["threads"],
        plugin=plugin,
        native_library=native,
        qnn_enumerate_cpu=selected.get("qnn_enumerate_cpu", False),
        direct_qnn_bundle=direct,
    )
    runtime.allow_isolated_spikes = allow_spikes
    return runtime
