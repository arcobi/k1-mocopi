import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from k1_mocap import native_runtime
from k1_mocap.runtime import PolicyRuntime, device_identity, file_sha, guarded_trial_qualified, select_runtime


@pytest.fixture
def gpu_bundle(tmp_path, monkeypatch):
    manifest = Path(__file__).resolve().parents[1] / "models/ufo/manifest.json"
    if not manifest.is_file():
        pytest.skip("step-33,146,880 manifest is not staged")
    from k1_mocap.features import load_manifest

    config, contract = load_manifest(manifest)
    files = {
        name: tmp_path / name
        for name in ("libk1_policy_qnn.so", "libactor.so", "libencoder.so", "libQnnGpu.so")
    }
    for name, path in files.items():
        path.write_text(name)
    bundle = tmp_path / "bundle.json"
    bundle.write_text(
        json.dumps(
            dict(
                schema_version=1,
                contract_sha256=contract,
                files={name: dict(path=str(path), sha256=file_sha(path)) for name, path in files.items()},
            )
        )
    )
    calls = []

    class Graphs:
        version = "test"

        def __init__(self, library, directory, plugin, backend, threads, *, graph_paths):
            calls.append((library, plugin, backend, graph_paths))

        def infer(self, *_inputs):
            return np.full(22, 0.25, dtype=np.float32)

    monkeypatch.setattr(native_runtime, "NativeGraphs", Graphs)
    return manifest, config, contract, bundle, files, calls


def test_report_loads_direct_gpu_and_keeps_policy_action_mapping(gpu_bundle, tmp_path):
    manifest, config, contract, bundle, files, calls = gpu_bundle
    report = tmp_path / "backend.json"
    selected = dict(
        provider="QNNExecutionProvider",
        options={},
        threads=1,
        direct_qnn_bundle=str(bundle),
        direct_qnn_sha256=file_sha(bundle),
        parity_passed=True,
        p99_ms=7.0,
        max_ms=10.0,
        moving_reference_50hz=dict(max_ms=11.0, skipped_ticks=0),
        fixed_reference_50hz=dict(max_ms=9.0, skipped_ticks=0),
    )
    report.write_text(json.dumps(dict(contract_sha256=contract, device=device_identity(), selected=selected)))
    runtime = select_runtime(manifest, report)
    assert calls == [
        (
            str(files["libk1_policy_qnn.so"]),
            None,
            str(files["libQnnGpu.so"]),
            (files["libactor.so"], files["libencoder.so"]),
        )
    ]
    target, action, _ = runtime.infer(*[np.zeros(shape) for shape in (50, 22, 288, (8, 50), (8, 343))])
    limits = np.array(config["joint_limits"])
    np.testing.assert_allclose(action, 0.25 * config["normalize_to"])
    np.testing.assert_allclose(
        target,
        np.clip(np.array(config["neutral"]) + action * config["action_scale"], limits[:, 0], limits[:, 1]),
        atol=1e-7,
    )
    selected["moving_reference_50hz"]["max_ms"] = 20.0
    report.write_text(json.dumps(dict(contract_sha256=contract, device=device_identity(), selected=selected)))
    with pytest.raises(RuntimeError, match="did not qualify at 50 Hz"):
        select_runtime(manifest, report)
    selected["moving_reference_50hz"].update(max_ms=11.0, skipped_ticks=1)
    report.write_text(json.dumps(dict(contract_sha256=contract, device=device_identity(), selected=selected)))
    with pytest.raises(RuntimeError, match="did not qualify at 50 Hz"):
        select_runtime(manifest, report)
    bundle.write_text(bundle.read_text() + "\n")
    with pytest.raises(ValueError, match="changed since"):
        select_runtime(manifest, report)


def test_direct_gpu_fails_closed_on_incorrect_graph_or_policy(gpu_bundle):
    manifest, _config, _contract, bundle, files, calls = gpu_bundle
    files["libactor.so"].write_text("changed")
    with pytest.raises(ValueError, match="libactor.so"):
        PolicyRuntime(manifest, provider="QNNExecutionProvider", direct_qnn_bundle=bundle)
    stale = json.loads(bundle.read_text())
    stale["contract_sha256"] = "another policy"
    bundle.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="another policy"):
        PolicyRuntime(manifest, provider="QNNExecutionProvider", direct_qnn_bundle=bundle)
    assert calls == []


def test_spike_receipt_requires_an_explicit_pass_in_both_worker_trials(gpu_bundle, tmp_path):
    manifest, _config, contract, bundle, _files, _calls = gpu_bundle
    report = tmp_path / "guarded.json"
    trial = dict(
        attempted=500, accepted=499, held=1, fault="", p95_ms=15.0, max_ms=52.0, max_target_age_ms=78.0
    )
    selected = dict(
        provider="QNNExecutionProvider",
        options={},
        threads=1,
        direct_qnn_bundle=str(bundle),
        direct_qnn_sha256=file_sha(bundle),
        parity_passed=True,
        p99_ms=22.0,
        max_ms=51.0,
        allow_isolated_spikes=True,
        moving_reference_50hz=dict(trial),
        fixed_reference_50hz=dict(trial),
    )
    receipt = dict(contract_sha256=contract, device=device_identity(), selected=selected, iterations=500)
    report.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="spike trial"):
        select_runtime(manifest, report)
    receipt["iterations"] = 1000
    for key in ("moving_reference_50hz", "fixed_reference_50hz"):
        selected[key].update(attempted=1000, accepted=999)
    report.write_text(json.dumps(receipt))
    assert select_runtime(manifest, report).allow_isolated_spikes
    selected["fixed_reference_50hz"]["fault"] = "repeated overrun"
    report.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="spike trial"):
        select_runtime(manifest, report)


def test_paced_inference_skips_expired_ticks(monkeypatch):
    from scripts import benchmark

    now = 0.0
    durations = iter((0.065, 0.004, 0.004))

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(benchmark, "time", SimpleNamespace(perf_counter=lambda: now, sleep=sleep))
    result = benchmark.timing(
        SimpleNamespace(infer=lambda: sleep(next(durations))), [((), None)], 3, period=0.02
    )
    assert result["skipped_ticks"] == 2
    assert result["over_20_ms"] == 1
    assert result["max_ms"] == pytest.approx(65.0)
    assert result["p50_ms"] == pytest.approx(9.0)


def test_gpu_receipt_uses_the_same_fresh_target_timeout_as_control():
    trial = dict(
        attempted=1000, accepted=1000, held=0, fault="", p95_ms=15.0, max_ms=125.0, max_target_age_ms=149.0
    )
    assert guarded_trial_qualified(trial, 1000)
    trial["max_target_age_ms"] = 151.0
    assert not guarded_trial_qualified(trial, 1000)
