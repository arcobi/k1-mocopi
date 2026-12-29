#!/usr/bin/env python3
"""Measure policy execution; retain failures and qualified backends."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/k1_mocap"))
from k1_mocap.runtime import PolicyRuntime, device_identity, file_sha, guarded_trial_qualified
from k1_mocap.core import CONTROL_PERIOD_S, Supervisor
from k1_mocap.features import ReferenceFeatures


def latency_summary(latencies):
    if not latencies:
        return {}
    return dict(
        p50_ms=float(np.percentile(latencies, 50)),
        p95_ms=float(np.percentile(latencies, 95)),
        p99_ms=float(np.percentile(latencies, 99)),
        max_ms=float(max(latencies)),
        mean_ms=float(np.mean(latencies)),
        over_20_ms=int(np.sum(np.asarray(latencies) >= 20)),
        over_40_ms=int(np.sum(np.asarray(latencies) >= 40)),
    )


def timing(runtime, samples, iterations, period=None):
    latencies = []
    skipped_ticks = 0
    tick = time.perf_counter()
    for i in range(iterations):
        started = time.perf_counter()
        if period:
            time.sleep(max(0, tick - started))
            late_ticks = max(0, int((time.perf_counter() - tick) // period))
            skipped_ticks += late_ticks
            tick += late_ticks * period
            started = tick
        runtime.infer(*samples[i % len(samples)][0])
        latencies.append((time.perf_counter() - started) * 1000)
        if period:
            tick += period
    result = latency_summary(latencies)
    if period:
        result["skipped_ticks"] = skipped_ticks
    return result


def guarded_timing(runtime, samples, iterations):
    """Run the one-in-flight worker and control timing guard without ROS or hardware."""
    supervisor = Supervisor(allow_isolated_spikes=True)
    supervisor.phase, supervisor.observed_mode = "neutral", 3
    latencies = []
    accepted = 0
    max_age = 0.0
    pending = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(runtime.infer, *samples[0][0]).result()
        start = started = next_submit = next_poll = supervisor.last_policy = time.monotonic()
        while len(latencies) < iterations:
            now = time.monotonic()
            supervisor.state_received(now)
            supervisor.check(now)
            max_age = max(max_age, now - supervisor.last_policy)
            if supervisor.fault:
                break
            if pending is not None and pending.done():
                pending.result()
                duration = now - started
                latencies.append(duration * 1000)
                if supervisor.policy_result(now, duration_s=duration, target_error=0.0):
                    accepted += 1
                pending = None
            if supervisor.fault or len(latencies) == iterations:
                break
            if pending is None and now >= next_submit:
                started = now
                pending = worker.submit(runtime.infer, *samples[len(latencies) % len(samples)][0])
                next_submit = now + CONTROL_PERIOD_S
            next_poll += 0.002
            if next_poll <= now:
                next_poll = now + 0.002
            time.sleep(max(0.0, next_poll - time.monotonic()))
        elapsed = time.monotonic() - start
    return dict(
        **latency_summary(latencies),
        attempted=len(latencies),
        accepted=accepted,
        held=0,
        fault=supervisor.fault,
        max_target_age_ms=max_age * 1000,
        accepted_hz=accepted / elapsed,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="models/ufo/manifest.json")
    p.add_argument("--output", default="artifacts/benchmark.json")
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--qnn-lib-dir", default="/opt/qcom/qirp-sdk/lib/aarch64-oe-linux-gcc11.2")
    p.add_argument("--qnn-plugin")
    p.add_argument("--native-library")
    p.add_argument(
        "--direct-qnn-bundle",
        type=Path,
        help="Benchmark the direct GPU path using a moving-reference fixture",
    )
    p.add_argument("--fixture", type=Path, help="Direct QNN input fixture (.npz)")
    p.add_argument(
        "--allow-isolated-spikes",
        action="store_true",
        help="Qualify the direct GPU with the bounded active-worker timing profile",
    )
    p.add_argument(
        "--qnn-enumerate-cpu",
        action="store_true",
        help="Advertise a QNN registration device on old adsprpc kernels; computation still uses the explicit backend",
    )
    p.add_argument(
        "--compare-to", help="Retain previously measured Python CPU candidates from this same device/contract"
    )
    args = p.parse_args()
    if args.iterations < 100:
        p.error("At least 100 measured iterations are required")
    if bool(args.fixture) != bool(args.direct_qnn_bundle):
        p.error("--direct-qnn-bundle and --fixture must be used together")
    if args.direct_qnn_bundle and any((args.qnn_plugin, args.qnn_enumerate_cpu, args.compare_to)):
        p.error("Direct QNN benchmarks use a separate bundle from ORT plugin comparisons")
    if args.allow_isolated_spikes and not args.direct_qnn_bundle:
        p.error("--allow-isolated-spikes requires --direct-qnn-bundle")
    original_affinity = sorted(os.sched_getaffinity(0))
    frequencies = {}
    for cpu in original_affinity:
        try:
            frequencies[cpu] = int(
                Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq").read_text()
            )
        except OSError:
            frequencies[cpu] = 0
    fastest = sorted(original_affinity, key=lambda cpu: frequencies[cpu], reverse=True)[:4]
    baseline = PolicyRuntime(args.manifest)
    state, privileged = ReferenceFeatures(baseline.config).neutral()
    rng = np.random.default_rng(71)
    samples = []
    for _ in range(32):
        measured = state.copy()
        measured[:22] += rng.normal(0, 0.02, 22)
        inputs = (
            measured,
            rng.normal(0, 0.02, 22).astype(np.float32),
            rng.normal(0, 0.02, 288).astype(np.float32),
            np.tile(state, (8, 1)),
            np.tile(privileged, (8, 1)),
        )
        samples.append((inputs, baseline.infer(*inputs)[:2]))
    fixed_samples = samples
    if args.fixture:
        samples = []
        with np.load(args.fixture, allow_pickle=False) as fixture:
            actor_inputs = [fixture[name] for name in ("state", "previous", "history")]
            actor_inputs = [
                value[:, 0] if value.ndim == 3 and value.shape[1] == 1 else value for value in actor_inputs
            ]
            references = [fixture[name] for name in ("ref_state", "ref_privileged")]
        for item in zip(*actor_inputs, *references, strict=True):
            samples.append((item, baseline.infer(*item)[:2]))
        if len(samples) < 2 or not any(
            any(not np.array_equal(a, b) for a, b in zip(before[0][3:], after[0][3:]))
            for before, after in zip(samples, samples[1:])
        ):
            p.error("The direct GPU fixture must exercise changing references")
    contract = baseline.contract_sha
    del baseline
    gc.collect()
    candidates = [
        dict(provider="CPUExecutionProvider", options={}, threads=n, affinity=fastest) for n in (1, 2, 4)
    ]
    results = []
    if args.compare_to:
        previous_report = json.loads(Path(args.compare_to).read_text())
        if previous_report["device"] != device_identity() or previous_report["contract_sha256"] != contract:
            raise ValueError("Comparison CPU report belongs to another device/contract")
        results = [
            r
            for r in previous_report["candidates"]
            if r["provider"] == "CPUExecutionProvider" and not r.get("native_library")
        ]
        candidates = []
    if args.native_library and not args.compare_to:
        candidates.extend(
            [
                dict(
                    provider="CPUExecutionProvider",
                    options={},
                    threads=n,
                    affinity=fastest,
                    native_library=args.native_library,
                )
                for n in (1, 2, 4)
            ]
        )
    if args.direct_qnn_bundle:
        candidates = [
            dict(
                provider="QNNExecutionProvider",
                threads=1,
                affinity=fastest,
                options={},
                direct_qnn_bundle=str(args.direct_qnn_bundle.resolve()),
            )
        ]
        if args.native_library:
            candidates.append(
                dict(
                    provider="CPUExecutionProvider",
                    threads=4,
                    affinity=fastest,
                    options={},
                    native_library=args.native_library,
                )
            )
    else:
        for backend in ("libQnnGpu.so", "libQnnHtp.so"):
            candidates.append(
                dict(
                    provider="QNNExecutionProvider",
                    threads=1,
                    affinity=fastest,
                    plugin=args.qnn_plugin,
                    native_library=args.native_library,
                    qnn_enumerate_cpu=args.qnn_enumerate_cpu,
                    options={
                        "backend_path": str(Path(args.qnn_lib_dir) / backend),
                        **({"htp_performance_mode": "burst"} if "Htp" in backend else {}),
                    },
                )
            )
    parity_samples = samples + fixed_samples if args.fixture else samples
    try:
        for candidate in candidates:
            result = dict(candidate)
            runtime = None
            try:
                os.sched_setaffinity(0, candidate["affinity"])
                started = time.perf_counter()
                runtime = PolicyRuntime(
                    args.manifest,
                    **{k: candidate[k] for k in ("provider", "threads")},
                    provider_options=candidate["options"],
                    plugin=candidate.get("plugin"),
                    native_library=candidate.get("native_library"),
                    direct_qnn_bundle=candidate.get("direct_qnn_bundle"),
                    qnn_enumerate_cpu=candidate.get("qnn_enumerate_cpu", False),
                )
                if candidate.get("direct_qnn_bundle"):
                    result["direct_qnn_sha256"] = file_sha(candidate["direct_qnn_bundle"])
                if candidate.get("plugin"):
                    result["plugin_sha256"] = file_sha(candidate["plugin"])
                if candidate.get("native_library"):
                    result["native_sha256"] = file_sha(candidate["native_library"])
                    result["native_ort_library"] = str(
                        Path(candidate["native_library"]).resolve().parents[2]
                        / "vendor/onnxruntime-linux-aarch64-1.30.0/lib/libonnxruntime.so"
                    )
                    result["native_ort_sha256"] = file_sha(result["native_ort_library"])
                result["startup_ms"] = (time.perf_counter() - started) * 1000
                maximum_error = 0.0
                for inputs, expected in parity_samples:
                    actual = runtime.infer(*inputs)
                    maximum_error = max(
                        maximum_error, *(float(np.max(np.abs(a - b))) for a, b in zip(actual[:2], expected))
                    )
                result["max_abs_error"] = maximum_error
                result["parity_passed"] = maximum_error <= 1e-4
                for _ in range(30):
                    runtime.infer(*samples[0][0])
                result.update(timing(runtime, samples, args.iterations))
                result["qualified"] = result["parity_passed"] and result["max_ms"] < 20
                if args.allow_isolated_spikes and candidate.get("direct_qnn_bundle"):
                    result["allow_isolated_spikes"] = True
                    moving = result["moving_reference_50hz"] = guarded_timing(
                        runtime, samples, args.iterations
                    )
                    fixed = result["fixed_reference_50hz"] = guarded_timing(
                        runtime, fixed_samples, args.iterations
                    )
                    result["qualified"] = result["parity_passed"] and all(
                        guarded_trial_qualified(t, args.iterations) for t in (moving, fixed)
                    )
                elif args.fixture:
                    result["moving_reference_50hz"] = timing(runtime, samples, args.iterations, period=0.02)
                    result["fixed_reference_50hz"] = timing(
                        runtime, fixed_samples, args.iterations, period=0.02
                    )
                    result["qualified"] &= all(
                        t["max_ms"] < 20 and t["skipped_ticks"] == 0
                        for t in (result["moving_reference_50hz"], result["fixed_reference_50hz"])
                    )
            except Exception as exc:
                result.update(qualified=False, error=f"{type(exc).__name__}: {exc}")
            finally:
                del runtime
                gc.collect()
            results.append(result)
            print(json.dumps(result), flush=True)
    finally:
        os.sched_setaffinity(0, original_affinity)
    qualified = [r for r in results if r["qualified"]]
    report = dict(
        contract_sha256=contract,
        device=device_identity(),
        iterations=args.iterations,
        measured="FP32 policy on a fixed eight-frame reference: actor + action mapping every call; native runtime reuses byte-identical encoder inputs; ROS scheduling measured separately",
        available_providers=ort.get_available_providers(),
        cpu_max_frequency_khz=frequencies,
        candidates=results,
        selected=min(qualified, key=lambda r: r["p99_ms"]) if qualified else None,
        hardware_commands=False,
    )
    if args.fixture:
        report.update(
            fixture_sha256=file_sha(args.fixture),
            measured="FP32 policy on moving and fixed eight-frame references; paced results include scheduler wakeup, skip expired ticks and record them separately; no ROS",
        )
    if args.allow_isolated_spikes:
        report["measured"] = (
            "The direct GPU runs one in-flight worker, a 50 Hz submission ceiling, "
            "2 ms polling and the active timing guard on fixed and moving references. No ROS."
        )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report: {destination}; selected: {report['selected']}")
    return 0 if qualified else 2


if __name__ == "__main__":
    raise SystemExit(main())
