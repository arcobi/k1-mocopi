# k1-mocopi

Whole-body human-motion tracking stack for the 22-DoF **Booster K1** humanoid: Forward-Backward (FB) policy training adapted from [Roboparty/UFO](https://github.com/Roboparty/UFO), FP32 ONNX export with parity verification, and real-time Sony mocopi teleoperation with native C++ Qualcomm QNN inference on the onboard Adreno 740 GPU.

## Live Hardware Demo

![Booster K1 live Sony mocopi teleoperation demo](docs/figures/k1_teleop_demo.gif)

*Live Sony mocopi teleoperation on the physical Booster K1: upper-body low-latency tracking and full-body tracking.*

**Collaboration:** Built with a teammate on the same physical Booster K1. We each independently trained tracking policies and wrote control code, and ran live hardware tests together (one operator in the mocopi suit while the other monitored the laptop stack and robot safety).

**Release history:** Clean public release exported from our private research monorepo to exclude non-redistributable mocap datasets, checkpoints, and internal experiment logs.

```text
Training (GPU / MuJoCo)
  Public mocap (KIT / Bandai / LAFAN1) -> GMR retarget -> UFO-FB (vendor/ufo + src/k1_motion) -> FP32 ONNX

Deployment (Laptop + Booster K1 SoC)
  mocopi UDP -> GMR + 40 ms filter + 400 ms causal buffer -> ROS 2 ReferenceWindow
                                                                   |
  Booster /joint_ctrl & mode RPC <- 50 Hz watchdog <- C++ QNN 2.28 (Adreno 740) <- 500 Hz /low_state
```

## Pretrained Policy

The step-33.1M FP32 ONNX export (`actor.onnx`, `encoder.onnx`, `manifest.json`) is hosted on Hugging Face under CC BY-NC 4.0:

- **Weights:** [huggingface.co/arcobi/k1-ufo-policy](https://huggingface.co/arcobi/k1-ufo-policy)
- **Control contract:** 50 Hz (`dt = 0.02 s`), 22-DoF residual joint position offsets (`action_scale = 0.25`) around neutral, 8-frame (`0.16 s`) reference window, 4-frame proprioceptive history.
- **Numerical parity (32 samples vs PyTorch FP32, tol `1e-4`):** max abs action error `2.36e-5` on x86 ONNX CPU and `1.71e-5` on K1 Adreno 740 native C++ QNN FP32.

Download and verify hashes locally:

```bash
python3 deploy/scripts/fetch_model.py
```

## Repository Layout

| Path | Contents |
| --- | --- |
| `src/k1_motion/` | Motion adapters, GMR retargeting & admission, Booster K1 actuator/fidelity models, UFO-FB K1 training & evaluation (`ufo_*.py`), MuJoCo/CPU/Warp backends |
| `vendor/ufo/` | Unmodified pinned upstream [Roboparty/UFO](https://github.com/Roboparty/UFO) (`0b89378`, CC BY-NC 4.0) with `LICENSE` and `provenance.json` |
| `scripts/` | Corpus acquisition & validation, GMR LAFAN1 reference builder, UFO training/evaluation (`train_ufo.py`, `evaluate_ufo.py`), checkpoint stripping (`export_ufo_inference.py`), pinned Booster asset fetcher (`setup_assets.py`) |
| `deploy/native/` | Native C++ onboard components: Qualcomm QNN 2.28 GPU runner (`policy_qnn.cpp`), CPU runner (`policy.cpp`), motor velocity estimator (`motor_velocity.cpp`), battery telemetry (`battery.cpp`) |
| `deploy/src/` | ROS 2 packages (`k1_mocap` and `k1_mocap_interfaces`) for mocopi UDP ingest, causal playback buffering, distributed inference, safety watchdogs, and MuJoCo preview |
| `deploy/scripts/` | Hugging Face model downloader, Fast DDS profile builder, native C++ build scripts, hardware timing benchmarks, and offline bundle staging |
| `configs/`, `deploy/config/` | K1 kinematic/controller configs, mocopi-to-K1 retarget map, and pinned policy manifest |
| `docs/figures/` | Live teleop demo GIF and onboard inference, DDS timing, live hardware walk, and UDP burst recovery plots |

## Hardware Benchmarks & Telemetry

*Benchmark setup: UFO-FB policies from this stack were tested closed-loop on the physical Booster K1 (shown in the live demo above). For repeatable latency and numerical parity profiling without motor disturbances, the onboard QNN, DDS, and shadow-loop benchmarks below were measured on the physical K1 SoC with motor outputs disconnected (`motor_output_connected = false`; the exported step-33.1M manifest retains `hardware_verified: false` from export).*

### 1. Onboard K1 SoC Policy Inference (50 Hz = 20 ms Budget)

![Onboard K1 SoC policy inference benchmark](docs/figures/k1_onboard_inference_benchmark.png)

Measured on the physical Booster K1 Qualcomm SoC for the 33.1M-step encoder + actor graphs (Python ONNX Runtime 1.23.2 on ARM CPU vs native C++ QNN 2.28 on Adreno 740 GPU):
- **CPU thread contention (`n = 500`, idle):** scaling Python ORT from 1 pinned thread (`p99 = 10.5 ms`, `0` misses) to 4 threads degrades tail latency to `49.7 ms` (`199/500` misses, `323%` CPU).
- **Concurrency & 50 Hz pacing (`n = 1,000` raw, `n = 500` paced):** under concurrent workload, native C++ QNN FP32 holds `9.9 ms` raw / `8.9 ms` paced p99 with `0/500` misses at `8.5%` CPU, versus `26.6 ms` raw / `31.5 ms` paced p99 (`46/500` misses, `68.5%` CPU) on single-threaded Python ORT.
- **Numerical parity (`<= 1e-4` vs PyTorch FP32):** QNN FP32 passes (`1.71e-5` max abs action error); QNN FP16 (`3.55e-3`) and QNN Hybrid (`2.90e-3`) fail parity and are excluded.

### 2. Real-Time 500 Hz `LowState` DDS Delivery & Shadow Stack Latency

![500 Hz LowState DDS delivery and shadow controller latency](docs/figures/k1_realtime_feedback_timing.png)

Measured across 66,680 native C++ DDS packets and 90-180 s Python + QNN shadow runs on the K1:
- **OS isolation:** disabling noisy background services reduces 500 Hz `LowState` delivery-to-callback p99 from `15.5 ms` (`49` stalls > 20 ms over `17.6 s`) to `0.70 ms` (`1` isolated spike over `89.7 s`).
- **Subsystem breakdown (untruncated log scale):** inside the 50 Hz Python shadow loop, the nested QNN GPU graph stays within budget (`6.0 ms` p50, `10.3 ms` p99, `19.7 ms` max), while remaining worker tail spikes (`14.5-18.0 ms` p99, up to `28.0 ms` max) come from Python worker scheduling/GIL contention rather than GPU execution.

### 3. Live Physical Booster K1 Hardware Deployment Telemetry

![Booster K1 live hardware walking telemetry](docs/figures/k1_hardware_walk_telemetry.png)

Recorded from a 43.6 s physical ROS 2 hardware run (`prepare -> stand -> 20.1 s walk` under `wz = +0.20 rad/s`, followed by stale-state fallback):
- **Attitude & heading:** torso roll stays rhythmic within `[-3.5, +4.2] deg` during `+119 deg` of cumulative in-place yaw rotation; stale IMU rows after `t = 38.35 s` are masked as held.
- **Joint tracking (`22-28 s` steady walk):** bilateral knee pitch RMSE `5.2-5.5 deg`, left hip pitch RMSE `3.5 deg` (`r = 0.73`), right hip yaw RMSE `1.2 deg` (`r = 0.86`).
- **Safety watchdog:** median `LowState` age is `1.03 ms` during walking; when state updates stall and cross the `100 ms` threshold (`109 ms` at `t = 38.46 s`), the controller transitions `walk -> stand`.

### 4. Mocopi UDP Outage & Burst Catch-Up (Synthetic Standing Replay)

![Mocopi UDP outage and burst recovery](docs/figures/k1_mocopi_udp_burst_recovery.png)

Offline synthetic standing replay exercising the 400 ms causal playback buffer across a `533 ms` incoming UDP packet hold followed by 2-frame catch-up bursts:
- Output reference cadence holds a `20.1 ms` median (`50.0 Hz`) around the single `481 ms` gap.
- Playback queue peaks at `8` frames on burst arrival and drains back to `0` within `220 ms` while staying in `live` phase (`193` frames retargeted, `43` skipped).

## Quickstart

### Assets & Training Environment

```bash
# Fetch pinned upstream Booster K1 MJCF/assets (BSD-3-Clause)
python3 scripts/setup_assets.py

# Install core package + test/training extras
pip install -e ".[train,test]"
pip install -r requirements-ufo.txt

# Run unit tests
pytest tests/test_ufo.py -q
```

Training and ONNX export entry points:

```bash
# Train UFO-FB policy for K1
python3 scripts/train_ufo.py --help

# Strip full training checkpoint to inference-only .pt, then export verified FP32 ONNX graphs
python3 scripts/export_ufo_inference.py --help
python3 deploy/scripts/export_ufo_onnx.py --help
```

### Deployment Runtime (Laptop Preview & Onboard K1)

*(Live mocopi retargeting requires placing upstream GMR `params.py` and `motion_retarget.py` under `deploy/vendor/gmr/`; K1 MJCF resolves automatically from `third_party/booster_assets/` after running `scripts/setup_assets.py`.)*

```bash
cd deploy

# Download verified step-33.1M ONNX policy from Hugging Face
python3 scripts/fetch_model.py

# Build ROS 2 interfaces, Python package, and native C++ extensions
bash scripts/bootstrap.sh laptop   # or: bash scripts/bootstrap.sh robot

# Run local MuJoCo preview or mocopi UDP retarget preview (UDP port 12351)
bash scripts/run.sh preview
bash scripts/run.sh gmr-preview

# Run deploy test suite
bash scripts/run.sh test -q
```

On the K1 SoC with Qualcomm QIRP/QNN 2.28 installed, compile the native Adreno GPU policy runner with `deploy/scripts/build_native.sh` and `deploy/scripts/build_direct_qnn.py`.

## Licenses & Attribution

- **Repository & Pretrained Policy:** Released under **CC BY-NC 4.0** ([LICENSE](LICENSE)), matching upstream [Roboparty/UFO](https://github.com/Roboparty/UFO) (`0b89378`, unmodified under `vendor/ufo/`).
- **Robot Models:** Booster K1 assets are fetched from [BoosterRobotics/booster_assets](https://github.com/BoosterRobotics/booster_assets) (`BSD-3-Clause`).
- **Motion Corpora:** Acquisition scripts fetch public non-commercial datasets directly from their original sources ([KIT Motion-Language](https://motion-annotation.humanoids.kit.edu/dataset/), [Bandai Namco Research](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset) CC BY-NC 4.0, [Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) CC BY-NC-ND 4.0). No raw or adapted motion-capture data is redistributed in this repository; keep adapted LAFAN1 data private per its upstream license. See `licenses/` for full upstream terms.
