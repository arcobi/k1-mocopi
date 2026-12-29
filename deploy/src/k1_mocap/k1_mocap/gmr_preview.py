"""Direct mocopi -> GMR -> MuJoCo poses, without ROS or a learned controller."""

import argparse
import base64
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import threading
import time

import mujoco
import numpy as np

from .features import load_manifest
from .mocopi import decode, sample_time
from .retarget import Retargeter


STALE_S = 0.150


class DirectPreview:
    def __init__(self, root, height):
        self.config, self.contract = load_manifest(root / "models/ufo/manifest.json")
        self.ik_config_sha = hashlib.sha256((root / "config/mocopi_to_k1.json").read_bytes()).hexdigest()
        self.retarget = Retargeter(root, self.config, human_height=height)
        self.model = self.retarget.gmr.model
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = self.config["neutral_qpos"]
        mujoco.mj_forward(self.model, self.data)
        self.pending = None
        self.last_number = self.last_arrival = self.last_sample = None
        self.offset = None
        self.source_clock = "none"
        self.last_error = ""
        self.last_velocity = np.zeros(28)
        self.filter_reset = False
        self.status = "WAITING FOR UDP"
        self.counts = dict(
            packets_received=0,
            motion_frames_received=0,
            frames_retargeted=0,
            malformed_packets=0,
            duplicate_or_out_of_order_frames=0,
            retarget_failures=0,
            arrival_gaps_over_150ms=0,
            stale_transitions=0,
            fresh_recoveries=0,
            source_restarts=0,
            calibration_count=0,
        )
        self.was_stale = True
        self.durations = []
        self.max_change = 0.0
        self.max_gap = 0.0

    def ingest(self, packet, received):
        self.counts["packets_received"] += 1
        try:
            result = decode(packet)
            if result is None:
                return
            number, human = result
            clock, sample = sample_time(packet, received)
            gap = None if self.last_arrival is None else received - self.last_arrival
            step = None if self.last_number is None else (number - self.last_number) % 2**32
            restart = step is not None and step >= 2**31 and gap > STALE_S
            if step is not None and not restart and not 0 < step < 2**31:
                self.counts["duplicate_or_out_of_order_frames"] += 1
                return
            if restart:
                self.recenter()
                self.counts["source_restarts"] += 1
            if gap is not None:
                self.max_gap = max(self.max_gap, gap)
                self.counts["arrival_gaps_over_150ms"] += int(gap > STALE_S)
            if clock != self.source_clock or restart:
                self.offset, self.last_sample = None, None
                self.retarget.reset_filter()
            self.offset = (
                min(received - sample, self.offset) if self.offset is not None else received - sample
            )
            self.source_clock = clock
            self.last_number, self.last_arrival = number, received
            self.counts["motion_frames_received"] += 1
            self.pending = human, sample
        except (ValueError, KeyError, TypeError, struct.error) as exc:
            self.counts["malformed_packets"] += 1
            self.last_error = f"Packet rejected: {exc}"

    def apply(self):
        if self.pending is None:
            return
        human, sample = self.pending
        self.pending = None
        self.filter_reset = self.last_sample is not None and not 0.005 <= sample - self.last_sample <= 0.150
        if self.filter_reset:
            # A sampling discontinuity resets smoothing, keeping the world origin.
            self.retarget.reset_filter()
        started = time.monotonic()
        try:
            pose, velocity = self.retarget.step(human, sample)
            if pose.shape != (29,) or not np.isfinite(pose).all():
                raise ValueError("Expected 29 finite K1 qpos values")
            self.data.qpos[:] = pose
            self.data.qvel[:] = 0
            mujoco.mj_forward(self.model, self.data)
            self.last_sample = sample
            self.last_velocity = velocity
            self.counts["frames_retargeted"] += 1
            self.max_change = max(self.max_change, float(np.max(np.abs(pose[7:] - self.config["neutral"]))))
            self.last_error = ""
        except Exception as exc:
            self.counts["retarget_failures"] += 1
            self.retarget.reset_filter()
            self.last_error = f"GMR rejected: {type(exc).__name__}: {exc}"
        self.durations.append((time.monotonic() - started) * 1000)

    def recenter(self):
        self.retarget.calibrate()
        self.last_sample = None
        self.counts["calibration_count"] += 1

    def freshness(self, now):
        age = None if self.last_arrival is None else max(0.0, now - self.last_arrival)
        stale = age is None or age > STALE_S
        if stale != self.was_stale:
            self.counts["stale_transitions" if stale else "fresh_recoveries"] += 1
        self.was_stale = stale
        delay = (
            None
            if self.last_arrival is None or self.offset is None or self.last_sample is None
            else max(0.0, self.last_arrival - self.last_sample - self.offset)
        )
        self.status = (
            "WAITING FOR UDP"
            if age is None
            else "STALE - HOLDING LAST POSE"
            if stale
            else "DELAYED INPUT"
            if delay is not None and delay > STALE_S
            else "LIVE GMR"
        )
        return age, delay

    def receipt(self):
        return dict(
            pipeline="direct_gmr",
            hardware_output=False,
            ros_nodes_created=0,
            contract_sha256=self.contract,
            gmr_config_sha256=self.ik_config_sha,
            source_clock=self.source_clock,
            **self.counts,
            status=self.status,
            last_error=self.last_error,
            last_qpos=self.data.qpos.tolist(),
            max_joint_change_from_neutral_rad=self.max_change,
            max_arrival_gap_ms=self.max_gap * 1000,
            gmr_ms=None
            if not self.durations
            else dict(
                p50=float(np.percentile(self.durations, 50)),
                p99=float(np.percentile(self.durations, 99)),
                maximum=max(self.durations),
            ),
            freshness_definition="Arrival age since last accepted frame; added delay is relative to the minimum observed source-to-arrival offset, not absolute latency.",
        )


def recording(path, clock):
    first_source = first_arrival = None
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            arrival = row["elapsed_ns"] / 1e9
            raw = base64.b64decode(row["payload_base64"], validate=True)
            if clock == "source" and row.get("kind") == "frame":
                fields = row.get("source_time_fields_hex", {})
                value = fields.get("uttm")
                if value is None:
                    raise ValueError("Source-timed playback requires recorded uttm fields")
                source = struct.unpack("<d", bytes.fromhex(value))[0]
                if first_source is None:
                    first_source, first_arrival = source, arrival
                arrival = first_arrival + source - first_source
            elif clock == "source":
                continue
            yield arrival, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=12351)
    parser.add_argument("--height", type=float, default=1.8)
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--timing", choices=["arrival", "source"], default="arrival")
    parser.add_argument("--no-realtime", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--pose-log", type=Path, help="Write every successfully applied K1 pose as JSONL")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not math.isfinite(args.height) or args.height <= 0:
        parser.error("Use a valid port and a positive finite human height")
    if not math.isfinite(args.duration) or args.duration < 0:
        parser.error("Duration must be finite and nonnegative")
    if args.no_realtime and not args.recording:
        parser.error("--no-realtime requires --recording")
    root = Path(os.environ.get("K1_MOCAP_ROOT", Path(__file__).resolve().parents[3]))
    sock = None
    if not args.recording:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind((args.address, args.port))
        except OSError:
            sock.close()
            parser.exit(1, f"Cannot bind UDP {args.port}; stop the other mocopi receiver first.\n")
        sock.setblocking(False)
        print(
            f"Listening for mocopi UDP on {args.address}:{args.port}; direct GMR, no ROS/hardware output",
            flush=True,
        )
    engine = DirectPreview(root, args.height)
    stopped, recenter = threading.Event(), threading.Event()
    signal.signal(signal.SIGINT, lambda *unused: stopped.set())
    view = None
    if not args.headless:
        from mujoco import viewer as mjviewer

        view = mjviewer.launch_passive(
            engine.model,
            engine.data,
            key_callback=lambda key: recenter.set() if key in (ord("C"), ord("c")) else None,
        )
        view.cam.distance, view.cam.azimuth, view.cam.elevation = 2.5, 130, -15
        view.cam.lookat[:] = [0, 0, 0.5]
    data_lock = view.lock() if view is not None else nullcontext()
    pose_log = None
    if args.pose_log:
        args.pose_log.parent.mkdir(parents=True, exist_ok=True)
        pose_log = args.pose_log.open("w")
    last_logged = 0
    print("Ready for raw UDP" if sock is not None else "Ready for recording playback", flush=True)
    started = time.monotonic()
    rows = iter(recording(args.recording, args.timing)) if args.recording else None
    next_row = next(rows, None) if rows is not None else None
    last_print = last_render = -float("inf")
    now = 0.0
    try:
        while not stopped.is_set() and (view is None or view.is_running()):
            elapsed = time.monotonic() - started
            if args.duration and elapsed >= args.duration:
                break
            if recenter.is_set():
                recenter.clear()
                engine.recenter()
                print("Origin and heading will reset on the next frame", flush=True)
            if rows is not None:
                if next_row is None:
                    break
                planned, raw = next_row
                if not args.no_realtime and elapsed < planned:
                    now = elapsed
                else:
                    now = planned
                    engine.ingest(raw, now)
                    with data_lock:
                        engine.apply()
                    next_row = next(rows, None)
            else:
                now = elapsed
                for _ in range(256):
                    try:
                        raw, _ = sock.recvfrom(65536)
                    except BlockingIOError:
                        break
                    now = time.monotonic() - started
                    engine.ingest(raw, now)
                with data_lock:
                    engine.apply()
                now = time.monotonic() - started
            age, delay = engine.freshness(now)
            if pose_log is not None and engine.counts["frames_retargeted"] != last_logged:
                row = dict(
                    source_frame_number=engine.last_number,
                    sample_time_s=engine.last_sample,
                    received_elapsed_s=engine.last_arrival,
                    applied_elapsed_s=now,
                    qpos=engine.data.qpos.tolist(),
                    gmr_velocity=engine.last_velocity.tolist(),
                    arrival_age_ms=None if age is None else age * 1000,
                    added_delay_estimate_ms=None if delay is None else delay * 1000,
                    filter_reset=engine.filter_reset,
                    calibration_rotation_wxyz=engine.retarget.rotation.tolist(),
                    calibration_origin=engine.retarget.origin.tolist(),
                )
                pose_log.write(json.dumps(row, allow_nan=False) + "\n")
                last_logged = engine.counts["frames_retargeted"]
            if view is not None and elapsed - last_render >= 1 / 30:
                with view.lock():
                    view.cam.lookat[:] = engine.data.qpos[:3]
                input_label = (
                    f"Recording: {args.recording.parent.name} ({args.timing})"
                    if args.recording
                    else f"UDP input :{args.port}"
                )
                view.set_texts(
                    (
                        None,
                        None,
                        "DIRECT GMR\nInput\nStatus\nMotion frames\nArrival age\nAdded delay (estimate)\nControls",
                        f"KINEMATIC PREVIEW\n{input_label}\n{engine.status}\n{engine.counts['motion_frames_received']}\n"
                        f"{'waiting' if age is None else f'{age * 1000:.0f} ms'}\n"
                        f"{'unknown' if delay is None else f'{delay * 1000:.0f} ms'}\nC: recenter origin/heading",
                    )
                )
                view.sync()
                last_render = elapsed
            if elapsed - last_print >= 2:
                print(
                    f"{engine.status}: frames={engine.counts['frames_retargeted']} "
                    f"arrival_age_ms={None if age is None else round(age * 1000)} "
                    f"added_delay_ms={None if delay is None else round(delay * 1000)} {engine.last_error}",
                    flush=True,
                )
                last_print = elapsed
            if not args.no_realtime:
                time.sleep(0.002)
    finally:
        if view is not None:
            view.close()
        if sock is not None:
            sock.close()
        if pose_log is not None:
            pose_log.close()
        receipt = engine.receipt()
        receipt.update(
            input=str(args.recording) if args.recording else f"udp://{args.address}:{args.port}",
            recording_timing=args.timing if args.recording else None,
            elapsed_s=now,
        )
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(receipt, indent=2) + "\n")
        if args.image:
            from PIL import Image

            engine.model.vis.global_.offwidth, engine.model.vis.global_.offheight = 960, 720
            camera = mujoco.MjvCamera()
            camera.distance, camera.azimuth, camera.elevation = 2.5, 130, -15
            camera.lookat[:] = engine.data.qpos[:3]
            with mujoco.Renderer(engine.model, 720, 960) as renderer:
                renderer.update_scene(engine.data, camera=camera)
                args.image.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(renderer.render()).save(args.image)
        print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
