"""Queued arrival jitter must survive; an outage uses local standing inference."""

import socket
import json
import copy
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from k1_mocap.mocopi import demo_packet, chunks


def packet(number, source=None):
    if source is not None:

        def encode(name, value):
            payload = b"".join(encode(*entry) for entry in value) if isinstance(value, list) else value
            return struct.pack("<I4s", len(payload), name) + payload

        fields = dict(chunks(source[min(number, len(source) - 1)]))[b"fram"]
        fields = [(name, value) for name, value in fields if name not in (b"fnum", b"uttm", b"time")]
        fields += [
            (b"fnum", struct.pack("<I", number)),
            (b"uttm", struct.pack("<d", 1700000000.0 + number * 0.02)),
        ]
        return encode(b"fram", fields)
    raw = demo_packet(number)
    timing = struct.pack("<I4s", 8, b"uttm") + struct.pack("<d", 1700000000.0 + number * 0.02)
    payload = raw[8:] + timing
    return struct.pack("<I4s", len(payload), b"fram") + payload


@pytest.mark.ros
@pytest.mark.parametrize("held_frames,take", [(9, None), (25, None), (25, "take02")])
def test_400ms_playout_handles_burst_then_returns_to_local_neutral(held_frames, take):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from k1_mocap.laptop import LaptopNode
    from k1_mocap.robot_node import RobotNode
    from k1_mocap.viewer import ViewerNode
    from k1_mocap_interfaces.msg import ControllerStatus, PolicyTarget, ReferenceWindow
    from k1_mocap_interfaces.srv import Control
    from k1_mocap.ros_common import stream_qos

    source = None
    if take:
        from k1_mocap.gmr_preview import recording

        path = Path(__file__).resolve().parents[1] / "artifacts/mocopi/20261009-live-take02/packets.jsonl"
        if not path.is_file():
            pytest.skip(f"optional recorded mocopi capture absent: {path}")
        saved = []
        for stamp, raw in recording(path, "source"):
            saved.append((stamp, raw))
            if stamp >= 4.8:
                break
        times = np.array([entry[0] for entry in saved])
        indices = np.maximum(np.searchsorted(times, np.arange(240) * 0.02, side="right") - 1, 0)
        source = [saved[i][1] for i in indices]
    rclpy.init()
    executor = SingleThreadedExecutor()
    nodes, statuses, targets, references = [], [], [], []
    stopped = threading.Event()
    source_done = threading.Event()
    source_started = []
    source_ended = []
    batch_times, reference_times, tilts = [], [], []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        robot = RobotNode()
        assert robot.supervisor.reference_timeout == 1.0
        viewer = ViewerNode(parameter_overrides=[Parameter("viewer", value=False)])
        laptop = LaptopNode(
            parameter_overrides=[Parameter("port", value=port), Parameter("reference_max_gap_s", value=0.05)]
        )
        original_submit = laptop.numerical.submit

        def timed_submit(*args, **kwargs):
            begin = time.monotonic()
            future = original_submit(*args, **kwargs)
            future.add_done_callback(
                lambda done: batch_times.append(dict(begin=begin, end=time.monotonic(), frames=len(args[5])))
            )
            return future

        laptop.numerical.submit = timed_submit
        observer = rclpy.create_node("recorded_policy_test")
        nodes = [robot, viewer, laptop, observer]
        for node in nodes:
            executor.add_node(node)
        observer.create_subscription(ControllerStatus, "/k1_mocap/status", statuses.append, 10)
        observer.create_subscription(PolicyTarget, "/k1_mocap/target", targets.append, stream_qos())

        def receive_reference(msg):
            references.append(msg)
            reference_times.append(
                dict(time=time.monotonic(), frames=laptop.frames_retargeted, queued=len(laptop.frames))
            )

        observer.create_subscription(ReferenceWindow, "/k1_mocap/reference", receive_reference, stream_qos())
        replay = observer.create_publisher(ReferenceWindow, "/k1_mocap/reference", stream_qos())
        control = observer.create_client(Control, "/k1_mocap/control")
        calibrate = observer.create_client(Control, "/k1_mocap/calibrate")

        def until(predicate, timeout=10):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and not predicate():
                executor.spin_once(timeout_sec=0.005)
                tilts.append(
                    float(np.degrees(np.arccos(np.clip(1 - 2 * np.sum(viewer.data.qpos[4:6] ** 2), -1, 1))))
                )
            assert predicate(), (laptop.error, [(s.phase, s.fault) for s in statuses[-3:]])

        def command(name, client=control):
            until(client.service_is_ready)
            future = client.call_async(Control.Request(command=name))
            until(future.done)
            assert future.result().accepted, future.result().message

        until(lambda: bool(statuses) and statuses[-1].state_fresh)
        command("calibrate", calibrate)
        command("neutral")

        def send():
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                start = time.monotonic()
                source_started.append(start)
                pending = []
                for number in range(240):
                    if stopped.is_set():
                        break
                    stopped.wait(max(0.0, start + number * 0.02 - time.monotonic()))
                    # Preserve the complete source sequence across the stall.
                    if 90 <= number < 90 + held_frames:
                        pending.append(packet(number, source))
                        continue
                    for raw in pending:
                        sock.sendto(raw, ("127.0.0.1", port))
                    pending.clear()
                    sock.sendto(packet(number, source), ("127.0.0.1", port))
                source_ended.append(time.monotonic())
                source_done.set()

        sender = threading.Thread(target=send)
        sender.start()
        until(lambda: statuses[-1].phase == "neutral")
        until(lambda: statuses[-1].reference_fresh)
        command("live")
        until(source_done.is_set, 8)
        diagnostic = dict(
            source_start=source_started[0],
            batches=batch_times,
            references=reference_times,
            source_error=laptop.error,
            retargeted=laptop.frames_retargeted,
            phase=statuses[-1].phase,
            notice=statuses[-1].notice,
        )
        (
            Path(__file__).resolve().parents[1]
            / f"artifacts/burst-timing-{held_frames}-{take or 'standing'}.json"
        ).write_text(json.dumps(diagnostic, indent=2) + "\n")
        assert not any(s.phase == "fault" for s in statuses), [
            (s.phase, s.fault) for s in statuses if s.fault
        ]
        burst_phase = statuses[-1].phase
        assert burst_phase == "live"
        assert all(
            not s.notice or (s.phase == "warming" and s.notice.startswith("Waiting for timestamped"))
            for s in statuses
        )
        assert sum(t.phase == "live" for t in targets) > 75
        assert np.isfinite([t.position for t in targets]).all()
        assert laptop.sample_clock == "mocopi_uttm"
        stamps = np.array([r.header.stamp.sec + r.header.stamp.nanosec * 1e-9 for r in references])
        reference_gap = float(np.max(np.diff(stamps)))
        if held_frames == 25:
            assert reference_gap > 0.20
        assert len({r.session_id for r in references}) == 1
        # A delayed packet from the disconnected link must not turn a
        # reference outage into a damping fault or refresh the watchdog.
        stale = copy.deepcopy(references[-1])
        stale.header.stamp.sec -= 1
        replay.publish(stale)
        until(lambda: time.monotonic() - source_ended[0] > 0.65)
        assert statuses[-1].phase == "live"
        until(lambda: statuses[-1].phase == "neutral" and bool(statuses[-1].notice))
        outage_to_neutral = time.monotonic() - source_ended[0]
        assert 1.1 < outage_to_neutral < 1.5
        assert "reference" in statuses[-1].notice.lower()
        assert not any(s.phase == "fault" for s in statuses)
        before = len(targets)
        until(lambda: len(targets) >= before + 75)
        assert all(t.phase == "neutral" for t in targets[before:])
        assert all(r.schema_version == 2 and 0.23 <= r.source_age_s <= 0.28 for r in references)
        assert laptop.frames_retargeted + laptop.frames_skipped == 240
        if held_frames == 25:
            assert laptop.frames_skipped > 0
            assert reference_gap < 0.75
        assert not laptop.frames_dropped
        # A new stream may become fresh, but cannot automatically resume Live.
        assert all(t.reference_sequence == 0 for t in targets if t.phase == "neutral")
        upright_tilt = float(
            np.degrees(np.arccos(np.clip(1 - 2 * np.sum(viewer.data.qpos[4:6] ** 2), -1, 1)))
        )
        assert upright_tilt < 20 and viewer.data.qpos[2] > 0.45
        retargeted_before_reconnect = laptop.frames_retargeted
        skipped_before_reconnect = laptop.frames_skipped

        def reconnect():
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                first = int((time.monotonic() - source_started[0]) / 0.02) + 1
                for number in range(first, first + 35):
                    stopped.wait(max(0.0, source_started[0] + number * 0.02 - time.monotonic()))
                    if stopped.is_set():
                        return
                    sock.sendto(packet(number, source), ("127.0.0.1", port))

        reconnected = threading.Thread(target=reconnect)
        reconnected.start()
        until(lambda: statuses[-1].reference_fresh)
        assert statuses[-1].phase == "neutral"
        assert not any(s.hardware_enabled for s in statuses)
        filename = "recorded-policy-acceptance.json" if held_frames == 9 else "burst-policy-acceptance.json"
        if take:
            filename = f"burst-policy-{take}-acceptance.json"
        assert max(tilts) < 60
        artifact = Path(__file__).resolve().parents[1] / "artifacts" / filename
        artifact.write_text(
            json.dumps(
                dict(
                    hardware_output=False,
                    motion_source=take or "synthetic_standing",
                    maximum_trunk_tilt_deg=max(tilts),
                    live_targets=sum(t.phase == "live" for t in targets),
                    source_clock=laptop.sample_clock,
                    reference_delay_s=0.4,
                    held_packet_duration_s=held_frames * 0.02,
                    arrival_gap_s=(held_frames + 1) * 0.02,
                    burst_frames=held_frames,
                    phase_after_burst=burst_phase,
                    maximum_reference_publication_gap_s=reference_gap,
                    maximum_reference_joint_step_rad=float(
                        np.max(np.abs(np.diff(np.array([r.state[:22] for r in references]), axis=0)))
                    ),
                    resumption_blending=False,
                    reference_timeout_s=1.0,
                    phone_outage_to_neutral_s=outage_to_neutral,
                    burst_stayed_live=burst_phase == "live",
                    no_damping_fault=True,
                    long_outage_returned_to_neutral=True,
                    neutral_targets_after_outage=len(targets) - before,
                    reconnection_auto_resumed=False,
                    neutral_trunk_tilt_deg=upright_tilt,
                    frames_retargeted_before_reconnect=retargeted_before_reconnect,
                    frames_skipped=skipped_before_reconnect,
                    frames_dropped=laptop.frames_dropped,
                    maximum_inference_ms=max(t.inference_ms for t in targets),
                    reproduction="./scripts/run.sh test tests/test_recorded_policy.py -q",
                ),
                indent=2,
            )
            + "\n"
        )
    finally:
        stopped.set()
        if "sender" in locals():
            sender.join(timeout=1)
        if "reconnected" in locals():
            reconnected.join(timeout=1)
        for node in reversed(nodes):
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        rclpy.shutdown()
