"""Mocopi UDP -> exact K1 GMR -> buffered, stamped ROS reference features."""

import socket
import threading
import time
import uuid
import signal
import struct
from collections import deque
import numpy as np
import rclpy
from rclpy.node import Node
from k1_mocap_interfaces.msg import ReferenceWindow, SourceStatus
from k1_mocap_interfaces.srv import Control, TimeSync
from builtin_interfaces.msg import Time
from .core import ReferenceBuffer
from .features import ReferenceFeatures, load_manifest
from .retarget import Retargeter
from .lifecycle import ProcessWorker
from .mocopi import decode, demo_packet, sample_time
from .ros_common import root, stream_qos


_pipeline = None


def discard_expired_frames(frames, anchor):
    """Keep the anchor's predecessor and all newer source samples."""
    if not np.isfinite(anchor):
        raise ValueError("Nonfinite playback anchor")
    skipped = 0
    while len(frames) > 1 and frames[1][1] <= anchor:
        frames.popleft()
        skipped += 1
    return skipped


def select_retarget_batch(frames, *, previous_stamp, max_step_s):
    """Coalesce queued samples within interpolation coverage; release two at a time."""
    batch, skipped = [], 0
    while frames and len(batch) < 2:
        if previous_stamp is not None:
            while len(frames) > 1 and frames[1][1] <= previous_stamp + max_step_s + 1e-7:
                frames.popleft()
                skipped += 1
        batch.append(frames.popleft())
        previous_stamp = batch[-1][1]
    return batch, skipped


def retarget_frames(location, config, height, tau, frames, reset, calibration=None):
    """Ordered batch in an isolated numerical process, without ROS handles."""
    global _pipeline
    if _pipeline is None:
        _pipeline = Retargeter(location, config, height, tau), ReferenceFeatures(config)
        if calibration is not None and not reset:
            _pipeline[0].origin, _pipeline[0].rotation = (np.asarray(value).copy() for value in calibration)
    retarget, features = _pipeline
    if reset:
        retarget.calibrate()
    result = []
    for human, stamp in frames:
        if retarget.previous_stamp is not None and not 0.005 <= stamp - retarget.previous_stamp <= 0.150:
            retarget.reset_filter()
        pose, velocity = retarget.step(human, stamp)
        state, privileged = features.compute(pose, velocity)
        result.append((stamp, state, privileged))
    return result, (retarget.origin.copy(), retarget.rotation.copy())


class LaptopNode(Node):
    def __init__(self, **kwargs):
        super().__init__("k1_mocap_laptop", **kwargs)
        for name, value in (
            ("manifest", str(root() / "models/ufo/manifest.json")),
            ("port", 12351),
            ("address", "0.0.0.0"),
            ("human_height", 1.8),
            ("smooth_tau", 0.04),
            ("demo", False),
            ("reference_max_gap_s", 0.050),
            ("reference_delay_s", 0.400),
        ):
            self.declare_parameter(name, value)
        self.buffer = ReferenceBuffer(
            delay_s=self.get_parameter("reference_delay_s").value,
            max_gap_s=self.get_parameter("reference_max_gap_s").value,
        )
        self.config, self.contract_sha = load_manifest(self.get_parameter("manifest").value)
        self.worker_restarts = 0
        self.calibration = None
        self.session, self.sequence = uuid.uuid4().hex, 0
        self.stop_event, self.lock = threading.Event(), threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.frames = deque(maxlen=128)
        self.generation, self.frames_retargeted, self.frames_dropped = 0, 0, 0
        self.frames_skipped = 0
        self.retarget_seconds_per_frame = 0.020
        self.source_offset = self.source_start = None
        self.last_arrival = self.last_playout = -float("inf")
        self.arrival_delay_ms = self.arrival_gap_ms = self.retarget_ms = float("nan")
        self.error = "Waiting for mocopi UDP"
        self.sample_clock = "none"
        self.calibrated = bool(self.get_parameter("demo").value)
        self.reset_requested = True
        self.publisher = self.create_publisher(ReferenceWindow, "/k1_mocap/reference", stream_qos())
        self.status = self.create_publisher(SourceStatus, "/k1_mocap/source_status", 10)
        self.create_service(Control, "/k1_mocap/calibrate", self._calibrate)
        self.clock_client = self.create_client(TimeSync, "/k1_mocap/time_sync")
        self.clock_pending, self.clock_offset, self.clock_updated = None, 0.0, -float("inf")
        self.clock_best_rtt = float("inf")
        self.create_timer(0.5, self._sync_clock)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind((self.get_parameter("address").value, self.get_parameter("port").value))
        except OSError:
            self.sock.close()
            super().destroy_node()
            raise
        self.numerical = ProcessWorker()
        self.sock.settimeout(0.05)
        self.receiver = threading.Thread(target=self._receive, daemon=True)
        self.worker = threading.Thread(target=self._process, daemon=True)
        self.receiver.start()
        self.worker.start()
        self.demo_thread = None
        if self.get_parameter("demo").value:
            self.demo_thread = threading.Thread(target=self._demo, daemon=True)
            self.demo_thread.start()
        self.create_timer(0.020, self._publish)
        self.create_timer(0.2, self._status)

    def _reset_stream_locked(self, *, calibrate=True):
        self.generation += 1
        self.session, self.sequence = uuid.uuid4().hex, 0
        self.frames.clear()
        self.buffer.reset()
        self.source_offset = self.source_start = None
        self.last_playout = -float("inf")
        self.reset_requested = self.reset_requested or calibrate
        if calibrate:
            self.calibration = None

    def _calibrate(self, request, response):
        if request.command != "calibrate":
            response.message = "Expected calibrate"
            return response
        with self.condition:
            self.calibrated = True
            self._reset_stream_locked()
        response.accepted, response.message = (
            True,
            "Standing origin/heading will be captured on the next frame; filling 400 ms playback buffer",
        )
        return response

    def _source_now(self, now):
        return self.source_start + np.floor((now - self.source_offset - self.source_start) / 0.020) * 0.020

    def _discard_expired_locked(self, now, lookahead_s=0.0):
        # Reserve the first calibration sample even if startup is slow.
        if self.source_offset is not None and not self.reset_requested:
            anchor = self._source_now(now + lookahead_s) - self.buffer.delay_s
            self.frames_skipped += discard_expired_frames(self.frames, anchor)

    def _receive(self):
        number = None
        last_sample = sample_interval = None
        last_received = -float("inf")
        while not self.stop_event.is_set():
            try:
                data, _ = self.sock.recvfrom(65536)
                result = decode(data)
                if result is None:
                    continue
                current, human = result
                received = time.monotonic()
                clock, sample = sample_time(data, received)
                step = None if number is None else (current - number) % (2**32)
                restart = step is not None and step >= 2**31 and received - last_received > 0.4
                if step is not None and not restart and not 0 < step < 2**31:
                    continue
                clock_changed = clock != self.sample_clock or restart
                discontinuity = False
                if clock != "arrival" and last_sample is not None and not clock_changed:
                    source_step = sample - last_sample
                    interval = source_step / step
                    # Packet loss changes the frame count; transport bursts do
                    # not change the source interval per generated frame.
                    discontinuity = not 0.005 <= interval <= 0.050 or (
                        sample_interval is not None and abs(source_step - step * sample_interval) > 0.150
                    )
                    if not discontinuity:
                        sample_interval = (
                            interval if sample_interval is None else 0.9 * sample_interval + 0.1 * interval
                        )
                if clock_changed or discontinuity:
                    sample_interval = None
                last_sample = sample
                number, last_received = current, received
                with self.condition:
                    if clock_changed:
                        self._reset_stream_locked(calibrate=restart)
                    elif discontinuity:
                        # Invalidate old coverage/pending GMR results without
                        # moving the already calibrated human world origin.
                        self._reset_stream_locked(calibrate=False)
                    self.arrival_gap_ms = (received - self.last_arrival) * 1000
                    self.sample_clock, self.last_arrival = clock, received
                    if clock == "arrival":
                        self.error = "Waiting for mocopi source timestamps; arrival-only packets cannot control the policy"
                        continue
                    if not self.calibrated:
                        continue
                    self._discard_expired_locked(received)
                    if len(self.frames) == self.frames.maxlen:
                        self.frames_dropped += len(self.frames)
                        self._reset_stream_locked(calibrate=False)
                        self.error = "Input queue overflow; rebuilding playback buffer"
                    if self.source_offset is None:
                        self.source_offset, self.source_start = received - sample, sample
                    else:
                        # A delayed first packet must not permanently add its
                        # transport backlog to playback. Better delivery may
                        # advance the clock; a later stall must never rewind it.
                        self.source_offset = min(self.source_offset, received - sample)
                    self.arrival_delay_ms = (
                        (received - sample - self.source_offset) * 1000
                        if clock != "arrival"
                        else float("nan")
                    )
                    self.frames.append((human, sample))
                    self.condition.notify()
            except socket.timeout:
                pass
            except (ValueError, KeyError, TypeError, struct.error, socket.error) as exc:
                if not self.stop_event.is_set():
                    self.error = f"Rejected UDP packet: {exc}"

    def _process(self):
        while not self.stop_event.is_set():
            with self.condition:
                self.condition.wait_for(lambda: self.stop_event.is_set() or bool(self.frames), timeout=0.1)
                if self.stop_event.is_set():
                    return
                if not self.frames:
                    continue
                # Select work for its expected completion time. Limit the
                # projection to one trained horizon; publication stays on its
                # original source clock and waits for real sample coverage.
                lead = min(0.160, self.retarget_seconds_per_frame * min(2, len(self.frames)))
                self._discard_expired_locked(time.monotonic(), lookahead_s=lead)
                previous = (
                    self.buffer.samples[-1][0] if self.buffer.samples and not self.reset_requested else None
                )
                batch, skipped = select_retarget_batch(
                    self.frames, previous_stamp=previous, max_step_s=min(0.040, self.buffer.max_gap_s)
                )
                self.frames_skipped += skipped
                generation, reset = self.generation, self.reset_requested
                self.reset_requested = False
            try:
                started = time.monotonic()
                future = self.numerical.submit(
                    retarget_frames,
                    str(root()),
                    self.config,
                    self.get_parameter("human_height").value,
                    self.get_parameter("smooth_tau").value,
                    batch,
                    reset,
                    self.calibration,
                )
                result, calibration = future.result(timeout=5)
                with self.lock:
                    if generation == self.generation:
                        self.calibration = calibration
                        cost = (time.monotonic() - started) / len(result)
                        self.retarget_ms = cost * 1000
                        if not reset:
                            self.retarget_seconds_per_frame = (
                                0.8 * self.retarget_seconds_per_frame + 0.2 * cost
                            )
                        for stamp, state, privileged in result:
                            self.buffer.push(stamp, state, privileged)
                        self.frames_retargeted += len(result)
            except Exception as exc:
                with self.lock:
                    if generation == self.generation:
                        self._reset_stream_locked(calibrate=False)
                self.error = f"Retarget worker restarting: {type(exc).__name__}: {exc}"
                self.numerical.close()
                with self.condition:
                    if self.stop_event.is_set():
                        return
                    self.numerical = ProcessWorker()
                    self.worker_restarts += 1

    def _publish(self):
        now = time.monotonic()
        if not self.calibrated:
            self.error = "Stand in place, then press Calibrate"
            return
        if self.sample_clock == "arrival":
            self.error = (
                "Waiting for mocopi source timestamps; arrival-only packets cannot control the policy"
            )
            return
        if now - self.clock_updated > 10:
            self.error = "Waiting for bounded ROS clock synchronization with inference node"
            return
        with self.lock:
            if self.source_offset is None:
                self.error = "Waiting for mocopi UDP"
                return
            source_now = self._source_now(now)
            if source_now <= self.last_playout:
                return
            window = self.buffer.window(now=source_now)
            if window is None:
                self.error = f"Playback buffer unavailable · delay {self.buffer.delay_s * 1000:.0f} ms · arrival age {(now - self.last_arrival) * 1000:.0f} ms"
                return
            anchor, state, privileged = window
            self.last_playout = source_now
            msg = ReferenceWindow()
            published = self.get_clock().now().nanoseconds * 1e-9 + self.clock_offset
            seconds = int(published)
            msg.header.stamp = Time(sec=seconds, nanosec=int((published - seconds) * 1e9))
            msg.header.frame_id = "mocap_aligned_world"
            msg.schema_version, msg.session_id, msg.sequence = 2, self.session, self.sequence
            msg.contract_sha256 = self.contract_sha
            msg.source_age_s = now - (anchor + 0.160 + self.source_offset)
            msg.state, msg.privileged_state = state.ravel().tolist(), privileged.ravel().tolist()
            self.publisher.publish(msg)
            self.sequence += 1
            self.error = f"Playing · delay {self.buffer.delay_s * 1000:.0f} ms · arrival age {(now - self.last_arrival) * 1000:.0f} ms · queued {len(self.frames)} · skipped {self.frames_skipped}"

    def _status(self):
        msg = SourceStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        with self.lock:
            msg.message, msg.source_clock = self.error, self.sample_clock
            msg.arrival_age_ms = float((time.monotonic() - self.last_arrival) * 1000)
            msg.arrival_delay_ms, msg.arrival_gap_ms = (
                float(self.arrival_delay_ms),
                float(self.arrival_gap_ms),
            )
            msg.retarget_ms = float(self.retarget_ms)
            msg.queued_frames, msg.skipped_frames = len(self.frames), self.frames_skipped
            msg.worker_restarts = self.worker_restarts
        self.status.publish(msg)

    def _sync_clock(self):
        if self.clock_pending is not None:
            future, started, sent = self.clock_pending
            if time.monotonic() - started > 1:
                future.cancel()
                self.clock_pending = None
            return
        if self.clock_client.service_is_ready():
            started, sent = time.monotonic(), self.get_clock().now().nanoseconds * 1e-9
            future = self.clock_client.call_async(TimeSync.Request())
            self.clock_pending = future, started, sent

            def done(result):
                self.clock_pending = None
                elapsed = time.monotonic() - started
                received = self.get_clock().now().nanoseconds * 1e-9
                try:
                    offset = result.result().server_time_s - (sent + received) / 2
                    if elapsed < 0.02 and np.isfinite(offset):
                        if elapsed <= self.clock_best_rtt or abs(offset - self.clock_offset) > 0.05:
                            self.clock_offset, self.clock_best_rtt = offset, elapsed
                        self.clock_updated = time.monotonic()
                except Exception:
                    pass

            future.add_done_callback(done)

    def _demo(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            number = 0
            source_start, started = time.time(), time.monotonic()
            while not self.stop_event.is_set():
                body = demo_packet(number)[8:] + struct.pack("<I4sd", 8, b"uttm", source_start + number / 60)
                sock.sendto(
                    struct.pack("<I4s", len(body), b"fram") + body,
                    ("127.0.0.1", self.get_parameter("port").value),
                )
                number += 1
                self.stop_event.wait(max(0.0, started + number / 60 - time.monotonic()))
        finally:
            sock.close()

    def destroy_node(self):
        with self.condition:
            self.stop_event.set()
            self.condition.notify_all()
        self.sock.close()
        self.numerical.close()
        for thread in (self.receiver, self.worker, self.demo_thread):
            if thread is not None:
                thread.join(timeout=1)
        return super().destroy_node()


def main():
    rclpy.init()
    node = LaptopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
