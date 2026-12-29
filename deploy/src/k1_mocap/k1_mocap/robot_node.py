"""Onboard UFO worker, confirmed mode handover and bounded ROS hardware control."""

from math import cos, sin
import json
import time
import signal
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rcl_interfaces.msg import ParameterDescriptor
from k1_mocap_interfaces.msg import RobotState, ReferenceWindow, PolicyTarget, PolicyTrace, ControllerStatus
from k1_mocap_interfaces.srv import Control, TimeSync
from .health import HardwareFeedback, DelayedFeedback
from .telemetry import LatencyStats, BatteryReading
from .battery import BatteryMonitor
from .core import (
    Supervisor,
    ActorHistory,
    validate_vector,
    DEFAULT_HANDOVER_ERROR_RAD,
    CONTROL_PERIOD_S,
    POLICY_TARGET_TIMEOUT_FAULT,
)
from .features import ReferenceFeatures, state_features, quaternion
from .runtime import PolicyRuntime, select_runtime
from .actuation import command_gains
from .policy_trace import PolicyTracer
from .policy_worker import PolicyWorker
from .velocity_feedback import VelocityFeedback
from .ros_common import root, stream_qos, status_qos, stamp_seconds, hardware_executor

MIN_POLICY_COMMAND_INTERVAL_S = 0.010
CUSTOM_PRIME_S = 0.100
CYCLE_TIMING_NAMES = ("prep", "queue", "run", "pickup")


def _policy_watchdog_snapshot(now, phase, supervisor, pending, last_cycle):
    def age_ms(stamp):
        return round((now - stamp) * 1000, 3) if np.isfinite(stamp) else None

    worker = dict(stage="idle")
    if pending is not None:
        future, generation, submitted, reference_sequence = pending
        worker.update(
            stage="unavailable",
            age_ms=age_ms(submitted),
            generation=generation,
            reference_sequence=reference_sequence,
        )
        timing = getattr(future, "timing", None)
        if timing is not None:
            started = timing.started
            finished = timing.finished
            if not 0 < started <= now:
                worker.update(stage="queued", queue_ms=age_ms(timing.submitted))
            elif not started <= finished <= now:
                worker.update(
                    stage="running",
                    queue_ms=round((started - timing.submitted) * 1000, 3),
                    run_ms=age_ms(started),
                )
            else:
                worker.update(
                    stage="finished",
                    queue_ms=round((started - timing.submitted) * 1000, 3),
                    run_ms=round((finished - started) * 1000, 3),
                    pickup_ms=age_ms(finished),
                )
    return dict(
        phase=phase,
        monotonic_s=now,
        timeout_ms=supervisor.policy_timeout * 1000,
        target_age_ms=age_ms(supervisor.last_policy),
        feedback_age_ms=age_ms(supervisor.last_state),
        worker=worker,
        last_cycle_ms=dict(zip(CYCLE_TIMING_NAMES, last_cycle)) if last_cycle else None,
    )


class RobotNode(Node):
    def __init__(self, **kwargs):
        super().__init__("k1_mocap_robot", **kwargs)
        for name, value in (
            ("manifest", str(root() / "models/ufo/manifest.json")),
            ("backend_report", ""),
            ("enable_hardware", False),
            ("neutral_only", False),
            ("provider", "CPUExecutionProvider"),
            ("threads", 2),
            ("reference_timeout_s", 1.0),
            ("motor_temperature_limit_c", 80.0),
            ("max_handover_error_rad", DEFAULT_HANDOVER_ERROR_RAD),
            ("hardware_ankle_kd_scale", 1.0),
            ("enable_policy_trace", False),
            ("hardware_velocity_cutoff_hz", 25.0),
        ):
            self.declare_parameter(
                name,
                value,
                ParameterDescriptor(
                    read_only=name
                    in {"hardware_ankle_kd_scale", "enable_policy_trace", "hardware_velocity_cutoff_hz"}
                ),
            )
        report = self.get_parameter("backend_report").value
        manifest = self.get_parameter("manifest").value
        self.hardware = bool(self.get_parameter("enable_hardware").value)
        if self.hardware and not report:
            raise RuntimeError("Hardware requires a qualified backend report from this robot")
        self.worker = PolicyWorker()
        try:
            self.runtime, self.neutral, self.neutral_state, self.neutral_privileged, self.static_reference = (
                self.worker.initialize(
                    self._load_policy,
                    manifest,
                    report,
                    self.get_parameter("provider").value,
                    self.get_parameter("threads").value,
                )
            )
        except BaseException:
            self.worker.shutdown()
            raise
        self.config, self.contract_sha = self.runtime.config, self.runtime.contract_sha
        velocity_feedback = VelocityFeedback(self.get_parameter("hardware_velocity_cutoff_hz").value)
        self.velocity_feedback = (
            velocity_feedback if self.hardware and velocity_feedback.cutoff_hz != 25.0 else None
        )
        self.neutral_only = bool(self.get_parameter("neutral_only").value)
        self.command_kp, self.command_kd = command_gains(
            self.config,
            hardware=self.hardware,
            ankle_kd_scale=self.get_parameter("hardware_ankle_kd_scale").value,
        )
        self.history, self.previous = ActorHistory(), np.zeros(22, np.float32)
        reference_timeout = self.get_parameter("reference_timeout_s").value
        if not np.isfinite(reference_timeout) or reference_timeout <= 0:
            raise ValueError("Reference timeout must be positive and finite")
        handover_error = self.get_parameter("max_handover_error_rad").value
        if not np.isfinite(handover_error) or handover_error <= 0:
            raise ValueError("Handover error limit must be positive and finite")
        self.supervisor = Supervisor(
            reference_timeout=reference_timeout,
            max_handover_error=handover_error,
            allow_isolated_spikes=self.runtime.allow_isolated_spikes,
        )
        self.state, self.reference, self.target, self.duration = None, None, None, 0.0
        self.last_state_warning = -float("inf")
        self.reference_sequence, self.generation = 0, 0
        self.pending_warmup = False
        self.feedback_health = HardwareFeedback(self.get_parameter("motor_temperature_limit_c").value)
        self.feedback_notice = "Waiting for feedback"
        self.latencies, self.battery = LatencyStats(), BatteryReading()
        self.graph_duration = float("nan")
        self.reference_anchor = self.pending_anchor = self.applied_anchor = None
        self.last_cycle_timing = None
        self.pending, self.next_inference = None, 0.0
        self.rpc, self.rpc_future, self.rpc_started, self.rpc_expected = None, None, 0.0, None
        self.next_mode_query = 0.0
        self.target_pub = self.create_publisher(PolicyTarget, "/k1_mocap/target", stream_qos())
        self.policy_trace = None
        if self.get_parameter("enable_policy_trace").value:
            trace_pub = self.create_publisher(PolicyTrace, "/k1_mocap/policy_trace", stream_qos())
            self.policy_trace = PolicyTracer(trace_pub.publish, self.get_logger().error)
        self.status_pub = self.create_publisher(ControllerStatus, "/k1_mocap/status", status_qos())
        self.create_subscription(ReferenceWindow, "/k1_mocap/reference", self._reference, stream_qos())
        self.create_service(Control, "/k1_mocap/control", self._control)
        self.create_service(TimeSync, "/k1_mocap/time_sync", self._time_sync)
        self.lowcmd_pub = None
        self.last_command, self.custom_prime = -float("inf"), None
        self.last_command_target = None
        self.command_started = self.custom_requested = False
        self.raw_feedback, self.next_feedback = None, 0.0
        self.battery_monitor = None
        if self.hardware:
            from booster_interface.msg import LowState, LowCmd, MotorCmd, FallDownState
            from booster_interface.srv import RpcService

            self.rpc_type = RpcService
            self.rpc = self.create_client(RpcService, "/booster_rpc_service")
            self.lowcmd_pub = self.create_publisher(LowCmd, "/joint_ctrl", 1)
            self.lowcmd = LowCmd(cmd_type=LowCmd.CMD_TYPE_SERIAL, motor_cmd=[MotorCmd() for _ in range(22)])
            self._command_damping = None
            self.lowstate_type = LowState
            raw_state = self.velocity_feedback is None
            # The optional velocity compensation needs consecutive 2 ms samples.
            # Default policy feedback decodes only the newest DDS sample per tick.
            state_subscription = self.create_subscription(
                LowState,
                "/low_state",
                self._stage_feedback if raw_state else self._hardware_state,
                stream_qos(),
                raw=raw_state,
            )
            state_subscription._k1_message_info = True
            self.create_subscription(FallDownState, "/fall_down", self._fall, stream_qos())
            self.battery_monitor = BatteryMonitor(root() / "artifacts/native/k1_battery", self.battery)
        else:
            self.supervisor.observe_mode(1)
            self.create_subscription(RobotState, "/k1_mocap/state", self._state, stream_qos())
        self.worker.wakeup = self.create_guard_condition(self._tick).trigger
        self.create_timer(0.002, self._tick)
        self.create_timer(0.1, self._status)
        self.get_logger().info(f"UFO ready: {self.runtime.backend}; hardware writes={self.hardware}")
        if self.velocity_feedback is not None:
            self.get_logger().info(
                f"Policy velocity compensation: 25 -> {velocity_feedback.cutoff_hz:g} Hz; "
                f"maximum frequency gain {velocity_feedback.maximum_frequency_gain:g}; "
                "motor damping unchanged; hardware recovery unqualified"
            )

    @staticmethod
    def _load_policy(manifest, report, provider, threads):
        runtime = (
            select_runtime(manifest, report)
            if report
            else PolicyRuntime(manifest, provider=provider, threads=threads)
        )
        neutral = np.asarray(runtime.config["neutral"], np.float32)
        state, privileged = ReferenceFeatures(runtime.config).neutral()
        reference = (np.tile(state, (8, 1)), np.tile(privileged, (8, 1)))
        # Build and warm the runtime on the thread that will run policy calls.
        previous, history = np.zeros(22, np.float32), np.zeros(288, np.float32)
        for _ in range(3):
            runtime.infer(state, previous, history, *reference)
        return runtime, neutral, state, privileged, reference

    def _state(self, msg):
        try:
            age = self.get_clock().now().nanoseconds * 1e-9 - stamp_seconds(msg.header.stamp)
            self._accept_state(msg.position, msg.velocity, msg.orientation_wxyz, msg.gyro, age)
        except ValueError as exc:
            self.supervisor.last_state = -float("inf")
            if time.monotonic() - self.last_state_warning > 2:
                self.get_logger().warning(str(exc))
                self.last_state_warning = time.monotonic()
            if self.supervisor.infer:
                self.supervisor.fail(str(exc))

    def _accept_state(
        self, position, velocity, orientation, gyro, age, *, publication_stamp=None, publisher=None
    ):
        if not -0.05 <= age <= 0.1:
            raise ValueError(f"State capture age {age:.3f}s is stale or clocks differ")
        sample = (
            validate_vector(position, 22),
            validate_vector(velocity, 22),
            quaternion(orientation),
            validate_vector(gyro, 3),
        )
        if publication_stamp is not None and self.velocity_feedback is not None:
            velocity = self.velocity_feedback.observe(publication_stamp, sample[1], publisher)
            sample = (sample[0], velocity, sample[2], sample[3])
        self.state = sample
        self.supervisor.state_received(time.monotonic() - max(0.0, age))

    def _fall(self, msg):
        if self.supervisor.infer and msg.fall_down_state != msg.IS_READY:
            self.supervisor.fail("Vendor fall detector is not ready")

    def _stage_feedback(self, data, info):
        self.raw_feedback = (data, info)

    def _read_feedback(self, now, *, policy_due=False):
        if self.raw_feedback is None or (not policy_due and now < self.next_feedback):
            return
        data, info = self.raw_feedback
        self.raw_feedback = None
        self.next_feedback = now + CONTROL_PERIOD_S
        try:
            msg = deserialize_message(data, self.lowstate_type)
        except (ValueError, RuntimeError) as exc:
            self.feedback_notice = f"Cannot decode LowState: {exc}"
            return  # A decode error cannot extend publication freshness.
        self._hardware_state(msg, info)

    def _hardware_state(self, msg, info):
        try:
            if len(msg.motor_state_serial) != 22:
                raise ValueError("K1 serial LowState must have exactly 22 motors")
            now = self.get_clock().now().nanoseconds * 1e-9
            stamp = self.feedback_health.check(msg.motor_state_parallel, info, now)
            roll, pitch, yaw = msg.imu_state.rpy
            cr, sr, cp, sp, cy, sy = (
                cos(roll / 2),
                sin(roll / 2),
                cos(pitch / 2),
                sin(pitch / 2),
                cos(yaw / 2),
                sin(yaw / 2),
            )
            orientation = [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ]
            self._accept_state(
                [m.q for m in msg.motor_state_serial],
                [m.dq for m in msg.motor_state_serial],
                orientation,
                msg.imu_state.gyro,
                now - stamp,
                publication_stamp=stamp,
                publisher=self.feedback_health.publisher,
            )
            self.feedback_notice = "DDS publication fresh; sensor capture time unavailable"
        except DelayedFeedback as exc:
            self.feedback_notice = str(exc)
        except ValueError as exc:
            self.feedback_notice = str(exc)
            self.supervisor.last_state = -float("inf")
            if self.supervisor.infer:
                self.supervisor.fail(str(exc))

    def _reference(self, msg):
        if self.neutral_only:
            return
        try:
            age = self.get_clock().now().nanoseconds * 1e-9 - stamp_seconds(msg.header.stamp)
            if msg.schema_version != 2 or msg.contract_sha256 != self.contract_sha:
                raise ValueError("Reference schema/model contract differs")
            if not np.isfinite(age) or not np.isfinite(msg.source_age_s) or msg.source_age_s < 0:
                raise ValueError("Invalid reference age")
            if not -0.05 <= age <= 0.15 or msg.source_age_s > 0.4 or age + msg.source_age_s > 0.4:
                # Delayed network packets cannot refresh playback freshness.
                # The same watchdog as a silent outage selects local Neutral.
                return
            state = validate_vector(msg.state, 400).reshape(8, 50)
            privileged = validate_vector(msg.privileged_state, 2744).reshape(8, 343)
            previous_phase = self.supervisor.phase
            if self.supervisor.reference_received(time.monotonic(), msg.session_id, msg.sequence):
                if previous_phase == "live" and self.supervisor.phase == "neutral":
                    self.generation += 1
                self.reference, self.reference_sequence = (state, privileged), msg.sequence
                self.reference_anchor = time.monotonic() - (age + msg.source_age_s + 0.160)
                if self.supervisor.notice.startswith("Waiting for timestamped"):
                    self.supervisor.notice = ""
        except ValueError as exc:
            if self.supervisor.phase == "live":
                self.supervisor.fail(str(exc))

    def _control(self, request, response):
        if self.neutral_only and request.command == "live":
            response.accepted = False
            response.message = "Live is disabled in the standalone neutral test"
            return response
        if self.lowcmd_pub is not None and request.command in {"neutral", "live"}:
            if self.supervisor.phase == "switching_custom":
                response.accepted = False
                response.message = "Custom handover is already in progress"
                return response
            if self.supervisor.observed_mode == 1 and self.lowcmd_pub.get_subscription_count() == 0:
                response.accepted = False
                response.message = "Waiting for a matched /joint_ctrl subscriber; keeping vendor Stand"
                return response
        previous = self.supervisor.phase
        accepted = self.supervisor.request(request.command, time.monotonic())
        if accepted:
            self.generation += 1
            if previous not in self.supervisor.ACTIVE:
                self.history.reset()
                self.previous.fill(0)
                if request.command in {"neutral", "live"}:
                    self.target = self.state[0].copy()
        response.accepted = accepted
        response.message = (
            self.supervisor.phase
            if accepted
            else "Requires fresh state/reference, vendor Stand, and an explicitly reset fault"
        )
        return response

    def _time_sync(self, request, response):
        response.server_time_s = self.get_clock().now().nanoseconds * 1e-9
        return response

    def _tick(self):
        now = time.monotonic()
        trace = getattr(self, "policy_trace", None)
        if getattr(self, "raw_feedback", None) is not None:
            policy_due = (
                self.supervisor.infer
                and now >= self.next_inference
                and (self.pending is None or self.pending[0].done())
            )
            self._read_feedback(now, policy_due=policy_due)
        waiting = (
            not self.neutral_only
            and self.supervisor.phase == "warming"
            and self.reference is None
            and self.pending is None
        )
        if waiting:
            # Vendor Stand keeps ownership until source timing/coverage exists.
            # No learned motion or fictitious warm-up proposals before that.
            self.supervisor.last_policy = self.supervisor.warm_started = now
            self.supervisor.frames = 0
            self.supervisor.notice = "Waiting for timestamped mocopi synchronization; holding standing pose"
        previous_phase = self.supervisor.phase
        hardware = getattr(self, "hardware", False)
        if not hardware:
            self._modes(now)
        now = time.monotonic()
        self.supervisor.check(now)
        target_watchdog = (
            previous_phase != "fault"
            and self.supervisor.phase == "fault"
            and self.supervisor.fault == POLICY_TARGET_TIMEOUT_FAULT
        )
        pending_at_watchdog = self.pending if target_watchdog else None
        if waiting and self.supervisor.phase == "warming":
            if hardware:
                self._modes(now)
            if now >= self.next_inference:
                self.next_inference = now + CONTROL_PERIOD_S
                self.target = self.state[0].copy()
                self.duration = self.graph_duration = 0.0
                self.applied_anchor = None
                self._publish_neutral_hold()
            return
        if previous_phase == "live" and self.supervisor.phase == "neutral":
            self.generation += 1
        drove_fresh_target = False
        if self.pending is not None and self.pending[0].done():
            future, generation, started, reference_sequence = self.pending
            self.pending = None
            trace_result = None
            trace_outcome = "discarded_generation" if generation != self.generation else "inactive"
            if generation == self.generation and self.supervisor.infer:
                try:
                    trace_result = future.result()
                    desired, action, graph_duration = trace_result
                    trace_outcome = "rejected"
                    target = (
                        self.target.copy()
                        if self.supervisor.phase in {"warming", "switching_custom"}
                        else desired
                    )
                    self.duration = now - started
                    self.graph_duration = graph_duration
                    timing = getattr(future, "timing", None)
                    breakdown = ""
                    if timing is not None:
                        self.last_cycle_timing = tuple(
                            1000 * (end - begin)
                            for begin, end in zip(
                                (started, timing.submitted, timing.started, timing.finished),
                                (timing.submitted, timing.started, timing.finished, now),
                            )
                        )
                    custom_requested = getattr(self, "custom_requested", False)
                    cold_warmup = (
                        self.supervisor.retry_late_stand_proposal(custom_requested)
                        and self.duration > self.supervisor.policy_deadline
                    )
                    if not cold_warmup:
                        self.latencies.add(self.duration)
                    error = float(np.max(np.abs(desired - self.state[0])))
                    handover = self.pending_warmup or self.supervisor.phase in {"warming", "switching_custom"}
                    snapshot = ""
                    if handover and not cold_warmup and error > self.supervisor.max_handover_error:
                        joint = int(np.argmax(np.abs(desired - self.state[0])))
                        self.supervisor.fail(
                            f"Policy target exceeds the stand-to-custom handover limit: "
                            f"{self.config['joint_names'][joint]} measured={self.state[0][joint]:.4f} "
                            f"requested={desired[joint]:.4f} delta={error:.4f} "
                            f"limit={self.supervisor.max_handover_error:.4f} rad"
                        )
                        snapshot = "; handover_snapshot=" + json.dumps(
                            dict(
                                joint_names=self.config["joint_names"],
                                measured_rad=self.state[0].tolist(),
                                requested_rad=desired.tolist(),
                                limit_rad=self.supervisor.max_handover_error,
                                contract_sha256=self.contract_sha,
                                observed_mode=self.supervisor.observed_mode,
                            )
                        )
                    accepted = self.supervisor.policy_result(
                        now,
                        duration_s=self.duration,
                        target_error=error,
                        handover=handover,
                        custom_requested=custom_requested,
                    )
                    if cold_warmup and self.supervisor.vendor_warmup:
                        trace_outcome = "cold_warmup_discarded"
                    if self.supervisor.phase == "fault":
                        if timing is not None:
                            prep, queue, run, pickup = self.last_cycle_timing
                            breakdown = (
                                f"; prep {prep:.2f}, queue {queue:.2f}, run {run:.2f}, pickup {pickup:.2f} ms"
                            )
                        self.get_logger().error(
                            f"{self.supervisor.fault}; worker roundtrip {self.duration * 1000:.2f} ms"
                            f"{breakdown}{snapshot}"
                        )
                    if self.supervisor.infer and accepted:
                        trace_outcome = (
                            "held_for_handover"
                            if self.supervisor.phase in {"warming", "switching_custom"}
                            else "applied"
                        )
                        self.target, self.previous = target, action
                        self.applied_anchor = self.pending_anchor
                        if self.lowcmd_pub is not None:
                            # Act on the completion before serializing target or trace telemetry.
                            self._drive_hardware(time.monotonic())
                            drove_fresh_target = True
                        msg = PolicyTarget()
                        msg.header.stamp, msg.header.frame_id = (
                            self.get_clock().now().to_msg(),
                            "k1_joint_order",
                        )
                        msg.position = target.tolist()
                        msg.raw_action = (action / self.config["normalize_to"]).tolist()
                        msg.reference_sequence, msg.contract_sha256 = reference_sequence, self.contract_sha
                        msg.phase, msg.backend, msg.inference_ms = (
                            self.supervisor.phase,
                            self.runtime.backend,
                            float(self.duration * 1000),
                        )
                        self.target_pub.publish(msg)
                except Exception as exc:
                    self.supervisor.fail(f"Inference failed: {exc}")
                    trace_outcome = "inference_error"
            if trace is not None:
                commanded = self.state[0] if self.supervisor.phase in {"fault", "damping"} else self.target
                trace.finish(
                    self.get_clock().now().to_msg(),
                    now,
                    self.supervisor.phase,
                    trace_outcome,
                    trace_result,
                    commanded,
                )
        if (
            self.supervisor.infer
            and self.state is not None
            and self.pending is None
            and now >= self.next_inference
        ):
            # One pending call: slow work controls the cadence; fast work waits
            # until 20 ms after the previous submission (at most 50 Hz).
            self.next_inference = now + CONTROL_PERIOD_S
            state = state_features(*self.state, self.neutral)
            history = self.history.before_and_push(state, self.previous)
            reference = self.reference if self.supervisor.phase == "live" else self.static_reference
            self.pending_warmup = self.supervisor.phase in {"warming", "switching_custom"}
            self.pending_anchor = self.reference_anchor if self.supervisor.phase == "live" else None
            if trace is not None:
                trace.capture(
                    now,
                    now - self.supervisor.last_state,
                    self.generation,
                    self.reference_sequence if self.supervisor.phase == "live" else 0,
                    state,
                    self.previous,
                    history,
                )
            self.pending = (
                self.worker.submit(self.runtime.infer, state, self.previous.copy(), history, *reference),
                self.generation,
                now,
                self.reference_sequence if self.supervisor.phase == "live" else 0,
            )
        if self.lowcmd_pub is not None and (not drove_fresh_target or self.supervisor.phase == "fault"):
            self._drive_hardware(time.monotonic())
        if hardware:
            self._modes(now)
        if target_watchdog:
            detail = _policy_watchdog_snapshot(
                now,
                previous_phase,
                self.supervisor,
                pending_at_watchdog,
                getattr(self, "last_cycle_timing", None),
            )
            self.get_logger().error(f"{POLICY_TARGET_TIMEOUT_FAULT}; watchdog_snapshot={json.dumps(detail)}")

    def _publish_neutral_hold(self):
        msg = PolicyTarget()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), "k1_joint_order"
        msg.position, msg.raw_action = self.target.tolist(), [0.0] * 22
        msg.reference_sequence, msg.contract_sha256 = 0, self.contract_sha
        msg.phase, msg.backend, msg.inference_ms = "warming", self.runtime.backend, 0.0
        self.target_pub.publish(msg)

    def _drive_hardware(self, now):
        phase = self.supervisor.phase
        if phase == "stand":
            self.command_started = False
            self.last_command_target = None
        if phase != "switching_custom":
            self.custom_prime = None
            self.custom_requested = False
        if (
            self.state is None
            or not self.supervisor.writes
            or phase == "warming"
            or (phase != "switching_custom" and not self.command_started)
        ):
            return
        if phase == "switching_custom":
            if self.supervisor.observed_mode != 1 or self.lowcmd_pub.get_subscription_count() == 0:
                self.custom_prime = None
                return
            if self.custom_prime is None or now - self.last_command > 2 * CONTROL_PERIOD_S:
                self.custom_prime = None
                self.target = self.state[0].copy()
        urgent = phase in {"damping", "fault"} and not getattr(self, "_command_damping", False)
        interval = CONTROL_PERIOD_S
        if phase in {"neutral", "live"}:
            # Inference is submitted at most once per 20 ms. Let a completed
            # result advance the stream promptly while bounding completion jitter.
            interval = (
                2 * CONTROL_PERIOD_S
                if self.target is self.last_command_target
                else MIN_POLICY_COMMAND_INTERVAL_S
            )
        if not urgent and now < self.last_command + interval - 1e-9:
            return
        self._write()
        self.command_started, self.last_command = True, now
        self.last_command_target = self.target
        if phase == "switching_custom" and self.custom_prime is None:
            self.custom_prime = now

    def _write(self):
        damping = self.supervisor.phase in {"fault", "damping"} or (
            self.supervisor.phase == "switching_stand"
            and (bool(self.supervisor.fault) or getattr(self, "_command_damping", False))
        )
        if not damping and self.target is None:
            return
        positions = self.state[0] if damping else self.target
        # The serial position changes each send. Damping updates stiffness first.
        if damping != getattr(self, "_command_damping", None):
            for motor, kp, kd in zip(
                self.lowcmd.motor_cmd, self.command_kp.tolist(), self.command_kd.tolist()
            ):
                motor.dq, motor.tau, motor.weight = 0.0, 0.0, 0.0
                motor.kp, motor.kd = (0.0 if damping else kp), kd
            self._command_damping = damping
        for motor, position in zip(self.lowcmd.motor_cmd, positions.tolist()):
            motor.q = position
        self.lowcmd_pub.publish(self.lowcmd)

    def _modes(self, now):
        requested = self.supervisor.mode_request
        if not self.hardware:
            if requested is not None:
                self.supervisor.observe_mode(requested)
            return
        if self.rpc_future is not None:
            if self.rpc_future.done():
                future, expected = self.rpc_future, self.rpc_expected
                self.rpc_future = None
                try:
                    result = future.result()
                    if result is None or result.msg.status != 0:
                        raise RuntimeError("Booster RPC rejected the request")
                    if expected is None:
                        mode = int(json.loads(result.msg.body)["current_mode"])
                        self.supervisor.observe_mode(mode)
                    self.next_mode_query = now if expected is not None else now + 0.2
                except Exception as exc:
                    self.supervisor.mode_failed(f"Mode RPC failed: {exc}")
                    self.next_mode_query = now + 0.2
            elif now - self.rpc_started > 1.0:
                self.rpc_future.cancel()
                self.rpc_future = None
                self.supervisor.mode_failed("Mode RPC response timed out")
                self.next_mode_query = now + 0.2
            return
        if now < self.next_mode_query:
            return
        if not self.rpc.service_is_ready():
            self.next_mode_query = now + 0.2
            return
        # Every ChangeMode is followed by GetStatus; service success alone is
        # never treated as confirmation of control ownership.
        change = (
            requested is not None and requested != self.supervisor.observed_mode and self.rpc_expected is None
        )
        if change and requested == 3:
            change = (
                not self.custom_requested
                and self.supervisor.observed_mode == 1
                and self.custom_prime is not None
                and now - self.custom_prime >= CUSTOM_PRIME_S
                and now - self.last_command <= 2 * CONTROL_PERIOD_S
                and self.lowcmd_pub.get_subscription_count() > 0
            )
        req = self.rpc_type.Request()
        req.msg.api_id = 2000 if change else 2018
        req.msg.body = json.dumps({"mode": requested}) if change else ""
        self.rpc_expected = requested if change else None
        self.rpc_future, self.rpc_started = self.rpc.call_async(req), now
        if change and requested == 3:
            self.custom_requested = True
        self.next_mode_query = now + 0.2

    def _status(self):
        now = time.monotonic()
        msg = ControllerStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.phase, msg.vendor_mode = self.supervisor.phase, self.supervisor.observed_mode
        msg.hardware_enabled, msg.backend = self.hardware, self.runtime.backend
        msg.state_fresh = now - self.supervisor.last_state <= self.supervisor.state_timeout
        msg.reference_fresh = now - self.supervisor.last_reference <= self.supervisor.reference_timeout
        msg.fault, msg.inference_ms, msg.contract_sha256 = (
            self.supervisor.fault,
            float(self.duration * 1000),
            self.contract_sha,
        )
        msg.notice = self.supervisor.notice
        stats = self.latencies.snapshot()
        msg.inference_graph_ms = float(self.graph_duration * 1000)
        msg.inference_p95_ms, msg.inference_max_ms = stats["p95_ms"], stats["max_ms"]
        msg.inference_over_20ms, msg.inference_over_40ms = stats["over_20ms"], stats["over_40ms"]
        msg.total_latency_estimate_ms = (
            float((now - self.applied_anchor) * 1000)
            if self.applied_anchor is not None and self.supervisor.phase == "live"
            else float("nan")
        )
        battery = self.battery.snapshot(now)
        msg.battery_percent, msg.battery_voltage, msg.battery_current = (
            battery["percent"],
            battery["voltage"],
            battery["current"],
        )
        msg.battery_age_s, msg.battery_fresh = float(battery["age_s"]), battery["fresh"]
        msg.battery_notice = (
            self.battery_monitor.notice if self.battery_monitor is not None else "Unavailable in preview"
        )
        msg.feedback_notice = self.feedback_notice if self.hardware else "Simulated measured feedback"
        self.status_pub.publish(msg)

    def destroy_node(self):
        self.supervisor.request("damping", time.monotonic())
        try:
            if self.hardware and self.command_started and self.state is not None and rclpy.ok():
                self._write()
                if self.rpc.service_is_ready():
                    req = self.rpc_type.Request()
                    req.msg.api_id, req.msg.body = 2000, json.dumps({"mode": 0})
                    future = self.rpc.call_async(req)
                    rclpy.spin_until_future_complete(self, future, executor=self.executor, timeout_sec=0.5)
        finally:
            if self.battery_monitor is not None:
                self.battery_monitor.close()
            self.worker.shutdown(wait=False, cancel_futures=True)
        return super().destroy_node()


def main():
    rclpy.init()
    node = RobotNode()
    executor = hardware_executor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
