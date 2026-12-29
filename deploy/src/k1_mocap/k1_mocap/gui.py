"""Laptop operator controls; every button awaits the robot's service result."""

import sys
import time
import signal
import json
import math
import os
from datetime import datetime
from collections import deque
import rclpy
from rclpy.node import Node
from PyQt5 import QtCore, QtGui, QtWidgets
from k1_mocap_interfaces.msg import ControllerStatus, PolicyTarget, SourceStatus, ReferenceWindow, RobotState
from k1_mocap_interfaces.srv import Control
from .ros_common import root, stamp_seconds, status_qos, stream_qos


class GuiNode(Node):
    def __init__(self, **kwargs):
        super().__init__("k1_mocap_gui", **kwargs)
        self.declare_parameter("neutral_only", False)
        self.neutral_only = self.get_parameter("neutral_only").value
        self.status, self.target, self.status_time = None, None, -float("inf")
        self.reference = self.measured = None
        self.source, self.notice, self.last_response = "Waiting for laptop source", "", None
        self.source_metrics, self.source_time = None, -float("inf")
        self.telemetry_rows = deque(maxlen=120)
        self.telemetry_count = 0
        self.telemetry_path = (
            root()
            / "artifacts/telemetry"
            / datetime.now().strftime("%Y%m%d")
            / (datetime.now().strftime("%H%M%S-%f") + f"-{os.getpid()}.jsonl")
        )
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        self.telemetry_file = self.telemetry_path.open("a", buffering=1)
        self.create_timer(1.0, self._log_telemetry)
        self.pending = None
        self.pending_started = 0.0
        self.control = self.create_client(Control, "/k1_mocap/control")
        self.calibrate = self.create_client(Control, "/k1_mocap/calibrate")
        self.create_subscription(ControllerStatus, "/k1_mocap/status", self._status, status_qos())
        self.create_subscription(
            PolicyTarget, "/k1_mocap/target", lambda msg: setattr(self, "target", msg), stream_qos()
        )
        self.create_subscription(
            ReferenceWindow, "/k1_mocap/reference", lambda msg: setattr(self, "reference", msg), stream_qos()
        )
        self.create_subscription(
            RobotState, "/k1_mocap/state", lambda msg: setattr(self, "measured", msg), stream_qos()
        )
        self.create_subscription(SourceStatus, "/k1_mocap/source_status", self._source_status, 10)

    def _status(self, msg):
        self.status, self.status_time = msg, time.monotonic()

    def _source_status(self, msg):
        self.source_metrics, self.source_time = msg, time.monotonic()
        self.source = msg.message

    def telemetry(self):
        now = time.monotonic()
        status, source = self.status, self.source_metrics
        result = dict(
            time=datetime.now().astimezone().isoformat(),
            controller_fresh=status is not None and now - self.status_time < 0.5,
            source_fresh=source is not None and now - self.source_time < 0.6,
            total_latency_kind="mapped reference anchor to applied target; excludes sensor, smoothing, actuator delay",
        )
        for prefix, message, names in (
            (
                "",
                status,
                (
                    "phase",
                    "battery_percent",
                    "battery_voltage",
                    "battery_current",
                    "battery_age_s",
                    "battery_fresh",
                    "inference_ms",
                    "inference_graph_ms",
                    "inference_p95_ms",
                    "inference_max_ms",
                    "inference_over_20ms",
                    "inference_over_40ms",
                    "total_latency_estimate_ms",
                    "feedback_notice",
                    "notice",
                    "fault",
                    "reference_fresh",
                    "contract_sha256",
                ),
            ),
            (
                "mocopi_",
                source,
                (
                    "message",
                    "source_clock",
                    "arrival_age_ms",
                    "arrival_delay_ms",
                    "arrival_gap_ms",
                    "retarget_ms",
                    "queued_frames",
                    "skipped_frames",
                    "worker_restarts",
                ),
            ),
        ):
            if message is not None:
                for name in names:
                    value = getattr(message, name)
                    result[prefix + name] = (
                        None if isinstance(value, float) and not math.isfinite(value) else value
                    )
        if self.reference is not None:
            reference = self.reference
            result.update(
                reference_session=reference.session_id,
                reference_sequence=reference.sequence,
                reference_published_s=stamp_seconds(reference.header.stamp),
                reference_joint_offset=list(map(float, reference.state[:22])),
                reference_joint_velocity=list(map(float, reference.state[22:44])),
            )
        if self.target is not None:
            result.update(
                target_reference_sequence=self.target.reference_sequence,
                target_phase=self.target.phase,
                target_published_s=stamp_seconds(self.target.header.stamp),
                target_position=list(map(float, self.target.position)),
            )
        if self.measured is not None:
            result.update(
                measured_published_s=stamp_seconds(self.measured.header.stamp),
                measured_position=list(map(float, self.measured.position)),
                measured_velocity=list(map(float, self.measured.velocity)),
            )
        return result

    def _log_telemetry(self):
        row = self.telemetry()
        self.telemetry_rows.append(row)
        self.telemetry_count += 1
        try:
            self.telemetry_file.write(json.dumps(row, allow_nan=False) + "\n")
        except OSError as exc:
            self.notice = f"Telemetry log failed: {exc}"

    def destroy_node(self):
        self.telemetry_file.close()
        return super().destroy_node()

    def command(self, name):
        client = self.calibrate if name == "calibrate" else self.control
        if not client.service_is_ready():
            self.notice = "Service unavailable: " + client.srv_name
            return
        # Damping may supersede an outstanding operator command.
        if self.pending is not None and not self.pending.done() and name not in {"stand", "damping"}:
            self.notice = "Waiting for the previous command response"
            return
        self.notice, self.last_response = "Requested " + name, None
        self.pending = client.call_async(Control.Request(command=name))
        self.pending_started = time.monotonic()

        def done(future):
            if future is not self.pending:
                return
            try:
                self.last_response = future.result()
                self.notice = (
                    "Accepted: " if self.last_response.accepted else "Refused: "
                ) + self.last_response.message
            except Exception as exc:
                self.notice = "Control service failed: " + str(exc)

        self.pending.add_done_callback(done)


class JointPlot(QtWidgets.QWidget):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.setMinimumHeight(175)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        painter.fillRect(self.rect(), QtGui.QColor("#101c29"))
        painter.setPen(QtGui.QColor("#384b61"))
        painter.drawLine(15, h // 2, w - 15, h // 2)
        target = self.node.target
        if target is None:
            painter.setPen(QtGui.QColor("#a6b4c5"))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "Waiting for returned policy targets")
            return
        span = (w - 40) / 22
        for i, value in enumerate(target.position):
            x, length = 20 + i * span, max(-h * 0.38, min(h * 0.38, value / 2.5 * h * 0.38))
            painter.fillRect(
                QtCore.QRectF(x, min(h / 2, h / 2 - length), span * 0.65, max(2, abs(length))),
                QtGui.QColor("#5edac5"),
            )
            painter.setPen(QtGui.QColor("#a6b4c5"))
            painter.drawText(QtCore.QRectF(x - 2, h - 30, span, 24), QtCore.Qt.AlignCenter, str(i))


class ControlWindow(QtWidgets.QWidget):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.setWindowTitle("K1 neutral test" if node.neutral_only else "K1 mocap control")
        self.resize(1000, 900)
        self.setStyleSheet(
            "QWidget {background:#101923;color:#e8edf3;font-size:15px;} QPushButton {background:#25394b;padding:14px;border-radius:7px;} QPushButton:disabled {color:#72808e;} QLabel {padding:4px;}"
        )
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        title = QtWidgets.QLabel("K1 / STAND → NEUTRAL TEST" if node.neutral_only else "K1 / MOCAP")
        title.setStyleSheet("font-size:28px;font-weight:bold;color:#5edac5;")
        layout.addWidget(title)
        self.mode, self.details, self.source, self.fault, self.notice = [QtWidgets.QLabel() for _ in range(5)]
        for label in (self.mode, self.details, self.source, self.fault, self.notice):
            label.setWordWrap(True)
            layout.addWidget(label)
        self.mode.setStyleSheet("font-size:22px;font-weight:bold;")
        self.fault.setStyleSheet("color:#ffac9c;")
        self.battery, self.timing, self.mocopi_latency, self.total_latency = [
            QtWidgets.QLabel() for _ in range(4)
        ]
        for label in (self.battery, self.timing, self.mocopi_latency, self.total_latency):
            label.setWordWrap(True)
            layout.addWidget(label)
        self.telemetry_log = QtWidgets.QPlainTextEdit()
        self.telemetry_log.setReadOnly(True)
        self.telemetry_log.setMaximumBlockCount(120)
        self.telemetry_log.setMaximumHeight(100)
        self.telemetry_seen = 0
        layout.addWidget(self.telemetry_log)
        self.plot = JointPlot(node)
        layout.addWidget(self.plot, 1)
        layout.addWidget(QtWidgets.QLabel("Returned targets · canonical joints 0–21 · radians"))
        grid = QtWidgets.QGridLayout()
        self.buttons = {}
        controls = (
            ("calibrate", "Calibrate standing pose"),
            ("live", "Start live mocap"),
            ("neutral", "Return to neutral · policy on"),
            ("stand", "Return to vendor Stand"),
            ("damping", "DAMPING"),
        )
        if node.neutral_only:
            controls = (
                ("stand", "1 · Vendor Stand / reset"),
                ("neutral", "2 · Start Neutral policy"),
                ("damping", "DAMPING"),
            )
            self.mocopi_latency.hide()
            self.total_latency.hide()
        for i, (name, label) in enumerate(controls):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda checked=False, command=name: node.command(command))
            self.buttons[name] = button
            grid.addWidget(button, i // 2, i % 2, 1, 2 if name == "damping" else 1)
        self.buttons["damping"].setStyleSheet("background:#9d403d;font-weight:bold;")
        layout.addLayout(grid)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(50)
        self.refresh()

    def refresh(self):
        if not rclpy.ok():
            self.timer.stop()
            return
        if (
            self.node.pending is not None
            and not self.node.pending.done()
            and time.monotonic() - self.node.pending_started > 1
        ):
            future, self.node.pending = self.node.pending, None
            future.cancel()
            self.node.notice = "Control response timed out; verify robot status"
        status = self.node.status
        fresh = status is not None and time.monotonic() - self.node.status_time < 0.5
        self.mode.setText(
            ("HARDWARE" if status and status.hardware_enabled else "PREVIEW")
            + "  /  "
            + (status.phase.upper() if fresh else "DISCONNECTED")
        )
        self.details.setText(
            f"{status.backend}  ·  vendor mode {status.vendor_mode}" if fresh else "Waiting for robot status"
        )
        self.source.setText(
            "Standalone neutral reference · no mocopi required · press Stand, then Neutral"
            if self.node.neutral_only
            else "Mocopi: " + self.node.source
        )
        self.fault.setText(status.fault if fresh else "")
        self.notice.setText((status.notice if fresh else "") or self.node.notice)

        def number(value, suffix="ms"):
            return f"{value:.1f} {suffix}" if value is not None and math.isfinite(value) else "unavailable"

        if fresh:
            if math.isfinite(status.battery_percent):
                battery_state = (
                    "" if status.battery_fresh else f" · STALE ({number(status.battery_age_s, 's')})"
                )
                self.battery.setText(
                    f"Battery: {number(status.battery_percent, '%')} · {number(status.battery_voltage, 'V')} · {number(status.battery_current, 'A')}{battery_state}"
                )
            else:
                self.battery.setText(
                    "Battery: unavailable" + (f" · {status.battery_notice}" if status.battery_notice else "")
                )
            self.timing.setText(
                f"Inference round trip: {number(status.inference_ms)} · model {number(status.inference_graph_ms)} · p95 {number(status.inference_p95_ms)} · peak {number(status.inference_max_ms)} · >20 ms: {status.inference_over_20ms} · >40 ms: {status.inference_over_40ms}"
            )
            self.timing.setStyleSheet("color:#ffac9c;" if status.inference_ms > 20 else "")
            self.total_latency.setText(
                f"Reference age at applied target (estimated): {number(status.total_latency_estimate_ms)} · excludes sensor, smoothing and actuator delay"
            )
        else:
            self.battery.setText("Battery: unavailable — controller disconnected")
            self.timing.setText("Inference: unavailable — controller disconnected")
            self.total_latency.setText("Reference age at applied target (estimated): unavailable")
        source = self.node.source_metrics
        if source is not None and time.monotonic() - self.node.source_time < 0.6:
            self.mocopi_latency.setText(
                f"Mocopi: arrival age {number(source.arrival_age_ms)} · last gap {number(source.arrival_gap_ms)} · extra arrival delay {number(source.arrival_delay_ms)} · GMR/frame {number(source.retarget_ms)} · queue {source.queued_frames} · skipped {source.skipped_frames} · restarts {source.worker_restarts}"
            )
        else:
            self.mocopi_latency.setText("Mocopi timing: unavailable — source disconnected")
        if self.telemetry_seen != self.node.telemetry_count:
            row = self.node.telemetry_rows[-1]
            line = f"{row['time'][11:19]}  battery {number(row.get('battery_percent'), '%')}  infer {number(row.get('inference_ms'))}"
            if not self.node.neutral_only:
                line += f"  mocopi age {number(row.get('mocopi_arrival_age_ms'))}  total est. {number(row.get('total_latency_estimate_ms'))}"
                if not row["source_fresh"]:
                    line += "  [source stale]"
            line += "  [controller stale]" if not row["controller_fresh"] else ""
            line += (
                "  [battery stale]"
                if row.get("battery_percent") is not None and not row.get("battery_fresh")
                else ""
            )
            self.telemetry_log.appendPlainText(line)
            self.telemetry_seen = self.node.telemetry_count
        ready = fresh and status.state_fresh and status.phase in {"stand", "neutral", "live"}
        self.buttons["neutral"].setEnabled(ready)
        if not self.node.neutral_only:
            self.buttons["live"].setEnabled(ready and status.reference_fresh)
            self.buttons["calibrate"].setEnabled(fresh and status.phase == "stand")
        self.buttons["stand"].setEnabled(self.node.control.service_is_ready())
        self.buttons["damping"].setEnabled(self.node.control.service_is_ready())
        self.plot.update()


def main():
    rclpy.init()
    app = QtWidgets.QApplication(sys.argv[:1])
    node = GuiNode()
    window = ControlWindow(node)
    timer = QtCore.QTimer()

    def spin():
        if not rclpy.ok():
            app.quit()
            return
        rclpy.spin_once(node, timeout_sec=0)

    timer.timeout.connect(spin)
    timer.start(5)
    signal.signal(signal.SIGINT, lambda signum, frame: app.quit())
    window.show()
    try:
        app.exec()
    finally:
        timer.stop()
        window.timer.stop()
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
