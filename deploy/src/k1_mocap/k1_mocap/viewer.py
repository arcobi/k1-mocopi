"""Returned policy targets in MuJoCo, optionally closing the simulated state loop."""

import time
import signal
import numpy as np
import mujoco
import rclpy
from rclpy.node import Node
from k1_mocap_interfaces.msg import PolicyTarget, ControllerStatus, RobotState
from k1_mocap_interfaces.srv import TimeSync
from builtin_interfaces.msg import Time
from .features import load_manifest
from .core import validate_vector
from .ros_common import root, stream_qos, status_qos, stamp_seconds
from .simulation import step_pd


class ViewerNode(Node):
    def __init__(self, **kwargs):
        super().__init__("k1_mocap_viewer", **kwargs)
        for name, value in (
            ("manifest", str(root() / "models/ufo/manifest.json")),
            ("viewer", True),
            ("feedback", True),
        ):
            self.declare_parameter(name, value)
        self.config, self.contract_sha = load_manifest(self.get_parameter("manifest").value)
        self.feedback = self.get_parameter("feedback").value
        xml = root() / "assets/k1/K1_22dof.xml"
        if not xml.is_file():
            xml = root().parent / "third_party/booster_assets/robots/K1/K1_22dof.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        if [self.model.joint(i).name for i in range(1, self.model.njnt)] != self.config["joint_names"]:
            raise ValueError("Viewer and inference joint orders differ")
        self.model.opt.timestep = 0.002
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = self.config["neutral_qpos"]
        mujoco.mj_forward(self.model, self.data)
        self.phase, self.mode, self.target = "stand", 1, None
        self.last_target = self.last_status = -float("inf")
        self.clock_offset, self.clock_updated = 0.0, -float("inf")
        self.clock_client = self.create_client(TimeSync, "/k1_mocap/time_sync")
        self.clock_pending = None
        self.create_timer(0.5, self._sync_clock)
        self.kp, self.kd = np.array(self.config["kp"]), np.array(self.config["kd"])
        self.effort = np.array(self.config["effort"])
        self.speed, self.knee = (
            np.array(self.config["nominal_velocity"]),
            np.array(self.config["knee_velocity"]),
        )
        self.create_subscription(PolicyTarget, "/k1_mocap/target", self._target, stream_qos())
        self.create_subscription(ControllerStatus, "/k1_mocap/status", self._status, status_qos())
        self.publisher = (
            self.create_publisher(RobotState, "/k1_mocap/state", stream_qos()) if self.feedback else None
        )
        self.view = None
        if self.get_parameter("viewer").value:
            from mujoco import viewer as mjviewer

            self.view = mjviewer.launch_passive(self.model, self.data)
            self.view.cam.distance = 2.5
            self.view.cam.lookat[:] = [0, 0, 0.5]
            self.create_timer(0.033, self._render)
        self.create_timer(0.002, self._step)
        if self.feedback:
            self.create_timer(0.01, self._publish)

    def _target(self, msg):
        if msg.contract_sha256 != self.contract_sha:
            return
        age = self.get_clock().now().nanoseconds * 1e-9 + self.clock_offset - stamp_seconds(msg.header.stamp)
        if not -0.05 <= age <= 0.1:
            return
        try:
            self.target = validate_vector(msg.position, 22)
            self.last_target = time.monotonic()
        except ValueError:
            return

    def _status(self, msg):
        if msg.contract_sha256 == self.contract_sha:
            self.phase, self.mode = msg.phase, msg.vendor_mode
            self.last_status = time.monotonic()

    def _step(self):
        if not self.feedback:
            if self.target is not None:
                self.data.qpos[7:] = self.target
                self.data.qvel[:] = 0
                mujoco.mj_forward(self.model, self.data)
            return
        if self.mode == 1 and self.phase not in {"damping", "fault"}:
            # Preview emulates vendor Stand ownership, not its undisclosed controller.
            self.data.qpos[:] = self.config["neutral_qpos"]
            self.data.qvel[:] = 0
            self.data.qfrc_applied[:] = 0
            mujoco.mj_forward(self.model, self.data)
            return
        now = time.monotonic()
        active = (
            self.mode == 3
            and self.phase in {"live", "neutral", "switching_stand"}
            and self.target is not None
            and now - self.last_target < 0.1
            and now - self.last_status < 0.3
        )
        step_pd(
            self.model, self.data, self.target, active, self.kp, self.kd, self.effort, self.speed, self.knee
        )

    def _publish(self):
        if time.monotonic() - self.clock_updated > 10:
            return
        msg = RobotState()
        captured = self.get_clock().now().nanoseconds * 1e-9 + self.clock_offset
        seconds = int(captured)
        msg.header.stamp = Time(sec=seconds, nanosec=int((captured - seconds) * 1e9))
        msg.header.frame_id = "simulated_k1"
        msg.position, msg.velocity = self.data.qpos[7:].tolist(), self.data.qvel[6:].tolist()
        msg.orientation_wxyz, msg.gyro = self.data.qpos[3:7].tolist(), self.data.qvel[3:6].tolist()
        self.publisher.publish(msg)

    def _sync_clock(self):
        if self.clock_pending is not None:
            future, started = self.clock_pending
            if time.monotonic() - started > 1:
                future.cancel()
                self.clock_pending = None
            return
        if not self.clock_client.service_is_ready():
            return
        started, sent = time.monotonic(), self.get_clock().now().nanoseconds * 1e-9
        future = self.clock_client.call_async(TimeSync.Request())
        self.clock_pending = future, started

        def done(result):
            self.clock_pending = None
            received = self.get_clock().now().nanoseconds * 1e-9
            try:
                offset = result.result().server_time_s - (sent + received) / 2
                if time.monotonic() - started < 0.02 and np.isfinite(offset):
                    self.clock_offset, self.clock_updated = offset, time.monotonic()
            except Exception:
                pass

        future.add_done_callback(done)

    def _render(self):
        if self.view.is_running():
            self.view.sync()

    def destroy_node(self):
        if self.view is not None:
            self.view.close()
        return super().destroy_node()


def main():
    rclpy.init()
    node = ViewerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
