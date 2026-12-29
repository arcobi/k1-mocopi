"""End-to-end ROS acceptance using the learned model, with no hardware writes."""

import os
import time
from pathlib import Path
import pytest
import numpy as np


@pytest.mark.ros
def test_return_targets_and_gui_controls():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from k1_mocap.robot_node import RobotNode
    from k1_mocap.viewer import ViewerNode
    from k1_mocap.laptop import LaptopNode
    from k1_mocap.gui import GuiNode, ControlWindow
    from PyQt5.QtWidgets import QApplication
    from k1_mocap_interfaces.msg import PolicyTarget, ControllerStatus, ReferenceWindow
    from k1_mocap_interfaces.srv import Control
    from rclpy.parameter import Parameter
    from k1_mocap.ros_common import stream_qos

    root = Path(__file__).resolve().parents[1]
    remote = os.environ.get("K1_TEST_REMOTE") == "1"
    artifact = root / ("artifacts/distributed-roundtrip.json" if remote else "artifacts/ros-roundtrip.json")
    rclpy.init()
    app = QApplication.instance() or QApplication([])
    executor = SingleThreadedExecutor()
    nodes = []
    try:
        robot = (
            None
            if remote
            else RobotNode(
                parameter_overrides=[Parameter("manifest", value=str(root / "models/ufo/manifest.json"))]
            )
        )
        viewer = ViewerNode(
            parameter_overrides=[
                Parameter("manifest", value=str(root / "models/ufo/manifest.json")),
                Parameter("viewer", value=False),
            ]
        )
        laptop = LaptopNode(
            parameter_overrides=[
                Parameter("manifest", value=str(root / "models/ufo/manifest.json")),
                Parameter("demo", value=True),
                Parameter("port", value=32151),
                Parameter("reference_max_gap_s", value=0.050 if remote else 0.150),
            ]
        )
        observer = rclpy.create_node("roundtrip_observer")
        gui = GuiNode()
        window = ControlWindow(gui)
        nodes = [node for node in [robot, viewer, laptop, observer, gui] if node is not None]
        for node in nodes:
            executor.add_node(node)
        targets, statuses, references = [], [], []
        observer.create_subscription(PolicyTarget, "/k1_mocap/target", targets.append, stream_qos())
        observer.create_subscription(ReferenceWindow, "/k1_mocap/reference", references.append, stream_qos())
        observer.create_subscription(ControllerStatus, "/k1_mocap/status", statuses.append, 10)
        observer.create_client(Control, "/k1_mocap/control")

        def until(predicate, timeout=10):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and not predicate():
                executor.spin_once(timeout_sec=0.01)
                app.processEvents()
            assert predicate(), ([(s.phase, s.fault) for s in statuses[-5:]], laptop.error)

        def request(command):
            assert statuses and not any(s.hardware_enabled for s in statuses), (
                "Acceptance may not command hardware"
            )
            until(lambda: window.buttons[command].isEnabled() and gui.control.service_is_ready())
            gui.last_response = None
            window.buttons[command].click()
            until(lambda: gui.last_response is not None)
            assert gui.last_response.accepted, gui.last_response.message

        until(lambda: bool(statuses))
        assert not statuses[-1].hardware_enabled, (
            "Distributed acceptance must never use the hardware controller"
        )
        request("stand")
        until(lambda: statuses[-1].phase == "stand")
        until(lambda: statuses[-1].state_fresh)
        until(lambda: len(references) >= 3)
        request("neutral")
        until(lambda: bool(targets) and statuses[-1].phase == "neutral")
        request("live")
        until(lambda: statuses[-1].phase == "live")
        until(lambda: sum(target.phase == "live" for target in targets) >= 75)
        until(lambda: gui.source_metrics is not None)
        window.refresh()
        assert "p95" in window.timing.text()
        assert "estimated" in window.total_latency.text().lower()
        assert "unavailable" in window.battery.text().lower()
        assert statuses[-1].inference_p95_ms > 0
        assert statuses[-1].total_latency_estimate_ms >= 390
        live_total_latency = statuses[-1].total_latency_estimate_ms
        assert gui.telemetry_path.exists()
        assert gui.telemetry_path.stat().st_size > 0
        window.show()
        app.processEvents()
        artifact.parent.mkdir(exist_ok=True)
        window.grab().save(str(artifact.parent / "gui-live.png"))
        if not remote:
            limits = np.asarray(viewer.config["joint_limits"])
            for target in targets:
                if target.phase in {"neutral", "live"}:
                    expected = np.clip(
                        np.asarray(viewer.config["neutral"])
                        + np.clip(np.asarray(target.raw_action) * viewer.config["normalize_to"], -5, 5)
                        * viewer.config["action_scale"],
                        limits[:, 0],
                        limits[:, 1],
                    )
                    np.testing.assert_allclose(target.position, expected, atol=1e-6, rtol=0)
        live_target = [float(value) for value in targets[-1].position]
        assert any(
            abs(value - neutral) > 0.01 for value, neutral in zip(live_target, viewer.config["neutral"])
        )
        request("neutral")
        until(lambda: statuses[-1].phase == "neutral")
        request("stand")
        until(lambda: statuses[-1].phase == "stand")
        request("damping")
        until(lambda: statuses[-1].phase == "damping")
        until(lambda: gui.status is not None and gui.status.phase == "damping")
        window.refresh()
        window.resize(900, 620)
        window.show()
        app.processEvents()
        artifact.parent.mkdir(exist_ok=True)
        window.grab().save(str(artifact.parent / "gui.png"))
        window.close()
        assert not any(s.hardware_enabled for s in statuses)
        assert len(targets[-1].position) == 22
        import json

        artifact.parent.mkdir(exist_ok=True)
        artifact.write_text(
            json.dumps(
                dict(
                    hardware_commands=False,
                    remote_inference=remote,
                    ros_distro=os.environ.get("ROS_DISTRO"),
                    targets=len(targets),
                    references=len(references),
                    final_phase=statuses[-1].phase,
                    backend=targets[-1].backend,
                    contract_sha256=targets[-1].contract_sha256,
                    last_target=live_target,
                    target_phase="live",
                    maximum_inference_ms=max(t.inference_ms for t in targets),
                    telemetry_log=str(gui.telemetry_path),
                    total_latency_estimate_ms=live_total_latency,
                    reference_source_age_ms=dict(
                        p99=float(np.percentile([r.source_age_s * 1000 for r in references], 99)),
                        maximum=float(max(r.source_age_s * 1000 for r in references)),
                    ),
                    modes=sorted(set(s.phase for s in statuses)),
                ),
                indent=2,
            )
            + "\n"
        )
    finally:
        for node in reversed(nodes):
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        rclpy.shutdown()
