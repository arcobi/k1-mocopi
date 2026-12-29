"""Laptop-only learned-policy loop; no Booster command publisher exists."""

import os
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    common = dict(package="k1_mocap", prefix=os.environ["K1_MOCAP_PYTHON"], output="screen")
    manifest = str(Path(os.environ["K1_MOCAP_ROOT"]) / "models/ufo/manifest.json")
    actions = [
        DeclareLaunchArgument("demo", default_value="false"),
        DeclareLaunchArgument("viewer", default_value="true"),
        DeclareLaunchArgument("port", default_value="12351"),
        Node(
            executable="robot",
            parameters=[{"manifest": manifest, "enable_hardware": False, "threads": 2}],
            **common,
        ),
        Node(
            executable="laptop",
            parameters=[
                {
                    "manifest": manifest,
                    "demo": LaunchConfiguration("demo"),
                    "reference_max_gap_s": 0.050,
                    "port": LaunchConfiguration("port"),
                }
            ],
            **common,
        ),
        Node(
            executable="viewer",
            parameters=[{"manifest": manifest, "viewer": LaunchConfiguration("viewer"), "feedback": True}],
            **common,
        ),
        Node(executable="gui", **common),
    ]
    nodes = [action for action in actions if isinstance(action, Node)]
    actions.extend(
        RegisterEventHandler(
            OnProcessExit(
                target_action=node, on_exit=[EmitEvent(event=Shutdown(reason="A K1 process exited"))]
            )
        )
        for node in nodes
    )
    return LaunchDescription(actions)
