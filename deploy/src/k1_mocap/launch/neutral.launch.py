"""Local standalone Neutral test: actual policy, simulated feedback, operator GUI."""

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
    default = str(Path(os.environ["K1_MOCAP_ROOT"]) / "models/ufo/manifest.json")
    manifest = LaunchConfiguration("manifest")
    nodes = [
        Node(
            executable="robot",
            parameters=[{"manifest": manifest, "neutral_only": True, "enable_hardware": False, "threads": 2}],
            **common,
        ),
        Node(
            executable="viewer",
            parameters=[{"manifest": manifest, "feedback": True, "viewer": LaunchConfiguration("viewer")}],
            **common,
        ),
        Node(executable="gui", parameters=[{"neutral_only": True}], **common),
    ]
    return LaunchDescription(
        [
            DeclareLaunchArgument("manifest", default_value=default),
            DeclareLaunchArgument("viewer", default_value="true"),
            *nodes,
            *[
                RegisterEventHandler(
                    OnProcessExit(
                        target_action=node,
                        on_exit=[EmitEvent(event=Shutdown(reason="A neutral test process exited"))],
                    )
                )
                for node in nodes
            ],
        ]
    )
