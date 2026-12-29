"""Mocopi and operator GUI on the laptop; inference runs on the other ROS peer."""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    common = dict(package="k1_mocap", prefix=os.environ["K1_MOCAP_PYTHON"], output="screen")
    actions = [
        DeclareLaunchArgument("demo", default_value="false"),
        DeclareLaunchArgument("viewer", default_value="true"),
        DeclareLaunchArgument("feedback", default_value="false"),
        DeclareLaunchArgument("port", default_value="12351"),
        Node(
            executable="laptop",
            parameters=[{"demo": LaunchConfiguration("demo"), "port": LaunchConfiguration("port")}],
            **common,
        ),
        Node(executable="gui", **common),
        Node(
            executable="viewer",
            parameters=[{"feedback": LaunchConfiguration("feedback")}],
            condition=IfCondition(LaunchConfiguration("viewer")),
            **common,
        ),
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
