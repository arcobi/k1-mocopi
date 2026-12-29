"""Shared ROS defaults; algorithms remain importable without ROS."""

import os
from pathlib import Path
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.executors import SingleThreadedExecutor, await_or_execute
from rclpy.subscription import Subscription


class LegacyInfoExecutor(SingleThreadedExecutor):
    """Retain take_message metadata discarded by older Humble executors.

    Used only where Subscription has no native two-argument callback support.
    All unmarked subscriptions keep the installed executor's behavior.
    """

    def _take_subscription(self, sub):
        if not getattr(sub, "_k1_message_info", False):
            return super()._take_subscription(sub)
        with sub.handle:
            return sub.handle.take_message(sub.msg_type, sub.raw)

    async def _execute_subscription(self, sub, message):
        if getattr(sub, "_k1_message_info", False):
            if message is not None:
                await await_or_execute(sub.callback, *message)
        else:
            await super()._execute_subscription(sub, message)


def hardware_executor():
    return (SingleThreadedExecutor if hasattr(Subscription, "CallbackType") else LegacyInfoExecutor)()


def root():
    return Path(os.environ.get("K1_MOCAP_ROOT", Path(__file__).resolve().parents[3])).resolve()


def stream_qos():
    return QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)


def status_qos():
    return QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
    )


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9
