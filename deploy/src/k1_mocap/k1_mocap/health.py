"""Publication freshness and vendor motor diagnostics, not capture timestamps."""

import math


class DelayedFeedback(ValueError):
    """Discard a delayed/loss-affected sample; the state watchdog still runs."""


class HardwareFeedback:
    def __init__(self, max_temperature=80.0):
        if not math.isfinite(max_temperature) or not 0 < max_temperature <= 125:
            raise ValueError("Motor temperature threshold must be in (0, 125] C")
        self.max_temperature = max_temperature
        self.publisher = self.last_stamp = self.last_sequence = self.losses = None
        self.max_observed_temperature = float("nan")
        self.motor_modes = []

    def check(self, motors, info, now):
        if len(motors) != 22:
            raise ValueError("K1 parallel motor diagnostics must have exactly 22 motors")
        field = (
            info.get if isinstance(info, dict) else lambda name, default=None: getattr(info, name, default)
        )
        stamp = field("source_timestamp", 0) * 1e-9
        if stamp <= 0 or not -0.05 <= now - stamp <= 0.1:
            raise DelayedFeedback("LowState DDS publication is stale or has no timestamp")
        # rclpy metadata is a dict. Older Humble exposes timestamps only;
        # retain strict global timestamp progress when publisher IDs are absent.
        publisher = bytes(field("publisher_gid") or b"")
        sequence = field("publication_sequence_number", 0) or 0
        if publisher == self.publisher:
            if stamp <= self.last_stamp or (
                sequence > 0 and self.last_sequence > 0 and sequence <= self.last_sequence
            ):
                raise DelayedFeedback("Duplicate or reordered LowState publication")
        else:
            self.losses = None
        self.publisher, self.last_stamp, self.last_sequence = publisher, stamp, sequence
        temperatures = [int(m.temperature) for m in motors]
        self.max_observed_temperature = max(temperatures)
        self.motor_modes = [int(m.mode) for m in motors]
        if self.max_observed_temperature >= self.max_temperature:
            raise ValueError(f"Motor temperature reached {self.max_observed_temperature} C")
        for i, motor in enumerate(motors):
            if motor.reserve[0]:
                raise ValueError(f"Motor {i} reports communication error flags {motor.reserve[0]}")
        losses = [int(m.lost) for m in motors]
        increased = self.losses is not None and any(a > b for a, b in zip(losses, self.losses))
        self.losses = losses
        if increased:
            raise DelayedFeedback("Motor packet-loss counter increased")
        return stamp
