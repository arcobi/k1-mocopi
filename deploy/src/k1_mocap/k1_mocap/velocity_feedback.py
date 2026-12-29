"""Bounded compensation for RobotCore's inspected 25 Hz velocity telemetry.

H_target/H_25 cancels the shared bilinear zero without inverting it. Its stable
pole remains below Nyquist and its frequency gain is at most target/25. This
changes policy observations only; motor damping and capture age are unchanged.
"""

import numpy as np


class VelocityFeedback:
    SOURCE_HZ = 25.0
    PERIOD_S = 0.002

    def __init__(self, cutoff_hz=25.0):
        if not np.isfinite(cutoff_hz) or not 25.0 <= cutoff_hz <= 30.0:
            raise ValueError("Hardware velocity cutoff must be finite and in [25, 30] Hz")
        self.cutoff_hz = float(cutoff_hz)
        source_u = 2 * np.pi * self.SOURCE_HZ * self.PERIOD_S
        target_u = 2 * np.pi * self.cutoff_hz * self.PERIOD_S
        self.source_a = (2 - source_u) / (2 + source_u)
        self.target_a = (2 - target_u) / (2 + target_u)
        self.ratio = (target_u / (2 + target_u)) / (source_u / (2 + source_u))
        self.maximum_frequency_gain = self.cutoff_hz / self.SOURCE_HZ
        self.previous = np.zeros(22)
        self.output = np.zeros(22)
        self.last_stamp = self.publisher = None
        self.resets = 0

    def observe(self, stamp, velocity, publisher):
        sample = np.asarray(velocity, dtype=float)
        if not np.isfinite(stamp) or sample.shape != (22,) or not np.isfinite(sample).all():
            raise ValueError("Invalid velocity telemetry sample")
        same_publisher = publisher == self.publisher
        if same_publisher and self.last_stamp is not None and stamp <= self.last_stamp:
            raise ValueError("Velocity telemetry requires increasing publication timestamps")
        dt = stamp - self.last_stamp if self.last_stamp is not None else float("inf")
        # Missing samples cannot be reconstructed. Seed at the delivered velocity
        # rather than replaying a stale filter state after a gap or source change.
        reset = not same_publisher or not 0.0015 <= dt <= 0.0025
        if reset or self.cutoff_hz == self.SOURCE_HZ:
            output = sample.copy()
        else:
            output = self.target_a * self.output + self.ratio * (sample - self.source_a * self.previous)
        if not np.isfinite(output).all():
            raise ValueError("Velocity compensation produced nonfinite feedback")
        self.output[:] = output
        self.previous[:] = sample
        self.last_stamp, self.publisher = stamp, publisher
        self.resets += int(reset)
        return output
