"""Bounded timing summaries and explicitly expiring battery readings."""

from collections import deque
import math
import numpy as np


class LatencyStats:
    def __init__(self):
        self.values = deque(maxlen=500)
        self.peak = 0.0
        self.over_20ms = self.over_40ms = 0

    def add(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid latency")
        value = seconds * 1000
        self.values.append(value)
        self.peak = max(self.peak, value)
        self.over_20ms += seconds > 0.020
        self.over_40ms += seconds > 0.040

    def snapshot(self):
        return dict(
            p95_ms=float(np.percentile(self.values, 95)) if self.values else float("nan"),
            max_ms=self.peak if self.values else float("nan"),
            over_20ms=self.over_20ms,
            over_40ms=self.over_40ms,
        )


class BatteryReading:
    def __init__(self):
        self.reading = (float("nan"), float("nan"), float("nan"), -float("inf"))

    def update(self, data, now):
        soc, voltage, current = (float(data[k]) for k in ("soc", "voltage", "current"))
        if not all(map(math.isfinite, (soc, voltage, current))) or not 0 <= soc <= 100 or voltage <= 0:
            raise ValueError("Invalid battery reading")
        self.reading = soc, voltage, current, now

    def snapshot(self, now):
        soc, voltage, current, received = self.reading
        return dict(
            percent=soc, voltage=voltage, current=current, age_s=now - received, fresh=now - received <= 3.0
        )
