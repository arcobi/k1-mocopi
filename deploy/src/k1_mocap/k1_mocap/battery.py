"""Own the read-only native battery subscriber and its bounded shutdown."""

import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path


def consume_battery_line(line, reading, now):
    if not line.startswith("BATTERY "):
        return False
    data = json.loads(line[8:])
    received = float(data["received_monotonic"])
    if not math.isfinite(received) or received <= 0 or received > now + 0.05:
        raise ValueError("Invalid native battery receipt time")
    reading.update(data, received)
    return True


class BatteryMonitor:
    def __init__(self, executable, reading):
        self.executable, self.reading = str(executable), reading
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.process = None
        self.notice = "Waiting for native battery telemetry"
        self.thread = threading.Thread(target=self._run, daemon=True, name="k1-battery")
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                if not Path(self.executable).is_file():
                    raise FileNotFoundError("Run scripts/build_battery.sh on the robot")
                with self.lock:
                    if self.stop.is_set():
                        return
                    self.process = subprocess.Popen(
                        [self.executable, str(os.getpid())],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                for line in self.process.stdout:
                    try:
                        if consume_battery_line(line, self.reading, time.monotonic()):
                            self.notice = ""
                    except (ValueError, KeyError, TypeError) as exc:
                        self.notice = f"Battery data rejected: {exc}"
                self.process.wait()
                self.process.stdout.close()
                self.notice = "Battery reader exited; retrying"
            except OSError as exc:
                self.notice = str(exc)
            self.stop.wait(5.0)

    def close(self):
        with self.lock:
            self.stop.set()
            process = self.process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=0.5)
        self.thread.join(timeout=1.0)
