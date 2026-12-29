"""Offline binding to the motor-local C++ estimator; never imports the robot SDK.

The simulation explicitly chooses observation or inner-loop placement. Importing
this module does not install an estimator in the physical robot's motor loop.
"""

import ctypes
from pathlib import Path
import numpy as np

LIBRARY = Path(__file__).resolve().parents[1] / "artifacts/native/libk1_motor_velocity.so"


class EncoderVelocity:
    def __init__(self, cutoff_hz):
        self.handle = None
        if not np.isfinite(cutoff_hz) or not 0 < cutoff_hz < 250:
            raise ValueError("Encoder velocity cutoff must be finite and in (0, 250) Hz")
        if not LIBRARY.is_file():
            raise RuntimeError("Build the native estimator with bash scripts/build_motor_velocity.sh")
        self.lib = ctypes.CDLL(str(LIBRARY))
        self.lib.k1_velocity_abi.restype = ctypes.c_uint
        if self.lib.k1_velocity_abi() != 1:
            raise RuntimeError("Unsupported motor velocity ABI; rebuild the native estimator")
        self.lib.k1_velocity_create.argtypes = [ctypes.c_double]
        self.lib.k1_velocity_create.restype = ctypes.c_void_p
        self.lib.k1_velocity_destroy.argtypes = [ctypes.c_void_p]
        self.lib.k1_velocity_reset.argtypes = [ctypes.c_void_p]
        self.lib.k1_velocity_destroy.restype = self.lib.k1_velocity_reset.restype = None
        array = np.ctypeslib.ndpointer(dtype=np.float64, shape=(22,), flags="C_CONTIGUOUS")
        self.lib.k1_velocity_observe.argtypes = [ctypes.c_void_p, ctypes.c_uint64, array, array]
        self.lib.k1_velocity_observe.restype = ctypes.c_int
        self.handle = self.lib.k1_velocity_create(cutoff_hz)
        if not self.handle:
            raise RuntimeError("Native estimator allocation failed")
        self.cutoff_hz = float(cutoff_hz)
        self.velocity = np.zeros(22)
        self.ready = False

    def observe(self, now, position):
        self.ready = False
        if not self.handle:
            return -1
        try:
            position = np.ascontiguousarray(position, dtype=np.float64)
            if not np.isfinite(now) or not 0 <= now < (2**64 - 1) / 1e9 or position.shape != (22,):
                return -1
            timestamp = round(now * 1e9)
            if timestamp >= 2**64:
                return -1
        except (TypeError, ValueError, OverflowError):
            return -1
        status = self.lib.k1_velocity_observe(self.handle, timestamp, position, self.velocity)
        self.ready = status == 1
        return status

    def reset(self):
        if not self.handle:
            raise RuntimeError("Encoder estimator is closed")
        self.lib.k1_velocity_reset(self.handle)
        self.velocity.fill(0)
        self.ready = False

    def close(self):
        if self.handle:
            self.lib.k1_velocity_destroy(self.handle)
            self.handle = None
            self.ready = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()
