"""Small C ABI, no ROS/Python version coupling and no accelerator fallback."""

import ctypes
from pathlib import Path
import numpy as np


class NativeGraphs:
    def __init__(self, library, directory, plugin, backend, threads, *, graph_paths=None):
        self.lib = ctypes.CDLL(library)
        self.lib.k1_error.restype = ctypes.c_char_p
        self.lib.k1_version.restype = ctypes.c_char_p
        self.lib.k1_create.argtypes = [ctypes.c_char_p] * 4 + [ctypes.c_int]
        self.lib.k1_create.restype = ctypes.c_void_p
        self.lib.k1_destroy.argtypes = [ctypes.c_void_p]
        array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.k1_run.argtypes = [ctypes.c_void_p] + [array] * 6
        self.lib.k1_run.restype = ctypes.c_int
        actor, encoder = graph_paths or (directory / "actor.onnx", directory / "encoder.onnx")
        self.handle = self.lib.k1_create(
            str(actor).encode(),
            str(encoder).encode(),
            (str(Path(plugin).resolve()) if plugin else "").encode(),
            (str(Path(backend).resolve()) if backend else "").encode(),
            threads,
        )
        if not self.handle:
            raise RuntimeError(self.lib.k1_error().decode())
        self.version = self.lib.k1_version().decode()

    def infer(self, state, previous, history, reference, privileged):
        values = [
            np.ascontiguousarray(value, dtype=np.float32)
            for value in (state, previous, history, reference, privileged)
        ]
        output = np.empty(22, np.float32)
        if self.lib.k1_run(self.handle, *values, output):
            raise RuntimeError(self.lib.k1_error().decode())
        return output

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.k1_destroy(self.handle)
