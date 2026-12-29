"""Owned numerical subprocess with bounded teardown and Linux parent death."""

import ctypes
import multiprocessing
import os
import signal
import threading
from concurrent.futures import Future, TimeoutError


def die_with_parent(parent_pid):
    # PR_SET_PDEATHSIG; checking after installation closes the parent-death race.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot install parent-death signal")
    if os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGKILL)


def _serve(connection, parent_pid):
    die_with_parent(parent_pid)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        while True:
            function, args = connection.recv()
            try:
                result = function(*args)
            except Exception as exc:
                connection.send((False, f"{type(exc).__name__}: {exc}"))
            else:
                connection.send((True, result))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class _Result(Future):
    def __init__(self, worker):
        super().__init__()
        self.worker = worker

    def result(self, timeout=None):
        if not self.done():
            if not self.worker.connection.poll(timeout):
                raise TimeoutError("Retarget worker deadline exceeded")
            try:
                ok, value = self.worker.connection.recv()
            except (EOFError, OSError) as exc:
                self.set_exception(RuntimeError(f"Retarget worker exited: {exc}"))
            else:
                if ok:
                    self.set_result(value)
                else:
                    self.set_exception(RuntimeError(value))
        return super().result(timeout=0)


class ProcessWorker:
    def __init__(self):
        self.close_lock = threading.Lock()
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(
            target=_serve, args=(child, os.getpid()), daemon=True, name="k1-retarget"
        )
        self.process.start()
        child.close()
        self.pending = None

    @property
    def pid(self):
        return self.process.pid

    def submit(self, function, *args):
        if self.pending is not None and not self.pending.done():
            raise RuntimeError("Only one retarget batch may be pending")
        self.connection.send((function, args))
        self.pending = _Result(self)
        return self.pending

    def close(self):
        with self.close_lock:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=0.5)
            if self.process.is_alive():
                self.process.kill()
            self.process.join(timeout=0.5)
            self.connection.close()
