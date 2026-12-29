"""Single inference worker with completion notifications and monotonic timing."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from time import monotonic


@dataclass(slots=True)
class WorkerTiming:
    submitted: float
    started: float = 0.0
    finished: float = 0.0


class PolicyWorker:
    def __init__(self, wakeup=None):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ufo-inference")
        self.wakeup = wakeup
        self.notification_lock = Lock()

    def initialize(self, fn, *args):
        return self.executor.submit(fn, *args).result()

    def submit(self, fn, *args):
        timing = WorkerTiming(monotonic())

        def run():
            timing.started = monotonic()
            try:
                return fn(*args)
            finally:
                timing.finished = monotonic()

        future = self.executor.submit(run)
        future.timing = timing
        future.add_done_callback(self._completed)
        return future

    def _completed(self, future):
        if not future.cancelled():
            with self.notification_lock:
                if self.wakeup is not None:
                    self.wakeup()

    def shutdown(self, *, wait=False, cancel_futures=True):
        with self.notification_lock:
            self.wakeup = None
        self.executor.shutdown(wait=wait, cancel_futures=cancel_futures)
