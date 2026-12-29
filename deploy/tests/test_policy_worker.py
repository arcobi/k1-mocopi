from threading import Event, get_native_id
from time import monotonic

from k1_mocap.policy_worker import PolicyWorker


def test_worker_warms_and_infers_on_the_same_thread_and_signals_after_finishing():
    ready = Event()
    worker = PolicyWorker(ready.set)
    try:
        warmed = worker.initialize(get_native_id)
        submitted = monotonic()
        future = worker.submit(get_native_id)
        assert ready.wait(1.0)
        assert future.done() and future.result() == warmed
        assert (
            submitted
            <= future.timing.submitted
            <= future.timing.started
            <= future.timing.finished
            <= monotonic()
        )
        assert future.result() != get_native_id()
    finally:
        worker.shutdown(wait=True)
