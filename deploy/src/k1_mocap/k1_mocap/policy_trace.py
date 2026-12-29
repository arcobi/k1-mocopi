"""Optional per-inference diagnostics; disk recording belongs to rosbag."""

from k1_mocap_interfaces.msg import PolicyTrace
import numpy as np


class PolicyTracer:
    def __init__(self, publish, report_error):
        self.publish, self.report_error = publish, report_error
        self.sequence, self.dropped = 0, 0
        self.pending = None

    def capture(self, now, feedback_age, generation, reference_sequence, state, previous, history):
        self.sequence += 1
        self.pending = (
            self.sequence,
            now,
            feedback_age,
            generation,
            reference_sequence,
            np.array(state, dtype=np.float32, copy=True),
            np.array(previous, dtype=np.float32, copy=True),
            np.array(history, dtype=np.float32, copy=True),
        )

    def finish(self, stamp, now, phase, outcome, result, commanded):
        pending, self.pending = self.pending, None
        if pending is None:
            return
        try:
            seq, start, age, generation, reference, state, previous, history = pending
            msg = PolicyTrace(
                observation=state,
                previous_action=previous,
                history=history,
                commanded_position=np.array(commanded, dtype=np.float32, copy=True),
            )
            msg.header.stamp, msg.header.frame_id = stamp, "k1_joint_order"
            msg.sequence, msg.generation, msg.reference_sequence = seq, generation, reference
            msg.submitted_monotonic_s, msg.completed_monotonic_s = float(start), float(now)
            msg.feedback_age_ms, msg.worker_ms = float(age * 1000), float((now - start) * 1000)
            msg.phase, msg.outcome, msg.has_result = phase, outcome, result is not None
            if result is not None:
                desired, action, graph_duration = result
                msg.proposed_position = np.array(desired, dtype=np.float32, copy=True)
                msg.normalized_action = np.array(action, dtype=np.float32, copy=True)
                msg.graph_ms = float(graph_duration * 1000)
            msg.dropped_traces = self.dropped
            self.publish(msg)
        except Exception as exc:
            self.dropped += 1
            if self.dropped == 1 or self.dropped % 50 == 0:
                self.report_error(f"Policy trace dropped ({self.dropped}): {exc}")
