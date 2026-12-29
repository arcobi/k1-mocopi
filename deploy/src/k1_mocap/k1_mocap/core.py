"""ROS-independent numerical contracts and explicit control ownership."""

from collections import deque
import numpy as np


DEFAULT_HANDOVER_ERROR_RAD = 2.0
CONTROL_PERIOD_S = 0.020
POLICY_DEADLINE_S = 0.040
POLICY_TIMEOUT_S = 0.100
GPU_POLICY_TIMEOUT_S = 0.150
POLICY_TARGET_TIMEOUT_FAULT = "Policy worker stopped producing targets"


def validate_vector(value, size):
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Expected {size} finite values, got {result.shape}")
    return result


class ActorHistory:
    def __init__(self, length=4):
        self.frames = np.zeros((length, 72), np.float32)

    def reset(self):
        self.frames.fill(0)

    def before_and_push(self, state, action):
        state, action = validate_vector(state, 50), validate_vector(action, 22)
        result = np.concatenate(
            [self.frames[:, a:b].reshape(-1) for a, b in ((50, 72), (47, 50), (0, 22), (22, 44), (44, 47))]
        )
        self.frames[1:] = self.frames[:-1].copy()
        self.frames[0, :50], self.frames[0, 50:] = state, action
        return result


class ReferenceBuffer:
    def __init__(self, delay_s=0.400, dt=0.020, max_gap_s=0.050):
        self.dt = float(dt)
        self.delay_s = float(delay_s)
        self.max_gap_s = float(max_gap_s)
        if not self.dt <= self.max_gap_s <= 0.150:
            raise ValueError("Reference interpolation gap must be between one sample and 150 ms")
        self.count = 8
        if not np.isclose(self.dt, 0.020) or not 0.160 <= self.delay_s <= 0.400:
            raise ValueError("Playback delay must be 160–400 ms; policy requires eight 20 ms frames")
        self.samples = deque(maxlen=256)

    def reset(self):
        self.samples.clear()

    def push(self, stamp, state, privileged):
        if not np.isfinite(stamp):
            raise ValueError("Nonfinite reference timestamp")
        state, privileged = validate_vector(state, 50), validate_vector(privileged, 343)
        if self.samples:
            gap = stamp - self.samples[-1][0]
            if gap <= 0:
                raise ValueError("Reference timestamps must increase")
        self.samples.append((stamp, state.copy(), privileged.copy()))

    def window(self, now=None):
        if len(self.samples) < self.count + 1:
            return None
        times = np.array([s[0] for s in self.samples])
        # Interpolate on an exact 50 Hz clock; mocopi may arrive at 60 Hz.
        anchor = (times[-1] if now is None else float(now)) - self.delay_s
        if not np.isfinite(anchor):
            raise ValueError("Nonfinite playback timestamp")
        if anchor < times[0] - 1e-7:
            return None
        requested = anchor + np.arange(1, self.count + 1) * self.dt
        if requested[-1] > times[-1] + 1e-7:
            return None
        # Retain earlier valid coverage when a later source gap arrives. Never
        # synthesize a policy horizon that spans a disallowed source gap.
        spans = (times[:-1] < requested[-1] - 1e-7) & (times[1:] > anchor + 1e-7)
        if np.any(np.diff(times)[spans] > self.max_gap_s + 1e-7):
            return None
        values = np.stack([np.r_[s[1], s[2]] for s in self.samples])
        upper = np.clip(np.searchsorted(times, requested, side="right"), 1, len(times) - 1)
        lower = upper - 1
        fraction = ((requested - times[lower]) / (times[upper] - times[lower]))[:, None]
        interpolated = (values[lower] + fraction * (values[upper] - values[lower])).astype(np.float32)
        return float(anchor), interpolated[:, :50], interpolated[:, 50:]


class Supervisor:
    ACTIVE = {"warming", "switching_custom", "neutral", "live", "switching_stand"}

    def __init__(
        self,
        *,
        warmup_s=0.5,
        warmup_frames=25,
        state_timeout=0.1,
        reference_timeout=1.0,
        policy_deadline=POLICY_DEADLINE_S,
        policy_timeout=None,
        max_handover_error=DEFAULT_HANDOVER_ERROR_RAD,
        mode_timeout=2.0,
        allow_isolated_spikes=False,
    ):
        self.warmup_s, self.warmup_frames = warmup_s, warmup_frames
        self.state_timeout, self.reference_timeout = state_timeout, reference_timeout
        default_timeout = GPU_POLICY_TIMEOUT_S if allow_isolated_spikes else POLICY_TIMEOUT_S
        self.policy_deadline = policy_deadline
        self.policy_timeout = default_timeout if policy_timeout is None else policy_timeout
        self.allow_isolated_spikes = allow_isolated_spikes
        self.max_handover_error, self.mode_timeout = max_handover_error, mode_timeout
        self.phase, self.observed_mode, self.goal = "stand", -1, "neutral"
        self.fault, self.mode_request = "", None
        self.notice = ""
        self.last_state = self.last_reference = self.last_policy = -float("inf")
        self.session, self.sequence = None, -1
        self.warm_started, self.frames = 0.0, 0
        self.transition_started = None

    @property
    def vendor_warmup(self):
        return self.phase == "warming" and self.observed_mode == 1

    def state_received(self, now):
        self.last_state = now

    def reference_received(self, now, session, sequence):
        if not session or sequence < 0:
            return False
        if self.session is not None and session != self.session:
            if self.phase == "live":
                self.phase = "neutral"
                self.notice = (
                    "Reference publisher changed; using local policy Neutral. Select Live to resume."
                )
            self.sequence = -1
        if sequence <= self.sequence:
            return False
        self.session, self.sequence, self.last_reference = session, sequence, now
        return True

    def request(self, command, now):
        if command == "damping":
            self.notice = ""
            self.phase, self.mode_request = "damping", 0
            self.transition_started = now
            return True
        if command == "stand":
            self.notice = ""
            self.phase, self.mode_request = "switching_stand", 1
            self.transition_started = now
            return True
        if command not in {"neutral", "live"} or self.phase in {"fault", "damping", "switching_stand"}:
            return False
        if now - self.last_state > self.state_timeout:
            return False
        if command == "live" and now - self.last_reference > self.reference_timeout:
            return False
        if self.observed_mode == 3 and self.phase in {"live", "neutral"}:
            self.phase = command
            self.notice = ""
            return True
        if self.observed_mode != 1:
            return False
        self.goal, self.phase, self.fault = command, "warming", ""
        self.notice = ""
        self.warm_started, self.frames, self.last_policy = now, 0, now
        return True

    def observe_mode(self, mode):
        self.observed_mode = mode
        if mode == 0:
            if self.phase != "fault":
                self.phase = "damping"
            self.mode_request = None
            self.transition_started = None
        elif mode == 1 and self.phase == "switching_stand":
            self.phase, self.fault, self.mode_request = "stand", "", None
            self.transition_started = None
        elif mode == 3 and self.phase == "switching_custom":
            self.phase, self.mode_request = self.goal, None
            self.transition_started = None
        elif self.phase in {"live", "neutral"} and mode != 3:
            self.fail(f"Unexpected vendor mode {mode}")

    def mode_failed(self, reason):
        self.fail(reason)

    def fail(self, reason):
        self.phase, self.fault, self.mode_request = "fault", reason, 0
        self.notice = ""
        self.transition_started = None

    def retry_late_stand_proposal(self, custom_requested):
        return self.vendor_warmup or (
            self.allow_isolated_spikes
            and self.phase == "switching_custom"
            and self.observed_mode == 1
            and not custom_requested
        )

    def policy_result(self, now, *, duration_s, target_error, handover=False, custom_requested=False):
        if self.phase not in self.ACTIVE:
            return False
        valid_duration = np.isfinite(duration_s) and duration_s >= 0
        tolerate = self.allow_isolated_spikes and (
            self.phase in {"neutral", "live"} or (self.phase == "switching_custom" and custom_requested)
        )
        if not valid_duration or (not tolerate and duration_s > self.policy_deadline):
            if valid_duration and self.retry_late_stand_proposal(custom_requested):
                self.phase, self.mode_request, self.transition_started = "warming", None, None
                self.frames = 0
                self.warm_started = self.last_policy = now
                self.notice = (
                    "Policy warming under vendor Stand; slow proposal discarded, restarting qualification"
                )
                return False
            self.fail(f"Inference missed the {self.policy_deadline * 1000:g} ms deadline")
            return False
        if (
            handover or self.phase in {"warming", "switching_custom"}
        ) and target_error > self.max_handover_error:
            self.fail("Policy target exceeds the stand-to-custom handover limit")
            return False
        self.last_policy = now
        if self.phase == "warming":
            self.notice = ""
            self.frames += 1
            if now - self.warm_started >= self.warmup_s and self.frames >= self.warmup_frames:
                self.phase, self.mode_request = "switching_custom", 3
                self.transition_started = now
        return True

    def check(self, now):
        if self.phase in self.ACTIVE:
            if now - self.last_state > self.state_timeout:
                self.fail("Measured state is stale")
            elif self.vendor_warmup and now - self.last_policy > 5.0:
                self.phase = "stand"
                self.frames = 0
                self.notice = (
                    "Policy warm-up stalled; keeping vendor Stand. Retry Neutral when the backend is ready."
                )
            elif (
                not self.vendor_warmup
                and self.phase != "switching_stand"
                and now - self.last_policy > self.policy_timeout
            ):
                self.fail(POLICY_TARGET_TIMEOUT_FAULT)
            elif self.phase == "live" and now - self.last_reference > self.reference_timeout:
                self.phase = "neutral"
                self.notice = (
                    "Mocopi reference lost; returning to local policy Neutral. Select Live to resume."
                )
        if self.transition_started is not None and now - self.transition_started > self.mode_timeout:
            self.fail("Robot mode transition timed out")

    @property
    def infer(self):
        return self.phase in self.ACTIVE

    @property
    def writes(self):
        return self.phase in self.ACTIVE | {"damping", "fault"}
