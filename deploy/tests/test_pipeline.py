"""Failure-first checks for the distributed policy/control contract."""

import numpy as np
import pytest

from k1_mocap.core import Supervisor, ReferenceBuffer, ActorHistory, validate_vector


def ready(now=0.0):
    control = Supervisor(warmup_s=0.5, warmup_frames=3)
    control.observe_mode(1)
    control.state_received(now)
    return control


def warm(control):
    assert control.request("neutral", 0.0)
    for now in (0.0, 0.25, 0.5):
        control.state_received(now)
        control.policy_result(now, duration_s=0.005, target_error=0.1)
    assert control.mode_request == 3
    assert control.phase == "switching_custom"
    control.observe_mode(3)
    assert control.phase == "neutral"


def test_stand_neutral_custom_live_neutral_stand_and_damping():
    c = ready()
    warm(c)
    c.reference_received(0.5, "session", 1)
    assert c.request("live", 0.5)
    assert c.phase == "live"
    assert c.request("neutral", 0.5)
    assert c.phase == "neutral"
    assert c.request("stand", 0.5)
    assert c.mode_request == 1
    assert c.phase == "switching_stand"
    c.observe_mode(1)
    assert c.phase == "stand"
    assert c.request("damping", 0.5)
    assert c.mode_request == 0
    assert c.phase == "damping"
    assert not c.request("live", 0.5)
    c.observe_mode(0)
    c.check(3.0)
    assert c.phase == "damping"


def test_missing_state_and_vendor_mode_refuse_entry():
    c = Supervisor()
    assert not c.request("neutral", 0.0)
    c.state_received(0.0)
    c.observe_mode(2)
    assert not c.request("neutral", 0.0)
    c.observe_mode(1)
    assert not c.request("neutral", 1.0)


def test_stale_live_reference_returns_to_local_neutral_without_auto_resume():
    c = ready()
    warm(c)
    c.reference_received(0.5, "session", 1)
    assert c.request("live", 0.5)
    for now in (0.7, 1.49):
        c.state_received(now)
        c.last_policy = now
        c.check(now)
        assert c.phase == "live"
    c.state_received(1.502)
    c.last_policy = 1.502
    c.check(1.502)
    assert c.phase == "neutral"
    assert c.mode_request is None
    assert "reference" in c.notice.lower()
    c.reference_received(1.502, "session", 2)
    assert c.phase == "neutral"
    assert c.request("live", 1.502)
    assert not c.notice


def test_reference_outage_does_not_hide_local_policy_or_state_failure():
    for stale_state in (True, False):
        c = ready()
        warm(c)
        c.reference_received(0.5, "session", 1)
        assert c.request("live", 0.5)
        if not stale_state:
            c.state_received(0.7)
        c.check(0.7)
        assert c.phase == "fault" and c.mode_request == 0


def test_new_sender_selects_neutral_and_requires_explicit_live_reentry():
    c = ready()
    warm(c)
    assert c.reference_received(0.5, "session", 4)
    assert c.request("live", 0.5)
    assert not c.reference_received(0.6, "session", 4)
    assert c.last_reference == 0.5
    assert c.reference_received(0.6, "other", 0)
    assert c.phase == "neutral"
    assert c.mode_request is None and not c.fault
    assert "publisher changed" in c.notice.lower()
    assert (c.session, c.sequence) == ("other", 0)
    assert c.reference_received(0.62, "other", 1)
    assert not c.reference_received(0.63, "other", 1)
    assert c.last_reference == 0.62 and c.phase == "neutral"
    c.state_received(0.64)
    assert c.request("live", 0.64)
    assert c.phase == "live" and not c.notice


@pytest.mark.parametrize("problem", ["state", "policy", "fault", "damping"])
def test_source_replacement_does_not_bypass_local_faults(problem):
    c = ready()
    warm(c)
    c.reference_received(0.5, "old", 1)
    assert c.request("live", 0.5)
    if problem == "fault":
        c.fail("existing fault")
    elif problem == "damping":
        c.request("damping", 0.5)
    elif problem == "state":
        c.last_policy = 0.7
    else:
        c.state_received(0.7)
    c.reference_received(0.7, "new", 0)
    c.check(0.7)
    assert c.phase == ("damping" if problem == "damping" else "fault")
    assert c.mode_request == 0


def test_stale_state_and_target_jump_prevent_custom():
    for reason in ("state", "jump"):
        c = ready()
        assert c.request("neutral", 0)
        if reason == "state":
            c.check(0.2)
        else:
            c.policy_result(0, duration_s=0.001, target_error=2.5)
        assert c.phase == "fault"
        assert c.mode_request == 0


def test_external_damping_and_rpc_failure_are_latched():
    c = ready()
    warm(c)
    c.observe_mode(0)
    assert c.phase == "damping"
    assert not c.request("neutral", 0.5)
    assert c.request("stand", 0.5)
    c.mode_failed("RPC timeout")
    assert c.phase == "fault"
    assert "RPC timeout" in c.fault


def test_history_matches_training_field_order_and_is_causal():
    history = ActorHistory(4)
    state = np.arange(50, dtype=np.float32)
    action = np.arange(22, dtype=np.float32) + 100
    assert not history.before_and_push(state, action).any()
    got = history.before_and_push(state + 1, action + 1)
    assert got.shape == (288,)
    assert np.array_equal(got[:22], action)
    assert np.array_equal(got[88:91], state[47:50])
    assert np.array_equal(got[100:122], state[:22])


def test_reference_buffer_delays_400ms_without_changing_trained_horizon():
    buffer = ReferenceBuffer()
    for i in range(21):
        buffer.push(i * 0.02, np.full(50, i), np.full(343, i))
    assert buffer.window(now=0.38) is None
    result = buffer.window(now=0.4)
    assert result is not None
    anchor, state, privileged = result
    assert anchor == pytest.approx(0)
    assert state.shape == (8, 50)
    assert privileged.shape == (8, 343)
    assert np.array_equal(state[:, 0], np.arange(1, 9))
    # During a receive pause, consume buffered future samples rather than
    # repeat a frozen window. No unseen future sample may be extrapolated.
    assert buffer.window(now=0.60)[0] == pytest.approx(0.20)
    assert buffer.window(now=0.64)[1][-1, 0] == pytest.approx(20)
    assert buffer.window(now=0.66) is None


def test_playout_preserves_earlier_coverage_but_never_interpolates_large_gaps():
    buffer = ReferenceBuffer()
    for i in range(21):
        buffer.push(i * 0.02, np.full(50, i), np.full(343, i))
    buffer.push(0.6, np.full(50, 30), np.full(343, 30))
    assert buffer.window(now=0.4) is not None
    assert buffer.window(now=0.8) is None
    buffer.reset()
    assert buffer.window(now=1.0) is None


def test_delay_contract_rejects_invalid_configuration():
    for delay, dt in ((0.1, 0.02), (0.401, 0.02), (0.4, 0.05), (float("nan"), 0.02)):
        with pytest.raises(ValueError):
            ReferenceBuffer(delay_s=delay, dt=dt)


def test_buffer_rejects_bad_timestamps_gaps_and_shapes():
    buffer = ReferenceBuffer()
    buffer.push(1, np.zeros(50), np.zeros(343))
    with pytest.raises(ValueError):
        buffer.push(1, np.zeros(50), np.zeros(343))
    buffer.push(2, np.zeros(50), np.zeros(343))
    assert buffer.window() is None
    for value in (np.zeros(21), np.full(22, np.nan), np.full(22, np.inf)):
        with pytest.raises(ValueError):
            validate_vector(value, 22)


def test_default_worker_deadline_accepts_40ms_and_rejects_above_it():
    for duration, accepted in ((0.02, True), (0.03, True), (0.04, True), (0.040001, False)):
        c = Supervisor()
        c.phase = "neutral"
        c.policy_result(1.0, duration_s=duration, target_error=0.0)
        assert (c.phase == "neutral") == accepted
        if accepted:
            assert c.last_policy == 1.0


def test_handover_guard_accepts_200_and_rejects_larger_proposal():
    for error, accepted in (
        (0.4, True),
        (0.8, True),
        (1.0, True),
        (1.25, True),
        (2.0, True),
        (2.00001, False),
    ):
        c = Supervisor()
        c.phase = "warming"
        c.policy_result(0.01, duration_s=0.006, target_error=error)
        assert (c.phase != "fault") == accepted
