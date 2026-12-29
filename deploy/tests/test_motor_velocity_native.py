"""Failure cases: stale/invalid epochs, output aliasing, cross-axis coupling,
wrong units, silent Python fallback, and numerical drift from the tested model.
The native fixture also checks allocation-free updates and non-disruptive sample rejection.
"""

from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module", autouse=True)
def build(tmp_path_factory):
    import motor_velocity

    library = tmp_path_factory.mktemp("native-velocity") / "libk1_motor_velocity.so"
    subprocess.run(["bash", str(ROOT / "scripts/build_motor_velocity.sh"), str(library)], check=True)
    previous = motor_velocity.LIBRARY
    motor_velocity.LIBRARY = library
    yield
    motor_velocity.LIBRARY = previous


def test_native_matches_previous_estimator_on_causal_jittered_signal():
    from motor_velocity import EncoderVelocity

    rng = np.random.default_rng(307)
    estimator = EncoderVelocity(40)
    previous = None
    velocity = np.zeros(22)
    timestamp = 0
    for _ in range(3000):
        elapsed = int(rng.integers(1500000, 2500001))
        dt = elapsed * 1e-9
        timestamp += elapsed
        now = timestamp * 1e-9
        position = rng.normal(size=22) * 0.0001 + np.sin(now * np.arange(1, 23)) * 0.03
        if previous is not None:
            velocity += -np.expm1(-2 * np.pi * 40 * dt) * ((position - previous) / dt - velocity)
        estimator.observe(now, position)
        np.testing.assert_allclose(estimator.velocity, velocity, atol=1e-10, rtol=1e-9)
        previous = position.copy()
    assert estimator.ready


def test_constant_ramp_units_axis_isolation_and_input_ownership():
    from motor_velocity import EncoderVelocity

    with EncoderVelocity(40) as estimator:
        speed = np.arange(22) * 0.2
        position = np.zeros(22)
        estimator.observe(0.0, position)
        assert not estimator.ready
        position[:] = 999
        for tick in range(1, 101):
            estimator.observe(tick * 0.002, speed * tick * 0.002)
        np.testing.assert_allclose(estimator.velocity, speed, atol=1e-10)
        assert estimator.ready
    assert estimator.observe(0.202, speed * 0.202) == -1
    estimator.close()


@pytest.mark.parametrize("bad_time", [0.002, 0.001, float("nan"), float("inf"), -0.1, 1e300])
def test_invalid_timestamps_reject_without_a_silent_fallback(bad_time):
    from motor_velocity import EncoderVelocity

    with EncoderVelocity(40) as estimator:
        estimator.observe(0.0, np.zeros(22))
        estimator.observe(0.002, np.ones(22) * 0.002)
        held = estimator.velocity.copy()
        assert estimator.observe(bad_time, np.zeros(22)) == -1
        np.testing.assert_array_equal(estimator.velocity, held)
        assert not estimator.ready
        assert estimator.observe(0.004, np.ones(22) * 0.004) == 1


def test_gap_reanchors_without_zeroing_and_recovers_on_next_sample():
    from motor_velocity import EncoderVelocity

    with EncoderVelocity(40) as estimator:
        estimator.observe(0.0, np.zeros(22))
        estimator.observe(0.002, np.ones(22) * 0.002)
        held = estimator.velocity.copy()
        assert estimator.observe(0.030, np.ones(22) * 0.030) == 2
        np.testing.assert_array_equal(estimator.velocity, held)
        assert not estimator.ready
        assert estimator.observe(0.032, np.ones(22) * 0.032) == 1
        assert np.all(estimator.velocity > held)
        assert np.all(estimator.velocity < 1)
        estimator.reset()
        assert estimator.observe(0.034, np.ones(22) * 0.034) == 0
        np.testing.assert_array_equal(estimator.velocity, 0)


@pytest.mark.parametrize("cutoff", [0, -1, float("nan"), float("inf"), 250])
def test_invalid_configuration_rejected(cutoff):
    from motor_velocity import EncoderVelocity

    with pytest.raises(ValueError):
        EncoderVelocity(cutoff)


def test_native_fault_and_allocation_contract(tmp_path):
    source = ROOT / "tests/native_motor_velocity.cpp"
    for flags, name in [
        (["-O3"], "release"),
        (["-O1", "-g", "-fsanitize=undefined", "-fno-sanitize-recover=all"], "ubsan"),
    ]:
        binary = tmp_path / name
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                *flags,
                "-I" + str(ROOT / "native"),
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
        )
        subprocess.run([str(binary)], check=True)
