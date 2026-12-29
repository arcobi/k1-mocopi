import os
from pathlib import Path

import numpy as np
import pytest

from k1_motion.adapters import Bvh, BVH_BASIS, BVH_MAPS
from k1_motion.gmr_soma import load_lafan, build_core
from k1_motion.robot import K1Model


SOURCE = Path(os.environ.get("K1_DATA_ROOT", "data")) / "raw/lafan1/walk1_subject1.bvh"
UPSTREAM = Path(os.environ.get("K1_GMR_ROOT", "third_party/GMR"))


def test_lafan_explicit_dialect_preserves_positions_and_source_clock():
    if not SOURCE.is_file():
        pytest.skip(f"requires local LAFAN1 source: {SOURCE}")
    raw = Bvh.load(SOURCE)
    xyz, _ = raw.fk(translation_mode="replace")
    ids = [raw.names.index(name) for name in BVH_MAPS["lafan1"]]
    expected = BVH_BASIS.apply(xyz[0, ids] * 0.01)
    motion = load_lafan(SOURCE)
    np.testing.assert_allclose(motion.positions[0], expected, atol=1e-12)
    assert motion.times[-1] == pytest.approx((len(raw.values) - 1) * raw.dt)
    assert np.linalg.det(motion.frames[0]["pelvis"][1].as_matrix()) == pytest.approx(1)
    assert set(motion.frames[0]) == set(motion.scales)


def test_lafan_loader_rejects_soma_dummy_root():
    soma = (
        Path(os.environ.get("K1_DATA_ROOT", "data"))
        / "bones-seed/soma_proportional/bvh/230905/walk_ff_loop_360_R_normal_pace_001__A446.bvh"
    )
    if not soma.is_file():
        pytest.skip(f"requires local SOMA fixture: {soma}")
    with pytest.raises(ValueError, match="LAFAN"):
        load_lafan(str(soma))


def test_exact_k1_lafan_retarget_roundtrip_and_causal_velocity(tmp_path):
    if not SOURCE.is_file() or not UPSTREAM.is_dir():
        pytest.skip("requires local LAFAN1 source and pinned GMR checkout")
    robot = K1Model()
    core = build_core(
        SOURCE,
        robot,
        UPSTREAM,
        tmp_path / "bridge",
        dict(
            id="lafan-canary",
            split="train",
            capture_group="lafan1/walk1",
            source_motion_id="lafan1/walk1_subject1",
        ),
        max_seconds=0.2,
        source_format="lafan1",
    )
    assert core.metadata["source_format"] == "lafan1"
    assert "LAFAN" in core.metadata["anatomical_adapter"]
    assert core.metadata["source_motion_id"] == "lafan1/walk1_subject1"
    assert core.metadata["model_signature"] == robot.signature
    assert np.isfinite(core.values["joint_position"]).all()
    assert np.all(core.values["joint_position"] >= robot.limits[:, 0] - 1e-6)
    assert np.all(core.values["joint_position"] <= robot.limits[:, 1] + 1e-6)
    np.testing.assert_allclose(
        core.values["joint_velocity"][1:], np.diff(core.values["joint_position"], axis=0) / 0.02
    )
    assert (core.source_times <= core.times + 1e-12).all()
    core.save(tmp_path / "lafan.npz")
    from k1_motion.contracts import MotionClip

    np.testing.assert_array_equal(
        MotionClip.load(tmp_path / "lafan.npz").values["joint_position"], core.values["joint_position"]
    )


def test_unknown_retarget_source_format_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="source format"):
        build_core(
            SOURCE,
            None,
            UPSTREAM,
            tmp_path / "bridge",
            dict(id="bad"),
            max_seconds=0.1,
            source_format="guess",
        )
