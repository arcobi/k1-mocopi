"""Full UFO replay validation and fixed source mixture sequences."""

import copy
import pytest
import torch
from k1_motion.ufo_replay import CompactReplay, MotionReplay
from k1_motion.ufo_rewards import AUX_NAMES


def compact(n=2, value=0.0):
    return {
        k: torch.full((n, d), value)
        for k, d in [("state", 50), ("privileged_state", 343), ("last_action", 22)]
    }


def transition(value, n=2, done=False):
    return dict(
        observation=compact(n, value),
        action=torch.full((n, 22), value),
        z=torch.full((n, 256), value),
        next=dict(
            observation=compact(n, value + 0.5),
            terminated=torch.full((n, 1), done),
            truncated=torch.zeros(n, 1, dtype=torch.bool),
        ),
        aux_rewards={key: torch.zeros(n, 1) for key in AUX_NAMES},
    )


def test_replay_restore_exact_and_bad_shapes_fail_before_mutation():
    r = CompactReplay(16, 2, 3, "cpu")
    for t in range(6):
        r.extend(transition(float(t)))
    state = copy.deepcopy(r.state_dict())
    restored = CompactReplay(16, 2, 3, "cpu")
    restored.load_state_dict(state)
    torch.manual_seed(7)
    a = r.sample(16)
    torch.manual_seed(7)
    b = restored.sample(16)
    for k in a["observation"]:
        assert torch.equal(a["observation"][k], b["observation"][k])
    bad = transition(20.0)
    bad["action"] = torch.zeros(2, 21)
    before = r.total_ticks
    with pytest.raises(ValueError):
        r.extend(bad)
    assert r.total_ticks == before
    invalid = copy.deepcopy(state)
    invalid["num_envs"] = 3
    with pytest.raises(ValueError):
        restored.load_state_dict(invalid)


def test_motion_replay_sequences_never_cross_clips_and_sample_uniform_time():
    clips = [dict(observation=compact(260, float(i)), source=i // 2, id=str(i)) for i in range(4)]
    replay = MotionReplay(clips, seq_length=8, device="cpu")
    torch.manual_seed(9)
    draws = replay.sample(8000)
    values = draws["observation"]["state"][:, 0].reshape(-1, 8)
    assert (values == values[:, :1]).all()
    assert abs((values[:, 0] < 2).float().mean().item() - 0.5) < 0.035
    with pytest.raises(ValueError):
        replay.sample(1024, seq_length=250)
    with pytest.raises(ValueError):
        replay.sample(500, seq_length=261)
    with pytest.raises(ValueError):
        MotionReplay([dict(observation=compact(1, 0.0), source=0, id="too-short")])
