"""Lossless full-observation replay sharded across GPUs; causal history rebuilt."""

import torch
from .ufo_observations import SIZES, history_features


def _sample_observation(storage, rows, prefix=""):
    return {k: storage[prefix + k][rows] for k in SIZES if prefix + k in storage}


class CompactReplay:
    version = "k1-ufo-full-replay-v3"

    def __init__(
        self, capacity, num_envs, history=4, device="cuda", *, aux_rewards=None, secondary_device=None
    ):
        from .ufo_rewards import AUX_NAMES

        if num_envs < 1 or history < 1 or capacity % num_envs or capacity // num_envs < history + 2:
            raise ValueError("Replay capacity must contain complete world ticks and history")
        self.capacity, self.num_envs, self.history = capacity, num_envs, history
        self.device = torch.device(device)
        self.length = capacity // num_envs
        self.aux_rewards = tuple(AUX_NAMES if aux_rewards is None else aux_rewards)
        if self.aux_rewards != AUX_NAMES:
            raise ValueError("Full FB replay requires upstream auxiliary terms")
        self.total_ticks = 0
        self.shards = []
        split = num_envs if secondary_device is None else max(1, min(num_envs - 1, round(num_envs * 0.55)))
        layout = [(0, split, self.device)]
        if split < num_envs:
            layout.append((split, num_envs - split, torch.device(secondary_device)))
        shapes = dict(
            SIZES,
            **{"next_" + k: v for k, v in SIZES.items()},
            action=22,
            z=256,
            **{key: 1 for key in self.aux_rewards},
        )
        for start, count, owner in layout:
            storage = {
                key: torch.zeros(self.length, count, size, device=owner) for key, size in shapes.items()
            }
            ends = {
                key: torch.zeros(self.length, count, 1, device=owner, dtype=torch.bool)
                for key in ("terminated", "truncated")
            }
            self.shards.append(
                dict(
                    start=start,
                    count=count,
                    device=owner,
                    storage=storage,
                    ends=ends,
                    episodes=torch.zeros(self.length, count, device=owner, dtype=torch.long),
                    current_episode=torch.zeros(count, device=owner, dtype=torch.long),
                )
            )

    @property
    def allocated_bytes(self):
        return sum(
            v.numel() * v.element_size()
            for s in self.shards
            for v in [*s["storage"].values(), *s["ends"].values(), s["episodes"], s["current_episode"]]
        )

    def __len__(self):
        return min(self.total_ticks, self.length) * self.num_envs

    def extend(self, data):
        values = {k: data["observation"][k] for k in SIZES}
        values.update({"next_" + k: data["next"]["observation"][k] for k in SIZES})
        values.update(
            action=data["action"], z=data["z"], **{k: data["aux_rewards"][k] for k in self.aux_rewards}
        )
        ends = {key: data["next"][key] for key in ("terminated", "truncated")}
        for key, value in {**values, **ends}.items():
            expected = self.shards[0]["ends" if key in ends else "storage"][key]
            if (
                value.shape != (self.num_envs, expected.shape[-1])
                or value.dtype != expected.dtype
                or value.device != self.device
            ):
                raise ValueError("Replay tensor contract differs: " + key)
        index = self.total_ticks % self.length
        for shard in self.shards:
            first, last = shard["start"], shard["start"] + shard["count"]
            for key, target in shard["storage"].items():
                target[index].copy_(values[key][first:last].detach())
            for key, target in shard["ends"].items():
                target[index].copy_(ends[key][first:last])
            shard["episodes"][index].copy_(shard["current_episode"])
            shard["current_episode"].add_(
                (shard["ends"]["terminated"][index] | shard["ends"]["truncated"][index]).flatten().long()
            )
        self.total_ticks += 1

    def _local_at(self, shard, ticks, envs):
        device = shard["device"]
        ticks = ticks.to(device)
        envs = (envs.to(device) - shard["start"]).clamp(0, shard["count"] - 1)
        slots = ticks.remainder(self.length)
        storage = shard["storage"]
        obs = _sample_observation(storage, (slots, envs))
        nxt = _sample_observation(storage, (slots, envs), "next_")
        past = ticks[:, None] - torch.arange(1, self.history + 1, device=device)
        previous = past.remainder(self.length)
        valid = (past >= 0) & (
            shard["episodes"][previous, envs[:, None]] == shard["episodes"][slots, envs, None]
        )
        frames = torch.cat(
            (storage["state"][previous, envs[:, None]], storage["last_action"][previous, envs[:, None]]), -1
        )
        frames = torch.where(valid[..., None], frames, 0.0)
        obs["history_actor"] = history_features(frames)
        current = torch.cat((obs["state"], obs["last_action"]), -1)[:, None]
        nxt["history_actor"] = history_features(torch.cat((current, frames[:, :-1]), 1))
        done = shard["ends"]["terminated"][slots, envs] | shard["ends"]["truncated"][slots, envs]
        nxt["history_actor"] = torch.where(done, 0.0, nxt["history_actor"])
        return dict(
            observation=obs,
            action=storage["action"][slots, envs],
            z=storage["z"][slots, envs],
            next=dict(observation=nxt, **{key: value[slots, envs] for key, value in shard["ends"].items()}),
            aux_rewards={key: storage[key][slots, envs] for key in self.aux_rewards},
        )

    def sample_at(self, ticks, envs):
        oldest = max(0, self.total_ticks - self.length)
        lower = oldest + self.history if oldest else 0
        if (
            ticks.ndim != 1
            or envs.shape != ticks.shape
            or ticks.device != self.device
            or envs.device != self.device
        ):
            raise ValueError("Replay indices must be matching device vectors")
        valid = (ticks >= lower) & (ticks < self.total_ticks) & (envs >= 0) & (envs < self.num_envs)
        if self.device.type == "cpu":
            if not bool(valid.all()):
                raise ValueError("Replay history overwritten or index outside live range")
        else:
            torch._assert_async(valid.all(), "Replay history overwritten or index outside live range")

        def merge(left, right, mask):
            if isinstance(left, dict):
                return {key: merge(left[key], right[key], mask) for key in left}
            right = right.to(self.device)
            return torch.where(mask.reshape((-1,) + (1,) * (left.ndim - 1)), right, left)

        result = self._local_at(self.shards[0], ticks, envs)
        for shard in self.shards[1:]:
            result = merge(result, self._local_at(shard, ticks, envs), envs >= shard["start"])
        return result

    def sample(self, batch_size):
        oldest = max(0, self.total_ticks - self.length)
        lower = oldest + self.history if oldest else 0
        if self.total_ticks <= lower:
            raise ValueError("Replay has no intact history")
        return self.sample_at(
            torch.randint(lower, self.total_ticks, (batch_size,), device=self.device),
            torch.randint(self.num_envs, (batch_size,), device=self.device),
        )

    def state_dict(self):
        return dict(
            version=self.version,
            capacity=self.capacity,
            num_envs=self.num_envs,
            history=self.history,
            total_ticks=self.total_ticks,
            shards=[{k: v for k, v in shard.items() if k != "device"} for shard in self.shards],
        )

    def load_state_dict(self, state):
        for key in ("version", "capacity", "num_envs", "history"):
            if state[key] != getattr(self, key):
                raise ValueError("Replay contract mismatch: " + key)
        if (
            len(state["shards"]) != len(self.shards)
            or type(state["total_ticks"]) is not int
            or state["total_ticks"] < 0
        ):
            raise ValueError("Replay layout or clock mismatch")
        for shard, saved in zip(self.shards, state["shards"]):
            if (shard["start"], shard["count"]) != (saved["start"], saved["count"]):
                raise ValueError("Replay shard differs")
            for group in ("storage", "ends"):
                if shard[group].keys() != saved[group].keys():
                    raise ValueError("Replay fields differ")
                for key, target in shard[group].items():
                    source = saved[group][key]
                    if source.shape != target.shape or source.dtype != target.dtype:
                        raise ValueError("Replay tensor differs")
            for key in ("episodes", "current_episode"):
                if saved[key].shape != shard[key].shape or saved[key].dtype != shard[key].dtype:
                    raise ValueError("Replay episode tensor differs")
        for shard, saved in zip(self.shards, state["shards"]):
            for group in ("storage", "ends"):
                for key, target in shard[group].items():
                    target.copy_(saved[group][key])
            for key in ("episodes", "current_episode"):
                shard[key].copy_(saved[key])
        self.total_ticks = state["total_ticks"]


class MotionReplay:
    """Uniform admitted windows, followed by a uniform start inside each window."""

    def __init__(self, clips, seq_length=8, device="cpu"):
        if not clips or seq_length < 1:
            raise ValueError("Invalid motion replay sources or sequence length")
        self.device, self.seq_length = torch.device(device), seq_length
        self.sampling = "uniform_reference_window_v1"
        self.sources = torch.tensor([c["source"] for c in clips], device=device, dtype=torch.long)
        if any(not isinstance(c["source"], int) or c["source"] < 0 for c in clips):
            raise ValueError("Invalid reference source index")
        self.lengths = torch.tensor([len(c["observation"]["state"]) for c in clips], device=device)
        if bool((self.lengths < 2).any()):
            raise ValueError("Every reference needs at least one transition")
        self.clip_lengths = [len(c["observation"]["state"]) for c in clips]
        self.clip_sources = [c["source"] for c in clips]
        windows = torch.bincount(self.sources).float()
        self.weights = windows / windows.sum()
        self.source_weights = self.weights.tolist()
        self.offsets = torch.cat(
            (torch.zeros(1, device=device, dtype=torch.long), self.lengths.cumsum(0)[:-1])
        )
        self.storage = {
            key: torch.cat([c["observation"][key] for c in clips]).to(device)
            for key in ("state", "privileged_state")
        }
        self.reset_states = (
            torch.cat([c["reset_state"] for c in clips]).to(device)
            if all("reset_state" in c for c in clips)
            else None
        )
        self.identity = [(c["id"], c["source"], len(c["observation"]["state"])) for c in clips]
        self._sampling_probabilities = {}

    def _probabilities(self, length):
        if length in self._sampling_probabilities:
            return self._sampling_probabilities[length]
        if length < 1:
            raise ValueError("Positive sequence length required")
        available = (self.lengths > length).float()
        if not bool(available.sum() > 0):
            raise ValueError("No reference has a complete sequence")
        probabilities = available / available.sum()
        self._sampling_probabilities[length] = probabilities
        return probabilities

    def sample(self, batch_size, seq_length=None):
        length = self.seq_length if seq_length is None else seq_length
        if length < 1 or batch_size < length or batch_size % length:
            raise ValueError("Motion batch must contain complete sequences")
        probabilities = self._probabilities(length)
        indices = torch.multinomial(probabilities, batch_size // length, replacement=True)
        starts = (torch.rand(len(indices), device=self.device) * (self.lengths[indices] - length)).long()
        rows = (
            self.offsets[indices, None] + starts[:, None] + torch.arange(length, device=self.device)
        ).flatten()
        return dict(
            observation=_sample_observation(self.storage, rows),
            next=dict(observation=_sample_observation(self.storage, rows + 1)),
        )

    def sample_resets(self, count):
        if self.reset_states is None:
            raise ValueError("Motion replay has no reference reset states")
        indices = torch.multinomial(self._probabilities(1), count, replacement=True)
        ticks = torch.rand(count, device=self.device) * (self.lengths[indices] - 1)
        lower = ticks.floor().long()
        fraction = (ticks - lower)[:, None]
        a = self.reset_states[self.offsets[indices] + lower]
        b = self.reset_states[self.offsets[indices] + (lower + 1).minimum(self.lengths[indices] - 1)]
        b = b.clone()
        b[:, 3:7] *= torch.where((a[:, 3:7] * b[:, 3:7]).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        values = a * (1 - fraction) + b * fraction
        values[:, 3:7] = torch.nn.functional.normalize(values[:, 3:7], dim=-1)
        return (
            dict(
                root_position=values[:, :3],
                root_orientation=values[:, 3:7],
                joint_position=values[:, 7:29],
                root_velocity=values[:, 29:35],
                joint_velocity=values[:, 35:],
            ),
            indices,
            ticks * 0.02,
        )

    def state_dict(self):
        return dict(identity=self.identity, weights=self.weights, sampling=self.sampling)

    def load_state_dict(self, state):
        if (
            state.get("sampling") != self.sampling
            or "priorities" in state
            or state["identity"] != self.identity
            or not torch.equal(state["weights"].to(self.device), self.weights)
        ):
            raise ValueError("Expert replay contract mismatch")
