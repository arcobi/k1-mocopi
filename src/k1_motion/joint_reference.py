"""Original-only world-coordinate motion chains for fixed-duration rollouts.

The corpus stays in a compact CPU pose map. Episode plans and their preview tails
are composed once at reset, so rollout reference queries are batched array gathers.
Walk quotas count episodes; every segment in a walk episode is a walk original.
"""

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

DT = 0.02
EPISODE_TICKS = 1500
PREVIEW_TICKS = 8
CHAIN_FRAMES = EPISODE_TICKS + PREVIEW_TICKS + 1
BLEND_TICKS = 25
CACHE_VERSION = "original-joint-chains-v1"


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(directory, expected_originals):
    path = Path(directory) / "index.jsonl"
    digest = hashlib.sha256()
    rows = []
    keys = (
        "id",
        "family",
        "capture_group",
        "dataset",
        "frames",
        "reference_path",
        "model_signature",
        "split",
        "is_mirror",
        "training_eligible",
    )
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] == "train" and not row.get("is_mirror", False):
                rows.append({key: row.get(key) for key in keys})
    if len(rows) != expected_originals or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Expected {expected_originals} unique training originals, got {len(rows)}")
    if len({row["model_signature"] for row in rows}) != 1:
        raise ValueError("Training originals have different robot model signatures")
    if any(not isinstance(row["frames"], int) or row["frames"] < 2 for row in rows):
        raise ValueError("Each original needs at least two motion frames")
    return rows, digest.hexdigest()


def _source_path(directory, row):
    # A prepared cache links the original manifest. Relative reference paths
    # remain relative to that manifest's own directory after the cache moves.
    base = (Path(directory) / "index.jsonl").resolve().parent
    return (base / row["reference_path"]).resolve()


def _load_pose(directory, row):
    path = _source_path(directory, row)
    before = path.stat()
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
        times = payload["times"]
        root, quat, joints = (payload[key] for key in ("root_position", "root_orientation", "joint_position"))
        length = len(times)
        if (
            length != row["frames"]
            or root.shape != (length, 3)
            or quat.shape != (length, 4)
            or joints.shape != (length, 22)
        ):
            raise ValueError("Original pose shape/frame inventory mismatch: " + row["id"])
        if (
            not np.isfinite(times).all()
            or not np.isfinite(root).all()
            or not np.isfinite(quat).all()
            or not np.isfinite(joints).all()
        ):
            raise ValueError("Original joint/root poses must be finite: " + row["id"])
        if not np.allclose(np.diff(times), DT, atol=1e-8, rtol=0):
            raise ValueError("Original reference clock must run at 50 Hz: " + row["id"])
        norm = np.linalg.norm(quat, axis=1, keepdims=True)
        if np.any(norm < 1e-8) or not np.allclose(norm, 1, atol=1e-4, rtol=0):
            raise ValueError("Original root orientation must be a unit quaternion: " + row["id"])
        quat = quat / norm
        # Sign continuity changes the representation, never the physical pose.
        sign = np.r_[1.0, np.cumprod(np.where(np.sum(quat[1:] * quat[:-1], axis=1) < 0, -1.0, 1.0))]
        pose = np.concatenate([root, quat * sign[:, None], joints], axis=1).astype(np.float32)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Original payload changed during preparation: " + row["id"])
    fingerprint = dict(
        id=row["id"],
        path=str(path),
        frames=length,
        family=row["family"],
        size=after.st_size,
        mtime_ns=after.st_mtime_ns,
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    return pose, fingerprint


def _build_poses(directory, rows, poses, workers):
    lengths = np.array([row["frames"] for row in rows], dtype=np.int64)
    offsets = np.r_[0, lengths.cumsum()[:-1]]
    sources = [None] * len(rows)

    def populate(index):
        pose, fingerprint = _load_pose(directory, rows[index])
        poses[offsets[index] : offsets[index] + lengths[index]] = pose
        sources[index] = fingerprint

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(populate, range(len(rows))):
            pass
    return lengths, offsets, sources


def _inventory(directory, rows, manifest_sha256, sources):
    walks = sum(row["family"] == "walk" for row in rows)
    return dict(
        version=CACHE_VERSION,
        complete=True,
        directory=str(Path(directory).resolve()),
        manifest_sha256=manifest_sha256,
        originals=len(rows),
        walk_originals=walks,
        other_originals=len(rows) - walks,
        frames=sum(row["frames"] for row in rows),
        model_signature=rows[0]["model_signature"],
        dt=DT,
        pose_columns=29,
        pose_dtype="float32",
        source_selection="all original training rows, no admission filter",
        episode_seconds=30,
        transition_seconds=0.5,
        preview_seconds=0.15,
        alignment="world root XYZ and yaw; gravity axis preserved",
        sources=sources,
    )


def _validate_cache(directory, cache, rows, manifest_sha256):
    report = json.loads((cache / "inventory.json").read_text())
    if (
        report.get("version") != CACHE_VERSION
        or not report.get("complete")
        or report.get("manifest_sha256") != manifest_sha256
        or report.get("originals") != len(rows)
        or len(report.get("sources", [])) != len(rows)
    ):
        raise ValueError("Reference cache differs from original manifest inventory")
    for row, fingerprint in zip(rows, report["sources"]):
        path = _source_path(directory, row)
        stat = path.stat()
        if (
            fingerprint["id"] != row["id"]
            or fingerprint["path"] != str(path)
            or (fingerprint["size"], fingerprint["mtime_ns"]) != (stat.st_size, stat.st_mtime_ns)
        ):
            raise ValueError("Original source fingerprint changed: " + row["id"])
    if report.get("pose_sha256") != _file_sha256(cache / "poses.npy"):
        raise ValueError("Prepared pose cache checksum differs from its full-corpus inventory")
    return report


def prepare_joint_reference_cache(directory, cache_directory, *, expected_originals=18068, workers=64):
    """Produce a checksummed full-corpus inventory and a compact CPU pose map."""
    rows, manifest_sha256 = _manifest(directory, expected_originals)
    cache = Path(cache_directory)
    if cache.exists():
        return _validate_cache(directory, cache, rows, manifest_sha256)
    cache.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=cache.name + ".partial-", dir=cache.parent))
    try:
        total = sum(row["frames"] for row in rows)
        poses = np.lib.format.open_memmap(
            staging / "poses.npy", mode="w+", dtype=np.float32, shape=(total, 29)
        )
        lengths, offsets, sources = _build_poses(directory, rows, poses, workers)
        poses.flush()
        del poses
        np.save(staging / "lengths.npy", lengths)
        np.save(staging / "offsets.npy", offsets)
        report = _inventory(directory, rows, manifest_sha256, sources)
        report["pose_bytes"] = total * 29 * 4
        report["pose_sha256"] = _file_sha256(staging / "poses.npy")
        (staging / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
        (staging / "index.jsonl").symlink_to((Path(directory) / "index.jsonl").resolve())
        staging.rename(cache)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _heading(quat):
    w, x, y, z = quat
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _transform(pose, yaw, shift):
    pose = pose.copy()
    yaw = float(yaw)
    shift = np.asarray(shift, dtype=pose.dtype)
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = pose[:, 0].copy(), pose[:, 1].copy()
    pose[:, 0], pose[:, 1] = c * x - s * y, s * x + c * y
    pose[:, :3] += shift
    pose[:, 3:7] = _quat_mul(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), pose[:, 3:7])
    return pose


def _hermite_bridge(previous, source_end, destination_start, following):
    """C1 pose bridge with endpoint tangents, normalized quaternion interpolation."""
    start, end = source_end.astype(np.float64), destination_start.astype(np.float64)
    previous, following = previous.astype(np.float64), following.astype(np.float64)
    if np.dot(start[3:7], end[3:7]) < 0:
        end[3:7] *= -1
        following[3:7] *= -1
    v0, v1 = (start - previous) / DT, (following - end) / DT
    for pose, velocity in ((start, v0), (end, v1)):
        velocity[3:7] -= pose[3:7] * np.dot(pose[3:7], velocity[3:7])
    u = (np.arange(1, BLEND_TICKS + 1) / BLEND_TICKS)[:, None]
    duration = DT * BLEND_TICKS
    bridge = (
        (2 * u**3 - 3 * u**2 + 1) * start
        + (u**3 - 2 * u**2 + u) * duration * v0
        + (-2 * u**3 + 3 * u**2) * end
        + (u**3 - u**2) * duration * v1
    )
    bridge[:, 3:7] /= np.linalg.norm(bridge[:, 3:7], axis=1, keepdims=True)
    bridge[-1] = end
    return bridge.astype(np.float32)


class JointReferenceLibrary:
    def __init__(
        self,
        directory,
        num_envs,
        seed=0,
        expected_originals=18068,
        cache_directory=None,
        workers=64,
        episode_ticks=EPISODE_TICKS,
        composition="chained",
        admission_path=None,
    ):
        if (
            isinstance(episode_ticks, (bool, np.bool_))
            or not isinstance(episode_ticks, (int, np.integer))
            or episode_ticks <= 0
        ):
            raise ValueError("episode_ticks must be a positive integer")
        if composition not in ("chained", "contiguous"):
            raise ValueError("Unknown reference composition")
        if (composition == "contiguous") != (admission_path is not None):
            raise ValueError("Contiguous references require explicit admission")
        self.composition, self.admission_sha256 = composition, None
        self.admitted_starts = {}
        self.episode_ticks = int(episode_ticks)
        self.chain_frames = self.episode_ticks + PREVIEW_TICKS + 1
        self._gpu_reference = None
        self._prefetch_pool = self._prefetch_pending = None
        self._prefetch_enabled = self._prefetch_worker = False
        self.directory = Path(directory)
        self.rows, self.manifest_sha256 = _manifest(directory, expected_originals)
        if cache_directory is None and (self.directory / "poses.npy").exists():
            cache_directory = self.directory
        if cache_directory is not None:
            cache = Path(cache_directory)
            self.inventory = prepare_joint_reference_cache(
                directory, cache, expected_originals=expected_originals, workers=workers
            )
            self.source_poses = np.load(cache / "poses.npy", mmap_mode="r", allow_pickle=False)
            self.source_lengths = np.load(cache / "lengths.npy", allow_pickle=False)
            self.source_offsets = np.load(cache / "offsets.npy", allow_pickle=False)
        else:
            self.source_poses = np.empty((sum(row["frames"] for row in self.rows), 29), np.float32)
            self.source_lengths, self.source_offsets, fingerprints = _build_poses(
                directory, self.rows, self.source_poses, workers
            )
            self.source_poses.setflags(write=False)
            self.inventory = _inventory(directory, self.rows, self.manifest_sha256, fingerprints)
        if (
            self.source_poses.shape != (int(self.source_lengths.sum()), 29)
            or not np.array_equal(self.source_lengths, [row["frames"] for row in self.rows])
            or not np.array_equal(self.source_offsets, np.r_[0, self.source_lengths.cumsum()[:-1]])
        ):
            raise ValueError("Reference cache pose/frame inventory mismatch")
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.rng = np.random.default_rng(seed)
        self.pools = [
            np.flatnonzero([row["family"] != "walk" for row in self.rows]),
            np.flatnonzero([row["family"] == "walk" for row in self.rows]),
        ]
        if composition == "contiguous":
            path = Path(admission_path)
            admission = json.loads(path.read_text())
            if (
                admission.get("version") != "contiguous-reference-admission-v1"
                or admission.get("manifest_sha256") != self.manifest_sha256
                or admission.get("episode_ticks") != self.episode_ticks
                or admission.get("preview_ticks") != PREVIEW_TICKS
                or not all(admission.get("gates", {}).get(k) is True for k in ("joint_limits", "foot_floor"))
            ):
                raise ValueError("Reference admission does not match source and episode contract")
            for row in admission["clips"]:
                clip, intervals = row["clip"], row["starts"]
                if (
                    not isinstance(clip, int)
                    or not 0 <= clip < len(self.rows)
                    or clip in self.admitted_starts
                ):
                    raise ValueError("Invalid admitted reference window clip")
                previous = 0
                for interval in intervals:
                    if (
                        len(interval) != 2
                        or not all(isinstance(v, int) for v in interval)
                        or not previous <= interval[0] < interval[1]
                        or interval[1] > int(self.source_lengths[clip]) - self.chain_frames + 2
                    ):
                        raise ValueError("Invalid admitted contiguous window including preview")
                    previous = interval[1]
                if not intervals:
                    raise ValueError("Empty admitted reference windows")
                self.admitted_starts[clip] = np.asarray(intervals, dtype=np.int64)
            self.admission_sha256 = _file_sha256(path)
            self.pools = [
                np.asarray([i for i in pool if int(i) in self.admitted_starts], dtype=np.int64)
                for pool in self.pools
            ]
        if any(len(pool) == 0 for pool in self.pools):
            raise ValueError("Selected corpus needs both walk and non-walk originals")
        self.decks = [np.array([], np.int64), np.array([], np.int64)]
        self.deck_positions = [0, 0]
        self.episodes = self.walk_episodes = 0
        self.source_counts = np.zeros(len(self.rows), dtype=np.int64)
        self.lengths = np.full(self.num_envs, self.episode_ticks + 1, dtype=np.int64)
        self.episode_is_walk = np.zeros(self.num_envs, dtype=bool)
        self.poses = np.zeros((self.num_envs, self.chain_frames, 29), dtype=np.float32)
        self.initialized = np.zeros(self.num_envs, dtype=bool)
        self.segments = [[] for _ in range(self.num_envs)]

    def _draw(self, category):
        if self.deck_positions[category] == len(self.decks[category]):
            self.decks[category] = self.rng.permutation(self.pools[category])
            self.deck_positions[category] = 0
        clip = int(self.decks[category][self.deck_positions[category]])
        self.deck_positions[category] += 1
        self.source_counts[clip] += 1
        return clip

    def _source(self, clip, start=0):
        offset, length = self.source_offsets[clip], self.source_lengths[clip]
        return self.source_poses[offset + start : offset + length]

    def _compose(self, env, category):
        clip = self._draw(category)
        if self.composition == "contiguous":
            intervals = self.admitted_starts[clip]
            counts = intervals[:, 1] - intervals[:, 0]
            offset = int(self.rng.integers(int(counts.sum())))
            index = int(np.searchsorted(counts.cumsum(), offset, side="right"))
            start = int(intervals[index, 0] + offset - int(counts[:index].sum()))
        else:
            start = int(self.rng.integers(max(1, int(self.source_lengths[clip]) - self.chain_frames + 1)))
        source = self._source(clip, start)
        yaw = -_heading(source[0, 3:7])
        first = _transform(source[: self.chain_frames], yaw, np.zeros(3))
        shift = np.r_[-first[0, :2], 0.0]
        first[:, :3] += shift
        length = len(first)
        self.poses[env, :length] = first
        segments = [
            dict(
                clip=clip,
                source_start=start,
                start_tick=0,
                end_tick=length - 1,
                transition_start=None,
                transition_end=None,
                yaw=float(yaw),
                shift=shift.tolist(),
            )
        ]
        if self.composition == "contiguous" and length != self.chain_frames:
            raise RuntimeError("Admitted source window lost its preview tail")
        while length < self.chain_frames:
            clip = self._draw(category)
            remaining = self.chain_frames - length
            window = min(int(self.source_lengths[clip]), max(2, remaining - BLEND_TICKS + 1))
            start = int(self.rng.integers(max(1, int(self.source_lengths[clip]) - window + 1)))
            source = self._source(clip, start)
            endpoint = self.poses[env, length - 1]
            yaw = _heading(endpoint[3:7]) - _heading(source[0, 3:7])
            first_point = _transform(source[:1], yaw, np.zeros(3))[0, :3]
            shift = endpoint[:3] - first_point
            incoming = _transform(source[: min(len(source), remaining + 1)], yaw, shift)
            bridge = _hermite_bridge(self.poses[env, length - 2], endpoint, incoming[0], incoming[1])
            transition_start, transition_end = length - 1, length - 1 + BLEND_TICKS
            copied = min(remaining, BLEND_TICKS)
            self.poses[env, length : length + copied] = bridge[:copied]
            length += copied
            copied = min(self.chain_frames - length, len(incoming) - 1)
            if copied:
                # The bridge can flip quaternion signs; preserve that choice in the destination.
                if np.dot(bridge[-1, 3:7], incoming[0, 3:7]) < 0:
                    incoming[:, 3:7] *= -1
                self.poses[env, length : length + copied] = incoming[1 : copied + 1]
                length += copied
            segments.append(
                dict(
                    clip=clip,
                    source_start=start,
                    start_tick=transition_end,
                    end_tick=length - 1,
                    transition_start=transition_start,
                    transition_end=transition_end,
                    yaw=float(yaw),
                    shift=shift.tolist(),
                )
            )
        self.segments[env] = segments
        self.initialized[env] = True

    def sample(self, ids):
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= self.num_envs):
            raise ValueError("Episode sample ids must be unique valid environment indices")
        if self._prefetch_pending is not None:
            planned_ids, future = self._prefetch_pending
            self._prefetch_pending = None
            if np.array_equal(ids, planned_ids):
                prepared = future.result()
                for key in (
                    "rng",
                    "decks",
                    "deck_positions",
                    "episodes",
                    "walk_episodes",
                    "source_counts",
                    "episode_is_walk",
                    "initialized",
                    "segments",
                    "poses",
                ):
                    setattr(self, key, getattr(prepared, key))
                return self._sample_ready(ids)
            future.cancel()
        count = len(ids)
        walks = (self.episodes + count) * 3 // 5 - self.episodes * 3 // 5
        categories = self.rng.permutation(np.arange(count) < walks)
        self.episode_is_walk[ids] = categories
        for env, category in zip(ids, categories):
            self._compose(int(env), int(category))
        self.episodes += count
        self.walk_episodes += walks
        return self._sample_ready(ids)

    def _sample_ready(self, ids):
        if self._gpu_reference is not None:
            self._gpu_reference.sync(ids)
        result = self.frames(ids, np.zeros(len(ids)))
        if self._prefetch_enabled:
            self.prefetch(ids)
        return result

    def enable_prefetch(self):
        """Compose the next reset off-thread without advancing the active sampler."""
        self._prefetch_enabled = True
        if self._prefetch_pool is None:
            self._prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="k1-reference")
        if self.initialized.all():
            self.prefetch(np.arange(self.num_envs))
        return self

    def prefetch(self, ids):
        if not self._prefetch_enabled:
            raise RuntimeError("Call enable_prefetch() before scheduling reference chains")
        ids = np.asarray(ids, dtype=np.int64).reshape(-1).copy()
        if self._prefetch_pending is not None:
            previous, future = self._prefetch_pending
            if np.array_equal(ids, previous):
                return
            future.cancel()
        prepared = copy.copy(self)
        prepared._gpu_reference = prepared._prefetch_pool = prepared._prefetch_pending = None
        prepared._prefetch_enabled, prepared._prefetch_worker = False, True
        prepared.rng = np.random.default_rng()
        prepared.rng.bit_generator.state = copy.deepcopy(self.rng.bit_generator.state)
        prepared.decks = [deck.copy() for deck in self.decks]
        prepared.deck_positions = list(self.deck_positions)
        for key in ("source_counts", "episode_is_walk", "initialized"):
            setattr(prepared, key, getattr(self, key).copy())
        full_reset = len(ids) == self.num_envs and np.array_equal(np.sort(ids), np.arange(self.num_envs))
        prepared.poses = np.empty_like(self.poses) if full_reset else self.poses.copy()
        prepared.segments = [[] for _ in range(self.num_envs)] if full_reset else copy.deepcopy(self.segments)

        def compose():
            prepared.sample(ids)
            return prepared

        self._prefetch_pending = (ids, self._prefetch_pool.submit(compose))

    def close(self):
        if self._prefetch_pool is not None:
            self._prefetch_pool.shutdown(wait=True, cancel_futures=True)
            self._prefetch_pool = self._prefetch_pending = None
            self._prefetch_enabled = False

    def _pose_frames(self, ids, ticks):
        lower = np.floor(ticks).astype(np.int64)
        upper = np.minimum(lower + 1, self.chain_frames - 1)
        fraction = (ticks - lower)[:, None]
        a, b = self.poses[ids, lower], self.poses[ids, upper]
        pose = a * (1 - fraction) + b * fraction
        # Adjacent composed poses have continuous signs; normalized interpolation
        # preserves a valid quaternion at the fractional 7.5-tick preview.
        quat = pose[:, 3:7]
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        return pose.astype(np.float32)

    def frames(self, ids, ticks):
        ids, ticks = np.broadcast_arrays(np.asarray(ids, dtype=np.int64), np.asarray(ticks, dtype=np.float64))
        ids, ticks = ids.reshape(-1), ticks.reshape(-1)
        if (
            np.any(ids < 0)
            or np.any(ids >= self.num_envs)
            or not np.isfinite(ticks).all()
            or np.any(ticks < 0)
            or np.any(ticks > self.chain_frames - 1)
        ):
            raise ValueError("Reference query outside the planned episode and preview tail")
        if not self.initialized[ids].all():
            raise ValueError("Reference episode must be sampled before querying")
        pose = self._pose_frames(ids, ticks)
        previous = self._pose_frames(ids, np.maximum(ticks - 1, 0))
        at_start = ticks < 1
        if at_start.any():
            following = self._pose_frames(ids[at_start], ticks[at_start] + 1)
            previous[at_start], pose_for_velocity = pose[at_start], following
        velocity_pose = pose.copy()
        if at_start.any():
            velocity_pose[at_start] = pose_for_velocity
        linear = (velocity_pose[:, :3] - previous[:, :3]) / DT
        joints = (velocity_pose[:, 7:] - previous[:, 7:]) / DT
        conjugate = previous[:, 3:7].copy()
        conjugate[:, 1:] *= -1
        delta = _quat_mul(velocity_pose[:, 3:7], conjugate)
        delta *= np.where(delta[:, :1] < 0, -1, 1)
        sine = np.linalg.norm(delta[:, 1:], axis=1, keepdims=True)
        angle = 2 * np.arctan2(sine, np.maximum(delta[:, :1], 0))
        angular = delta[:, 1:] * (angle / np.maximum(sine, 1e-12)) / DT
        return dict(
            root_position=pose[:, :3],
            root_orientation=pose[:, 3:7],
            joint_position=pose[:, 7:],
            root_velocity=np.concatenate([linear, angular], axis=1),
            joint_velocity=joints,
        )

    def exposure_statistics(self):
        return dict(
            eligible_originals=sum(len(pool) for pool in self.pools),
            excluded_originals=len(self.rows) - sum(len(pool) for pool in self.pools),
            episodes=self.episodes,
            walk_episodes=self.walk_episodes,
            walk_episode_fraction=self.walk_episodes / max(1, self.episodes),
            total_originals=len(self.rows),
            seen_originals=int(np.count_nonzero(self.source_counts)),
            walk_originals=len(self.pools[1]),
            other_originals=len(self.pools[0]),
            source_segments=int(self.source_counts.sum()),
        )

    def enable_gpu(self, device):
        """Upload composed chains once; subsequent sample/restore keeps them current."""
        from .joint_reference_gpu import DeviceJointReference

        self._gpu_reference = DeviceJointReference(self, device)
        return self

    def frames_gpu(self, ids, ticks):
        """Query device tensors without copying poses or query results through the host."""
        if self._gpu_reference is None:
            raise RuntimeError("Call enable_gpu(device) before querying device references")
        return self._gpu_reference.frames(ids, ticks)

    def state_dict(self):
        # Save compact immutable-source plans; episode poses can be rebuilt
        # exactly on resume and do not belong in every checkpoint.
        return dict(
            version=CACHE_VERSION,
            composition=self.composition,
            admission_sha256=self.admission_sha256,
            manifest_sha256=self.manifest_sha256,
            num_envs=self.num_envs,
            episode_ticks=self.episode_ticks,
            rng=copy.deepcopy(self.rng.bit_generator.state),
            decks=[deck.copy() for deck in self.decks],
            deck_positions=list(self.deck_positions),
            episodes=self.episodes,
            walk_episodes=self.walk_episodes,
            source_counts=self.source_counts.copy(),
            episode_is_walk=self.episode_is_walk.copy(),
            initialized=self.initialized.copy(),
            segments=copy.deepcopy(self.segments),
        )

    def _restore_plan(self, env):
        segments = self.segments[env]
        first = segments[0]
        if self.composition == "contiguous":
            intervals = self.admitted_starts.get(first["clip"])
            start = first["source_start"]
            if (
                len(segments) != 1
                or intervals is None
                or first["shift"][2] != 0
                or not any(low <= start < high for low, high in intervals)
            ):
                raise ValueError("Saved contiguous plan violates reference admission")
        source = self._source(first["clip"], first["source_start"])
        pose = _transform(source[: self.chain_frames], first["yaw"], np.asarray(first["shift"]))
        length = len(pose)
        self.poses[env, :length] = pose
        for segment in segments[1:]:
            source = self._source(segment["clip"], segment["source_start"])
            remaining = self.chain_frames - length
            incoming = _transform(
                source[: min(len(source), remaining + 1)], segment["yaw"], np.asarray(segment["shift"])
            )
            bridge = _hermite_bridge(
                self.poses[env, length - 2], self.poses[env, length - 1], incoming[0], incoming[1]
            )
            copied = min(remaining, BLEND_TICKS)
            self.poses[env, length : length + copied] = bridge[:copied]
            length += copied
            copied = min(self.chain_frames - length, len(incoming) - 1)
            if copied:
                if np.dot(bridge[-1, 3:7], incoming[0, 3:7]) < 0:
                    incoming[:, 3:7] *= -1
                self.poses[env, length : length + copied] = incoming[1 : copied + 1]
                length += copied
        if length != self.chain_frames:
            raise ValueError("Saved reference plan does not cover episode and preview tail")

    def load_state_dict(self, state):
        if (
            state.get("composition", "chained") != self.composition
            or state.get("admission_sha256") != self.admission_sha256
        ):
            raise ValueError("Reference sampler composition/admission changed")
        if (
            state["version"] != CACHE_VERSION
            or state["manifest_sha256"] != self.manifest_sha256
            or state["num_envs"] != self.num_envs
            or state.get("episode_ticks", EPISODE_TICKS) != self.episode_ticks
        ):
            raise ValueError(
                "Reference sampler checkpoint differs from corpus, environment count or episode length"
            )
        if self._prefetch_pending is not None:
            self._prefetch_pending[1].cancel()
            self._prefetch_pending = None
        self.rng.bit_generator.state = copy.deepcopy(state["rng"])
        self.decks = [np.asarray(deck, dtype=np.int64).copy() for deck in state["decks"]]
        self.deck_positions = list(state["deck_positions"])
        self.episodes, self.walk_episodes = int(state["episodes"]), int(state["walk_episodes"])
        for key in ("source_counts", "episode_is_walk", "initialized"):
            getattr(self, key)[:] = state[key]
        self.segments = copy.deepcopy(state["segments"])
        for env in np.flatnonzero(self.initialized):
            self._restore_plan(int(env))
        if self._gpu_reference is not None:
            self._gpu_reference.sync()
