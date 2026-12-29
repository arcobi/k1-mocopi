"""Detect sustained rigid skeleton motion separately from physical qualification."""

import numpy as np


def source_freeze_runs(
    pose, source_positions, dt, *, columns=slice(7, None), source_landmarks=None, minimum_seconds=0.1
):
    """Diagnose held robot articulation against moving human input.

    A stopped root is not evidence of a stationary source. These diagnostics
    never change admission or delete a motion; they identify generation stalls.
    """
    pose, source = np.asarray(pose, float), np.asarray(source_positions, float)
    if (
        pose.ndim != 2
        or pose.shape[1] != 29
        or source.shape != (len(pose), 17, 3)
        or len(pose) < 2
        or dt <= 0
        or minimum_seconds <= 0
        or not np.isfinite(pose).all()
        or not np.isfinite(source).all()
    ):
        raise ValueError("Freeze diagnostics require matching finite poses, source landmarks and clock")
    frozen = np.max(np.abs(np.diff(pose[:, columns], axis=0)), axis=1) < 1e-6
    edges = np.diff(np.r_[False, frozen, False].astype(int))
    landmarks = list(range(1, 17)) if source_landmarks is None else source_landmarks
    runs = []
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if (end - start) * dt < minimum_seconds - 1e-10:
            continue
        p = pose[start : end + 1]
        human = source[start : end + 1]
        root_path = float(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=-1).sum())
        source_root_path = float(np.linalg.norm(np.diff(human[:, 0], axis=0), axis=-1).sum())
        local = human[:, landmarks] - human[:, :1]
        articulation_path = float(np.linalg.norm(np.diff(local, axis=0), axis=-1).sum(axis=0).max())
        if articulation_path > 0.01 or (source_root_path > 0.02 and root_path < 1e-5):
            runs.append(
                dict(
                    start_tick=int(start),
                    end_tick=int(end),
                    seconds=float((end - start) * dt),
                    root_path_length_m=root_path,
                    source_root_path_m=source_root_path,
                    source_articulation_path_m=articulation_path,
                )
            )
    return runs


def rigid_runs(pose, columns):
    frozen = np.max(np.abs(np.diff(pose[:, columns], axis=0)), axis=1) < 1e-6
    edges = np.diff(np.r_[False, frozen, False].astype(int))
    runs = []
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        p = pose[start : end + 1]
        path = float(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=-1).sum())
        q = p[:, 3:7].astype(np.float64)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        turn = float(np.degrees(2 * np.arccos(np.clip(abs(q[0] @ q[-1]), 0, 1))))
        if end - start >= 50 and (path > 0.1 or turn > 15):
            runs.append(
                dict(
                    start_tick=int(start),
                    end_tick=int(end),
                    seconds=(end - start) * 0.02,
                    root_path_length_m=path,
                    root_orientation_change_degrees=turn,
                )
            )
    return frozen, runs
