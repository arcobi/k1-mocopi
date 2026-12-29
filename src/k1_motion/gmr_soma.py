"""Pinned upstream GMR with an explicit SOMA anatomy and exact K1 model bridge.

Upstream two-stage retargeting is executed unchanged. The API shim only fixes
its positional Mink limit argument; frame-anchored limits prevent its iterative
IK solves from spending the velocity budget repeatedly. These are kinematic
goals: inverse-dynamics diagnostics do not establish physical qualification.
"""

from dataclasses import dataclass
import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import sys
import types

import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .adapters import Bvh, BVH_BASIS, BVH_MAPS
from .contracts import CONVENTIONS, JOINT_NAMES, LANDMARKS, MotionClip
from .math3d import anatomical_rotation, quaternion, rotation
from .recovery_geometry import geometry_forward

GMR_REVISION = "bb1bbe40774794fceb2a7c579a3464a28e68c844"
VERSION = "upstream-gmr-soma-exact-k1-v2"
TEMPORAL_POSTURE_COST = 20.0
JOINT_LIMIT_POSTURE_BUFFER = 0.05
SOURCE_ROOT_COST = 150.0
BODY_MAP = {
    "pelvis": "trunk",
    "head": "aahead_pitch_link",
    "left_hip": "left_hip_yaw_link",
    "right_hip": "right_hip_yaw_link",
    "left_knee": "left_knee_pitch_link",
    "right_knee": "right_knee_pitch_link",
    "left_foot": "left_ankle_roll_link",
    "right_foot": "right_ankle_roll_link",
    "left_shoulder": "left_elbow_pitch_link",
    "right_shoulder": "right_elbow_pitch_link",
    "left_elbow": "left_elbow_yaw_link",
    "right_elbow": "right_elbow_yaw_link",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-9:
        raise ValueError("Degenerate SOMA anatomical direction")
    return v / norm


def _axes(forward, axis, longitudinal):
    """Right-handed body frame: leg +Z proximal, arm +Y to robot left."""
    long = _unit(longitudinal)
    x = _unit(forward - long * np.dot(forward, long))
    if axis == "z":
        return Rotation.from_matrix(np.column_stack([x, np.cross(long, x), long]))
    return Rotation.from_matrix(np.column_stack([x, long, np.cross(x, long)]))


@dataclass
class SomaMotion:
    times: np.ndarray
    frames: list
    positions: np.ndarray
    scales: dict
    source_dt: float
    source_sha256: str


def load_soma(path):
    """SOMA translation channels replace OFFSET; centimetres, Y-up -> metres Z-up.

    BVH longitudinal bone axes differ by body. Position-derived anatomical body
    frames explicitly map leg +Z, arm +Y and foot +X to K1's zero-pose axes.
    This adapter retains measured limb directions and pelvis yaw/roll/pitch;
    unobservable twist is resolved by a declared pelvis-forward convention.
    """
    bvh = Bvh.load(path)
    if (
        bvh.names[0] != "Root"
        or bvh.parents[bvh.names.index("Hips")] != 0
        or not np.allclose(bvh.offsets[0], 0)
        or not np.allclose(bvh.values[:, : len(bvh.channels[0])], 0)
    ):
        raise ValueError("SOMA adapter requires a stationary dummy Root")
    raw, _ = bvh.fk(translation_mode="replace")
    ids = [bvh.names.index(name) for name in BVH_MAPS["bones_seed_v2"]]
    positions = BVH_BASIS.apply(raw[:, ids].reshape(-1, 3) * 0.01).reshape(-1, 17, 3)
    return _anatomical_motion(bvh, positions, path)


def load_lafan(path):
    """LAFAN BVH: Hips root, replacement translation, centimetres and Y-up."""
    bvh = Bvh.load(path)
    if bvh.names[0] != "Hips" or bvh.parents[0] != -1:
        raise ValueError("LAFAN adapter requires the declared Hips-root skeleton")
    ids = [bvh.names.index(name) for name in BVH_MAPS["lafan1"]]
    raw, _ = bvh.fk(translation_mode="replace")
    positions = BVH_BASIS.apply(raw[:, ids].reshape(-1, 3) * 0.01).reshape(-1, 17, 3)
    return _anatomical_motion(bvh, positions, path)


def _anatomical_motion(bvh, positions, path):
    frames = []
    for p in positions:
        root = anatomical_rotation(p, LANDMARKS)
        forward = root.apply([1.0, 0.0, 0.0])
        frame = {"pelvis": [p[0].copy(), root], "head": [p[2].copy(), root]}
        for side, hip, knee, ankle, toe, shoulder, elbow in (
            ("left", 9, 10, 11, 12, 3, 4),
            ("right", 13, 14, 15, 16, 6, 7),
        ):
            sign = 1 if side == "left" else -1
            frame[side + "_hip"] = [p[hip].copy(), _axes(forward, "z", p[hip] - p[knee])]
            frame[side + "_knee"] = [p[knee].copy(), _axes(forward, "z", p[knee] - p[ankle])]
            foot_x = _unit(p[toe] - p[ankle])
            foot_y = _unit(np.cross([0.0, 0.0, 1.0], foot_x))
            foot = Rotation.from_matrix(np.column_stack([foot_x, foot_y, np.cross(foot_x, foot_y)]))
            frame[side + "_foot"] = [p[ankle].copy(), foot]
            frame[side + "_shoulder"] = [
                p[shoulder].copy(),
                _axes(forward, "y", sign * (p[elbow] - p[shoulder])),
            ]
            frame[side + "_elbow"] = [p[elbow].copy(), _axes(forward, "y", sign * (p[elbow + 1] - p[elbow]))]
        frames.append(frame)
    # Ratios are based on the first measured pelvis height; there is no future
    # floor minimum, time rescaling, phase selection, or old-IK pose dependency.
    scale = 0.54342176 / positions[0, 0, 2]
    scales = {key: scale for key in BODY_MAP}
    scales.update(
        head=scale * 0.86,
        left_shoulder=scale * 0.88,
        right_shoulder=scale * 0.88,
        left_elbow=scale * 0.88,
        right_elbow=scale * 0.88,
    )
    return SomaMotion(np.arange(len(positions)) * bvh.dt, frames, positions, scales, bvh.dt, sha256(path))


def checked_mink_solve(configuration, tasks, dt, solver, damping, limits):
    import mink

    if not limits or "limits" not in inspect.signature(mink.solve_ik).parameters:
        raise ValueError("GMR requires explicit Mink position and velocity limits")
    configuration.k1_active_limits = limits
    temporal_task = getattr(configuration, "k1_temporal_task", None)
    if temporal_task is not None:
        tasks = [*tasks, temporal_task]
    root_task = getattr(configuration, "k1_source_root_task", None)
    if root_task is not None:
        tasks = [*tasks, root_task]
    try:
        velocity = mink.solve_ik(
            configuration, tasks, dt, solver, damping=damping, safety_break=True, limits=limits
        )
    except mink.NoSolutionFound:
        configuration.k1_solver_retries = getattr(configuration, "k1_solver_retries", 0) + 1
        velocity = mink.solve_ik(
            configuration, tasks, dt, "quadprog", damping=damping, safety_break=True, limits=limits
        )
    return collision_safe_velocity(configuration, velocity, dt)


def collision_safe_velocity(configuration, velocity, dt):
    """Project a blocked differential step, preserving the original QP limits."""
    model = configuration.model
    data = mujoco.MjData(model)
    step = velocity.copy()
    safe = True
    for fraction in (0.5, 1.0):
        data.qpos[:] = configuration.q
        mujoco.mj_integratePos(model, data.qpos, step, dt * fraction)
        geometry_forward(model, data)
        if any(
            c.dist < -1e-8 and 0 not in model.geom_bodyid[[c.geom1, c.geom2]]
            for c in data.contact[: data.ncon]
        ):
            safe = False
            break
    if safe:
        return step
    data.qpos[:] = configuration.q
    mujoco.mj_integratePos(model, data.qpos, step, dt)
    proposed = data.qpos.copy()
    constraints = []
    for limit in getattr(configuration, "k1_active_limits", []):
        constraint = limit.compute_qp_inequalities(configuration, dt)
        if constraint.G is not None:
            finite = np.isfinite(constraint.h)
            constraints.append((constraint.G[finite], constraint.h[finite]))
    accepted = safe_control_pose(
        model, configuration.q, proposed, samples=10, displacement_constraints=constraints
    )
    if np.max(np.abs(accepted - proposed)) > 1e-12:
        configuration.k1_step_projections = getattr(configuration, "k1_step_projections", 0) + 1
    mujoco.mj_differentiatePos(model, step, dt, configuration.q, accepted)
    for _ in range(14):
        safe = True
        for fraction in (0.5, 1.0):
            data.qpos[:] = configuration.q
            mujoco.mj_integratePos(model, data.qpos, step, dt * fraction)
            geometry_forward(model, data)
            if any(
                c.dist < -1e-8 and 0 not in model.geom_bodyid[[c.geom1, c.geom2]]
                for c in data.contact[: data.ncon]
            ):
                safe = False
                break
        if safe:
            return step
        step *= 0.5
    step[:] = 0.0
    return step


def _self_clear(model, data, pose):
    data.qpos[:] = pose
    geometry_forward(model, data)
    return not any(
        c.dist < -1e-8 and 0 not in model.geom_bodyid[[c.geom1, c.geom2]] for c in data.contact[: data.ncon]
    )


def safe_control_pose(
    model, previous, proposed, samples=10, *, velocity_limits=None, dt=None, displacement_constraints=()
):
    """Check the saved control chord, which differs from the internal IK path."""
    data = mujoco.MjData(model)
    first_hinge = 7 if model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE else 0
    candidate = proposed.copy()
    # Project only the articulated displacement that violates the saved chord.
    # Scalar whole-body backtracking can pin a moving source indefinitely at a
    # foot contact, also suppressing all unblocked limbs and root travel.
    from qpsolvers import solve_qp

    first_dof = 6 if first_hinge else 0
    size = model.nq - first_hinge
    lower, upper = np.full(size, -np.inf), np.full(size, np.inf)
    for joint in range(int(bool(first_hinge)), model.njnt):
        column = int(model.jnt_qposadr[joint]) - first_hinge
        if model.jnt_limited[joint]:
            lower[column], upper[column] = model.jnt_range[joint] - previous[first_hinge + column]
    if velocity_limits is not None:
        if dt is None or dt <= 0 or np.shape(velocity_limits) != (size,):
            raise ValueError("Control projection requires explicit joint speed limits and clock")
        lower = np.maximum(lower, -np.asarray(velocity_limits) * dt)
        upper = np.minimum(upper, np.asarray(velocity_limits) * dt)
    desired = proposed[first_hinge:] - previous[first_hinge:]
    root_step = np.zeros(model.nv)
    mujoco.mj_differentiatePos(model, root_step, 1.0, previous, proposed)
    for entry_constraints in (False, True):
        candidate = proposed.copy()
        rows, bounds = [], []
        for matrix, bound in displacement_constraints:
            rows.extend(matrix[:, first_dof:])
            bounds.extend(bound - matrix[:, :first_dof] @ root_step[:first_dof])
        for _ in range(8):
            blocked = False
            for fraction in np.arange(1, samples + 1) / samples:
                data.qpos[:] = (1 - fraction) * previous + fraction * candidate
                if first_hinge:
                    data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
                geometry_forward(model, data)
                if not any(
                    c.dist < -1e-8 and 0 not in model.geom_bodyid[[c.geom1, c.geom2]]
                    for c in data.contact[: data.ncon]
                ):
                    continue
                blocked = True
                if entry_constraints:
                    # Deep overlap can reverse mesh normals and make the full
                    # chord linearization infeasible. Linearize at its first
                    # contact, then constrain the endpoint against that barrier.
                    low, high = fraction - 1 / samples, fraction
                    for _ in range(14):
                        middle = (low + high) / 2
                        pose = (1 - middle) * previous + middle * candidate
                        if first_hinge:
                            pose[3:7] /= np.linalg.norm(pose[3:7])
                        if _self_clear(model, data, pose):
                            low = middle
                        else:
                            high = middle
                    fraction = high
                    data.qpos[:] = (1 - fraction) * previous + fraction * candidate
                    if first_hinge:
                        data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
                    geometry_forward(model, data)
                for contact in data.contact[: data.ncon]:
                    pair = [int(contact.geom1), int(contact.geom2)]
                    if 0 in model.geom_bodyid[pair] or contact.dist >= -1e-8:
                        continue
                    if np.all(model.geom_type[pair] == mujoco.mjtGeom.mjGEOM_BOX):
                        distance, gradient = box_separation(model, data, *pair)
                    else:
                        j1, j2 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                        mujoco.mj_jac(model, data, j1, None, contact.pos, int(model.geom_bodyid[pair[0]]))
                        mujoco.mj_jac(model, data, j2, None, contact.pos, int(model.geom_bodyid[pair[1]]))
                        distance = float(contact.dist)
                        gradient = contact.frame[:3] @ (j2 - j1)
                    row = gradient[first_dof:] * (1 if entry_constraints else fraction)
                    anchor = fraction if entry_constraints else 1
                    rows.append(-row)
                    bounds.append(
                        distance - row @ (anchor * (candidate[first_hinge:] - previous[first_hinge:]))
                    )
                if entry_constraints:
                    break
            if not blocked:
                return candidate
            displacement = solve_qp(
                np.eye(size),
                -desired,
                np.asarray(rows),
                np.asarray(bounds),
                lb=lower,
                ub=upper,
                solver="quadprog",
            )
            if displacement is None:
                break
            candidate[first_hinge:] = previous[first_hinge:] + displacement
    for _ in range(16):
        safe = True
        for fraction in np.arange(1, samples + 1) / samples:
            pose = (1 - fraction) * previous + fraction * candidate
            if first_hinge:
                pose[3:7] /= np.linalg.norm(pose[3:7])
            if not _self_clear(model, data, pose):
                safe = False
                break
        if safe:
            return candidate
        candidate = (candidate + previous) * 0.5
        if first_hinge:
            candidate[3:7] /= np.linalg.norm(candidate[3:7])
    return previous.copy()


def box_separation(model, data, first, second):
    """Signed separating-axis gap and its configuration derivative for boxes.

    The gap is a conservative distance outside contact and negative in overlap.
    Unlike GJK's degenerate box witness, its selected axis remains nonzero at
    contact. Include axis rotation in the derivative, including edge axes.
    """
    a, b = data.geom_xmat[[first, second]].reshape(2, 3, 3)
    centres = data.geom_xpos[[first, second]]
    sizes = model.geom_size[[first, second]]
    axes = list(a.T) + list(b.T)
    owners = [(0, i) for i in range(3)] + [(1, i) for i in range(3)]
    for i in range(3):
        for j in range(3):
            axis = np.cross(a[:, i], b[:, j])
            if np.linalg.norm(axis) > 1e-8:
                axes.append(axis / np.linalg.norm(axis))
                owners.append((2, i, j))
    axes = np.asarray(axes)
    delta = centres[1] - centres[0]
    gaps = np.abs(axes @ delta) - np.abs(axes @ a) @ sizes[0] - np.abs(axes @ b) @ sizes[1]
    selected = int(np.argmax(gaps))
    normal = axes[selected].copy()
    sign = 1.0 if normal @ delta >= 0 else -1.0
    normal *= sign
    first_point = centres[0] + a @ (sizes[0] * np.sign(a.T @ normal))
    second_point = centres[1] - b @ (sizes[1] * np.sign(b.T @ normal))
    j1, j2, w1, w2 = (np.zeros((3, model.nv)) for _ in range(4))
    mujoco.mj_jac(model, data, j1, w1, first_point, int(model.geom_bodyid[first]))
    mujoco.mj_jac(model, data, j2, w2, second_point, int(model.geom_bodyid[second]))

    def cross_matrix(v):
        x, y, z = v
        return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

    owner = owners[selected]
    if owner[0] < 2:
        dn = -cross_matrix(normal) @ (w1 if owner[0] == 0 else w2)
    else:
        x, y = a[:, owner[1]], b[:, owner[2]]
        raw_derivative = cross_matrix(y) @ cross_matrix(x) @ w1 - cross_matrix(x) @ cross_matrix(y) @ w2
        dn = sign * (np.eye(3) - np.outer(normal, normal)) @ raw_derivative / np.linalg.norm(np.cross(x, y))
    gradient = normal @ (j2 - j1) + (second_point - first_point) @ dn
    return float(gaps[selected]), gradient


def displacement_collision_limit(model, pairs, **settings):
    """Correct Mink 0.0.13's velocity-unit bound for its delta-q optimization."""
    import mink
    from importlib.metadata import version

    if version("mink") != "0.0.13":
        raise ValueError("Collision inequality units must be reverified for this Mink version")

    class DisplacementCollisionLimit(mink.CollisionAvoidanceLimit):
        def compute_qp_inequalities(self, configuration, dt):
            # solve_ik solves delta_q, then returns delta_q/dt. Its collision
            # implementation alone divides clearance by dt, unlike both
            # ConfigurationLimit and VelocityLimit. A unit integration interval
            # gives the correct displacement bound without touching geometry.
            constraint = super().compute_qp_inequalities(configuration, 1.0)
            # Upstream freezes the bound at zero after clearance is lost. A
            # differential solve can then accumulate nonlinear penetration.
            # Retain its exact normal Jacobian but require clearance recovery.
            geometry_forward(self.model, configuration.data)
            manifold = {}
            for measured in configuration.data.contact[: configuration.data.ncon]:
                pair = tuple(sorted((int(measured.geom1), int(measured.geom2))))
                manifold[pair] = min(manifold.get(pair, 0.0), float(measured.dist))
            for index, pair in enumerate(self.geom_id_pairs):
                if np.all(self.model.geom_type[list(pair)] == mujoco.mjtGeom.mjGEOM_BOX):
                    centre_distance = np.linalg.norm(
                        configuration.data.geom_xpos[pair[1]] - configuration.data.geom_xpos[pair[0]]
                    )
                    radii = np.linalg.norm(self.model.geom_size[list(pair)], axis=1).sum()
                    if centre_distance - radii >= self.collision_detection_distance:
                        constraint.G[index] = 0.0
                        constraint.h[index] = np.inf
                        continue
                    distance, gradient = box_separation(self.model, configuration.data, *pair)
                    if distance >= self.collision_detection_distance:
                        constraint.G[index] = 0.0
                        constraint.h[index] = np.inf
                    else:
                        constraint.G[index] = -gradient
                        clearance = distance - self.minimum_distance_from_collisions
                        constraint.h[index] = self.gain * (distance if distance < 0 else max(clearance, 0.0))
                    continue
                if not np.isfinite(constraint.h[index]):
                    continue
                contact = self._compute_contact_with_minimum_distance(configuration.data, *pair)
                clearance = contact.dist - self.minimum_distance_from_collisions
                # MuJoCo 3.10's distance proxy can report deep negative overlap
                # for disjoint thin boxes near a separating axis. Recovery must
                # use the exact collision manifold also used by admission.
                penetration = manifold.get(pair, 0.0)
                if contact.dist < 0 and penetration == 0:
                    self.proxy_negative_without_contact = (
                        getattr(self, "proxy_negative_without_contact", 0) + 1
                    )
                constraint.h[index] = self.gain * (penetration if contact.dist < 0 else max(clearance, 0.0))
            return constraint

    result = DisplacementCollisionLimit(model, pairs, **settings)
    result.geom_id_pairs = sorted(set(result.geom_id_pairs))
    result.max_num_contacts = len(result.geom_id_pairs)
    return result


def _upstream(root):
    root = Path(root).resolve()
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != GMR_REVISION:
        raise ValueError(f"GMR revision mismatch: {actual}")
    files = ("general_motion_retargeting/params.py", "general_motion_retargeting/motion_retarget.py")
    for name in files:
        pristine = subprocess.check_output(["git", "-C", str(root), "show", f"{GMR_REVISION}:{name}"])
        if (root / name).read_bytes() != pristine:
            raise ValueError(f"Pinned GMR source was modified: {name}")
    package_name = "_k1_pinned_gmr"
    package = types.ModuleType(package_name)
    package.__path__ = [str(root / "general_motion_retargeting")]
    sys.modules[package_name] = package
    # The public package __init__ imports GUI/SMPL/torch; headless retargeting
    # loads the exact upstream params and motion modules without those extras.
    modules = {}
    for name in ("params", "motion_retarget"):
        spec = importlib.util.spec_from_file_location(
            package_name + "." + name, root / "general_motion_retargeting" / (name + ".py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    import mink

    proxy = types.SimpleNamespace(**{name: getattr(mink, name) for name in dir(mink)})
    proxy.solve_ik = checked_mink_solve
    modules["motion_retarget"].mink = proxy
    return modules, {name: sha256(root / name) for name in files}


def make_bridge(robot, motion, upstream, directory):
    import mink

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    xml_path = directory / "exact-k1.xml"
    mujoco.mj_saveLastXML(str(xml_path), robot.model)
    modules, hashes = _upstream(upstream)
    config = dict(
        robot_root_name="trunk",
        human_root_name="pelvis",
        ground_height=0.0,
        human_height_assumption=1.0,
        use_ik_match_table1=True,
        use_ik_match_table2=True,
        human_scale_table=motion.scales,
        ik_match_table1={},
        ik_match_table2={},
    )
    for key, body in BODY_MAP.items():
        foot = key.endswith("_foot")
        hip = key.endswith("_hip")
        head = key == "head"
        offset = [0.0, 0.0, -0.025] if foot else [0.0, 0.0, 0.0]
        # Toe ray slopes down from the ankle even with a flat sole. The SOMA
        # measured ray is corrected by its declared +25 degree anatomical angle.
        rot_offset = quaternion(Rotation.from_euler("y", -np.deg2rad(25))) if foot else [1.0, 0.0, 0.0, 0.0]
        config["ik_match_table1"][body] = [
            key,
            100 if foot else 10 if key == "pelvis" else 0,
            30 if foot else 10,
            offset,
            list(rot_offset),
        ]
        config["ik_match_table2"][body] = [
            key,
            100 if foot else 0 if hip else 10,
            30 if foot else 2 if head else 5,
            offset,
            list(rot_offset),
        ]
    config_path = directory / "soma-to-exact-k1.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    params = modules["params"]
    params.ROBOT_XML_DICT["exact_k1"] = xml_path
    params.IK_CONFIG_DICT["soma_proportional"] = {"exact_k1": config_path}
    retargeter = modules["motion_retarget"].GeneralMotionRetargeting(
        "soma_proportional", "exact_k1", verbose=False, solver="daqp", use_velocity_limit=True
    )
    model = retargeter.model
    if tuple(model.joint(i).name for i in range(1, model.njnt)) != JOINT_NAMES:
        raise ValueError("GMR K1 joint ordering differs")
    for name in (
        "jnt_axis",
        "jnt_range",
        "body_pos",
        "body_quat",
        "geom_type",
        "geom_bodyid",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_contype",
        "geom_conaffinity",
        "mesh_vert",
        "mesh_face",
    ):
        if not np.allclose(getattr(model, name), getattr(robot.model, name), atol=1e-6, rtol=1e-6):
            raise ValueError(f"GMR exact K1 bridge changed {name}")
    position = mink.ConfigurationLimit(model, gain=1.0, min_distance_from_limits=0.001)
    velocity = mink.VelocityLimit(model, dict(zip(JOINT_NAMES, robot.velocity_limit)))
    frame_budget = mink.ConfigurationLimit(model, gain=1.0, min_distance_from_limits=0.001)
    active_geoms = [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] != 0 and (model.geom_contype[i] or model.geom_conaffinity[i])
    ]
    collision = displacement_collision_limit(
        model,
        [(active_geoms, active_geoms)],
        gain=0.7,
        minimum_distance_from_collisions=0.004,
        collision_detection_distance=0.035,
    )
    retargeter.ik_limits = [position, velocity, frame_budget, collision]
    retargeter.configuration.update(robot.neutral_qpos.copy())
    return (
        retargeter,
        frame_budget,
        dict(
            gmr_source_sha256=hashes,
            bridge_xml_sha256=sha256(xml_path),
            ik_config_sha256=sha256(config_path),
            mink_version=__import__("importlib.metadata", fromlist=["version"]).version("mink"),
            mink_solve_ik_signature=str(inspect.signature(mink.solve_ik)),
            mink_limits_keyword_verified=True,
            joint_names=list(JOINT_NAMES),
            velocity_limits_rad_s=robot.velocity_limit.tolist(),
            frame_budget="joint configuration interval anchored before all upstream iterative solves",
            self_collision_pair_count=len(collision.geom_id_pairs),
            collision_inequality_units="delta_q; pinned Mink 0.0.13 velocity-bound mismatch corrected",
            nonlinear_collision_check="exact self contacts; constrained articulated step projection, then checked backtracking",
            control_chord_collision_check="500 Hz exact collision scan; joint/speed-bounded articulated projection, then checked backtracking",
            box_distance_contract="oriented-box separating-axis gap and full analytic derivative; stable at contact",
            exact_collision_model=True,
        ),
    )


def _sole_points(robot, data):
    points = []
    for side in ("left", "right"):
        body = robot.model.body(side + "_ankle_roll_link").id
        corners = np.array([[x, y, -0.038] for x in (-0.064, 0.116) for y in (-0.035, 0.035)])
        points.append(data.xpos[body] + corners @ data.xmat[body].reshape(3, 3).T)
    return np.asarray(points)


def _ground_lift(robot, data):
    correction = max(0.0, 0.0005 - float(_sole_points(robot, data)[..., 2].min()))
    for contact in data.contact[: data.ncon]:
        if 0 in robot.model.geom_bodyid[[contact.geom1, contact.geom2]]:
            correction = max(correction, 0.0005 - float(contact.dist))
    return correction


def arrays_from_qpos(qpos, times, robot, *, lift=True, source_contacts=None):
    qpos = np.array(qpos, copy=True)
    data = mujoco.MjData(robot.model)
    landmarks, soles, lifts = [], [], []
    for pose in qpos:
        data.qpos[:] = pose
        geometry_forward(robot.model, data)
        correction = _ground_lift(robot, data) if lift else 0.0
        pose[2] += correction
        data.qpos[:] = pose
        geometry_forward(robot.model, data)
        landmarks.append(robot.landmarks(data))
        soles.append(_sole_points(robot, data))
        lifts.append(correction)
    if lift:
        # Offline height envelope over saved 500 Hz command chords. Lifting both
        # endpoints by the interval's maximum deficit clears every sampled
        # point; neighboring lifts can only increase clearance. Source seconds
        # and joint motion remain unchanged; derivatives are rebuilt afterward.
        swept_lift = np.zeros(len(qpos))
        for index in range(len(qpos) - 1):
            correction = 0.0
            for fraction in np.arange(1, 10) / 10:
                data.qpos[:] = (1 - fraction) * qpos[index] + fraction * qpos[index + 1]
                data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
                geometry_forward(robot.model, data)
                correction = max(correction, _ground_lift(robot, data))
            swept_lift[index : index + 2] = np.maximum(swept_lift[index : index + 2], correction)
        qpos[:, 2] += swept_lift
        lifts = np.asarray(lifts) + swept_lift
        landmarks, soles = [], []
        for pose in qpos:
            data.qpos[:] = pose
            geometry_forward(robot.model, data)
            landmarks.append(robot.landmarks(data))
            soles.append(_sole_points(robot, data))
    landmarks, soles = np.asarray(landmarks), np.asarray(soles)
    dt = np.diff(times)
    joint_velocity = np.zeros((len(times), 22))
    root_velocity = np.zeros((len(times), 6))
    joint_velocity[1:] = np.diff(qpos[:, 7:], axis=0) / dt[:, None]
    root_velocity[1:, :3] = np.diff(qpos[:, :3], axis=0) / dt[:, None]
    rotations = rotation(qpos[:, 3:7])
    root_velocity[1:, 3:] = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / dt[:, None]
    sole_velocity = np.zeros_like(soles)
    sole_velocity[1:] = np.diff(soles, axis=0) / dt[:, None, None, None]
    height = soles[..., 2].min(axis=-1)
    speed = np.linalg.norm(sole_velocity[..., :2].mean(axis=2), axis=-1)
    confidence = np.clip(1 - height / 0.025, 0, 1) * np.clip(1 - speed / 0.4, 0, 1)
    if source_contacts is not None:
        confidence = np.minimum(confidence, source_contacts)
    values = dict(
        root_position=qpos[:, :3],
        root_orientation=qpos[:, 3:7],
        root_velocity=root_velocity,
        joint_position=qpos[:, 7:],
        joint_velocity=joint_velocity,
        landmarks=landmarks,
        contacts=(confidence >= 0.5).astype(float),
        contact_confidence=confidence,
        valid=np.ones(len(times)),
    )
    return values, np.asarray(lifts)


def build_core(
    source,
    robot,
    upstream,
    bridge_directory,
    metadata,
    max_seconds=None,
    *,
    source_format="soma",
    progress=None,
    canonical_motion=None,
):
    loaders = {"soma": load_soma, "lafan1": load_lafan}
    if source_format == "canonical" and canonical_motion is not None:
        motion = canonical_motion
    elif source_format in loaders and canonical_motion is None:
        motion = loaders[source_format](source)
    else:
        raise ValueError("Unsupported explicit GMR source format: " + source_format)
    motion.scales = {key: value * robot.neutral_qpos[2] / 0.54342176 for key, value in motion.scales.items()}
    retargeter, frame_budget, contract = make_bridge(robot, motion, upstream, bridge_directory)
    end = motion.times[-1] if max_seconds is None else min(max_seconds, motion.times[-1])
    times = np.arange(0.0, end + 1e-10, robot.control_dt)
    indices = np.searchsorted(motion.times, times + 1e-12, side="right") - 1
    origin = motion.positions[0, 0].copy()
    origin[2] = 0
    first_root = motion.frames[0]["pelvis"][1]
    forward = first_root.apply([1.0, 0.0, 0.0])
    yaw = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))
    poses, target_errors, raw_source_contacts, chord_corrections = [], [], [], []
    import mink

    temporal = mink.PostureTask(retargeter.model, cost=TEMPORAL_POSTURE_COST)
    root_task = mink.FrameTask(
        "trunk", "body", position_cost=SOURCE_ROOT_COST, orientation_cost=SOURCE_ROOT_COST, lm_damping=1.0
    )
    for tick, index in enumerate(indices):
        if progress is not None and tick % 100 == 0:
            progress(tick, len(indices), "retargeting")
        frame = {
            key: [yaw.apply(value[0] - origin), quaternion(yaw * value[1])]
            for key, value in motion.frames[index].items()
        }
        root_task.set_target(
            mink.SE3.from_rotation_and_translation(
                mink.SO3(frame["pelvis"][1]), frame["pelvis"][0] * motion.scales["pelvis"]
            )
        )
        retargeter.configuration.k1_source_root_task = root_task
        if tick == 0:
            # Offline first-pose solve is an initial condition, never a physical
            # neutral-to-moving reset. Connector construction supplies that path.
            for _ in range(12):
                pose = retargeter.retarget(copy.deepcopy(frame))
            chord_corrections.append(0.0)
        else:
            previous = retargeter.configuration.q.copy()
            predicted = previous.copy()
            if tick > 1:
                predicted[7:] += previous[7:] - poses[-2][7:]
            predicted[7:] = np.clip(
                predicted[7:],
                robot.limits[:, 0] + JOINT_LIMIT_POSTURE_BUFFER,
                robot.limits[:, 1] - JOINT_LIMIT_POSTURE_BUFFER,
            )
            clearance = np.minimum(previous[7:] - robot.limits[:, 0], robot.limits[:, 1] - previous[7:])
            limit_cost = TEMPORAL_POSTURE_COST * np.maximum(1.0, 0.025 / np.maximum(clearance, 0.001))
            temporal.set_cost(np.r_[np.zeros(6), limit_cost])
            temporal.set_target(predicted)
            retargeter.configuration.k1_temporal_task = temporal
            frame_budget.lower[7:] = np.maximum(
                robot.limits[:, 0] + 0.001, previous[7:] - robot.velocity_limit * robot.control_dt
            )
            frame_budget.upper[7:] = np.minimum(
                robot.limits[:, 1] - 0.001, previous[7:] + robot.velocity_limit * robot.control_dt
            )
            pose = retargeter.retarget(frame)
            proposal_pose = pose.copy()
            pose = safe_control_pose(
                robot.model,
                poses[-1],
                pose,
                samples=round(robot.control_dt / robot.model.opt.timestep),
                velocity_limits=robot.velocity_limit,
                dt=robot.control_dt,
            )
            retargeter.configuration.update(pose)
            chord_corrections.append(float(np.sqrt(np.mean((pose[7:] - proposal_pose[7:]) ** 2))))
        poses.append(pose)
        target_errors.append(float(retargeter.error2()))
        p = motion.positions[index]
        prior = motion.positions[indices[tick - 1]] if tick else p
        speed = np.linalg.norm(p[[11, 15], :2] - prior[[11, 15], :2], axis=-1) / robot.control_dt
        # Human ankle centres are above the ground, unlike K1 sole corners.
        foot_height = np.minimum(p[[11, 15], 2] - 0.10, p[[12, 16], 2] - 0.025)
        raw_source_contacts.append(
            np.clip(1 - np.maximum(foot_height, 0) / 0.09, 0, 1) * np.clip(1 - speed / 0.8, 0, 1)
        )
    if progress is not None:
        progress(len(indices), len(indices), "geometry_and_velocities")
    values, lifts = arrays_from_qpos(poses, times, robot, source_contacts=raw_source_contacts)
    from .reference_articulation import source_freeze_runs

    source_positions = motion.positions[indices] * motion.scales["pelvis"]
    generated_pose = np.c_[values["root_position"], values["root_orientation"], values["joint_position"]]
    freeze = dict(
        diagnostic_only=True,
        minimum_hold_seconds=0.1,
        whole_body=source_freeze_runs(generated_pose, source_positions, robot.control_dt),
        legs=source_freeze_runs(
            generated_pose,
            source_positions,
            robot.control_dt,
            columns=slice(17, None),
            source_landmarks=[9, 10, 11, 12, 13, 14, 15, 16],
        ),
    )
    versions = {
        "soma": VERSION,
        "lafan1": "upstream-gmr-lafan-exact-k1-v2",
        "canonical": "upstream-gmr-canonical-exact-k1-v2",
    }
    metadata = {
        **metadata,
        "retarget_version": versions[source_format],
        "gmr_revision": GMR_REVISION,
        "adapter_sha256": sha256(__file__),
        "gmr_limit_contract": contract,
        "model_signature": robot.signature,
        "joint_names": list(JOINT_NAMES),
        "conventions": CONVENTIONS,
        "source_path": str(Path(source).resolve()),
        "source_sha256": motion.source_sha256,
        "source_dt_s": motion.source_dt,
        "raw_source_frames": len(motion.times),
        "raw_source_end_s": float(motion.times[-1]),
        "source_motion_id": metadata.get("source_motion_id", "bones_seed/" + Path(source).stem),
        "source_frame_indices": indices.tolist(),
        "raw_source_times": motion.times[indices].tolist(),
        "core_timing_policy": "original physical seconds; causal latest-source sample on 50 Hz clock",
        "core_unplayed_tail_s": float(motion.times[-1] - times[-1]),
        "source_format": source_format,
        "anatomical_adapter": {
            "soma": "SOMA replace-offset, centimetres, proper Y-up basis; pelvis-forward body axes",
            "lafan1": "LAFAN Hips-root replace-offset, centimetres, proper Y-up basis; pelvis-forward body axes",
            "canonical": "Declared canonical metres/Z-up landmarks; pelvis-forward body axes",
        }[source_format],
        "human_scale_table": motion.scales,
        "root_yaw_transform_rad": float(yaw.as_rotvec()[2]),
        "root_xy_origin_m": origin.tolist(),
        "is_mirror": False,
        "physics_qualified": False,
        "sole_height_repair": {
            "maximum_lift_m": float(lifts.max()),
            "rms_lift_m": float(np.sqrt(np.mean(lifts**2))),
            "method": "offline 500 Hz sole-corner and all-body floor-contact height envelope; fresh FK and causal world-twist derivatives",
        },
        "source_distortion": {
            "gmr_task_error_mean": float(np.mean(target_errors)),
            "gmr_task_error_p95": float(np.quantile(target_errors, 0.95)),
            "control_chord_constrained_frames": int(np.count_nonzero(chord_corrections)),
            "control_chord_correction_rms_rad": float(np.sqrt(np.mean(np.square(chord_corrections)))),
        },
        "temporal_regularization": dict(
            posture_cost=TEMPORAL_POSTURE_COST,
            joint_limit_posture_buffer_rad=JOINT_LIMIT_POSTURE_BUFFER,
            joint_limit_cost="posture cost times max(1, .025/max(clearance_rad,.001))",
            source_root_cost=SOURCE_ROOT_COST,
            method="same upstream stages plus constant-velocity joint prediction and continuous joint-limit repulsion",
            source_clock_unchanged=True,
            hard_limits_unchanged=True,
        ),
        "generation_freeze_diagnostics": freeze,
        "solver_diagnostics": {
            "primary": "daqp",
            "retry": "quadprog",
            "same_constraints_preserved": True,
            "retry_count": getattr(retargeter.configuration, "k1_solver_retries", 0),
            "nonlinear_step_projection_count": getattr(retargeter.configuration, "k1_step_projections", 0),
            "distance_proxy_negative_without_manifold_contact": getattr(
                retargeter.ik_limits[-1], "proxy_negative_without_contact", 0
            ),
        },
        "variant": "moving",
        "source_id": metadata["id"],
        "taskspace_core": True,
        "segments": [dict(name="core", first_frame=0, last_frame=len(times) - 1)],
        "core_frame_range": [0, len(times)],
    }
    return MotionClip(times, values, metadata, motion.times[indices], motion.times[indices])


def _hermite(a, b, va, vb, t, duration):
    s = np.asarray(t)[:, None] / duration
    return (
        (2 * s**3 - 3 * s**2 + 1) * a
        + (s**3 - 2 * s**2 + s) * duration * va
        + (-2 * s**3 + 3 * s**2) * b
        + (s**3 - s**2) * duration * vb
    )


def add_connectors(core, robot, seconds=2.0):
    count = round(seconds / robot.control_dt)
    if count < 2 or not np.isclose(count * robot.control_dt, seconds):
        raise ValueError("Connector duration must be an integer number of control ticks")
    q = np.c_[core.values["root_position"], core.values["root_orientation"], core.values["joint_position"]]
    endpoints = []
    for pose in (q[0], q[-1]):
        neutral = robot.neutral_qpos.copy()
        neutral[:2] = pose[:2]
        forward = rotation(pose[3:7]).apply([1.0, 0.0, 0.0])
        neutral[3:7] = quaternion(Rotation.from_euler("z", np.arctan2(forward[1], forward[0])))
        endpoints.append(neutral)

    # Translation and hinges use boundary-velocity cubic Hermite connectors.
    # Rotation uses the same tangent-space polynomial; core quaternions remain
    # byte-identical and source clocks are separately retained in metadata.
    def bridge(a, b, va, vb, samples):
        result = np.zeros((len(samples), 29))
        channels = np.r_[0:3, 7:29]
        scale = np.ones(25)
        lower, upper = np.zeros(25), np.ones(25)
        check_times = np.linspace(0.0, seconds, 1001)
        for _ in range(32):
            tested = _hermite(a[channels], b[channels], va * scale, vb * scale, check_times, seconds)
            valid = np.r_[
                np.ones(3, bool),
                np.all(
                    (tested[:, 3:] >= robot.limits[:, 0] + 1e-8)
                    & (tested[:, 3:] <= robot.limits[:, 1] - 1e-8),
                    axis=0,
                ),
            ]
            lower = np.where(valid, scale, lower)
            upper = np.where(valid, upper, scale)
            scale = np.where(valid & (scale == 1.0), 1.0, (lower + upper) / 2)
        rel = (rotation(a[3:7]).inv() * rotation(b[3:7])).as_rotvec()
        s = samples / seconds
        result[:, 3:7] = quaternion(
            rotation(a[3:7]) * Rotation.from_rotvec((3 * s**2 - 2 * s**3)[:, None] * rel)
        )
        scan = np.zeros((len(check_times), 29))
        scan_s = check_times / seconds
        scan[:, 3:7] = quaternion(
            rotation(a[3:7]) * Rotation.from_rotvec((3 * scan_s**2 - 2 * scan_s**3)[:, None] * rel)
        )
        data = mujoco.MjData(robot.model)
        tangent_scale = 1.0
        for _ in range(14):
            scan[:, channels] = _hermite(
                a[channels],
                b[channels],
                va * lower * tangent_scale,
                vb * lower * tangent_scale,
                check_times,
                seconds,
            )
            if all(_self_clear(robot.model, data, pose) for pose in scan):
                break
            tangent_scale *= 0.5
        else:
            tangent_scale = 0.0
        result[:, channels] = _hermite(
            a[channels], b[channels], va * lower * tangent_scale, vb * lower * tangent_scale, samples, seconds
        )
        return result

    velocity = np.c_[core.values["root_velocity"][:, :3], core.values["joint_velocity"]]
    starting_velocity = (q[1, np.r_[0:3, 7:29]] - q[0, np.r_[0:3, 7:29]]) / robot.control_dt
    lead = bridge(endpoints[0], q[0], np.zeros(25), starting_velocity, np.arange(count) * robot.control_dt)
    stop = bridge(q[-1], endpoints[1], velocity[-1], np.zeros(25), np.arange(1, count + 1) * robot.control_dt)
    combined_q = np.r_[lead, q, stop]
    times = np.arange(len(combined_q)) * robot.control_dt
    values, lifts = arrays_from_qpos(combined_q, times, robot)
    # Height repair applies to connectors only; the admitted core stays exact.
    for key in (
        "root_position",
        "root_orientation",
        "joint_position",
        "landmarks",
        "contacts",
        "contact_confidence",
    ):
        values[key][count : count + len(q)] = core.values[key]
    final_q = np.c_[values["root_position"], values["root_orientation"], values["joint_position"]]
    derivatives, _ = arrays_from_qpos(final_q, times, robot, lift=False)
    values["root_velocity"] = derivatives["root_velocity"]
    values["joint_velocity"] = derivatives["joint_velocity"]
    metadata = {
        **core.metadata,
        "id": core.metadata["id"] + "-connector",
        "variant": "connector",
        "segments": [
            dict(name="startup", first_frame=0, last_frame=count - 1),
            dict(name="core", first_frame=count, last_frame=count + len(q) - 1),
            dict(name="stopping", first_frame=count + len(q), last_frame=len(times) - 1),
        ],
        "core_frame_range": [count, count + len(q)],
        "connector_duration_s": seconds,
        "connector_policy": "neutral endpoints, joint-limit-bounded boundary-velocity Hermite; core poses and duration unchanged",
        "connector_velocity_constraint": "boundary tangents reduced only where polynomial would cross a position limit; seam derivatives reconstructed",
        "connector_maximum_sole_lift_m": float(lifts.max()),
        "raw_core_source_times": core.source_times.tolist(),
        "composite_clock": "source/received clocks are composite availability; raw core clock stored separately",
    }
    return MotionClip(times, values, metadata, times.copy(), times.copy())


def exact_fk_extras(clip, robot):
    data = mujoco.MjData(robot.model)
    linear, angular, orientations = [], [], []
    jacp, jacr = np.zeros((3, robot.model.nv)), np.zeros((3, robot.model.nv))
    for i in range(len(clip.times)):
        data.qpos[:] = np.r_[
            clip.values["root_position"][i],
            clip.values["root_orientation"][i],
            clip.values["joint_position"][i],
        ]
        data.qvel[:] = np.r_[
            clip.values["root_velocity"][i, :3],
            rotation(clip.values["root_orientation"][i]).inv().apply(clip.values["root_velocity"][i, 3:]),
            clip.values["joint_velocity"][i],
        ]
        mujoco.mj_forward(robot.model, data)
        lv, av = [], []
        for site in robot.site_ids:
            mujoco.mj_jacSite(robot.model, data, jacp, jacr, site)
            lv.append(jacp @ data.qvel)
            av.append(jacr @ data.qvel)
        linear.append(lv)
        angular.append(av)
        orientations.append(data.xquat[robot.model.site_bodyid[robot.site_ids]].copy())
    return dict(
        landmark_velocity=np.asarray(linear),
        body_angular_velocity=np.asarray(angular),
        body_orientation=np.asarray(orientations),
    )


def save_with_extras(clip, robot, path):
    clip.save(path)
    with np.load(path, allow_pickle=False) as payload:
        arrays = {key: payload[key] for key in payload.files}
    temporary = Path(path).with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays, **exact_fk_extras(clip, robot))
    temporary.replace(path)


def unconstrained_inverse_dynamics(model, data):
    force = np.zeros(model.nv)
    mujoco.mj_rne(model, data, 1, force)
    # mj_rne omits rotor inertia, which mj_inverse adds outside rigid-body RNE.
    return force + model.dof_armature * data.qacc


def diagnose(clip, robot, audit_hz=500):
    """Independent swept collision audit and contact-wrench inverse dynamics.

    Friction-pyramid nonnegative corner forces minimize the six floating-base
    inverse-dynamics residual. Remaining generalized hinge torque is compared
    to the official symmetric torque-speed envelope. No forward rollout pass
    or physical-feasibility certificate is inferred from this diagnostic.
    """
    from .actuators import manufacturer_parameters, torque_envelope

    data = mujoco.MjData(robot.model)
    q = np.c_[clip.values["root_position"], clip.values["root_orientation"], clip.values["joint_position"]]
    worst_ground, worst_self, nonfoot = 0.0, 0.0, 0.0
    interpolated_ticks = int(round((clip.times[-1] - clip.times[0]) * audit_hz)) + 1
    foot_bodies = {robot.model.body(side + "_ankle_roll_link").id for side in ("left", "right")}
    collision_pairs = set()
    for t in np.arange(interpolated_ticks) / audit_hz:
        index = min(int(np.floor((t + 1e-10) / robot.control_dt)), len(q) - 1)
        following = min(index + 1, len(q) - 1)
        alpha = np.clip((t - clip.times[index]) / robot.control_dt, 0, 1)
        data.qpos[:] = (1 - alpha) * q[index] + alpha * q[following]
        # Normalized shortest-arc interpolation is sufficient at the small
        # 20ms knot separation and preserves all exact knot orientations.
        qa, qb = q[index, 3:7], q[following, 3:7]
        if np.dot(qa, qb) < 0:
            qb = -qb
        data.qpos[3:7] = (1 - alpha) * qa + alpha * qb
        data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
        geometry_forward(robot.model, data)
        for contact in data.contact[: data.ncon]:
            penetration = max(0.0, -float(contact.dist))
            bodies = robot.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if 0 in bodies:
                worst_ground = max(worst_ground, penetration)
                if not any(b in foot_bodies for b in bodies):
                    nonfoot = max(nonfoot, penetration)
            else:
                worst_self = max(worst_self, penetration)
                if penetration > 0.001:
                    collision_pairs.add(tuple(robot.model.body(int(b)).name for b in bodies))
    velocity = np.zeros((len(q), robot.model.nv))
    for i in range(len(q)):
        velocity[i] = np.r_[
            clip.values["root_velocity"][i, :3],
            rotation(q[i, 3:7]).inv().apply(clip.values["root_velocity"][i, 3:]),
            clip.values["joint_velocity"][i],
        ]
    acceleration = np.zeros_like(velocity)
    acceleration[1:] = np.diff(velocity, axis=0) / np.diff(clip.times)[:, None]
    parameters = manufacturer_parameters()
    from .actuators import effective_model, ACTUATOR_PROFILE

    model = effective_model(robot, {"actuator_profile": ACTUATOR_PROFILE})
    dynamics = mujoco.MjData(model)
    force, jp, jr = np.zeros(model.nv), np.zeros((3, model.nv)), np.zeros((3, model.nv))
    residuals, torque_ratios, slips, force_peaks = [], [], [], []
    rays = np.array([[0.7, 0, 1], [-0.7, 0, 1], [0, 0.7, 1], [0, -0.7, 1]])
    for i, pose in enumerate(q):
        dynamics.qpos[:] = pose
        dynamics.qvel[:] = velocity[i]
        dynamics.qacc[:] = acceleration[i]
        mujoco.mj_forward(model, dynamics)
        dynamics.qacc[:] = acceleration[i]
        force[:] = unconstrained_inverse_dynamics(model, dynamics)
        corners = _sole_points(robot, dynamics)
        columns = []
        for side_index, side in enumerate(("left", "right")):
            if corners[side_index, :, 2].min() > 0.035:
                continue
            body = model.body(side + "_ankle_roll_link").id
            for point in corners[side_index]:
                mujoco.mj_jac(model, dynamics, jp, jr, point, body)
                columns.extend((jp.T @ rays.T).T)
                slips.append(float(np.linalg.norm((jp @ velocity[i])[:2])))
        if columns:
            jacobian = np.asarray(columns).T
            # Scale moment residual by a declared 0.5m characteristic length.
            weights = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
            matrix = np.vstack([jacobian[:6] * weights[:, None], np.eye(jacobian.shape[1]) * 1e-6])
            target = np.r_[force[:6] * weights, np.zeros(jacobian.shape[1])]
            result = lsq_linear(matrix, target, bounds=(0.0, np.inf), method="bvls", tol=1e-6, max_iter=60)
            applied = jacobian @ result.x
            force_peaks.append(float(result.x.sum()))
        else:
            applied = np.zeros_like(force)
            force_peaks.append(0.0)
        residuals.append(float(np.linalg.norm((force - applied)[:6] * [1, 1, 1, 2, 2, 2])))
        envelope = torque_envelope(
            velocity[i, 6:], parameters["effort"], parameters["velocity"], parameters["knee"]
        )
        torque_ratios.append(float(np.max(np.abs((force - applied)[6:]) / np.maximum(envelope, 1e-6))))
    speed_ratio = float(np.max(np.abs(clip.values["joint_velocity"]) / robot.velocity_limit))
    joint_excess = float(
        np.maximum(np.maximum(robot.limits[:, 0] - q[:, 7:], q[:, 7:] - robot.limits[:, 1]), 0).max()
    )
    # Admission is intentionally geometry only. Dynamic and slip metrics remain
    # visible risks; qualification is delegated to real physics rollouts.
    reasons = []
    if worst_ground > 0.005:
        reasons.append("ground_penetration_over_5mm")
    if nonfoot > 0.001:
        reasons.append("nonfoot_ground_penetration")
    if worst_self > 0.001:
        reasons.append("self_penetration_over_1mm")
    if joint_excess > 1e-7:
        reasons.append("joint_position_limit")
    if speed_ratio > 1 + 1e-5:
        reasons.append("manufacturer_velocity_limit")
    return dict(
        version=VERSION + "-audit",
        accepted=not reasons,
        rejection_reasons=reasons,
        geometry_audited=True,
        audit_hz=audit_hz,
        samples=interpolated_ticks,
        max_ground_penetration_m=worst_ground,
        max_nonfoot_penetration_m=nonfoot,
        max_self_penetration_m=worst_self,
        self_collision_pairs=sorted(collision_pairs),
        joint_limit_max_error_rad=joint_excess,
        joint_speed_max_ratio=speed_ratio,
        gmr_limit_contract=clip.metadata["gmr_limit_contract"],
        physics_qualified=False,
        stance_slip_p95_m_s=float(np.quantile(slips, 0.95)) if slips else 0.0,
        dynamics=dict(
            method="official-armature inverse dynamics, nonnegative 0.7 friction-pyramid corner forces",
            contact_geometry_height_threshold_m=0.035,
            moment_equivalent_length_m=0.5,
            base_wrench_residual_p95_n_equivalent=float(np.quantile(residuals, 0.95)),
            base_wrench_residual_max_n_equivalent=float(max(residuals)),
            torque_speed_ratio_p95=float(np.quantile(torque_ratios, 0.95)),
            torque_speed_ratio_max=float(max(torque_ratios)),
            support_force_peak_n=float(max(force_peaks)),
            diagnostic_only=True,
        ),
    )
