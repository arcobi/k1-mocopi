"""Pinned upstream two-stage GMR, adapted to the exact UFO K1 model."""

import copy
import importlib.util
import sys
import types
from pathlib import Path
import numpy as np
import mink
from .features import quaternion, multiply, inverse, rotate, yaw, heading


class Retargeter:
    def __init__(self, root, manifest, human_height=1.8, smooth_tau=0.04):
        location = Path(root) / "vendor/gmr"
        package = types.ModuleType("_k1_gmr")
        package.__path__ = [str(location)]
        sys.modules[package.__name__] = package
        for name in ("params", "motion_retarget"):
            spec = importlib.util.spec_from_file_location("_k1_gmr." + name, location / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        params = sys.modules["_k1_gmr.params"]
        xml = Path(root) / "assets/k1/K1_22dof.xml"
        if not xml.is_file():
            xml = Path(root).parent / "third_party/booster_assets/robots/K1/K1_22dof.xml"
        params.ROBOT_XML_DICT["booster_k1"] = xml
        params.IK_CONFIG_DICT["mocopi"] = {"booster_k1": Path(root) / "config/mocopi_to_k1.json"}
        module = sys.modules["_k1_gmr.motion_retarget"]

        # Upstream passes limits in the old sixth position. Use the installed
        # Mink signature without mutating the upstream file or global module.
        def solve(configuration, tasks, dt, solver, damping, limits):
            return mink.solve_ik(configuration, tasks, dt, solver, damping=damping, limits=limits)

        module.mink = types.SimpleNamespace(**{**vars(mink), "solve_ik": solve})
        self.gmr = module.GeneralMotionRetargeting(
            "mocopi", "booster_k1", actual_human_height=human_height, verbose=False, use_velocity_limit=True
        )
        names = [self.gmr.model.joint(i).name for i in range(1, self.gmr.model.njnt)]
        if names != manifest["joint_names"]:
            raise ValueError("Retarget model differs from the policy joint order")
        self.gmr.model.opt.timestep = 0.020
        self.gmr.configuration.update(np.asarray(manifest["neutral_qpos"]))
        self.limits = np.asarray(manifest["joint_limits"])
        self.smooth_tau, self.previous, self.previous_stamp = smooth_tau, None, None
        self.origin, self.rotation = None, None

    def calibrate(self):
        self.origin = self.rotation = None
        self.reset_filter()

    def reset_filter(self):
        self.previous = self.previous_stamp = None

    def step(self, human, stamp):
        pose = self.gmr.retarget(copy.deepcopy(human), offset_to_ground=True)
        pose[3:7] = quaternion(pose[3:7])
        if self.origin is None:
            self.origin = pose[:3].copy()
            self.origin[2] = 0
            self.rotation = inverse(heading(yaw(pose[3:7])))
        pose[:3] = rotate(self.rotation, pose[:3] - self.origin)
        pose[3:7] = multiply(self.rotation, pose[3:7])
        pose[7:] = np.clip(pose[7:], self.limits[:, 0], self.limits[:, 1])
        velocity = np.zeros(28)
        if self.previous is not None:
            dt = stamp - self.previous_stamp
            if not 0.005 <= dt <= 0.15:
                self.previous = None
                raise ValueError("Mocopi sample clock has a gap")
            alpha = 1 - np.exp(-dt / self.smooth_tau) if self.smooth_tau > 0 else 1.0
            pose[:3] = self.previous[:3] + alpha * (pose[:3] - self.previous[:3])
            q = pose[3:7]
            if q @ self.previous[3:7] < 0:
                q = -q
            pose[3:7] = quaternion(self.previous[3:7] + alpha * (q - self.previous[3:7]))
            pose[7:] = self.previous[7:] + alpha * (pose[7:] - self.previous[7:])
            velocity[:3] = (pose[:3] - self.previous[:3]) / dt
            delta_q = quaternion(multiply(inverse(self.previous[3:7]), pose[3:7]))
            if delta_q[0] < 0:
                delta_q = -delta_q
            vector = delta_q[1:]
            norm = np.linalg.norm(vector)
            if norm > 1e-8:
                velocity[3:6] = vector / norm * (2 * np.arctan2(norm, delta_q[0])) / dt
            velocity[6:] = (pose[7:] - self.previous[7:]) / dt
        self.previous, self.previous_stamp = pose.copy(), stamp
        return pose, velocity
