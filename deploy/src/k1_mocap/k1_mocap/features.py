"""Portable UFO observations and reference FK in the checkpoint's joint order."""

import json
import hashlib
from pathlib import Path
import numpy as np
from .core import validate_vector


def quaternion(q):
    q = validate_vector(q, 4).astype(np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-6:
        raise ValueError("Degenerate quaternion")
    return q / norm


def multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return np.array(
        [
            w * v - x * i - y * j - z * k,
            w * i + x * v + y * k - z * j,
            w * j - x * k + y * v + z * i,
            w * k + x * j - y * i + z * v,
        ]
    )


def cross(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        axis=-1,
    )


def rotate(q, vector):
    vector = np.asarray(vector)
    uv = cross(q[1:], vector)
    return vector + 2 * (q[0] * uv + cross(q[1:], uv))


def inverse(q):
    return np.r_[q[0], -q[1:]]


def yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def heading(angle):
    return np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])


def state_features(position, velocity, orientation, gyro, neutral):
    q, dq, gyro = validate_vector(position, 22), validate_vector(velocity, 22), validate_vector(gyro, 3)
    w, x, y, z = quaternion(orientation)
    result = np.empty(50, np.float32)
    result[:22], result[22:44] = q - neutral, dq
    # R(q)^T [0, 0, -1], without constructing two cross products.
    result[44:47] = (2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1)
    result[47:] = gyro * 0.25
    return result


def load_manifest(path):
    path = Path(path).expanduser().resolve()
    encoded = path.read_bytes()
    config = json.loads(encoded)
    if (config["schema_version"], config["reference_frames"], config["history_frames"]) != (1, 8, 4):
        raise ValueError("Unsupported UFO inference contract")
    if len(set(config["joint_names"])) != 22:
        raise ValueError("Invalid canonical joint names")
    return config, hashlib.sha256(encoded).hexdigest()


class ReferenceFeatures:
    def __init__(self, config):
        self.config = config
        self.geometry = config["geometry"]
        self.neutral_joints = np.asarray(config["neutral"])
        if len(self.geometry["parents"]) != 23:
            raise ValueError("Reference encoder requires the exact 23 articulated links")

    def compute(self, pose, velocity):
        pose, velocity = validate_vector(pose, 29), validate_vector(velocity, 28)
        geom = self.geometry
        root = quaternion(pose[3:7])
        positions, rotations = [pose[:3].astype(float)], [root]
        linear, angular = [velocity[:3].astype(float)], [rotate(root, velocity[3:6])]
        for i in range(1, 23):
            parent = geom["parents"][i]
            pre = multiply(rotations[parent], geom["orientation"][i])
            origin = positions[parent] + rotate(rotations[parent], geom["position"][i])
            address, va = geom["qpos_address"][i], geom["qvel_address"][i]
            axis, pivot = np.asarray(geom["joint_axis"][i]), np.asarray(geom["joint_pivot"][i])
            angle = (pose[address] - geom["qpos0"][address]) / 2
            hinge = np.r_[np.cos(angle), np.sin(angle) * axis]
            rotation = multiply(pre, hinge)
            rotated_pivot = rotate(rotation, pivot)
            origin += rotate(pre, pivot) - rotated_pivot
            added = rotate(pre, axis) * velocity[va]
            spin = angular[parent] + added
            speed = linear[parent] + cross(angular[parent], origin - positions[parent])
            speed += cross(added, -rotated_pivot)
            positions.append(origin)
            rotations.append(rotation)
            linear.append(speed)
            angular.append(spin)
        positions, rotations = np.array(positions), np.array(rotations)
        heading_inverse = inverse(heading(yaw(root)))
        local_pos = rotate(heading_inverse, positions - positions[0])[1:]
        local_rot = np.array([multiply(heading_inverse, q) for q in rotations])
        tan_norm = np.array(
            [np.r_[rotate(q, [1.0, 0.0, 0.0]), rotate(q, [0.0, 0.0, 1.0])] for q in local_rot]
        )
        privileged = np.r_[
            positions[0, 2],
            local_pos.ravel(),
            tan_norm.ravel(),
            rotate(heading_inverse, linear).ravel(),
            rotate(heading_inverse, angular).ravel(),
        ]
        state = state_features(pose[7:], velocity[6:], root, velocity[3:6], self.neutral_joints)
        return state, validate_vector(privileged, 343)

    def neutral(self):
        return self.compute(self.config["neutral_qpos"], np.zeros(28))
