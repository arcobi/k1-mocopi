"""Bounded Sony mocopi UDP decoding and world-frame skeleton conversion."""

import struct
import math
import numpy as np
from .features import quaternion, multiply, rotate

NAMES = (
    "root",
    "torso_1",
    "torso_2",
    "torso_3",
    "torso_4",
    "torso_5",
    "torso_6",
    "torso_7",
    "neck_1",
    "neck_2",
    "head",
    "l_shoulder",
    "l_up_arm",
    "l_low_arm",
    "l_hand",
    "r_shoulder",
    "r_up_arm",
    "r_low_arm",
    "r_hand",
    "l_up_leg",
    "l_low_leg",
    "l_foot",
    "l_toes",
    "r_up_leg",
    "r_low_leg",
    "r_foot",
    "r_toes",
)
PARENTS = (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 7, 11, 12, 13, 7, 15, 16, 17, 0, 19, 20, 21, 0, 23, 24, 25)
BODY_MAP = dict(
    pelvis="root",
    head="head",
    left_hip="l_up_leg",
    right_hip="r_up_leg",
    left_knee="l_low_leg",
    right_knee="r_low_leg",
    left_foot="l_foot",
    right_foot="r_foot",
    left_shoulder="l_up_arm",
    right_shoulder="r_up_arm",
    left_elbow="l_low_arm",
    right_elbow="r_low_arm",
)
CONTAINERS = {b"head", b"sndf", b"fram", b"btrs", b"btra", b"skdf", b"bons", b"bone"}


def sample_time(packet, arrival):
    """Read mocopi's floating-point source clock, retaining arrival as fallback."""
    frame = dict(dict(chunks(packet))[b"fram"])
    for name, fmt, width in ((b"uttm", "<d", 8), (b"time", "<f", 4)):
        value = frame.get(name)
        if value is None:
            continue
        if len(value) != width:
            raise ValueError("Invalid mocopi source time width")
        stamp = struct.unpack(fmt, value)[0]
        if not math.isfinite(stamp):
            raise ValueError("Nonfinite mocopi source time")
        return "mocopi_" + name.decode(), stamp
    return "arrival", arrival


def chunks(data, depth=0, force_children=False):
    if depth > 8:
        raise ValueError("Mocopi nesting limit exceeded")
    result, offset = [], 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError("Truncated mocopi field")
        size, field = struct.unpack_from("<I4s", data, offset)
        end = offset + 8 + size
        if end > len(data) or size > 65528:
            raise ValueError("Invalid mocopi field length")
        payload = data[offset + 8 : end]
        result.append(
            (
                field,
                chunks(payload, depth + 1, force_children=field in {b"btrs", b"bons"})
                if force_children or field in CONTAINERS
                else payload,
            )
        )
        offset = end
        if len(result) > 128:
            raise ValueError("Too many mocopi fields")
    return result


def decode(packet):
    if not 8 <= len(packet) <= 65536:
        raise ValueError("Invalid UDP payload size")
    top = dict(chunks(packet))
    if b"fram" not in top:
        return None
    frame = dict(top[b"fram"])
    number = struct.unpack("<I", frame[b"fnum"])[0]
    transforms = {}
    for _, fields in frame[b"btrs"]:
        bone = dict(fields)
        index = struct.unpack("<H", bone[b"bnid"])[0]
        if not 0 <= index < len(NAMES) or index in transforms:
            raise ValueError("Invalid or duplicate mocopi bone")
        values = struct.unpack("<7f", bone[b"tran"])
        transforms[index] = (
            np.array([values[6], values[4], values[5]]),
            quaternion([values[3], values[2], values[0], values[1]]),
        )
    if len(transforms) != 27:
        raise ValueError("Mocopi frame must contain all 27 skeleton bones")
    world = {}
    for i in range(27):
        p, q = transforms[i]
        parent = PARENTS[i]
        if parent >= 0:
            pp, pq = world[NAMES[parent]]
            p, q = pp + rotate(pq, p), multiply(pq, q)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite mocopi translation")
        world[NAMES[i]] = (p, q)
    return number, {target: list(world[source]) for target, source in BODY_MAP.items()}


def demo_packet(number):
    """A documented synthetic standing skeleton, using the actual UDP encoding."""
    positions = {
        0: (0, 1.0, 0),
        **{i: (0, 0.08, 0) for i in range(1, 11)},
        11: (0.12, 0, 0),
        12: (0.08, 0, 0),
        13: (0.24, 0, 0),
        14: (0.23, 0, 0),
        15: (-0.12, 0, 0),
        16: (-0.08, 0, 0),
        17: (-0.24, 0, 0),
        18: (-0.23, 0, 0),
        19: (0.1, -0.05, 0),
        20: (0, -0.45, 0),
        21: (0, -0.45, 0),
        22: (0, 0, 0.12),
        23: (-0.1, -0.05, 0),
        24: (0, -0.45, 0),
        25: (0, -0.45, 0),
        26: (0, 0, 0.12),
    }

    def chunk(field, data):
        return struct.pack("<I4s", len(data), field) + data

    bones = b"".join(
        chunk(
            b"btra",
            chunk(b"bnid", struct.pack("<H", i))
            + chunk(b"tran", struct.pack("<7f", 0, 0, 0, 1, *positions[i])),
        )
        for i in range(27)
    )
    return chunk(b"fram", chunk(b"fnum", struct.pack("<I", number)) + chunk(b"btrs", bones))
