"""Convert between robot poses (m, xyzw) and Datum tool poses (cm, roll/pitch/yaw)."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from ..protocol import FIELDS, check_fields


def _vector(values, n):
    v = np.asarray(values, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"expected {n} finite values")
    return v


def _orientation(xyzw):
    q = _vector(xyzw, 4)
    if abs(np.linalg.norm(q) - 1) > 1e-3:
        raise ValueError("expected a unit quaternion in xyzw order")
    return Rotation.from_quat(q)


class Calibration:
    """Three measured tool positions on a level table and one reference orientation."""

    def __init__(self, *, center_m, forward_m, left_m, down_xyzw, center_cm, tool_offset_m):
        center = _vector(center_m, 3)
        x = _vector(forward_m, 3) - center
        x[2] = 0
        if np.linalg.norm(x) < 1e-4:
            raise ValueError("forward point too close to center")
        x /= np.linalg.norm(x)
        up = [0, 0, 1]
        y = np.cross(up, x)
        if y @ (_vector(left_m, 3) - center) < 1e-4:
            raise ValueError("left point must be on the positive y side")
        self.axes = Rotation.from_matrix([x, y, up])
        self.origin = center - self.axes.inv().apply(_vector(center_cm, 3) / 100)
        self.tool = _vector(tool_offset_m, 3).copy()
        down = self.axes * _orientation(down_xyzw)
        self.mount = down.inv() * Rotation.from_matrix(np.diag([1, -1, -1]))

    def to_model(self, pose):
        """Keep full precision for wrist alignment and relative actions."""
        pose = _vector(pose, 7)
        hand = _orientation(pose[3:])
        xyz = self.axes.apply(pose[:3] + hand.apply(self.tool) - self.origin) * 100
        rpy = (self.axes * hand * self.mount).as_euler("xyz")
        return np.concatenate((xyz, rpy))

    def to_robot(self, tool_pose):
        values = _vector(tool_pose, 6)
        hand = self.axes.inv() * Rotation.from_euler("xyz", values[3:]) * self.mount.inv()
        xyz = self.origin + self.axes.inv().apply(values[:3] / 100) - hand.apply(self.tool)
        return tuple(xyz.tolist() + hand.as_quat(canonical=True).tolist())


@dataclass(frozen=True)
class Command:
    pose: tuple[float, ...]
    gripper: Literal["open", "close", "hold"]
    limited: bool


@dataclass(frozen=True)
class Limits:
    """Application bounds. The hardware controller must independently validate every move."""

    xyz_cm: tuple[tuple[float, float], ...]
    max_step_m: float
    max_tilt_rad: float
    max_turn_rad: float

    def __post_init__(self):
        box = np.asarray(self.xyz_cm, dtype=float)
        if box.shape != (3, 2) or not np.isfinite(box).all() or np.any(box[:, 0] >= box[:, 1]):
            raise ValueError("expected [min, max] in cm for each of x, y, z")
        if not np.isfinite(self.max_step_m) or self.max_step_m <= 0:
            raise ValueError("expected a positive max_step_m")
        if not 0 < self.max_tilt_rad < np.pi / 2 or not 0 < self.max_turn_rad <= np.pi:
            raise ValueError("invalid tilt or turn limit")

    def command(self, calibration: Calibration, pose, action: dict) -> Command:
        check_fields(action, "action")
        current = calibration.to_model(pose)
        low, high = np.asarray(self.xyz_cm).T
        if np.any(current[:3] < low - 1e-8) or np.any(current[:3] > high + 1e-8):
            raise ValueError("measured tool position outside workspace")
        delta = _vector([action["arm"][k] for k in FIELDS["arm"]], 6)
        target = _vector(current + delta, 6)
        xyz = target[:3].clip(low, high)
        limited = not np.array_equal(xyz, target[:3])
        target[:3] = xyz

        def tilt(rpy):
            return Rotation.from_euler("xyz", rpy).as_matrix()[2, 2] > -np.cos(self.max_tilt_rad)

        if tilt(current[3:]):
            raise ValueError("measured orientation outside tilt limit")
        if tilt(target[3:]):
            target[3:] = current[3:]
            limited = True
        goal = np.array(calibration.to_robot(target))
        turn = _orientation(pose[3:]).inv() * _orientation(goal[3:])
        if turn.magnitude() > self.max_turn_rad:
            raise ValueError("requested rotation exceeds max_turn_rad")
        travel = goal[:3] - pose[:3]
        distance = np.linalg.norm(travel)
        if distance > self.max_step_m:
            goal[:3] = pose[:3] + travel * (self.max_step_m / distance)
            limited = True
        # A rotating tool can move across a boundary even when flange travel is capped.
        final = calibration.to_model(goal)[:3]
        if np.any(final < low - 1e-8) or np.any(final > high + 1e-8):
            raise ValueError("adjusted tool target outside workspace")
        change = action["gripper"]["width"]
        grip = "open" if change > 0 else "close" if change < 0 else "hold"
        return Command(tuple(goal.tolist()), grip, limited)
