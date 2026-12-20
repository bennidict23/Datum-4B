"""Optional two-camera adapter. No device discovery, network server or vendor SDK."""

import json
import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..protocol import BLOCK, FIELDS, Example, observation
from .camera import Camera, fit_shifts
from .motion import Calibration, Command, Limits

__all__ = [
    "Arm",
    "Calibration",
    "Camera",
    "Command",
    "Limits",
    "Reading",
    "fit_shifts",
    "load_policy",
    "run",
]


@dataclass(frozen=True)
class Reading:
    """One synchronized sample. Pose is (x, y, z, qx, qy, qz, qw) in metres and xyzw."""

    pose: tuple[float, ...]
    gap_cm: float
    agentview: np.ndarray
    wrist: np.ndarray


class Arm(Protocol):
    """Implement these methods in your local driver."""

    def read(self) -> Reading:
        """Return a fresh sample at rest with upright RGB views."""
        ...

    def move(self, start: Reading, target: Command) -> bool:
        """Check start and target, move and wait. Return True only to request another step."""
        ...

    def stop(self) -> None:
        """Cancel motion and enter the controller's safe hold state."""
        ...


def load_policy(model: str):
    """Load either checkpoint once and reuse it for each decision."""
    import torch

    from ..qwen import generate, load

    network, processor = load(model, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    network.eval()

    def predict(example, frames):
        return generate(network, processor, example, 2048, frames=frames)

    return predict


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field in robot command")
    return fields


def _propose(sample, instruction, policy, calibration, limits, agentview, wrist):
    tool = calibration.to_model(sample.pose)
    if not math.isfinite(sample.gap_cm) or sample.gap_cm < 0:
        raise ValueError("expected a nonnegative finger gap in cm")
    arm = {k: round(float(v), p) + 0.0 for k, v, p in zip(FIELDS["arm"], tool, [1, 1, 1, 2, 2, 2])}
    state = {"arm": arm, "gripper": {"width": round(float(sample.gap_cm), 1)}}
    system, content = observation(instruction, state)
    frames = [agentview.frame(sample.agentview, tool[2]), wrist.frame(sample.wrist, tool[2])]
    text = policy(Example(system, content, ()), frames)
    answer = text.rpartition("</think>")[2].strip()
    block = BLOCK.fullmatch(answer)
    if not block or text.count("</think>") > 1:
        raise ValueError("expected one complete fenced JSON command")
    action = json.loads(block[1], object_pairs_hook=_unique_fields)
    return limits.command(calibration, sample.pose, action)


def run(
    arm: Arm,
    policy,
    instruction: str,
    *,
    calibration: Calibration,
    limits: Limits,
    agentview: Camera,
    wrist: Camera,
    approve=None,
    steps: int = 1,
) -> Command:
    """Preview one decision by default. Only an explicit True from approve permits a move."""
    if type(steps) is not int or not 1 <= steps <= 40:
        raise ValueError("steps must be between 1 and 40")
    if approve is not None and not callable(approve):
        raise TypeError("approve must be a function of (reading, command)")
    try:
        for _ in range(steps):
            sample = arm.read()
            command = _propose(sample, instruction, policy, calibration, limits, agentview, wrist)
            if approve is None or approve(sample, command) is not True:
                break
            if arm.move(sample, command) is not True:
                break
        return command
    finally:
        if approve is not None:
            arm.stop()
