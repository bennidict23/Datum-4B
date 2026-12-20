"""Preview one recorded decision in an illustrative arm frame, without hardware."""

import argparse
import json
from pathlib import Path

import numpy as np

from datum.protocol import FENCE, FIELDS, convert
from datum.real_robot import Calibration, Camera, Limits, Reading, load_policy, run

MANIFEST = Path(__file__).with_name("observation.jsonl")


class Replay:
    def __init__(self, sample):
        self.sample = sample

    def read(self):
        return self.sample

    def move(self, start, target):
        raise RuntimeError("replay never executes commands")

    def stop(self):
        pass


def preview(model=None):
    row = json.loads(MANIFEST.read_text())
    example = convert(row, MANIFEST.parent)
    # A virtual driver reports the tool point directly. The recorded images already
    # have the correct size, mirroring and wrist shift.
    calibration = Calibration(
        center_m=(0.45, 0, 0),
        forward_m=(0.55, 0, 0),
        left_m=(0.45, 0.1, 0),
        down_xyzw=(1, 0, 0, 0),
        center_cm=(45, 0, 0),
        tool_offset_m=(0, 0, 0),
    )
    state = row["state"]
    pose = calibration.to_robot([state["arm"][name] for name in FIELDS["arm"]])
    frames = [np.asarray(image) for image in example.load_images()]
    arm = Replay(Reading(pose, state["gripper"]["width"], *frames))
    camera = Camera((0, 0, 512), mirror=False)
    limits = Limits(
        ((40, 80), (-32, 32), (3.5, 45)), max_step_m=0.4, max_tilt_rad=0.6, max_turn_rad=0.5
    )

    def recorded_action(prompt, images):
        assert prompt.answer is None and prompt.messages() == example.messages()
        return f"{FENCE}json\n{json.dumps(row['recorded_action'])}\n{FENCE}"

    policy = load_policy(model) if model else recorded_action
    target = run(
        arm,
        policy,
        row["instruction"],
        calibration=calibration,
        agentview=camera,
        wrist=camera,
        limits=limits,
    )
    print("Model prediction" if model else "Recorded decision")
    print("Tool target (cm):", calibration.to_model(target.pose)[:3].round(1).tolist())
    print("Gripper:", target.gripper)
    print("Limited:", target.limited)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="predict with a checkpoint instead of replaying the action")
    preview(parser.parse_args().model)
