"""Render training prompts from verified decisions. Never condition on simulator-only fields."""

import json
import math
import random
import re

from ..protocol import CAMERAS, FENCE, REMINDER, TEMPLATE, check_fields
from . import coordinates, manual

STANDARD = manual.render_env_prompt(manual.NOMINAL)
if TEMPLATE.count(STANDARD) != 1:
    raise ValueError("The training manual and the LIBERO inference prompt differ.")


def verify(spec, state, label, action, description, system):
    """Undo the coordinate transform, allowing only the rounding in the manual."""
    recovered = coordinates.true_action(spec.conv, action, state)
    for key, value in label["arm"].items():
        difference = recovered["arm"][key] - value
        if key in ("roll", "pitch", "yaw"):
            error = abs(math.remainder(difference, math.tau))
            limit = 0.011
        else:
            error = abs(difference)
            limit = 0.051
        if error > limit:
            raise ValueError(f"Action did not round-trip for {key}: {error}")
    if recovered["gripper"]["width"] != label["gripper"]["width"]:
        raise ValueError("Gripper command did not round-trip")
    for quote in re.findall(r'"([^"]+)"', description):
        if quote not in system:
            raise ValueError("The reasoning quotes a rule missing from the manual")


def render(record, index):
    """Apply the paper's per-record convention draw after balancing the physical examples."""
    check_fields(record["state"], "state")
    check_fields(record["label"], "label")
    if len(record["images"]) != 2 or not record["verified"]:
        raise ValueError("A verified two-view record is required")
    # The row index, including repeats of a physical example, determines the convention.
    spec = manual.sample(random.Random(f"p-20261203-full/{index}"))
    conv = spec.conv
    state, label = record["state"], record["label"]
    system = TEMPLATE.replace(STANDARD, manual.render_env_prompt(spec)).replace(
        "{instruction}", record["instruction"]
    )
    user = json.dumps(coordinates.shown_state(conv, state)) + "\n\n" + REMINDER
    action = coordinates.shown_action(conv, label, state)
    description = manual.tail(spec, label, action, state)
    verify(spec, state, label, action, description, system)
    think = record["think"] + (" " + description if description else "")
    answer = f"{think}\n</think>\n\n{FENCE}json\n{json.dumps(action)}\n{FENCE}"
    prompt = [{"type": "text", "text": user}]
    for camera in CAMERAS:
        prompt.extend([{"type": "text", "text": f"[{camera}]"}, {"type": "image"}])
    return {"system": system, "prompt": prompt, "images": record["images"], "answer": answer}
