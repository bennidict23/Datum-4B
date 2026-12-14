"""The same single observation is used for supervision and for inference."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

TEMPLATE = files("datum").joinpath("libero_prompt.txt").read_text(encoding="utf-8")
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
FIELDS = {"arm": ("x", "y", "z", "roll", "pitch", "yaw"), "gripper": ("width",)}
CAMERAS = ("agentview", "wrist")
FENCE = "```"
BLOCK = re.compile(FENCE + r"json\s*(\{.*?\})\s*" + FENCE, re.DOTALL)


def check_fields(value, name):
    """Reject incomplete or non-numeric actions and extra simulator state."""
    if not isinstance(value, dict) or value.keys() != FIELDS.keys():
        raise ValueError(f"{name} needs exactly arm and gripper")
    for part, keys in FIELDS.items():
        values = value[part]
        if not isinstance(values, dict) or set(values) != set(keys):
            raise ValueError(f"{name}.{part} needs exactly {', '.join(keys)}")
        for key, number in values.items():
            if type(number) not in (int, float) or not math.isfinite(number):
                raise ValueError(f"{name}.{part}.{key} must be a finite number")


def parse_action(text: str, *, repair: bool = False) -> dict:
    """Read the final JSON action after thinking. Optional repairs match LIBERO evaluation."""
    answer = text.rpartition("</think>")[2]
    blocks = BLOCK.findall(answer)
    if blocks:
        action = json.loads(blocks[-1])
    elif repair and FENCE + "json" in answer:
        action, _ = json.JSONDecoder().raw_decode(answer.rsplit(FENCE + "json", 1)[1].lstrip())
    else:
        raise ValueError("missing fenced JSON action")
    if repair and isinstance(action, dict):
        parts = {}
        for part, fields in FIELDS.items():
            group = action.get(part, {})
            if type(group) is not dict:
                raise ValueError(f"invalid action.{part}")
            parts[part] = {k: group.get(k, 0) for k in fields}
        action = parts
    check_fields(action, "action")
    return action


@dataclass
class Example:
    """An ordered multimodal prompt and an optional completion kept outside the input."""

    system: str
    content: list
    images: tuple[Path, ...]
    answer: str | None = None

    def messages(self) -> list:
        turns = [{"role": "system", "content": self.system}] if self.system else []
        return turns + [{"role": "user", "content": self.content}]

    def load_images(self):
        from PIL import Image

        frames = []
        for path in self.images:
            with Image.open(path) as image:
                frames.append(image.convert("RGB"))
        return frames


def observation(instruction: str, state: dict) -> tuple[str, list]:
    """Render only information available to the robot at this step."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("missing task instruction")
    check_fields(state, "state")
    parts = [{"type": "text", "text": json.dumps(state) + "\n\n" + REMINDER}]
    for camera in CAMERAS:
        parts.extend([{"type": "text", "text": f"[{camera}]"}, {"type": "image"}])
    return TEMPLATE.replace("{instruction}", instruction), parts


def convert(row: dict, root: Path) -> Example:
    """Read a two-view LIBERO record or a preformatted multimodal example."""
    names = row.get("images", [])
    if not isinstance(names, list):
        raise TypeError("images must be an ordered list")
    images = tuple(root / name for name in names)
    if "prompt" in row:
        # Pre-rendered control conventions and replay share this representation.
        system = row.get("system", "")
        parts = []
        for item in row["prompt"]:
            if item["type"] == "text" and isinstance(item["text"], str):
                parts.append({"type": "text", "text": item["text"]})
            elif item["type"] == "image":
                parts.append({"type": "image"})
            else:
                raise ValueError("prompt blocks must be text or image")
        if not parts or sum(p["type"] == "image" for p in parts) != len(images):
            raise ValueError("expected a prompt with one image block per frame")
        answer = row.get("answer")
    else:
        if len(images) != 2:
            raise ValueError("expected images in [agentview, wrist] order")
        system, parts = observation(row["instruction"], row["state"])
        answer = None
        if "label" in row:
            check_fields(row["label"], "label")
            target = json.dumps(row["label"])
            thought = row.get("think", "")
            if not isinstance(thought, str):
                raise ValueError("think must be a string when supplied")
            prefix = thought + "\n" if thought else ""
            answer = f"{prefix}</think>\n\n{FENCE}json\n{target}\n{FENCE}"
    if system is None:
        system = ""
    if not isinstance(system, str) or (answer is not None and not isinstance(answer, str)):
        raise ValueError("system and answer must be strings")
    return Example(system, parts, images, answer)
