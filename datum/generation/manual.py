"""Sample and describe the control convention, then explain the target in that convention."""

from __future__ import annotations

import random
from dataclasses import dataclass

from . import coordinates as C


@dataclass(frozen=True)
class PSpec:
    conv: C.Convention = C.NOMINAL
    gtemplate: int = 0
    gorder: int = 0
    example: int = 1  # 1: the grasp-check example keeps "open (width +1)"; 0: "open"

    @property
    def nominal(self) -> bool:
        return self.conv.nominal and self.gtemplate == 0 and self.gorder == 0 and self.example == 1


NOMINAL = PSpec()


def gripper_rule(spec: PSpec) -> tuple[str, str, str]:
    """(prefix, rule sentence, suffix) of the gripper bullet; the rule sentence is what the tail copies."""
    conv = spec.conv
    N, L, u = conv.n, (lambda v: C._p(C._len(conv, v))), conv.length
    w, grip = N["width"], N["grip"]
    opn, cls = ("positive", "negative") if conv.gripper > 0 else ("negative", "positive")
    rev = "" if conv.gripper > 0 else ", and on this robot the sign is reversed"
    tail = (
        f"Closed on nothing, the {w} ends near {L(0.4)}; closed on an object, it stays at the thickness of what is "
        f"pinched, which for a thin part such as a bowl's rim can be as low as {L(0.5)}, so a small {w} alone does "
        f"not tell whether something is held."
    )
    head = f"- {grip}: {w} is the gap between the fingers in {u}, about {L(7.6)} when fully open."
    t, first_open = spec.gtemplate, spec.gorder == 0
    if t == 0:
        o, c = (
            f"any {opn} change opens the fingers fully",
            f"any {cls} change closes them until they stop",
        )
        a, b = (
            (o, c)
            if first_open
            else (c.replace("closes them", "closes the fingers"), o.replace("the fingers", "them"))
        )
        rule = f"Only the sign of its change counts{rev}: {a}, {b}, and 0 leaves them."
    elif t == 1:
        o, c = (
            f"a {opn} change opens the fingers fully",
            f"a {cls} change closes the fingers until they stop",
        )
        a, b = (
            (o, c.replace("the fingers", "them"))
            if first_open
            else (c, o.replace("the fingers", "them"))
        )
        rule = f"In an action only the sign of the {w} change matters{rev}: {a}, {b}, and 0 keeps them as they are."
    elif t == 2:
        o, c = (
            f"to open them fully, write a {opn} {w} change",
            f"to close them until they stop, a {cls} one",
        )
        if first_open:
            rule = f"To open the fingers fully, write a {opn} {w} change; to close them until they stop, a {cls} one; 0 leaves them."
        else:
            rule = f"To close the fingers until they stop, write a {cls} {w} change; to open them fully, a {opn} one; 0 leaves them."
        if rev:
            rule = rule[:-1] + " (on this robot the sign is reversed)."
    else:
        if first_open:
            rule = (
                f"The sign of the {w} change is what counts{rev}: {opn} opens the fingers fully and {cls} closes "
                f"them until they stop; 0 does nothing."
            )
        else:
            rule = (
                f"The sign of the {w} change is what counts{rev}: {cls} closes the fingers until they stop and "
                f"{opn} opens them fully; 0 does nothing."
            )
    return head, rule, tail


def render_env_prompt(spec: PSpec) -> str:
    conv = spec.conv
    if spec.nominal:
        return C.render_env_prompt(conv)
    b = C._bullets(conv)
    N = conv.n
    gi = [i for i, x in enumerate(b) if x.startswith(f"- {N['grip']}: ")]
    assert len(gi) == 1, "gripper bullet not found"
    head, rule, tail = gripper_rule(spec)
    b[gi[0]] = f"{head} {rule} {tail}"
    if not spec.example:
        ei = [i for i, x in enumerate(b) if x.startswith("- worked example, checking a grasp")]
        sign = "+1" if conv.gripper > 0 else "-1"
        old = f"open ({N['width']} {sign})"
        assert len(ei) == 1 and b[ei[0]].count(old) == 1, "grasp-check example not found"
        b[ei[0]] = b[ei[0]].replace(old, "open")
    if conv.order:
        random.Random(conv.order).shuffle(b)
    return "\n".join(b)


def _turn_sentence(conv: C.Convention) -> str:
    N = conv.n
    return (
        f"The base frame here is turned {conv.turn * 90} degrees about +{N['z']} from the robot's usual one, so "
        f"{N['x']} and {N['y']} point along other directions than usual; the camera lines give them."
    )


def _agent_line(conv: C.Convention) -> str:
    N = conv.n
    return (
        f"+{N['x']} points toward the {C._dir_of_shown(conv, 'x', C._AGENT_DIR)} of the image and +{N['y']} toward "
        f"its {C._dir_of_shown(conv, 'y', C._AGENT_DIR)}."
    )


def _units_line(conv: C.Convention) -> str:
    return (
        f"every length, in the state and in actions, is in {C.UNIT[conv.length][2]}; every angle is in "
        f"{C.ANGLE[conv.angle][2]} (this replaces the general rule above)."
    )


def _abs_line(conv: C.Convention) -> str:
    N = conv.n
    arm, grip, w = N["arm"], N["grip"], N["width"]
    return (
        f"in an action, the {arm}'s {N['x']}, {N['y']}, {N['z']}, {N['roll']}, {N['pitch']} and {N['yaw']} are the "
        f"values to move to (targets), not changes; the {grip}'s {w} is still a change, of which only the sign "
        f"counts (this replaces the general rule above)."
    )


def tail(spec: PSpec, true_act: dict, shown_act: dict, state: dict | None = None) -> str:
    """The key-first tail: intent, verbatim prompt sentence(s), then this robot's numbers. Numbers are those of
    shown_act exactly."""
    conv = spec.conv
    N = conv.n
    a = true_act["arm"]
    sa = shown_act[N["arm"]]
    moving = [k for k in C.ARM_Q if abs(float(a[k])) > 1e-9]  # true keys that change
    if conv.mode == "abs":
        cur = C.shown_state(conv, state)[N["arm"]]
        smoving = [k for k in C.ARM_Q if cur[N[k]] != sa[N[k]]]  # shown keys whose target differs
    else:
        smoving = [k for k in C.ARM_Q if float(sa[N[k]]) != 0]  # shown keys with a nonzero change
    parts = []
    if moving:
        steps = []
        quotes = []
        if conv.turn % 4:
            quotes.append(_turn_sentence(conv))
            quotes.append(_agent_line(conv))
        rot_moving = any(k in moving for k in ("roll", "pitch", "yaw"))
        len_moving = any(k in moving for k in "xyz")
        if (conv.length != "cm" or conv.angle != "rad") and (
            conv.mode == "abs"
            or (conv.length != "cm" and len_moving)
            or (conv.angle != "rad" and rot_moving)
        ):
            quotes.append(_units_line(conv))
        if conv.mode == "abs":
            quotes.append(_abs_line(conv))
        chg = ", ".join(
            f"{k} {C._fmt(float(a[k]), 2 if k in ('roll', 'pitch', 'yaw') else 1)}" for k in moving
        )
        intent = (
            f"The move I want, in the usual terms (cm, rad, the usual axes, as changes), is {chg}."
        )
        if not quotes:
            parts.append(
                f"{intent} The notes give no other frame, units or action form for this robot, so the "
                f"{N['arm']} part is "
                + (", ".join(f"{N[k]} {sa[N[k]]}" for k in smoving) or "all 0")
                + "."
            )
        else:
            parts.append(intent + " The notes say: " + " ".join(f'"{q}"' for q in quotes))
            xy = [k for k in ("x", "y") if k in moving]
            if conv.turn % 4 and xy:
                sx, ax = C._axis_of_true(conv, "+x")
                sy, ay = C._axis_of_true(conv, "+y")
                rx, ry = C._rot(conv, float(a["x"]), float(a["y"]))
                steps.append(
                    f"the usual +x is {sx}{N[ax]} here and the usual +y is {sy}{N[ay]}: the horizontal "
                    f"change is {N['x']} {C._fmt(rx, 1)}, {N['y']} {C._fmt(ry, 1)} in cm"
                )
            if conv.length != "cm" and any(k in moving for k in "xyz"):
                f = C.UNIT[conv.length][0]
                st = f"in {conv.length}, 1 cm is {C._p(C._fmt(f, 4))} {conv.length}"
                if conv.mode == "delta":
                    rx, ry = C._rot(conv, float(a["x"]), float(a["y"]))
                    cm = {"x": rx, "y": ry, "z": float(a["z"])}
                    st += ": " + ", ".join(
                        f"{N[k]} {C._fmt(cm[k], 1)} cm is {sa[N[k]]} {conv.length}"
                        for k in "xyz"
                        if k in smoving
                    )
                steps.append(st)
            if conv.angle != "rad" and any(k in moving for k in ("roll", "pitch", "yaw")):
                steps.append(
                    "in degrees, "
                    + ", ".join(
                        f"{k} {C._fmt(float(a[k]), 2)} rad is {C._ang(conv, float(a[k]))}"
                        for k in moving
                        if k in ("roll", "pitch", "yaw")
                    )
                )
            if conv.mode == "abs":
                steps.append(
                    "targets are the current values plus the change: "
                    + ", ".join(f"{N[k]} {cur[N[k]]} -> {sa[N[k]]}" for k in smoving)
                    + ", the rest at their current values"
                )
            keys = C.ARM_Q if conv.mode == "abs" else smoving
            vals = (
                ", ".join(f"{N[k]} {sa[N[k]]}" for k in keys)
                if keys
                else "all 0 (the change rounds to 0 here)"
            )
            parts.append(
                ("So " + "; ".join(steps) + ". " if steps else "")
                + f"The {N['arm']} part is {vals}."
            )
    gw = true_act["gripper"]["width"]
    if gw:
        _, rule, _ = gripper_rule(spec)
        written = shown_act[N["grip"]][N["width"]]
        verb, noun = ("close the fingers", "closing") if gw < 0 else ("open the fingers", "opening")
        word = "negative" if written < 0 else "positive"
        parts.append(
            f'I want to {verb}. The notes say: "{rule}" So {noun} is the {word} {N["width"]} change here: '
            f"{N['width']} {'+1' if written > 0 else '-1'}."
        )
    return " ".join(parts)


def sample(rng: random.Random, nominal_share: float = 0.25) -> PSpec:
    """Vary the manual while keeping the gripper polarity and length unit fixed."""
    if rng.random() < nominal_share:
        return NOMINAL
    conv = C.sample(rng, nominal_share=0.0)
    return PSpec(conv, rng.randrange(4), rng.randrange(2), 1 if rng.random() < 0.5 else 0)
