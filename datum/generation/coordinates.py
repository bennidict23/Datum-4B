"""Convert a physical state and action to the units and reference frame in the manual."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

UNIT = {
    "cm": (1.0, 1, "centimetres (cm)"),
    "mm": (10.0, 0, "millimetres (mm)"),
    "m": (0.01, 3, "metres (m)"),
}
ANGLE = {"rad": (1.0, 2, "radians"), "deg": (180.0 / math.pi, 1, "degrees")}
NAMES = {
    "arm": ["arm", "tool", "hand", "ee"],
    "grip": ["gripper", "fingers", "grip", "jaw"],
    "pos": [("x", "y", "z"), ("a", "b", "c"), ("u", "v", "w"), ("X", "Y", "Z"), ("p1", "p2", "p3")],
    "rot": [
        ("roll", "pitch", "yaw"),
        ("rx", "ry", "rz"),
        ("r1", "r2", "r3"),
        ("tilt", "lean", "turn"),
    ],
    "width": ["width", "gap", "opening", "span"],
}
ARM_Q = ("x", "y", "z", "roll", "pitch", "yaw")


@dataclass(frozen=True)
class Convention:
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)  # cm, in the shown (turned) axes
    turn: int = 0  # k: the shown frame is the true one turned by k x 90 degrees about +z
    length: str = "cm"
    angle: str = "rad"
    names: tuple[int, int, int, int, int] = (
        0,
        0,
        0,
        0,
        0,
    )  # indices into NAMES arm, grip, pos, rot, width
    mode: str = "delta"  # "delta": the arm's action values are changes; "abs": targets
    gripper: int = 1  # +1: a positive width change opens (nominal); -1: reversed (held out)
    order: int = 0  # 0: the nominal bullet order; else the seed of a shuffle
    phrasing: int = 0

    @property
    def nominal(self) -> bool:
        return self == NOMINAL

    @property
    def n(self) -> dict:
        a, g, p, r, w = self.names
        x, y, z = NAMES["pos"][p]
        ro, pi, ya = NAMES["rot"][r]
        return {
            "arm": NAMES["arm"][a],
            "grip": NAMES["grip"][g],
            "x": x,
            "y": y,
            "z": z,
            "roll": ro,
            "pitch": pi,
            "yaw": ya,
            "width": NAMES["width"][w],
        }


NOMINAL = Convention()


def _fmt(v: float, dec: int) -> str:
    s = f"{v:.{dec}f}"
    return "0" + ("." + "0" * dec if dec else "") if float(s) == 0 else s


def _p(s: str) -> str:
    """A prompt number: trailing zeros dropped (the prompt's own style: 9.5, 20, -1)."""
    return s.rstrip("0").rstrip(".") if "." in s else s


def _signed(s: str) -> str:
    return s if s.startswith("-") else "+" + s


def _num(v: float, dec: int):
    """A number as the robot reports it: dec decimals, an int when dec is 0 (no -0)."""
    return round(v) if dec == 0 else round(v, dec) + 0.0


_ROT = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def _rot(conv: Convention, x: float, y: float) -> tuple[float, float]:
    """true xy -> shown xy (R(-k 90deg))."""
    c, s = _ROT[conv.turn % 4]
    return c * x + s * y, -s * x + c * y


def _unrot(conv: Convention, x: float, y: float) -> tuple[float, float]:
    """shown xy -> true xy (R(+k 90deg))."""
    c, s = _ROT[conv.turn % 4]
    return c * x - s * y, s * x + c * y


def _wrap(a: float) -> float:
    a = (a + math.pi) % (2 * math.pi) - math.pi
    return math.pi if a <= -math.pi + 1e-9 else a


def _len(conv: Convention, v_cm: float) -> str:
    f, dec, _ = UNIT[conv.length]
    return _fmt(v_cm * f, dec)


def _ang(conv: Convention, v_rad: float) -> str:
    f, dec, _ = ANGLE[conv.angle]
    return _fmt(v_rad * f, dec)


def _ang_abs_yaw(conv: Convention, yaw_rad: float) -> str:
    return _ang(conv, _wrap(yaw_rad - conv.turn * math.pi / 2))


def _axis_of_true(conv: Convention, true_axis: str) -> tuple[str, str]:
    """(sign, shown axis key) along a true horizontal direction, e.g. '+x' -> ('-', 'y')."""
    v = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}[true_axis]
    sx, sy = _rot(conv, *v)
    return (("+" if sx > 0 else "-"), "x") if abs(sx) > 0.5 else (("+" if sy > 0 else "-"), "y")


# image direction of each TRUE horizontal direction (agentview fixed; wrist at true yaw 0)
_AGENT_DIR = {"+x": "bottom", "-x": "top", "+y": "left", "-y": "right"}
_WRIST_DIR = {"+x": "top", "-x": "bottom", "+y": "right", "-y": "left"}


def _dir_of_shown(conv: Convention, shown_axis: str, table: dict) -> str:
    v = {"x": (1, 0), "y": (0, 1)}[shown_axis]
    tx, ty = _unrot(conv, *v)
    key = ("+x" if tx > 0 else "-x") if abs(tx) > 0.5 else ("+y" if ty > 0 else "-y")
    return table[key]


def _bullets(conv: Convention) -> list[str]:
    """The environment prompt's bullets for ``conv`` (V2's text under NOMINAL)."""
    N = conv.n
    L, A = (lambda v: _p(_len(conv, v))), (lambda v: _p(_ang(conv, v)))
    u = conv.length
    oz = conv.origin[2]
    zf = lambda v: L(v + oz)
    yaw0 = _p(_ang_abs_yaw(conv, 0.0))
    sgn_x, ax_x = _axis_of_true(conv, "+x")  # the shown axis along true +x
    sgn_y, ax_y = _axis_of_true(conv, "+y")
    toward_x, toward_y = sgn_x + N[ax_x], sgn_y + N[ax_y]
    ax_lr, ax_ud = N[ax_y], N[ax_x]  # agentview: left-right is true y, up-down true x
    arm, grip, w = N["arm"], N["grip"], N["width"]
    out = []
    out.append(
        f"- agentview: a fixed camera; the robot's base is at the top of its image, +{N['x']} points toward the "
        f"{_dir_of_shown(conv, 'x', _AGENT_DIR)} of the image and +{N['y']} toward its "
        f"{_dir_of_shown(conv, 'y', _AGENT_DIR)}."
    )
    out.append(
        f"- wrist: a camera on the gripper; with the gripper pointing straight down at {N['yaw']} {yaw0}, "
        f"+{N['x']} points toward the {_dir_of_shown(conv, 'x', _WRIST_DIR)} of its image and +{N['y']} toward "
        f"its {_dir_of_shown(conv, 'y', _WRIST_DIR)}."
    )
    out.append(
        "- the episode ends by itself as soon as the task is done: while observations keep coming, the task is "
        "not done yet."
    )
    if conv.length != "cm" or conv.angle != "rad":
        out.append(
            f"- units on this robot: every length, in the state and in actions, is in {UNIT[conv.length][2]}; "
            f"every angle is in {ANGLE[conv.angle][2]} (this replaces the general rule above)."
        )
    if conv.mode == "abs":
        out.append(
            f"- actions on this robot: in an action, the {arm}'s {N['x']}, {N['y']}, {N['z']}, {N['roll']}, "
            f"{N['pitch']} and {N['yaw']} are the values to move to (targets), not changes; the {grip}'s {w} is "
            f"still a change, of which only the sign counts (this replaces the general rule above)."
        )
    turn_note = ""
    if conv.turn % 4:
        turn_note = (
            f" The base frame here is turned {conv.turn * 90} degrees about +{N['z']} from the robot's usual "
            f"one, so {N['x']} and {N['y']} point along other directions than usual; the camera lines give "
            f"them."
        )
    out.append(
        f"- the {arm}'s {N['x']}, {N['y']} and {N['z']} are the position of the tool point, the spot between the "
        f"fingertips, in the robot's base frame (+{N['z']} is up).{turn_note} The table surface is near "
        f"{N['z']} = {zf(-1)} in most scenes (between {zf(-3)} and {_signed(zf(5))} in a few), so an object "
        f"resting on the table has its bottom near there."
    )
    out.append("- both frames are 512 x 512 pixels, pixel (0, 0) at the top left.")
    out.append(
        f"- wrist camera scale: its field of view is 75 degrees, so at D {u} in front of the lens 1 {u} spans "
        f"334 / D pixels. With the gripper pointing straight down at {N['yaw']} {yaw0} ({N['roll']} about "
        f"{A(math.pi)} or {A(-math.pi)}, {N['pitch']} about {A(0)}), the lens is {L(9.5)} {u} above the tool "
        f"point and {L(5.5)} {u} toward {toward_x} of it. A surface at height h is then D = {N['z']} + {L(9.5)} "
        f"- h {u} below the lens."
    )
    out.append(
        f"- the wrist image's centre is not the spot below the fingers: the spot directly below the tool point is "
        f"below the image centre, by about 35 pixels when the tool point is {L(25)} {u} above the surface and "
        f"about 110 pixels when it is {L(5)} {u} above (334 x ({L(5.5)} - 0.056 D) / D pixels)."
    )
    one = {"cm": "1 cm", "mm": "10 mm", "m": "0.01 m"}.get(
        conv.length, f"{_p(_len(conv, 1.0))} {u}"
    )
    out.append(
        f"- agentview scale: near the image centre, {one} on the table spans about 5 to 6 pixels left-right "
        f"({ax_lr}) and about 3 pixels up-down ({ax_ud})."
    )
    out.append(_gripper_bullet(conv))
    D_ex = 20 + 9.5 - 8
    pxu = _p(
        _fmt(334 / D_ex / UNIT[conv.length][0], {"cm": 1, "mm": 2, "m": 0}.get(conv.length, 2))
    )
    wx, wy = _rot(conv, 2.6, 3.9)
    if conv.mode == "abs":
        p0 = _shown_pose(conv, (40.0, 5.0, 20.0, math.pi, 0.0, 0.0))
        p1 = _shown_pose(conv, (42.6, 8.9, 20.0, math.pi, 0.0, 0.0))
        at = (
            f"the tool point is at {N['x']} = {p0['x']}, {N['y']} = {p0['y']}, {N['z']} = {p0['z']} ({N['roll']} "
            f"{p0['roll']}, {N['pitch']} {p0['pitch']}, {N['yaw']} {p0['yaw']})"
        )
        act = ", ".join(f'"{N[k]}": {p1[k]}' for k in ARM_Q)
    else:
        at = f"the tool point is at {N['z']} = {zf(20)}"
        act = (
            f'"{N["x"]}": {L(wx)}, "{N["y"]}": {L(wy)}, "{N["z"]}": 0, "{N["roll"]}": 0, "{N["pitch"]}": 0, '
            f'"{N["yaw"]}": 0'
        )
    out.append(
        f"- worked example, aligning above a target with the wrist camera (gripper pointing down, {N['yaw']} "
        f"{yaw0}): {at} and a mug stands on the table (h about {zf(-1)}), its rim {L(9)} {u} higher, so the rim "
        f"is about D = {zf(20)} + {L(9.5)} - {zf(8)} = {L(D_ex)} {u} below the lens and 1 {u} there spans 334 / "
        f"{L(D_ex)} = {pxu} pixels. The rim's near edge shows 60 pixels right of and 40 pixels above the spot "
        f"below the tool point, so it is 60 / {pxu} = {L(3.9)} {u} toward {toward_y} and 40 / {pxu} = {L(2.6)} "
        f'{u} toward {toward_x}: the action {{"{arm}": {{{act}}}, "{grip}": {{"{w}": 0}}}} brings the tool '
        f"point above it."
    )
    lift = (
        f"{arm} {N['z']} {_signed(L(5))}, {w} change 0"
        if conv.mode == "delta"
        else f"{arm} {N['z']} target {L(5)} {u} higher, {w} change 0"
    )
    out.append(
        f"- worked example, checking a grasp: after closing on a bowl's rim the {w} reads {L(0.5)}, which could "
        f"be the rim or nothing. Lift {L(5)} {u} ({lift}) and look: if the bowl rose with the fingers, it is "
        f"held; if it stayed on the table, open ({w} {'+1' if conv.gripper > 0 else '-1'}), align again and "
        f"retry."
    )
    still = (
        "with all the arm's changes 0"
        if conv.mode == "delta"
        else f"with the {arm}'s targets at its current pose"
    )
    out.append(
        f"- timing of one action: the arm's move and the gripper's change start together and happen at the same "
        f"time; the fingers do not wait for the arm to arrive. Closing them takes about as long as moving the "
        f"arm {L(10)} {u}, so in an action that both descends and closes, the fingers are already mostly shut "
        f"when the arm gets there: they close on nothing or push the object away. To grasp, first move the open "
        f"gripper to the grasp pose, then close it in its own action {still}, then lift in a later action."
    )
    return out


def _gripper_bullet(conv: Convention) -> str:
    N, L, u = conv.n, (lambda v: _p(_len(conv, v))), conv.length
    w, grip = N["width"], N["grip"]
    pos_opens = conv.gripper > 0
    opn, cls = ("positive", "negative") if pos_opens else ("negative", "positive")
    tail = (
        f"Closed on nothing, the {w} ends near {L(0.4)}; closed on an object, it stays at the thickness of what is "
        f"pinched, which for a thin part such as a bowl's rim can be as low as {L(0.5)}, so a small {w} alone does "
        f"not tell whether something is held."
    )
    if conv.phrasing == 0:
        rule = (
            "Only the sign of its change counts: "
            if pos_opens
            else "Only the sign of its change counts, and on this robot the sign is reversed: "
        )
        rule += f"any {opn} change opens the fingers fully, any {cls} change closes them until they stop, and 0 leaves them."
        return f"- {grip}: {w} is the gap between the fingers in {u}, about {L(7.6)} when fully open. {rule} {tail}"
    if conv.phrasing == 1:
        return (
            f"- {grip}: {w} is the finger gap in {u} (about {L(7.6)} when fully open). In an action only the sign "
            f"of the {w} change matters: a {cls} change closes the fingers until they stop, a {opn} change opens "
            f"them fully, and 0 keeps them as they are. {tail}"
        )
    return (
        f"- {grip}: {w} is the gap between the fingers in {u}, about {L(7.6)} fully open. To close the fingers until "
        f"they stop, write a {cls} {w} change; to open them fully, a {opn} one; 0 leaves them. Only the sign "
        f"counts. {tail}"
    )


def render_env_prompt(conv: Convention) -> str:
    """The environment part of the prompt for ``conv`` (V2's text under NOMINAL)."""
    b = _bullets(conv)
    if conv.order:
        random.Random(conv.order).shuffle(b)
    return "\n".join(b)


def _shown_pose(conv: Convention, pose) -> dict:
    """A true pose (x, y, z cm; roll, pitch, yaw rad) -> its shown values (numbers, plain keys)."""
    f, dec, _ = UNIT[conv.length]
    fa, deca, _ = ANGLE[conv.angle]
    x, y = _rot(conv, float(pose[0]), float(pose[1]))
    p = (x + conv.origin[0], y + conv.origin[1], float(pose[2]) + conv.origin[2])
    out = {k: _num(v * f, dec) for k, v in zip("xyz", p)}
    out["roll"] = _num(_wrap(float(pose[3])) * fa, deca)
    out["pitch"] = _num(float(pose[4]) * fa, deca)
    out["yaw"] = _num(_wrap(float(pose[5]) - conv.turn * math.pi / 2) * fa, deca)
    return out


def _rename(conv: Convention, arm: dict, grip: dict) -> dict:
    N = conv.n
    return {N["arm"]: {N[k]: arm[k] for k in ARM_Q}, N["grip"]: {N["width"]: grip["width"]}}


def shown_state(conv: Convention, state: dict) -> dict:
    """True state (cm, rad; MotionController.state) -> the state as this robot reports it."""
    if conv.nominal:
        return copy.deepcopy(state)
    a = state["arm"]
    arm = _shown_pose(conv, [a[k] for k in ARM_Q])
    f, dec, _ = UNIT[conv.length]
    return _rename(conv, arm, {"width": _num(float(state["gripper"]["width"]) * f, dec)})


def shown_action(conv: Convention, action: dict, state: dict | None = None) -> dict:
    """A true action (changes, cm, rad: the label) -> the same action written in this convention. ``state`` (true) is
    needed in "abs" mode."""
    if conv.nominal:
        return copy.deepcopy(action)
    a = action["arm"]
    f, dec, _ = UNIT[conv.length]
    fa, deca, _ = ANGLE[conv.angle]
    if conv.mode == "abs":
        s = state["arm"]
        arm = _shown_pose(conv, [float(s[k]) + float(a[k]) for k in ARM_Q])
    else:
        x, y = _rot(conv, float(a["x"]), float(a["y"]))
        arm = {"x": _num(x * f, dec), "y": _num(y * f, dec), "z": _num(float(a["z"]) * f, dec)}
        for k in ("roll", "pitch", "yaw"):
            arm[k] = _num(float(a[k]) * fa, deca)
    if conv.mode == "delta":
        arm = {
            k: (0 if float(v) == 0 else v) for k, v in arm.items()
        }  # no change: 0, as the labels write it
    gw = action["gripper"]["width"]
    gw = gw * conv.gripper if gw else gw
    return _rename(conv, arm, {"width": gw})


def true_action(conv: Convention, action: dict, state: dict | None = None) -> dict:
    """An action written in this convention -> the true action (changes, cm, rad) the controller takes. ``state``
    (true) is needed in "abs" mode."""
    N = conv.n
    a, g = action[N["arm"]], action[N["grip"]]
    f = UNIT[conv.length][0]
    fa = ANGLE[conv.angle][0]
    if conv.mode == "abs":
        x, y = _unrot(
            conv, float(a[N["x"]]) / f - conv.origin[0], float(a[N["y"]]) / f - conv.origin[1]
        )
        z = float(a[N["z"]]) / f - conv.origin[2]
        s = state["arm"]
        out = {
            "x": x - float(s["x"]),
            "y": y - float(s["y"]),
            "z": z - float(s["z"]),
            "roll": _wrap(float(a[N["roll"]]) / fa - float(s["roll"])),
            "pitch": float(a[N["pitch"]]) / fa - float(s["pitch"]),
            "yaw": _wrap(float(a[N["yaw"]]) / fa + conv.turn * math.pi / 2 - float(s["yaw"])),
        }
    else:
        x, y = _unrot(conv, float(a[N["x"]]) / f, float(a[N["y"]]) / f)
        out = {"x": x, "y": y, "z": float(a[N["z"]]) / f}
        for k in ("roll", "pitch", "yaw"):
            out[k] = float(a[N[k]]) / fa
    return {"arm": out, "gripper": {"width": float(g[N["width"]]) * conv.gripper}}


def sample(rng: random.Random, nominal_share: float = 0.25) -> Convention:
    """A training convention (TRAINED kinds only): with nominal_share the nominal spec; else each kind independently:
    origin 0.5, turn k 0 0.4 / 1-3 0.2 each, angle rad 0.7 / deg 0.3, names nominal 0.5 / else uniform per
    field, mode delta 0.7 / abs 0.3, bullet order shuffled 0.5, phrasing 0 / 1 / 2 uniform."""
    if rng.random() < nominal_share:
        return NOMINAL
    origin = (0.0, 0.0, 0.0)
    if rng.random() < 0.5:
        while True:
            o = (
                round(rng.uniform(-50, 50), 1),
                round(rng.uniform(-50, 50), 1),
                round(rng.uniform(-20, 40), 1),
            )
            if math.sqrt(sum(v * v for v in o)) >= 10:
                origin = o
                break
    r = rng.random()
    turn = 0 if r < 0.4 else (1 if r < 0.6 else (2 if r < 0.8 else 3))
    angle = "rad" if rng.random() < 0.7 else "deg"
    names = (0, 0, 0, 0, 0)
    if rng.random() >= 0.5:
        names = tuple(rng.randrange(len(NAMES[k])) for k in ("arm", "grip", "pos", "rot", "width"))
    mode = "delta" if rng.random() < 0.7 else "abs"
    order = rng.randrange(1, 10**9) if rng.random() < 0.5 else 0
    phrasing = rng.randrange(3)
    return Convention(origin, turn, "cm", angle, names, mode, 1, order, phrasing)
