"""Scripted drawer, knob, push, door, and sequential manipulation tasks."""

import collections
import json
import math
import random
import time

import numpy as np
from pear.envs.libero.controller import MotionController

from . import grasp, objects, scene, transport
from .environment import SkillEnv
from .isolation import Rule

ZERO, move_to, dist_xy, r1, _f = scene.ZERO, scene.move_to, scene.dist_xy, grasp.r1, transport._f
MAX_BRANCH = 20  # clean actions allowed per task step when verifying
MAX_CHAIN = 26  # recorded actions per task step
STUCK_UNVERIFIED = 5  # a chain ends after this many unverified states in a row
LAYOUT_TRIES = 6  # sample_layout calls (10 tries each) per job before the job is skipped
HELD_OUT = {
    ("libero_spatial", 8),
    ("libero_spatial", 9),
    ("libero_object", 8),
    ("libero_object", 9),
    ("libero_goal", 3),
    ("libero_goal", 4),
    ("libero_goal", 5),
    ("libero_goal", 7),
    ("libero_goal", 8),
    ("libero_10", 3),
    ("libero_10", 8),
    ("libero_10", 9),
}
_RULE = None


def rule():
    global _RULE
    if _RULE is None:
        _RULE = Rule()
    return _RULE


# geometry helpers
def base(sc):
    return MotionController._base(sc.env.scene)


def to_base(sc, v):
    bp, br = base(sc)
    return br.T @ (np.asarray(v) - bp) * 100.0


def rpy_matrix(rpy):
    return MotionController._rpy_to_matrix(rpy)


def rot_err(rpy_a, rpy_b):
    ra, rb = rpy_matrix(rpy_a), rpy_matrix(rpy_b)
    c = (np.trace(ra.T @ rb) - 1.0) / 2.0
    return float(math.acos(max(-1.0, min(1.0, c))))


def arm_rpy(arm):
    return [arm["roll"], arm["pitch"], arm["yaw"]]


def pointing_rpy(d, up=None):
    """rpy (base frame) of the tool pointing along unit vector d with the fingers closing along `up` (tool y); with
    up None, +z or -z (a parallel gripper is symmetric), whichever needs the smaller turn from pointing down (then the
    smaller |yaw|: the Panda's last joint cannot turn a full half turn)."""
    if up is None:
        cands = [pointing_rpy(d, (0.0, 0.0, 1.0)), pointing_rpy(d, (0.0, 0.0, -1.0))]
        return min(cands, key=lambda r: (round(rot_err(r, [math.pi, 0.0, 0.0]), 3), abs(r[2])))
    z = np.asarray(d, float) / np.linalg.norm(d)
    y = np.asarray(up, float)
    y = y - z * float(y @ z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return [float(v) for v in MotionController._matrix_to_rpy(np.stack([x, y, z], axis=1))]


DOWN_RPY = [math.pi, 0.0, 0.0]


def turn_to(arm, rpy_goal, act=None):
    """`act` (or a still action) with the arm's roll / pitch / yaw changed to rpy_goal (each change wrapped)."""
    act = act or {"arm": dict(ZERO), "gripper": {"width": 0}}
    for k, g in zip(("roll", "pitch", "yaw"), rpy_goal):
        act["arm"][k] = round(math.remainder(g - arm[k], 2 * math.pi), 2) + 0.0
    return act


def is_down(arm, tol=0.15):
    return (
        abs(math.remainder(arm["roll"] - math.pi, 2 * math.pi)) <= tol
        and abs(arm["pitch"]) <= tol
        and abs(arm["yaw"]) <= tol
    )


def contact_body(sc, body_ids):
    """Any gripper geom (fingers, pads, hand) touches a geom of the given bodies."""
    m, d = sc.env.scene.sim.model, sc.env.scene.sim.data
    gids = _gripper_geoms(m)
    for i in range(d.ncon):
        c = d.contact[i]
        a, b = c.geom1, c.geom2
        if (a in gids and m.geom_bodyid[b] in body_ids) or (
            b in gids and m.geom_bodyid[a] in body_ids
        ):
            return True
    return False


_GG = {}


def _gripper_geoms(m):
    k = id(m)
    if k not in _GG:
        _GG[k] = {g for g in range(m.ngeom) if (m.geom_id2name(g) or "").startswith("gripper0_")}
    return _GG[k]


def gripper_sentence(sc, part_name=None, touching=False):
    st = sc.state()
    w = st["gripper"]["width"]
    if not grasp.closed_cmd(sc):
        s = f"The fingers are open, {_f(w)} cm apart, holding nothing"
    elif touching:
        s = f"The fingers are closed at {_f(w)} cm on the {part_name}"
    else:
        s = f"The fingers are closed at {_f(w)} cm on nothing"
    arm = st["arm"]
    if is_down(arm):
        s += "; the gripper points straight down."
    else:
        s += f"; the gripper is turned (roll {arm['roll']:.2f}, pitch {arm['pitch']:.2f}, yaw {arm['yaw']:.2f})."
    return s


def rel_sentence(arm, p, what):
    return (
        f"{what} is {_f(p[0] - arm['x'])} cm in x, {_f(p[1] - arm['y'])} cm in y and {_f(p[2] - arm['z'])} cm "
        f"in z from the tool point"
    )


# articulated steps. Each: .done(sc) (LIBERO predicate with margin), .clear(sc) (finished and let go, the gripper
# pointing down again: the next step may start), .oracle(sc, head) -> ("label", phase, action, percept, decision, info)
# | ("fail", why), .perturb(rng, phase, act), .desc (what the instruction asks), .done_text(sc) (progress sentence).
class DrawerOpen:
    skill = "drawer_open"
    Q_TARGET = -0.155  # pull to here (joint range -0.16 .. 0.01; LIBERO: open below -0.14)
    Q_OPEN = -0.142
    TURN_OUT, TURN_UP = (
        10.0,
        8.0,
    )  # the turn pose: this far out from the handle along the opening axis, this high
    BACKOFF = 8.0
    CLEAR_UP = 10.0  # after the step: this far above the handle

    def __init__(self, sc, cab, level, cab_name, dz=0.3, dn=0.0, up=None):
        m = sc.env.scene.sim.model
        self.cab, self.level, self.cab_name = cab, level, cab_name
        self.jname = f"{cab}_{level}_level"
        self.j = m.joint_name2id(self.jname)
        self.adr = m.jnt_qposadr[self.j]
        self.body = m.jnt_bodyid[self.j]
        _, br = base(sc)
        self.n = -(br.T @ sc.env.scene.sim.data.xaxis[self.j])  # opening direction (base frame)
        self.n[2] = 0.0
        self.n /= np.linalg.norm(self.n)
        cands = [
            g
            for g in range(m.ngeom)
            if m.geom_bodyid[g] == self.body and (m.geom_contype[g] or m.geom_conaffinity[g])
        ]
        self.hg = max(
            cands, key=lambda g: float(to_base(sc, sc.env.scene.sim.data.geom_xpos[g]) @ self.n)
        )
        self.bodies = {self.body}
        self.rpy_pull = pointing_rpy(
            -self.n, up
        )  # up: which way the fingers close (None: the smaller turn)
        self.dz, self.dn = dz, dn
        self.part = f"handle of the {level} drawer"
        self.desc = f"open the {level} drawer of the {cab_name}"
        self.region = f"{cab}_{level}_region"

    def q(self, sc):
        return float(sc.env.scene.sim.data.qpos[self.adr])

    def handle(self, sc):
        return to_base(sc, sc.env.scene.sim.data.geom_xpos[self.hg])

    def done(self, sc):
        return sc.pred(["open", self.region])  # LIBERO's predicate (the episode ends there)

    def clear(self, sc):
        arm = sc.state()["arm"]
        h = self.handle(sc)
        along = float((np.array([arm["x"], arm["y"], arm["z"]]) - h) @ self.n)
        return (
            self.done(sc)
            and not grasp.closed_cmd(sc)
            and along >= self.BACKOFF - 0.5
            and is_down(arm)
            and arm["z"] >= h[2] + self.CLEAR_UP - 0.5
        )

    def done_text(self, sc):
        return f"the {self.level} drawer of the {self.cab_name} is open ({_f(-self.q(sc) * 100)} cm out, sim check)"

    def percept_part(self, sc, arm):
        q = self.q(sc)
        h = self.handle(sc)
        state = "open" if q < self.Q_OPEN else ("partly open" if q < -0.01 else "closed")
        return (
            f"The {self.level} drawer of the {self.cab_name} is {state}: pulled out {_f(-q * 100)} cm (it counts as "
            f"open from 14 cm). {rel_sentence(arm, h, 'Its handle')}."
        )

    def oracle(self, sc, head):
        st = sc.state()
        arm = st["arm"]
        a = np.array([arm["x"], arm["y"], arm["z"]])
        h = self.handle(sc)
        rel = a - h
        along = float(rel @ self.n)
        vert = float(rel[2])
        latv = rel - along * self.n
        latv[2] = 0.0
        lat = float(np.linalg.norm(latv))
        closed = grasp.closed_cmd(sc)
        touch = closed and contact_body(sc, self.bodies)
        q = self.q(sc)
        info = {
            "joint": self.jname,
            "joint_value": round(q, 4),
            "grip_state": "closed_part" if touch else ("empty" if closed else "open"),
            "width": st["gripper"]["width"],
        }
        percept = gripper_sentence(sc, self.part, touch) + head + " " + self.percept_part(sc, arm)
        oriented = rot_err(arm_rpy(arm), self.rpy_pull) <= 0.15

        def lab(phase, act, decision):
            return ("label", phase, act, percept, decision, info)

        if self.done(sc):
            if closed and touch and q > self.Q_TARGET + 0.008 and lat <= 2.0:
                dist = (q - self.Q_TARGET) * 100.0  # here can leave it on the threshold
                d = self.n * dist
                return lab(
                    "pull",
                    {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 0}},
                    f"The drawer counts as open but is not fully out. I pull it {dist:.1f} cm further along "
                    f"its axis before letting go.",
                )
            if closed:
                return lab(
                    "release",
                    {"arm": dict(ZERO), "gripper": {"width": 1}},
                    "The drawer is open. I open the fingers to let go of the handle, with the arm still.",
                )
            if along < self.BACKOFF - 0.5:
                d = self.n * (self.BACKOFF + 2.0 - along)
                return lab(
                    "back_off",
                    {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 0}},
                    f"The drawer is open and the fingers are open. I move {self.BACKOFF + 2.0 - along:.1f} cm "
                    f"straight back out from the handle.",
                )
            if not is_down(arm):
                return lab(
                    "turn_down",
                    turn_to(arm, DOWN_RPY),
                    "The drawer is open and the gripper is clear of it. I turn the gripper back to point "
                    "straight down, with the arm in place.",
                )
            if a[2] < h[2] + self.CLEAR_UP - 0.5:
                return lab(
                    "rise",
                    grasp.fix_rot(
                        arm,
                        {
                            "arm": {**ZERO, "z": r1(h[2] + self.CLEAR_UP + 1.0 - a[2])},
                            "gripper": {"width": 0},
                        },
                    ),
                    "The drawer is open. I rise clear of the cabinet.",
                )
            return ("done",)
        if touch and lat <= 2.0 and abs(vert - self.dz) <= 2.0:
            dist = (q - self.Q_TARGET) * 100.0
            d = self.n * dist
            act = turn_to(
                arm,
                self.rpy_pull,
                {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 0}},
            )
            if rot_err(arm_rpy(arm), self.rpy_pull) <= 0.1:
                act["arm"].update(roll=0.0, pitch=0.0, yaw=0.0)
            return lab(
                "pull",
                act,
                f"The fingers hold the handle. I pull it {dist:.1f} cm straight out along the "
                f"drawer's axis, with the width unchanged, so the drawer opens fully.",
            )
        if closed:
            d = self.n * 4.0
            return lab(
                "release_miss",
                {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 1}},
                "The fingers closed but do not hold the handle. I open them and move 4 cm back out to align "
                "again.",
            )
        if not oriented:
            return self._approach_turn(arm, a, h, along, lat, lab)
        g = h + self.n * self.dn
        g[2] = h[2] + self.dz
        ag = along - self.dn
        ev = abs(vert - self.dz)
        if lat <= 2.0 and ev <= 0.7 and ag <= 0.8:
            return lab(
                "grasp_close",
                {"arm": dict(ZERO), "gripper": {"width": -1}},
                "The open fingers are around the handle, one above and one below it. I close them with the arm "
                "still.",
            )
        pre = g + self.n * 8.0
        if lat <= 2.0 and ev <= 1.0 and ag <= 12.0:
            act = turn_to(
                arm,
                self.rpy_pull,
                {
                    "arm": {
                        **ZERO,
                        "x": r1(g[0] - a[0]),
                        "y": r1(g[1] - a[1]),
                        "z": r1(g[2] - a[2]),
                    },
                    "gripper": {"width": 0},
                },
            )
            return lab(
                "slide_in",
                act,
                "The gripper is lined up with the handle. I move it straight in until the "
                "handle is between the fingertips.",
            )
        if ag < 4.0:
            d = self.n * (8.0 - ag)
            return lab(
                "back_out",
                {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 0}},
                f"The fingers are near the handle but {lat:.1f} cm off to the side and {ev:.1f} cm off in "
                f"height. I move back out first, so they do not hit it.",
            )
        act = turn_to(
            arm,
            self.rpy_pull,
            {
                "arm": {
                    **ZERO,
                    "x": r1(pre[0] - a[0]),
                    "y": r1(pre[1] - a[1]),
                    "z": r1(pre[2] - a[2]),
                },
                "gripper": {"width": 0},
            },
        )
        return lab(
            "align", act, "I line the gripper up 8 cm in front of the handle, at its height."
        )

    def _approach_turn(self, arm, a, h, along, lat, lab):
        tp = h + self.n * self.TURN_OUT
        tp[2] = h[2] + self.TURN_UP
        if (
            float((a - tp) @ self.n) > -2.5
            and abs(a[2] - tp[2]) <= 2.5
            and float(np.linalg.norm((a - tp)[:2] - float((a - tp) @ self.n) * self.n[:2])) <= 2.5
        ):
            return lab(
                "turn",
                turn_to(arm, self.rpy_pull),
                "The gripper is in front of the handle, clear of the cabinet. I turn it to point at the "
                "drawer front, so the fingers can close on the handle from above and below.",
            )
        z_travel = max(20.0, tp[2])
        far = math.hypot(tp[0] - a[0], tp[1] - a[1]) > 3.0
        if (
            a[2] < h[2] + 3.0 and along < self.TURN_OUT - 3.0 and lat < 12.0
        ):  # low near the cabinet: out first
            d = self.n * (self.TURN_OUT - along)
            act = {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1]), "z": 3.0}, "gripper": {"width": 0}}
            why = "The gripper is low in front of the cabinet. I first move it straight out along the drawer's axis."
        elif far and a[2] < z_travel - 2.0:
            act = {"arm": {**ZERO, "z": r1(z_travel - a[2])}, "gripper": {"width": 0}}
            why = f"I first rise to {z_travel:.0f} cm, above everything on the way to the drawer."
        elif far:
            act = {
                "arm": {**ZERO, "x": r1(tp[0] - a[0]), "y": r1(tp[1] - a[1])},
                "gripper": {"width": 0},
            }
            why = (
                f"I move the gripper over the spot {self.TURN_OUT:.0f} cm in front of the handle, at this "
                f"height."
            )
        else:
            act = {
                "arm": {
                    **ZERO,
                    "x": r1(tp[0] - a[0]),
                    "y": r1(tp[1] - a[1]),
                    "z": r1(tp[2] - a[2]),
                },
                "gripper": {"width": 0},
            }
            why = (
                f"I move the gripper to {self.TURN_OUT:.0f} cm in front of the handle and {self.TURN_UP:.0f} cm "
                f"above it, where it can turn without touching the cabinet."
            )
        return lab("approach", grasp.fix_rot(arm, act), why)

    def perturb(self, rng, phase, act):
        u = rng.random()
        if phase == "pull" and u < 0.35:
            k = rng.uniform(0.2, 0.8)
            a2 = json.loads(json.dumps(act))
            a2["arm"]["x"], a2["arm"]["y"] = r1(act["arm"]["x"] * k), r1(act["arm"]["y"] * k)
            return a2, "part_pull"
        if phase == "grasp_close" and u < 0.15:
            r, ang = rng.uniform(1.0, 2.5), rng.uniform(0, 2 * math.pi)
            return {
                "arm": {**ZERO, "x": r1(r * math.cos(ang)), "z": r1(r * math.sin(ang))},
                "gripper": {"width": -1},
            }, "close_off"
        if phase == "turn" and u < 0.3:
            a2 = json.loads(json.dumps(act))
            a2["arm"]["roll"] = round(act["arm"]["roll"] * rng.uniform(0.5, 0.85), 2)
            return a2, "part_turn"
        if phase in ("approach", "align", "slide_in", "back_out") and u < 0.5:
            a2 = json.loads(json.dumps(act))
            r, ang = rng.uniform(0.5, 3.0), rng.uniform(0, 2 * math.pi)
            a2["arm"]["x"] = r1(act["arm"]["x"] + r * math.cos(ang))
            a2["arm"]["y"] = r1(act["arm"]["y"] + r * math.sin(ang))
            a2["arm"]["z"] = r1(act["arm"]["z"] + rng.uniform(-1.5, 1.5))
            return a2, "noise"
        return act, None


def geom_box(sc, g):
    """Base-frame AABB (lo, hi) of geom g, cm."""
    m, d = sc.env.scene.sim.model, sc.env.scene.sim.data
    _, br = base(sc)
    R = br.T @ d.geom_xmat[g].reshape(3, 3)
    c = to_base(sc, d.geom_xpos[g])
    he = np.abs(R) @ (m.geom_size[g] * 100.0)
    return c - he, c + he


def body_box(sc, body_ids):
    m = sc.env.scene.sim.model
    los, his = [], []
    for g in range(m.ngeom):
        if (
            m.geom_bodyid[g] in body_ids
            and (m.geom_contype[g] or m.geom_conaffinity[g])
            and m.geom_type[g] != 7
        ):
            lo, hi = geom_box(sc, g)
            los.append(lo)
            his.append(hi)
    return np.min(los, axis=0), np.max(his, axis=0)


def subtree(m, root):
    out = {root}
    for k in range(m.nbody):
        b = k
        while b > 0:
            if b == root:
                out.add(k)
                break
            b = m.body_parentid[b]
    return out


def jitter3(
    rng,
    act,
    keys=("approach", "align", "slide_in", "back_out", "rise", "lower", "position"),
    phase=None,
    p=0.5,
):
    if phase in keys and rng.random() < p:
        a2 = json.loads(json.dumps(act))
        r, ang = rng.uniform(0.5, 3.0), rng.uniform(0, 2 * math.pi)
        a2["arm"]["x"] = r1(act["arm"]["x"] + r * math.cos(ang))
        a2["arm"]["y"] = r1(act["arm"]["y"] + r * math.sin(ang))
        a2["arm"]["z"] = r1(act["arm"]["z"] + rng.uniform(-1.5, 1.5))
        return a2, "noise"
    return act, None


class DrawerClose(DrawerOpen):
    """Push an open drawer closed: the hand turned to point at the drawer front as for opening (from above, the hand's
    length hits the cabinet), fingers closed, lined up at handle height, pushed straight in along the
    slide axis until LIBERO's close predicate holds, then back off and turn down."""

    skill = "drawer_close"

    def __init__(self, sc, cab, level, cab_name, up=None):
        super().__init__(sc, cab, level, cab_name, up=up)
        self.desc = f"close the {level} drawer of the {cab_name}"

    def done(self, sc):
        return sc.pred(["close", self.region])

    def clear(self, sc):
        arm = sc.state()["arm"]
        h = self.handle(sc)
        along = float((np.array([arm["x"], arm["y"], arm["z"]]) - h) @ self.n)
        return (
            self.done(sc)
            and along >= self.BACKOFF - 0.5
            and is_down(arm)
            and arm["z"] >= h[2] + self.CLEAR_UP - 0.5
        )

    def done_text(self, sc):
        return f"the {self.level} drawer of the {self.cab_name} is closed (sim check)"

    def percept_part(self, sc, arm):
        q = self.q(sc)
        state = "closed" if self.done(sc) else ("open" if q < -0.14 else "partly open")
        return (
            f"The {self.level} drawer of the {self.cab_name} is {state}: out {_f(-q * 100)} cm (it counts as "
            f"closed only when pushed fully in). {rel_sentence(arm, self.handle(sc), 'Its handle')}."
        )

    def oracle(self, sc, head):
        st = sc.state()
        arm = st["arm"]
        a = np.array([arm["x"], arm["y"], arm["z"]])
        h = self.handle(sc)
        rel = a - h
        along = float(rel @ self.n)
        vert = float(rel[2])
        latv = rel - along * self.n
        latv[2] = 0.0
        lat = float(np.linalg.norm(latv))
        closed = grasp.closed_cmd(sc)
        touch = closed and contact_body(sc, self.bodies)
        q = self.q(sc)
        info = {
            "joint": self.jname,
            "joint_value": round(q, 4),
            "grip_state": "closed_part" if touch else ("empty" if closed else "open"),
            "width": st["gripper"]["width"],
        }
        percept = gripper_sentence(sc, self.part, touch) + head + " " + self.percept_part(sc, arm)
        oriented = rot_err(arm_rpy(arm), self.rpy_pull) <= 0.15

        def lab(phase, act, decision):
            return ("label", phase, act, percept, decision, info)

        if self.done(sc):
            if along < self.BACKOFF - 0.5:
                d = self.n * (self.BACKOFF + 2.0 - along)
                return lab(
                    "back_off",
                    {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 0}},
                    f"The drawer is closed. I move {self.BACKOFF + 2.0 - along:.1f} cm straight back out from "
                    f"the cabinet.",
                )
            if not is_down(arm):
                return lab(
                    "turn_down",
                    turn_to(arm, DOWN_RPY),
                    "The drawer is closed and the hand is clear of it. I turn the gripper back to point "
                    "straight down, with the arm in place.",
                )
            if a[2] < h[2] + self.CLEAR_UP - 0.5:
                return lab(
                    "rise",
                    grasp.fix_rot(
                        arm,
                        {
                            "arm": {**ZERO, "z": r1(h[2] + self.CLEAR_UP + 1.0 - a[2])},
                            "gripper": {"width": 0},
                        },
                    ),
                    "The drawer is closed. I rise clear of the cabinet.",
                )
            return ("done",)
        if not closed:
            return lab(
                "close_fingers",
                {"arm": dict(ZERO), "gripper": {"width": -1}},
                "I close the fingers first, so the fingertips push the drawer as one solid block.",
            )
        if not oriented:
            return self._approach_turn(arm, a, h, along, lat, lab)
        ev = abs(vert - self.dz)
        if lat <= 2.0 and ev <= 1.2 and along <= 12.0:
            dist = along - 0.9 + (-q) * 100.0 + 1.5
            d = -self.n * dist
            act = turn_to(
                arm,
                self.rpy_pull,
                {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 0}},
            )
            return lab(
                "push",
                act,
                f"The closed fingertips point at the handle, lined up with it. I push {dist:.1f} cm "
                f"straight in along the drawer's axis, until the drawer is fully closed.",
            )
        if along < 4.0:
            d = self.n * (8.0 - along)
            return lab(
                "back_out",
                {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 0}},
                f"The fingertips are near the handle but {lat:.1f} cm off to the side and {ev:.1f} cm off in "
                f"height. I move back out first.",
            )
        pre = h + self.n * 8.0
        pre[2] = h[2] + self.dz
        act = turn_to(
            arm,
            self.rpy_pull,
            {
                "arm": {
                    **ZERO,
                    "x": r1(pre[0] - a[0]),
                    "y": r1(pre[1] - a[1]),
                    "z": r1(pre[2] - a[2]),
                },
                "gripper": {"width": 0},
            },
        )
        return lab(
            "align", act, "I line the fingertips up 8 cm in front of the handle, at its height."
        )

    def perturb(self, rng, phase, act):
        u = rng.random()
        if phase == "push" and u < 0.35:
            k = rng.uniform(0.3, 0.8)
            a2 = json.loads(json.dumps(act))
            a2["arm"]["x"], a2["arm"]["y"] = r1(act["arm"]["x"] * k), r1(act["arm"]["y"] * k)
            return a2, "part_push"
        if phase == "turn" and u < 0.3:
            a2 = json.loads(json.dumps(act))
            a2["arm"]["roll"] = round(act["arm"]["roll"] * rng.uniform(0.5, 0.85), 2)
            return a2, "part_turn"
        return jitter3(rng, act, ("approach", "align", "back_out"), phase)


class KnobOn:
    """Turn the stove's knob on: grasp the knob's bar at its centre (hand pointing down, fingers across the bar), turn
    the hand about the vertical axis to Q_GOAL, let go, rise."""

    skill = "knob"
    Q_ON, Q_GOAL, GRASP_UP, UP = 0.5, 0.9, 2.7, 8.0

    def __init__(self, sc, stove="flat_stove_1", align_handle=False):
        m, d = sc.env.scene.sim.model, sc.env.scene.sim.data
        self.stove = stove
        self.jname = f"{stove}_button"
        self.j = m.joint_name2id(self.jname)
        self.adr = m.jnt_qposadr[self.j]
        self.bodies = subtree(m, m.jnt_bodyid[self.j])
        self.c = to_base(sc, d.xanchor[self.j])
        # The rotated stove in goal/7 needs a yaw offset for its handle.
        _, br = base(sc)
        R = br.T @ d.xmat[m.jnt_bodyid[self.j]].reshape(3, 3)
        self.yaw0 = (
            float(math.remainder(math.atan2(R[1, 0], R[0, 0]) - self.q(sc), math.pi))
            if align_handle
            else 0.0
        )
        self.part = "stove knob"
        self.desc = "turn on the stove"

    def q(self, sc):
        return float(sc.env.scene.sim.data.qpos[self.adr])

    def done(self, sc):
        return sc.pred(["turnon", self.stove])

    def clear(self, sc):
        arm = sc.state()["arm"]
        return (
            self.done(sc)
            and not grasp.closed_cmd(sc)
            and arm["z"] >= self.c[2] + self.GRASP_UP + 6.0
            and is_down(arm)
        )

    def done_text(self, sc):
        return f"the stove is on (knob at {self.q(sc):.2f} rad, sim check)"

    def percept_part(self, sc, arm):
        q = self.q(sc)
        return (
            f"The stove is {'on' if q >= self.Q_ON else 'off'}: its knob is turned {q:.2f} rad (it counts as on from "
            f"{self.Q_ON:.2f} rad); the knob's bar points at yaw {q + self.yaw0:.2f}. "
            f"{rel_sentence(arm, self.c + np.array([0.0, 0.0, self.GRASP_UP]), 'The knob centre')}."
        )

    def oracle(self, sc, head):
        st = sc.state()
        arm = st["arm"]
        a = np.array([arm["x"], arm["y"], arm["z"]])
        g = self.c + np.array([0.0, 0.0, self.GRASP_UP])
        dxy = float(np.linalg.norm((a - g)[:2]))
        dz = float(a[2] - g[2])
        closed = grasp.closed_cmd(sc)
        touch = closed and contact_body(sc, self.bodies)
        q = self.q(sc)
        info = {
            "joint": self.jname,
            "joint_value": round(q, 4),
            "grip_state": "closed_part" if touch else ("empty" if closed else "open"),
            "width": st["gripper"]["width"],
        }
        percept = gripper_sentence(sc, self.part, touch) + head + " " + self.percept_part(sc, arm)
        yerr = math.remainder(
            arm["yaw"] - q - self.yaw0, math.pi
        )  # the bar is symmetric: half-turn ambiguity

        def lab(phase, act, decision):
            return ("label", phase, act, percept, decision, info)

        if self.done(sc):
            if closed:
                return lab(
                    "release",
                    {"arm": dict(ZERO), "gripper": {"width": 1}},
                    "The stove is on. I open the fingers to let go of the knob, with the arm still.",
                )
            if dz < self.UP - 1.0:
                return lab(
                    "rise",
                    grasp.fix_rot(
                        arm, {"arm": {**ZERO, "z": r1(self.UP + 2.0 - dz)}, "gripper": {"width": 0}}
                    ),
                    "The stove is on and the fingers are open. I rise clear of the knob.",
                )
            if not is_down(arm, 0.2) or abs(arm["yaw"]) > 0.2:
                return lab(
                    "turn_down",
                    turn_to(arm, DOWN_RPY),
                    "The stove is on. I turn the hand back to its usual "
                    "pose, pointing straight down.",
                )
            return ("done",)
        if touch and dxy <= 1.6 and abs(dz) <= 1.5:
            dq = self.Q_GOAL - q
            return lab(
                "turn",
                {"arm": {**ZERO, "yaw": round(dq, 2)}, "gripper": {"width": 0}},
                f"The fingers hold the knob's bar. I turn the hand {dq:.2f} rad about the vertical axis "
                f"(counter-clockwise seen from above), which turns the knob to {self.Q_GOAL:.2f} rad.",
            )
        if closed:
            return lab(
                "release_miss",
                {"arm": {**ZERO, "z": 3.0}, "gripper": {"width": 1}},
                "The fingers closed but do not hold the knob. I open them and rise 3 cm to line up again.",
            )
        rpy_g = [math.pi, 0.0, arm["yaw"] - yerr]
        if dxy <= 0.8 and abs(dz) <= 0.7 and abs(yerr) <= 0.12:
            return lab(
                "grasp_close",
                {"arm": dict(ZERO), "gripper": {"width": -1}},
                "The open fingers are on both sides of the knob's bar. I close them with the arm still.",
            )
        if dxy <= 1.0 and abs(yerr) <= 0.12 and 0 < dz <= self.UP + 4.0:
            return lab(
                "lower",
                grasp.fix_rot(
                    arm,
                    {
                        "arm": {**ZERO, "x": r1(g[0] - a[0]), "y": r1(g[1] - a[1]), "z": r1(-dz)},
                        "gripper": {"width": 0},
                    },
                ),
                f"The hand is above the knob with the fingers across its bar. I lower it {dz:.1f} cm, so the "
                f"fingers reach down on both sides of the bar.",
            )
        if dz < self.UP - 2.0 and dxy > 1.0:
            return lab(
                "rise",
                grasp.fix_rot(
                    arm, {"arm": {**ZERO, "z": r1(self.UP - dz)}, "gripper": {"width": 0}}
                ),
                "The hand is low and not above the knob. I rise first.",
            )
        act = turn_to(
            arm,
            rpy_g,
            {
                "arm": {**ZERO, "x": r1(g[0] - a[0]), "y": r1(g[1] - a[1]), "z": r1(self.UP - dz)},
                "gripper": {"width": 1 if st["gripper"]["width"] < 6 else 0},
            },
        )
        return lab(
            "approach",
            act,
            f"I move the hand {self.UP:.0f} cm above the knob's centre and turn it so the "
            f"fingers lie across the knob's bar (yaw {rpy_g[2]:.2f}).",
        )

    def perturb(self, rng, phase, act):
        u = rng.random()
        if phase == "turn" and u < 0.35:
            a2 = json.loads(json.dumps(act))
            a2["arm"]["yaw"] = round(act["arm"]["yaw"] * rng.uniform(0.2, 0.55), 2)
            return a2, "part_turn"
        if phase == "grasp_close" and u < 0.15:
            r, ang = rng.uniform(1.0, 2.0), rng.uniform(0, 2 * math.pi)
            return {
                "arm": {**ZERO, "x": r1(r * math.cos(ang)), "y": r1(r * math.sin(ang))},
                "gripper": {"width": -1},
            }, "close_off"
        return jitter3(rng, act, ("approach", "lower", "rise"), phase)


class Push:
    """Push a movable object along the table to a spot with the closed hand pointing down: behind the object (seen
    from the spot), down to just above the table, push at most MAX_STEP cm per action toward the spot, re-plan."""

    skill = "push"
    MAX_STEP, BEHIND = 8.0, 2.5

    def __init__(self, sc, obj, name, spot_fn, spot_name, pred=None, tol=2.5):
        m = sc.env.scene.sim.model
        self.obj, self.name, self.spot_fn, self.spot_name, self.pred, self.tol = (
            obj,
            name,
            spot_fn,
            spot_name,
            pred,
            tol,
        )
        self.bid = sc.env.scene.env.obj_body_id[obj]
        self.bodies = subtree(m, self.bid)
        lo, hi = body_box(sc, self.bodies)
        c = sc.objects()[obj]
        self.r = float(max(c["x"] - lo[0], hi[0] - c["x"], c["y"] - lo[1], hi[1] - c["y"]))
        self.zlo, self.h = float(lo[2]), float(hi[2] - lo[2])
        self._z0 = float(c["z"])
        self.part = name
        self.desc = f"push the {name} to {spot_name}"
        self.jname = None

    def opos(self, sc):
        o = sc.objects()[self.obj]
        return np.array([o["x"], o["y"], o["z"]])

    def done(self, sc):
        if self.pred is not None:
            return sc.pred(self.pred)
        p = self.spot_fn(sc)
        return float(np.linalg.norm((self.opos(sc) - p)[:2])) <= self.tol

    def clear(self, sc):
        arm = sc.state()["arm"]
        return self.done(sc) and arm["z"] >= self.zlo + self.h + 3.0

    def done_text(self, sc):
        return f"the {self.name} is at {self.spot_name} (sim check)"

    def percept_part(self, sc, arm):
        o = self.opos(sc)
        p = self.spot_fn(sc)
        dd = float(np.linalg.norm((p - o)[:2]))
        return (
            f"{rel_sentence(arm, o, 'The ' + self.name)}. {self.spot_name[0].upper() + self.spot_name[1:]} is "
            f"{_f(p[0] - o[0])} cm in x and {_f(p[1] - o[1])} cm in y from the {self.name} ({_f(dd)} cm away)."
        )

    def oracle(self, sc, head):
        st = sc.state()
        arm = st["arm"]
        a = np.array([arm["x"], arm["y"], arm["z"]])
        o = self.opos(sc)
        p = self.spot_fn(sc)
        dv = (p - o)[:2]
        dist = float(np.linalg.norm(dv))
        u = dv / max(dist, 1e-6)
        rel = (a - o)[:2]
        along = float(rel @ u)
        lat = abs(float(rel[0] * -u[1] + rel[1] * u[0]))
        closed = grasp.closed_cmd(sc)
        touch = closed and contact_body(sc, self.bodies)
        zlo = self.zlo + (o[2] - self.o_z0(sc))
        z_push = zlo + max(1.2, min(2.0, 0.4 * self.h))
        top = zlo + self.h
        info = {
            "joint": None,
            "joint_value": None,
            "grip_state": "closed_part" if touch else ("empty" if closed else "open"),
            "width": st["gripper"]["width"],
            "push_dist": round(dist, 1),
        }
        percept = gripper_sentence(sc, self.name, touch) + head + " " + self.percept_part(sc, arm)

        def lab(phase, act, decision):
            return ("label", phase, act, percept, decision, info)

        if self.done(sc):
            if a[2] < top + 3.0:
                return lab(
                    "rise",
                    grasp.fix_rot(
                        arm, {"arm": {**ZERO, "z": r1(top + 5.0 - a[2])}, "gripper": {"width": 0}}
                    ),
                    f"The {self.name} is at {self.spot_name}. I rise clear of it.",
                )
            if not is_down(arm):
                return lab(
                    "turn_down",
                    turn_to(arm, DOWN_RPY),
                    "I turn the gripper back to point straight down.",
                )
            return ("done",)
        psi = math.remainder(math.atan2(u[1], u[0]), math.pi)
        rpy_t = [
            math.pi,
            0.0,
            psi,
        ]  # hand's length across the push (from above, its length runs along the fingers)
        posed = rot_err(arm_rpy(arm), rpy_t) <= 0.3
        if not closed:
            return lab(
                "close_fingers",
                {"arm": dict(ZERO), "gripper": {"width": -1}},
                "I close the fingers first, so the hand pushes as one solid block.",
            )
        behind_d = self.r + self.BEHIND
        if (
            posed
            and lat <= 1.8
            and -(self.r + 4.5) <= along <= -(self.r - 2.0)
            and abs(a[2] - z_push) <= 1.2
        ):
            gap = max(0.0, -along - self.r - 0.9)
            step = min(dist + gap, self.MAX_STEP)
            d = u * step
            return lab(
                "push",
                {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 0}},
                f"The closed hand is right behind the {self.name}, low, on the line to {self.spot_name}. I push "
                f"{step:.1f} cm toward it"
                + (" (it is too far for one push)." if step < dist + gap - 0.1 else "."),
            )
        b = o[:2] - u * behind_d
        dxy = float(np.linalg.norm(a[:2] - b))
        if dxy <= 1.2:
            return lab(
                "lower",
                turn_to(
                    arm, rpy_t, {"arm": {**ZERO, "z": r1(z_push - a[2])}, "gripper": {"width": 0}}
                ),
                f"The hand is behind the {self.name}, seen from {self.spot_name}. I lower it to just above the "
                f"table.",
            )
        if a[2] < top + 2.0:
            return lab(
                "rise",
                turn_to(
                    arm,
                    rpy_t,
                    {"arm": {**ZERO, "z": r1(top + 4.0 - a[2])}, "gripper": {"width": 0}},
                ),
                f"The hand is low but not behind the {self.name}. I rise above it first.",
            )
        return lab(
            "approach",
            turn_to(
                arm,
                rpy_t,
                {
                    "arm": {**ZERO, "x": r1(b[0] - a[0]), "y": r1(b[1] - a[1])},
                    "gripper": {"width": 0},
                },
            ),
            f"I move the hand over the spot {behind_d:.1f} cm behind the {self.name}, on the far side from "
            f"{self.spot_name}.",
        )

    def o_z0(self, sc):
        if not hasattr(self, "_z0"):
            self._z0 = float(self.opos(sc)[2])
        return self._z0

    def perturb(self, rng, phase, act):
        u = rng.random()
        if phase == "push" and u < 0.3:
            a2 = json.loads(json.dumps(act))
            ang = rng.uniform(-0.35, 0.35)
            x, y = act["arm"]["x"], act["arm"]["y"]
            a2["arm"]["x"], a2["arm"]["y"] = (
                r1(x * math.cos(ang) - y * math.sin(ang)),
                r1(x * math.sin(ang) + y * math.cos(ang)),
            )
            return a2, "push_angle"
        return jitter3(rng, act, ("approach", "lower", "rise"), phase)


class DoorClose:
    """Close a hinged door (microwave) by pushing its outer face near the free edge with the closed hand pointing
    down, along the closing direction, re-planned every action as the door turns."""

    skill = "door_close"
    UP_Z, BEHIND, MAX_STEP = 24.0, 3.0, 8.0

    def __init__(
        self, sc, joint="microwave_1_microjoint", fixture="microwave_1", name="microwave", rp_f=0.9
    ):
        m, d = sc.env.scene.sim.model, sc.env.scene.sim.data
        self.rp_f = (
            rp_f  # push point along the door, in units of the hinge-to-panel-centre distance
        )
        self.jname, self.fixture, self.name = joint, fixture, name
        self.j = m.joint_name2id(joint)
        self.adr = m.jnt_qposadr[self.j]
        self.bodies = subtree(m, m.jnt_bodyid[self.j])
        self.hinge = to_base(sc, d.xanchor[self.j])
        boxes = [
            g for g in range(m.ngeom) if m.geom_bodyid[g] in self.bodies and m.geom_type[g] == 6
        ]
        self.panel = max(boxes, key=lambda g: float(np.prod(m.geom_size[g])))
        self.part = f"{name} door"
        self.desc = f"close the {name}"

    def q(self, sc):
        return float(sc.env.scene.sim.data.qpos[self.adr])

    def geo(self, sc):
        lo, hi = geom_box(sc, self.panel)
        c = (lo + hi) / 2.0
        v = (c - self.hinge)[:2]
        lc = float(np.linalg.norm(v))
        u = v / lc
        t = np.array([-u[1], u[0]])  # d(point)/dq for a hinge about +z
        rp = self.rp_f * lc
        pt = self.hinge[:2] + u * rp
        zc = float(c[2])
        return u, t, rp, pt, zc

    def done(self, sc):
        return sc.pred(["close", self.fixture])

    def clear(self, sc):
        arm = sc.state()["arm"]
        return self.done(sc) and arm["z"] >= self.UP_Z - 3.0

    def done_text(self, sc):
        return f"the {self.name} is closed (sim check)"

    def percept_part(self, sc, arm):
        q = self.q(sc)
        _u, _t, _rp, pt, zc = self.geo(sc)
        p3 = np.array([pt[0], pt[1], zc])
        return (
            f"The {self.name} door is {'closed' if self.done(sc) else 'open'}: turned {abs(q):.2f} rad out on its "
            f"hinge (it counts as closed only when shut). {rel_sentence(arm, p3, 'The middle of the door')}."
        )

    def oracle(self, sc, head):
        st = sc.state()
        arm = st["arm"]
        a = np.array([arm["x"], arm["y"], arm["z"]])
        closed = grasp.closed_cmd(sc)
        touch = closed and contact_body(sc, self.bodies)
        q = self.q(sc)
        u, t, _rp, pt, zc = self.geo(sc)
        z_push = zc - 2.0
        info = {
            "joint": self.jname,
            "joint_value": round(q, 4),
            "grip_state": "closed_part" if touch else ("empty" if closed else "open"),
            "width": st["gripper"]["width"],
        }
        percept = gripper_sentence(sc, self.part, touch) + head + " " + self.percept_part(sc, arm)

        def lab(phase, act, decision):
            return ("label", phase, act, percept, decision, info)

        if self.done(sc):
            if a[2] < self.UP_Z - 3.0:
                return lab(
                    "rise",
                    grasp.fix_rot(
                        arm, {"arm": {**ZERO, "z": r1(self.UP_Z - a[2])}, "gripper": {"width": 0}}
                    ),
                    f"The {self.name} is closed. I rise clear of it.",
                )
            if not is_down(arm):
                return lab(
                    "turn_down",
                    turn_to(arm, DOWN_RPY),
                    "I turn the gripper back to point straight down.",
                )
            return ("done",)
        psi = math.remainder(math.atan2(t[1], t[0]), math.pi)
        rpy_t = [
            math.pi,
            0.0,
            psi,
        ]  # hand's length across the push (from above, its length runs along the fingers)
        posed = rot_err(arm_rpy(arm), rpy_t) <= 0.3
        if not closed:
            return lab(
                "close_fingers",
                {"arm": dict(ZERO), "gripper": {"width": -1}},
                "I close the fingers first, so the hand pushes the door as one solid block.",
            )
        rel = a[:2] - pt
        along_t = float(rel @ t)
        rad = float(rel @ u)
        if (
            posed
            and -(self.BEHIND + 4.0) <= along_t <= 1.0
            and abs(rad) <= 6.0
            and abs(a[2] - z_push) <= 2.0
        ):
            # along the tangent left the hand off the turned door and the re-approach stalled at the reach limit)
            cp = a[:2] + t * 2.0 - self.hinge[:2]
            ang = -q
            rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            t_shut = rot @ t
            goal = self.hinge[:2] + rot @ cp - t_shut * 2.0 + t_shut * 1.0
            d = goal - a[:2]
            return lab(
                "push",
                {"arm": {**ZERO, "x": r1(d[0]), "y": r1(d[1])}, "gripper": {"width": 0}},
                f"The closed hand is against the door's outer face. I push it "
                f"{float(np.linalg.norm(d)):.1f} cm toward where that part of the door is when shut, so the "
                f"door swings closed.",
            )
        b = pt - t * (self.BEHIND + 1.2)
        dxy = float(np.linalg.norm(a[:2] - b))
        if dxy <= 2.0:
            return lab(
                "lower",
                turn_to(
                    arm, rpy_t, {"arm": {**ZERO, "z": r1(z_push - a[2])}, "gripper": {"width": 0}}
                ),
                f"The hand is just outside the open door, halfway along it. I lower it to {z_push:.0f} cm, "
                f"the middle of the door.",
            )
        if a[2] < self.UP_Z - 3.0:
            return lab(
                "rise",
                turn_to(
                    arm,
                    rpy_t,
                    {"arm": {**ZERO, "z": r1(self.UP_Z - a[2])}, "gripper": {"width": 0}},
                ),
                f"I first rise to {self.UP_Z:.0f} cm, above the open door.",
            )
        return lab(
            "approach",
            turn_to(
                arm,
                rpy_t,
                {
                    "arm": {**ZERO, "x": r1(b[0] - a[0]), "y": r1(b[1] - a[1])},
                    "gripper": {"width": 0},
                },
            ),
            "I move the hand over the spot just outside the open door, halfway along it.",
        )

    def perturb(self, rng, phase, act):
        u = rng.random()
        if phase == "push" and u < 0.3:
            k = rng.uniform(0.3, 0.7)
            a2 = json.loads(json.dumps(act))
            a2["arm"]["x"], a2["arm"]["y"] = r1(act["arm"]["x"] * k), r1(act["arm"]["y"] * k)
            return a2, "part_push"
        return jitter3(rng, act, ("approach", "lower", "rise"), phase)


class PickPlace:
    skill = "pick_place"

    def __init__(self, tg):
        self.tg = tg
        self.desc = f"put the {tg.name} {tg.place.prep} the {tg.place.name}"

    def done(self, sc):
        return self.tg.placed(sc)

    def clear(self, sc):
        return transport.settled(sc, self.tg, sc.objects())

    def done_text(self, sc):
        return f"the {self.tg.name} is {self.tg.place.prep} the {self.tg.place.name} (placed, sim check)"


class Task5:
    def __init__(self, steps, instruction, movable):
        self.steps, self.instruction, self.movable = steps, instruction, movable
        self.cleared = (
            set()
        )  # steps (not the last) seen finished and clear: not revisited while their predicate holds

    def all_done(self, sc):
        return all(s.done(sc) for s in self.steps)


def task_oracle(sc, task):
    """The current step's label: a held pick-place target first; else the first step not finished ("clear"); the last
    step only needs its predicate (the episode ends there)."""
    steps = task.steps
    n = len(steps)
    objs = sc.objects()
    for i, s in enumerate(steps):
        if isinstance(s, PickPlace) and transport.held(sc, s.tg, objs):
            return step_oracle(sc, task, i)
    for i, s in enumerate(steps):
        if i < n - 1 and i in task.cleared and s.done(sc):
            continue  # into the drawer) re-opened this step's back-off / rise
        if i < n - 1 and s.clear(sc):
            task.cleared.add(i)
            continue
        o = step_oracle(sc, task, i)
        if o[0] == "done":
            if i < n - 1:
                continue
            return o
        return o
    return ("done",)


def progress_head(sc, task, i):
    n = len(task.steps)
    if n == 1:
        return ""
    if i == 0:
        return f" The instruction asks for two things: first {task.steps[0].desc}, then {task.steps[1].desc}."
    return f" Done so far: {task.steps[i - 1].done_text(sc)}; next: {task.steps[i].desc}."


def step_oracle(sc, task, i):
    s = task.steps[i]
    head = progress_head(sc, task, i)
    if isinstance(s, PickPlace):
        shim = transport.Task([s.tg], task.instruction, task.movable)
        o = transport.pair_oracle(sc, shim, 0)
        if o[0] != "label":
            return o
        _, phase, act, percept, decision, info = o
        if head:
            k = percept.index(". ") + 1
            percept = percept[:k] + head + percept[k:]
        if not is_down(sc.state()["arm"]) and phase in (
            "hover",
            "carry",
            "carry_up",
            "recentre",
            "descend",
        ):
            act = turn_to(sc.state()["arm"], DOWN_RPY, act)
        info = {**info, "step_i": i, "skill": "pick_place"}
        return ("label", phase, act, percept, decision, info)
    o = s.oracle(sc, head)
    if o[0] == "label":
        o = (*o[:5], {**o[5], "step_i": i, "skill": s.skill})
    return o


def oracle(sc, task):
    o = task_oracle(sc, task)
    if (
        o[0] == "label"
        and o[1] in ("hover", "carry", "recentre")
        and o[2]["arm"]["x"] < -grasp.UNSTICK_X
        and grasp.elbow_margin(sc) < grasp.ELBOW_MIN
    ):
        arm = sc.state()["arm"]
        return (
            "label",
            "unstick",
            grasp.fix_rot(arm, {"arm": {**ZERO, "z": grasp.UNSTICK_CM}, "gripper": {"width": 0}}),
            o[3],
            (
                f"The arm is stretched far out, where it cannot pull straight back, so I first rise "
                f"{grasp.UNSTICK_CM:.0f} cm with the width unchanged."
            ),
            o[5],
        )
    return o


def run_clean(sc, task, max_actions):
    n = steps = 0
    trace = []
    while n < max_actions:
        o = oracle(sc, task)
        if o[0] == "done":
            return True, "done", n, steps, trace
        if o[0] == "fail":
            return False, o[1], n, steps, trace
        trace.append(o[1])
        outcome, k = sc.act(o[2])
        n, steps = n + 1, steps + k
        if (
            outcome == "done"
        ):  # the task's goal fired (SkillEnv's success override): an eval episode ends here
            return task.all_done(sc), "task done", n, steps, trace
    return False, "too many actions", n, steps, trace


def verify(sc, task):
    snap, cleared = sc.save(), set(task.cleared)
    try:
        return run_clean(sc, task, MAX_BRANCH * len(task.steps))
    finally:
        sc.restore(snap)
        task.cleared = cleared


def perturb(rng, task, info, phase, act):
    s = task.steps[info["step_i"]]
    if isinstance(s, PickPlace):
        return transport.perturb4(rng, phase, act)
    return s.perturb(rng, phase, act)


def chain(sc, task, rng, w, s0, extra, chain_id, restored=False):
    """One noisy chain from snapshot s0 (the layout's start, or with restored=True a sim-restored intermediate state:
    a verified point where the first subgoal is done)."""
    sc.restore(s0)
    task.cleared = set()
    start = "restored" if restored else "init"
    if rng.random() >= transport.P_START_INIT:
        objs = sc.objects()
        movable = {o: objs[o] for o in task.movable if o in objs}
        ref = next(
            (s.tg.target for s in task.steps if isinstance(s, PickPlace)), None
        ) or rng.choice(list(movable))
        sc.act(objects.sample_move(rng, sc.state()["arm"], movable, ref))
        start = "restored_random" if restored else "random"
    prev_ok, prev_clean = None, False

    bad = 0
    for step in range(MAX_CHAIN * len(task.steps)):
        if bad >= STUCK_UNVERIFIED:
            return "stuck", step, start
        o = oracle(sc, task)
        if o[0] != "label":
            return (o[0] if o[0] == "done" else f"fail: {o[1]}"), step, start
        _, phase, act, percept, decision, info = o
        if prev_clean and prev_ok is not None:
            ok, why, n_left, steps_left, by = (
                prev_ok[0],
                prev_ok[1],
                max(0, prev_ok[2] - 1),
                None,
                "suffix",
            )
            trace = prev_ok[3][1:]
        else:
            ok, why, n_left, steps_left, trace = verify(sc, task)
            by = "branch"
        st, objs = sc.state(), sc.objects()
        rec = dict(extra)
        rec.update(
            {
                "phase": phase,
                "label": act,
                "think": percept + " " + decision,
                "percept": percept,
                "decision": decision,
                "state": st,
                "objects": objs,
                "outcome": None,
                "chain": chain_id,
                "chain_step": step,
                "chain_start": start,
                "verified": bool(ok),
                "verify_why": why,
                "verified_by": by,
                "actions_to_end": n_left,
                "native_steps_to_end": steps_left,
                "branch_trace": trace,
                "native_steps_so_far": sc.steps,
                **info,
                "subgoals_done": info["step_i"],
                "restored_intermediate": bool(restored),
            }
        )

        s = task.steps[info["step_i"]]
        if isinstance(s, PickPlace):
            rec.update(
                {
                    "target": s.tg.target,
                    "place": s.tg.place.key,
                    "place_name": s.tg.place.name,
                    "target_start": s.tg.t0,
                    "grasp_offset": list(s.tg.off),
                    "release_d": s.tg.d_rel,
                    "release_off": list(s.tg.place_off),
                    "release_cmd": s.tg.d_cmd,
                }
            )
        w.add(sc, rec)
        bad = 0 if ok else bad + 1
        executed, kind = perturb(rng, task, info, phase, act)
        rec["executed"] = executed if kind else None
        rec["noise"] = kind
        outcome, _ = sc.act(executed)
        prev_ok, prev_clean = (ok, why, n_left, trace), kind is None
        if outcome == "done":
            return "scene_done", step + 1, start
    return "cap", MAX_CHAIN * len(task.steps), start


def first_subgoal_point(sc, task, s0):
    """Re-runs the clean chain from s0 (deterministic: it verified) to the first state where the active step is the
    second one; returns (snapshot, n_actions to there) after checking that the clean chain finishes from it, or None."""
    sc.restore(s0)
    task.cleared = set()
    for n in range(MAX_BRANCH * len(task.steps)):
        o = oracle(sc, task)
        if o[0] != "label":
            return None
        if o[5]["step_i"] >= 1:
            ok, _, n_left, _, _ = verify(sc, task)
            return (sc.save(), n, n_left) if ok else None
        outcome, _ = sc.act(o[2])
        if outcome == "done":
            return None
    return None


# scenes: random layouts under the 2 cm rule
def sample_scene(env, rng, modes, stats):
    """Sets env.layout to a random layout (modes tried in turn) that passes the 2 cm rule; returns the mode or None.
    stats counts layouts drawn / rejected by the rule / failed to settle."""
    for k in range(LAYOUT_TRIES):
        mode = modes[k % len(modes)]
        lay = env.sample_jitter(rng) if mode == "jitter" else env.sample_layout(rng, mode)
        if lay is None:
            stats["settle_fail"] += 1
            continue
        stats["drawn"] += 1
        env._open_scene()
        try:
            from . import layouts as lz

            pos = lz.positions(env.scene)
        finally:
            env._close_scene()
        hit = rule().match(pos)
        if hit:
            stats["rejected_2cm"] += 1
            stats.setdefault("rejected_by", []).append(f"{hit[0]}/{hit[1]}")
            continue
        return mode
    env.layout = None
    return None


class Writer(grasp.Writer):
    pass


# family drawer_open: specs (scene source task, cabinet, level, cabinet name in the instruction, instruction)
DRAWER_OPEN = [  # (suite, task (scene source, a training task), cabinet, level, name, instruction, start joints)
    # cannot get that low: stopped at z 9 for a handle at z 3.4); the spatial scenes' cabinet (turned 0.43 rad, its
    # handle 76 cm out: align never reached, 0/6 layouts x variants); LIBERO-90 KS4's middle drawer (the forearm hits
    # the wine rack while pulling: q -0.10 at most, 0/9).
    (
        "libero_goal",
        0,
        "wooden_cabinet_1",
        "middle",
        "cabinet",
        "open the middle drawer of the cabinet",
        None,
    ),
    (
        "libero_90",
        22,
        "white_cabinet_1",
        "top",
        "cabinet",
        "open the top drawer of the cabinet",
        {"white_cabinet_1_bottom_level": 0.0},
    ),
    (
        "libero_90",
        28,
        "white_cabinet_1",
        "middle",
        "cabinet",
        "open the middle drawer of the cabinet",
        {"white_cabinet_1_top_level": 0.0},
    ),
    (
        "libero_90",
        0,
        "wooden_cabinet_1",
        "middle",
        "cabinet",
        "open the middle drawer of the cabinet",
        {"wooden_cabinet_1_top_level": 0.0},
    ),
    (
        "libero_90",
        6,
        "wooden_cabinet_1",
        "middle",
        "cabinet",
        "open the middle drawer of the cabinet",
        None,
    ),
]


SCENE_TRIES = (
    3  # rule-passing layouts tried per job (each with every variant) before the job is skipped
)
UPS = (
    None,
    (0.0, 0.0, -1.0),
    (0.0, 0.0, 1.0),
)  # turned-gripper variants: smaller turn first, then both explicit


def run_job(
    out_dir,
    fam,
    tag,
    suite,
    task_id,
    trial_id,
    joints,
    goals,
    instr,
    build,
    variants,
    n_chains,
    modes=("random", "perm"),
    extra=None,
    retry=False,
):
    """Generic skill job: a rule-passing random layout (sample_scene), the task built by build(sc, variant, movable)
    (a Task5, or a str = why not), a clean chain from the start that must verify (else the next variant, then the
    next layout), then n_chains noisy chains. A scene where every layout / variant fails is skipped and counted."""
    salt = "_r1" if retry else ""
    rng = random.Random(f"sft5/{fam}/{tag}/{trial_id}{salt}")
    env = SkillEnv(suite, task_id, trial_id)
    env.joints = joints
    w = Writer(out_dir, env, f"{fam}_{tag}_{suite}_{task_id}_{trial_id}")
    lstats = collections.Counter()
    st = {
        "family": fam,
        "spec": tag,
        "suite": suite,
        "task_id": task_id,
        "trial_id": trial_id,
        "instruction": instr,
    }
    tries = []
    ts = time.time()
    for k in range(6 if retry else SCENE_TRIES):
        mode = sample_scene(env, rng, list(modes), lstats)
        if mode is None:
            tries.append("no layout passed")
            break
        env.goals = goals
        sc = None
        try:
            sc = scene.Scene(env)
            sc.env.scene.env.horizon = 10**9
            s0 = sc.save()
            movable = [o for o in sc.objects() if o in (env.layout or {})]
            for v in variants:
                sc.restore(s0)
                task = build(sc, v, movable)
                if isinstance(task, str):
                    tries.append(f"{mode}/{v}: {task}")
                    continue
                if task.all_done(sc):
                    tries.append(f"{mode}/{v}: done at start")
                    continue
                ok, why, n_act, _, trace = verify(sc, task)
                if not ok:
                    tries.append(f"{mode}/{v}: {why} ..{'/'.join(trace[-3:])}")
                    continue
                sc.restore(s0)
                ex = {
                    "family": fam,
                    "spec": tag,
                    "suite": suite,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "salt": salt,
                    "layout_i": k,
                    "mode": mode,
                    "variant": str(v),
                    "layout": env.layout,
                    "joints_start": joints,
                    "held_out": False,
                    "instruction": instr,
                    "goals": goals,
                    "n_steps": len(task.steps),
                    "kind_held_out": False,
                    "composition": len(task.steps) > 1,
                    **(extra or {}),
                }
                comp = len(task.steps) > 1

                ends = [
                    chain(sc, task, rng, w, s0, ex, f"{fam}{tag}_{k}_{c}") for c in range(n_chains)
                ]
                if comp:
                    fp = first_subgoal_point(
                        sc, task, s0
                    )  # chain from it (sim-restored intermediate start)
                    if fp is not None:
                        snap, _n_to, _n_left = fp
                        sc.restore(snap)

                        ends.append(
                            chain(sc, task, rng, w, snap, ex, f"{fam}{tag}_{k}_r", restored=True)
                        )
                return w.records, [
                    {
                        **st,
                        "layouts": dict(lstats),
                        "tries": tries,
                        "mode": mode,
                        "variant": str(v),
                        "clean_actions": n_act,
                        "ends": ends,
                        "composition": comp,
                        "s": round(time.time() - ts),
                    }
                ]
        finally:
            if sc is not None:
                sc.close()
    return [], [
        {
            **st,
            "layouts": dict(lstats),
            "tries": tries,
            "skip": "no verified scene",
            "s": round(time.time() - ts),
        }
    ]


def job_drawer_open(out_dir, spec_i, trial_id, n_chains):
    suite, task_id, cab, level, cab_name, instr, joints = DRAWER_OPEN[spec_i]

    def build(sc, up, movable):
        return Task5([DrawerOpen(sc, cab, level, cab_name, up=up)], instr, movable)

    return run_job(
        out_dir,
        "drawer_open",
        spec_i,
        suite,
        task_id,
        trial_id,
        joints,
        [["open", f"{cab}_{level}_region"]],
        instr,
        build,
        UPS,
        n_chains,
    )


DRAWER_CLOSE = [  # (suite, task, cabinet, level, name, instruction, start joints); never the white BOTTOM drawer (10/3)
    (
        "libero_90",
        0,
        "wooden_cabinet_1",
        "top",
        "cabinet",
        "close the top drawer of the cabinet",
        None,
    ),
    (
        "libero_90",
        28,
        "white_cabinet_1",
        "top",
        "cabinet",
        "close the top drawer of the cabinet",
        None,
    ),
    # (not KS4: with a drawer pulled out the turn pose is near the wine rack and the forearm hits it, 0/6 + 0/3)
    (
        "libero_goal",
        0,
        "wooden_cabinet_1",
        "middle",
        "cabinet",
        "close the middle drawer of the cabinet",
        {"wooden_cabinet_1_middle_level": -0.15},
    ),
    (
        "libero_goal",
        0,
        "wooden_cabinet_1",
        "top",
        "cabinet",
        "close the top drawer of the cabinet",
        {"wooden_cabinet_1_top_level": -0.15},
    ),
    (
        "libero_90",
        6,
        "wooden_cabinet_1",
        "middle",
        "cabinet",
        "close the middle drawer of the cabinet",
        {"wooden_cabinet_1_middle_level": -0.15},
    ),
]
KNOB = [  # (suite, task, instruction); never in the goal scene (goal/7 held out) nor KITCHEN_SCENE8 (10/8)
    ("libero_90", 20, "turn on the stove"),
    ("libero_90", 44, "turn on the stove"),
    ("libero_10", 2, "turn on the stove"),
]
#    down to the knob there (lower stopped at z 1.7-3.0 off the knob, 0/6 layouts)
PUSH = [  # (suite, task, object, name); goal scene, to the front of the stove (never the plate: goal/5 held out)
    ("libero_goal", 1, "akita_black_bowl_1", "black bowl"),
    ("libero_goal", 6, "cream_cheese_1", "cream cheese"),
    ("libero_goal", 2, "akita_black_bowl_1", "black bowl"),
    ("libero_goal", 9, "cream_cheese_1", "cream cheese"),
]
DOOR = [
    ("libero_90", 35, "close the microwave")
]  # KITCHEN_SCENE7; the door opened by its joint at the start


def job_drawer_close(out_dir, spec_i, trial_id, n_chains):
    suite, task_id, cab, level, cab_name, instr, joints = DRAWER_CLOSE[spec_i]

    def build(sc, up, movable):
        return Task5([DrawerClose(sc, cab, level, cab_name, up=up)], instr, movable)

    return run_job(
        out_dir,
        "drawer_close",
        spec_i,
        suite,
        task_id,
        trial_id,
        joints,
        [["close", f"{cab}_{level}_region"]],
        instr,
        build,
        UPS,
        n_chains,
    )


def job_knob(out_dir, spec_i, trial_id, n_chains):
    suite, task_id, instr = KNOB[spec_i]

    def build(sc, v, movable):
        return Task5([KnobOn(sc)], instr, movable)

    return run_job(
        out_dir,
        "knob",
        spec_i,
        suite,
        task_id,
        trial_id,
        None,
        [["turnon", "flat_stove_1"]],
        instr,
        build,
        [None],
        n_chains,
    )


def site_xyz(sc, site):
    m, d = sc.env.scene.sim.model, sc.env.scene.sim.data
    return to_base(sc, d.site_xpos[m.site_name2id(site)])


def job_push(out_dir, spec_i, trial_id, n_chains):
    suite, task_id, obj, name = PUSH[spec_i]
    region = "main_table_stove_front_region"
    instr = f"push the {name.replace('black ', '') if name == 'black bowl' else name} to the front of the stove"

    def build(sc, v, movable):
        return Task5(
            [
                Push(
                    sc,
                    obj,
                    name,
                    lambda s: site_xyz(s, region),
                    "the front of the stove",
                    ["on", obj, region],
                )
            ],
            instr,
            movable,
        )

    return run_job(
        out_dir,
        "push",
        spec_i,
        suite,
        task_id,
        trial_id,
        None,
        [["on", obj, region]],
        instr,
        build,
        [None],
        n_chains,
    )


def job_door(out_dir, spec_i, trial_id, n_chains):
    suite, task_id, instr = DOOR[spec_i]
    q0 = (
        -0.45 - 0.6 * ((trial_id * 7919) % 40) / 40.0
    )  # start opening -0.45 .. -1.05 rad, fixed per trial

    def build(sc, v, movable):
        return Task5([DoorClose(sc, rp_f=v)], instr, movable)

    return run_job(
        out_dir,
        "door_close",
        spec_i,
        suite,
        task_id,
        trial_id,
        {"microwave_1_microjoint": q0},
        [["close", "microwave_1"]],
        instr,
        build,
        [0.9, 1.5, 1.2, 0.7],
        n_chains,
    )


PLACES = {  # key: (body, site, name, prep, predicate region, carry cap)
    "stove": (
        "flat_stove_1",
        "flat_stove_1_cook_region",
        "stove",
        "on",
        "flat_stove_1_cook_region",
        transport.ARM_Z_MAX,
    ),
    "cabtop": (
        "wooden_cabinet_1",
        "wooden_cabinet_1_top_side",
        "top of the cabinet",
        "on",
        "wooden_cabinet_1_top_side",
        transport.ARM_Z_MAX_HIGH,
    ),
    "wood_top_drawer": (
        "wooden_cabinet_1",
        "wooden_cabinet_1_top_region",
        "top drawer of the cabinet",
        "in",
        "wooden_cabinet_1_top_region",
        transport.ARM_Z_MAX_HIGH,
    ),
    "wood_mid_drawer": (
        "wooden_cabinet_1",
        "wooden_cabinet_1_middle_region",
        "middle drawer of the cabinet",
        "in",
        "wooden_cabinet_1_middle_region",
        transport.ARM_Z_MAX_HIGH,
    ),
}
TWO_STEP = [  # (suite, task, instruction, start joints, steps); steps: ("knob",), ("dopen"/"dclose", cab, level),
    # ("pp", object, name, place key). The goal/3 template is collected separately below.
    (
        "libero_10",
        2,
        "turn on the stove and put the moka pot on it",
        None,
        [("knob",), ("pp", "moka_pot_1", "moka pot", "stove")],
    ),
    (
        "libero_90",
        21,
        "turn on the stove and put the frying pan on it",
        None,
        [("knob",), ("pp", "chefmate_8_frypan_1", "frying pan", "stove")],
    ),
    (
        "libero_90",
        45,
        "turn on the stove and put the frying pan on it",
        None,
        [("knob",), ("pp", "chefmate_8_frypan_1", "frying pan", "stove")],
    ),
    (
        "libero_90",
        1,
        "close the top drawer of the cabinet and put the black bowl on top of it",
        None,
        [
            ("dclose", "wooden_cabinet_1", "top"),
            ("pp", "akita_black_bowl_1", "black bowl", "cabtop"),
        ],
    ),
    (
        "libero_90",
        5,
        "put the chocolate pudding in the top drawer of the cabinet and close it",
        None,
        [
            ("pp", "chocolate_pudding_1", "chocolate pudding", "wood_top_drawer"),
            ("dclose", "wooden_cabinet_1", "top"),
        ],
    ),
    (
        "libero_goal",
        0,
        "open the middle drawer of the cabinet and put the bowl inside",
        None,
        [
            ("dopen", "wooden_cabinet_1", "middle"),
            ("pp", "akita_black_bowl_1", "bowl", "wood_mid_drawer"),
        ],
    ),
    (
        "libero_goal",
        1,
        "open the middle drawer of the cabinet and put the cream cheese inside",
        None,
        [
            ("dopen", "wooden_cabinet_1", "middle"),
            ("pp", "cream_cheese_1", "cream cheese", "wood_mid_drawer"),
        ],
    ),
]


def _goal_of(step):
    if step[0] == "knob":
        return ["turnon", "flat_stove_1"]
    if step[0] in ("dopen", "dclose"):
        return ["open" if step[0] == "dopen" else "close", f"{step[1]}_{step[2]}_region"]
    return ["on" if PLACES[step[3]][3] == "on" else "in", step[1], PLACES[step[3]][4]]


def _make_op(sc, step, up):
    if step[0] == "knob":
        return KnobOn(sc)
    if step[0] == "dopen":
        return DrawerOpen(sc, step[1], step[2], "cabinet", up=up)
    return DrawerClose(sc, step[1], step[2], "cabinet", up=up)


def _home(sc, arm0):
    """(search only) open the fingers, rise, go back over the start pose, point down: the grasp module’s grasp search moves to the
    hover point in one straight action with the width unchanged, which fails from a pose low by a drawer or the knob,
    or with closed fingers."""
    sc.act({"arm": dict(ZERO), "gripper": {"width": 1}})
    a = sc.state()["arm"]
    sc.act({"arm": {**ZERO, "z": r1(max(0.0, 26.0 - a["z"]))}, "gripper": {"width": 0}})
    a = sc.state()["arm"]
    sc.act(
        turn_to(
            a,
            DOWN_RPY,
            {
                "arm": {**ZERO, "x": r1(arm0["x"] - a["x"]), "y": r1(arm0["y"] - a["y"])},
                "gripper": {"width": 0},
            },
        )
    )
    a = sc.state()["arm"]
    sc.act(
        turn_to(
            a, DOWN_RPY, {"arm": {**ZERO, "z": r1(arm0["z"] - a["z"])}, "gripper": {"width": 0}}
        )
    )


def _make_pp(sc, step, instr, movable, s_from, arm0=None):
    """the transport module’s grasp + release search for one pick-place step from snapshot s_from (homed first when arm0 is given):
    PickPlace or the reason."""
    _, obj, name, pk = step
    body, site, pname, prep, region, zmax = PLACES[pk]
    place = transport.Place(
        site or body, body, site, pname, prep, [[prep if prep == "in" else "on", obj, region]], zmax
    )
    sc.restore(s_from)
    tg = transport.new_target(sc, obj, place, name)
    if pk == "stove":
        tg.release_xy = tuple(grasp.RELEASE_XY) + (
            (0.0, 3.0),
            (0.0, -3.0),
            (3.0, 0.0),
            (-3.0, 0.0),
            (0.0, 5.0),
            (0.0, -5.0),
        )
    s_search = s_from
    if arm0 is not None:
        _home(sc, arm0)
        s_search = sc.save()
    why = transport.search_pair(sc, transport.Task([tg], instr, movable), 0, s_search)
    sc.restore(s_from)
    return why if why else PickPlace(tg)


def job_two_step(
    out_dir, spec_i, trial_id, n_chains, specs=None, fam="two_step", extra=None, retry=False
):
    suite, task_id, instr, joints, steps0 = (specs or TWO_STEP)[spec_i]
    goals = [_goal_of(st) for st in steps0]

    def build(sc, up, movable):
        s0 = sc.save()
        arm0 = sc.state()["arm"]
        steps = list(steps0)
        built = []
        for k, st in enumerate(steps):
            if st[0] == "pp":
                s_from = sc.save()
                pp = _make_pp(sc, st, instr, movable, s_from, arm0 if k > 0 else None)
                if isinstance(pp, str):
                    sc.restore(s0)
                    return f"step {k} pick-place: {pp}"
                built.append(pp)
                sc.restore(s_from)
            else:
                built.append(_make_op(sc, st, up))
            if (
                k < len(steps) - 1
            ):  # run this step's clean chain so the next step's search starts after it
                part = Task5(built[:], instr, movable)
                part_ok = False
                for _ in range(MAX_BRANCH * (k + 1)):
                    o = task_oracle(sc, Task5([built[-1]], instr, movable))
                    if o[0] == "done":
                        part_ok = True
                        break
                    if o[0] != "label":
                        break
                    sc.act(o[2])
                if not part_ok or not part.all_done(sc):
                    sc.restore(s0)
                    return f"step {k} clean chain did not finish"
        sc.restore(s0)
        return Task5(built, instr, movable)

    return run_job(
        out_dir,
        fam,
        spec_i,
        suite,
        task_id,
        trial_id,
        joints,
        goals,
        instr,
        build,
        UPS,
        n_chains,
        extra=extra,
        retry=retry,
    )


# Additional goal tasks included in the final training mix.
HO_TAG = {"heldout_tasks": True, "held_out": True}
HO_PUSH = [("libero_goal", 5, "plate_1", "plate", "push the plate to the front of the stove")]
HO_KNOB = [("libero_goal", 7, "turn on the stove")]
# Only goal/3 supplied additional two-step demonstrations in the paper run.
HO_TWO_STEP = [
    (
        "libero_goal",
        3,
        "open the top drawer and put the bowl inside",
        None,
        [
            ("dopen", "wooden_cabinet_1", "top"),
            ("pp", "akita_black_bowl_1", "bowl", "wood_top_drawer"),
        ],
    ),
]


def job_ho_push(out_dir, spec_i, trial_id, n_chains):
    suite, task_id, obj, name, instr = HO_PUSH[spec_i]
    region = "main_table_stove_front_region"

    def build(sc, v, movable):
        return Task5(
            [
                Push(
                    sc,
                    obj,
                    name,
                    lambda s: site_xyz(s, region),
                    "the front of the stove",
                    ["on", obj, region],
                )
            ],
            instr,
            movable,
        )

    return run_job(
        out_dir,
        "heldout_push",
        spec_i,
        suite,
        task_id,
        trial_id,
        None,
        [["on", obj, region]],
        instr,
        build,
        [None],
        n_chains,
        extra=HO_TAG,
    )


def job_ho_knob(out_dir, spec_i, trial_id, n_chains):
    suite, task_id, instr = HO_KNOB[spec_i]

    def build(sc, v, movable):
        return Task5([KnobOn(sc, align_handle=True)], instr, movable)

    return run_job(
        out_dir,
        "heldout_knob",
        spec_i,
        suite,
        task_id,
        trial_id,
        None,
        [["turnon", "flat_stove_1"]],
        instr,
        build,
        [None],
        n_chains,
        extra=HO_TAG,
    )


def job_ho_two_step(out_dir, spec_i, trial_id, n_chains):
    return job_two_step(
        out_dir, spec_i, trial_id, n_chains, HO_TWO_STEP, "heldout_two_step", HO_TAG
    )


TR = range(10, 50)
JOB_FAMILIES = {
    "drawer_open": (
        job_drawer_open,
        lambda: [(i, tr) for i in range(len(DRAWER_OPEN)) for tr in TR],
        2,
    ),
    "drawer_close": (
        job_drawer_close,
        lambda: [(i, tr) for i in range(len(DRAWER_CLOSE)) for tr in TR],
        2,
    ),
    "knob": (job_knob, lambda: [(i, tr) for i in range(len(KNOB)) for tr in TR], 2),
    "push": (job_push, lambda: [(i, tr) for i in range(len(PUSH)) for tr in TR], 2),
    "door_close": (job_door, lambda: [(i, tr) for i in range(len(DOOR)) for tr in TR], 2),
    "two_step": (job_two_step, lambda: [(i, tr) for i in range(len(TWO_STEP)) for tr in TR], 2),
    "heldout_push": (job_ho_push, lambda: [(i, tr) for i in range(len(HO_PUSH)) for tr in TR], 2),
    "heldout_knob": (job_ho_knob, lambda: [(i, tr) for i in range(len(HO_KNOB)) for tr in TR], 2),
    "heldout_two_step": (
        job_ho_two_step,
        lambda: [(i, tr) for i in range(len(HO_TWO_STEP)) for tr in TR],
        2,
    ),
}
