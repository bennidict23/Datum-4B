"""Closed-loop transport, including missed grasps, partial lifts and placement errors."""

import collections
import math
import random
import re
import time

from pear.envs.libero.controller import MotionController

from . import grasp, objects, scene
from .environment import PlacementEnv

ZERO, move_to, dist_xy, r1 = scene.ZERO, scene.move_to, scene.dist_xy, grasp.r1
yaw_tilt, closed_cmd, grasping, fix_rot, elbow_margin = (
    grasp.yaw_tilt,
    grasp.closed_cmd,
    grasp.grasping,
    grasp.fix_rot,
    grasp.elbow_margin,
)
HOVER_CM, LIFT_CM, REGRASP_RISE_CM, CLEAR_CM, RETREAT_CM = (
    grasp.HOVER_CM,
    grasp.LIFT_CM,
    grasp.REGRASP_RISE_CM,
    grasp.CLEAR_CM,
    grasp.RETREAT_CM,
)
ARM_Z_MAX = grasp.ARM_Z_MAX
ARM_Z_MAX_HIGH = 44.0  # carry cap over a raised receptacle (cabinet top, rack: 21-23 cm up)
RELEASE_TOUCH_E, RELEASED_XY, MOVED_XY, RISE_SURE, RISE_HELD = (
    grasp.RELEASE_TOUCH_E,
    grasp.RELEASED_XY,
    grasp.MOVED_XY,
    grasp.RISE_SURE,
    grasp.RISE_HELD,
)
ALIGN_DESCEND, LOW_CM, LOW_ZONE_CM, PLACE_TOL, CARRY_UP_CM, NEAR_PLACE, LOWER_TOL = (
    grasp.ALIGN_DESCEND,
    grasp.LOW_CM,
    grasp.LOW_ZONE_CM,
    grasp.PLACE_TOL,
    grasp.CARRY_UP_CM,
    grasp.NEAR_PLACE,
    grasp.LOWER_TOL,
)
RELEASE_D, RELEASE_XY, RELEASE_GOOD_CM = grasp.RELEASE_D, grasp.RELEASE_XY, grasp.RELEASE_GOOD_CM
UNSTICK_CM, UNSTICK_X, ELBOW_MIN = grasp.UNSTICK_CM, grasp.UNSTICK_X, grasp.ELBOW_MIN
ROBUST_MIN = grasp.ROBUST_MIN
MAX_BRANCH = grasp.MAX_BRANCH
MAX_CHAIN = 26
P_START_INIT = grasp.P_START_INIT
TRIALS = list(range(10, 50))
HELD_OUT = objects.HELD_OUT
SETTLED_XY = 8.0  # a placed earlier object counts as finished once the arm is this far off it (or risen clear)

P_PART_LIFT = 0.35  # grasp_lift executed as a lift of 1-15 cm instead of 10 (post-lift states at many heights)
P_CLOSE_OFF = 0.15  # grasp_close executed while moving 1.5-3.5 cm off (fingers shut during the move: often on nothing)
P_EARLY_CLOSE = (
    0.12  # descend executed as a close in place (premature close, high above the grasp point)
)
P_PUTBACK = 0.10

NUMW = {2: "two", 3: "three", 4: "four"}


# receptacles, targets, tasks
class Place:
    """A destination: a body (object / fixture, also used for contact) and optionally a site (a fixture's region) whose
    position is the release reference; LIBERO predicates that count as placed; the name the instruction uses."""

    def __init__(self, key, body, site, name, prep, preds, z_max=ARM_Z_MAX):
        self.key, self.body, self.site, self.name, self.prep, self.preds = (
            key,
            body,
            site,
            name,
            prep,
            preds,
        )
        self.z_max = z_max

    def pos(self, sc, objs):
        if self.site is None:
            return objs[self.body]
        m, d = sc.env.scene.sim.model, sc.env.scene.sim.data
        bp, br = MotionController._base(sc.env.scene)
        v = br.T @ (d.site_xpos[m.site_name2id(self.site)] - bp) * 100.0
        return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}

    def contact(self, sc, target, objs, t0):
        if self.body is None:  # a table region: resting on the table again, at the region
            return (
                objs[target]["z"] - t0["z"] < 0.8
                and dist_xy(objs[target], self.pos(sc, objs)) <= RELEASE_TOUCH_E + 3.0
            )
        return sc.contact(target, self.body)


class Target:
    """One pair of a task: the object, its destination, the grasp offset (found at the pair's start), release point."""

    def __init__(self, target, place, name, t0, yaw0, tilt0, phrase=None, kinds=None):
        self.target, self.place, self.name, self.t0, self.yaw0, self.tilt0 = (
            target,
            place,
            name,
            t0,
            yaw0,
            tilt0,
        )
        self.phrase, self.kinds = (
            phrase,
            kinds,
        )  # twins: "the one <phrase>"; plural kind name ("black bowls")
        self.off = None
        self.d_rel, self.place_off, self.d_cmd = None, (0.0, 0.0), None
        self.close_e, self.close_h = grasp.ALIGN_CLOSE, grasp.AT_HEIGHT
        self.preds = place.preds if place else []
        self.release_xy = (
            RELEASE_XY  # x/y offsets from the receptacle's reference tried by the release search
        )

    def grasp_point(self, sc, objs):
        t = objs[self.target]
        yaw, _, _ = yaw_tilt(sc, self.target)
        a = yaw - self.yaw0
        dx, dy, dz = self.off
        return {
            "x": t["x"] + dx * math.cos(a) - dy * math.sin(a),
            "y": t["y"] + dx * math.sin(a) + dy * math.cos(a),
            "z": t["z"] + dz,
        }

    def placed(self, sc):
        return any(sc.pred(p) for p in self.preds)


class Task:
    def __init__(self, pairs, instruction, movable, twin_names=None):
        self.pairs, self.instruction, self.movable = pairs, instruction, movable
        self.twin_names = (
            twin_names or {}
        )  # object -> how the twin sentence calls the OTHER object (default: position)

    def all_placed(self, sc):
        return all(tg.placed(sc) for tg in self.pairs)


def finger_touch(sc, name):
    """Any gripper geom (fingers, pads) touches the object."""
    p = sc.env.scene.env
    return bool(p.check_contact(sc.env.scene.robots[0].gripper, p.get_object(name)))


def held(sc, tg, objs):
    # An object picked off a high support may still be in the hand below its initial height.
    return _held(sc, tg, objs) or (
        sc.env.held_airborne is not None and sc.env.held_airborne(sc, tg, objs)
    )


def _held(sc, tg, objs):
    """the grasp module’s held(): fingers commanded closed, both pads on the target and the target risen (or resting on the
    receptacle while still gripped); or risen >= RISE_SURE with the hand (hooked by one finger)."""
    if not closed_cmd(sc):
        return False
    rise = objs[tg.target]["z"] - tg.t0["z"]
    if not grasping(sc, tg.target):
        arm = sc.state()[
            "arm"
        ]  # test: a target left raised on a rim read as held next to an empty hand)
        return (
            rise >= RISE_SURE
            and math.dist(
                (arm["x"], arm["y"], arm["z"]),
                (objs[tg.target]["x"], objs[tg.target]["y"], objs[tg.target]["z"]),
            )
            < 15.0
            and finger_touch(sc, tg.target)
        )
    return rise >= RISE_HELD or (
        tg.place is not None and tg.place.contact(sc, tg.target, objs, tg.t0)
    )


def settled(sc, tg, objs):
    """An earlier pair is finished: placed, not touching the gripper, and the arm risen clear or moved away."""
    if not tg.placed(sc) or finger_touch(sc, tg.target):
        return False
    arm, t = sc.state()["arm"], objs[tg.target]
    return (not closed_cmd(sc) and arm["z"] - t["z"] >= RETREAT_CM) or dist_xy(arm, t) > SETTLED_XY


# the oracle: one label from the current state (privileged), with its percept sentences and decision
def _f(v):
    return f"{v:.1f}".replace("-0.0", "0.0")


def pair_oracle(sc, task, i):
    """("label", phase, action, percept, decision, info) | ("done",) | ("fail", why) for pair i of the task."""
    tg = task.pairs[i]
    n = len(task.pairs)
    st, objs = sc.state(), sc.objects()
    arm, w = st["arm"], st["gripper"]["width"]
    t = objs[tg.target]
    name, pl = tg.name, tg.place
    rname, prep = pl.name, pl.prep
    tx, ty, tz = t["x"] - arm["x"], t["y"] - arm["y"], t["z"] - arm["z"]
    closed = closed_cmd(sc)
    is_held = held(sc, tg, objs)
    placed = not is_held and tg.placed(sc)
    _, tilt, _ = yaw_tilt(sc, tg.target)
    rise = t["z"] - tg.t0["z"]
    g = tg.grasp_point(sc, objs)
    gx, gy, gz = g["x"] - arm["x"], g["y"] - arm["y"], g["z"] - arm["z"]
    e, h = math.hypot(gx, gy), -gz
    d_f = math.dist((arm["x"], arm["y"], arm["z"]), (g["x"], g["y"], g["z"]))
    touch = closed and finger_touch(sc, tg.target)
    info = {
        "pair_i": i,
        "width": w,
        "rise": round(rise, 2),
        "grip_dist": round(d_f, 2),
        "touch": bool(touch),
        "held": bool(is_held),
    }
    if (
        not placed
        and not is_held
        and (tilt - tg.tilt0 > math.radians(35) or t["z"] < tg.t0["z"] - 5.0)
    ):
        return ("fail", "target tipped or fell")
    # (a) the gripper percept, sim truth
    if not closed:
        gs = "open"
        grip = (
            f"The fingers are open, {_f(w)} cm apart, holding nothing; the {name} is {_f(rise)} cm above its "
            f"starting height."
        )
    elif is_held:
        gs = "held"
        if rise >= RISE_HELD:
            grip = (
                f"The fingers are closed at {_f(w)} cm and the {name} is {_f(rise)} cm above its starting height, "
                f"{_f(d_f)} cm from the fingers: it moves with them, so it is held."
            )
        else:
            grip = (
                f"The fingers are closed at {_f(w)} cm on the {name}, which rests on the {rname} {_f(d_f)} cm from "
                f"the fingers: it is still held."
            )
    elif touch:
        gs = "pinched"
        grip = (
            f"The fingers are closed at {_f(w)} cm and touch the {name}, which is {_f(rise)} cm above its starting "
            f"height, {_f(d_f)} cm from the fingers."
        )
    else:
        gs = "empty"
        grip = (
            f"The fingers are closed at {_f(w)} cm on nothing: the {name} is {_f(d_f)} cm from them and {_f(rise)} "
            f"cm above its starting height."
        )
    info["grip_state"] = gs
    # (c) task progress (two-object tasks)
    pre = ""
    if n > 1:
        earlier = all(settled(sc, task.pairs[j], objs) for j in range(i))
        if i == 0:
            b = task.pairs[1]
            pre = (
                f" The instruction names two objects: first the {name} ({prep} the {rname}), then the {b.name} "
                f"({b.place.prep} the {b.place.name})."
            )
        elif earlier:
            a = task.pairs[i - 1]
            pre = f" The {a.name} is already {a.place.prep} the {a.place.name} (placed, sim check); next: the {name}."
    head = grip + pre

    # just let go over the receptacle, settling
    if not is_held and not closed and not placed:
        p0 = pl.pos(sc, objs)
        rel = math.hypot(p0["x"] + tg.place_off[0] - t["x"], p0["y"] + tg.place_off[1] - t["y"])
        if rel <= RELEASED_XY and math.hypot(t["x"] - tg.t0["x"], t["y"] - tg.t0["y"]) >= MOVED_XY:
            if arm["z"] - t["z"] >= 2 * RETREAT_CM:
                return ("fail", "not placed after release")
            percept = (
                head
                + f" The {name} has just been let go over the {rname}, {_f(-tz)} cm below the tool point."
            )
            return (
                "label",
                "retreat",
                fix_rot(arm, {"arm": {**ZERO, "z": RETREAT_CM}, "gripper": {"width": 0}}),
                percept,
                f"It is no longer held, so I rise {RETREAT_CM:.0f} cm, clear of it, and let it settle.",
                info,
            )
    if placed:
        if not closed and arm["z"] - t["z"] >= RETREAT_CM:
            return ("done",)
        percept = head + f" The {name} is {prep} the {rname}, {_f(-tz)} cm below the tool point."
        if not closed:
            return (
                "label",
                "retreat",
                fix_rot(arm, {"arm": {**ZERO, "z": RETREAT_CM}, "gripper": {"width": 0}}),
                percept,
                f"It has been let go there, so I rise {RETREAT_CM:.0f} cm, clear of it.",
                info,
            )
        return (
            "label",
            "retreat",
            fix_rot(arm, {"arm": {**ZERO, "z": RETREAT_CM}, "gripper": {"width": 1}}),
            percept,
            f"I open the fingers and rise {RETREAT_CM:.0f} cm, clear of it.",
            info,
        )
    if is_held:
        p0 = pl.pos(sc, objs)
        p = {"x": p0["x"] + tg.place_off[0], "y": p0["y"] + tg.place_off[1], "z": p0["z"]}
        px, py, pz = p["x"] - t["x"], p["y"] - t["y"], t["z"] - p["z"]
        e_p = math.hypot(px, py)
        spot = (
            f"the {rname}"
            if tg.place_off == (0.0, 0.0)
            else f"the spot to let it go over the {rname}"
        )
        # (b) the destination from the instruction
        percept = (
            head
            + f" The instruction says to put it {prep} the {rname}. From the images, {spot} is {_f(px)} cm "
            f"in x and {_f(py)} cm in y from the {name}, and the {name}'s origin is {_f(pz)} cm above the "
            f"{rname}."
        )
        touching = pl.contact(sc, tg.target, objs, tg.t0)
        if e_p > NEAR_PLACE:
            hang = arm["z"] - t["z"]
            goal_z = max(arm["z"], min(pl.z_max, p["z"] + CLEAR_CM + hang))
            if goal_z - arm["z"] > CARRY_UP_CM:
                act = {"arm": {**ZERO, "z": r1(goal_z - arm["z"])}, "gripper": {"width": 0}}
                return (
                    "label",
                    "carry_up",
                    fix_rot(arm, act),
                    percept,
                    (
                        f"Before carrying it over, I lift it {goal_z - arm['z']:.1f} cm so that it clears the {rname} "
                        f"and everything on the way, with the width unchanged."
                    ),
                    info,
                )
            act = {
                "arm": {**ZERO, "x": r1(px), "y": r1(py), "z": r1(goal_z - arm["z"])},
                "gripper": {"width": 0},
            }
            return (
                "label",
                "carry",
                fix_rot(arm, act),
                percept,
                f"I carry it above the {rname}, high enough to clear it, with the width unchanged.",
                info,
            )
        release = (
            "label",
            "release",
            {"arm": dict(ZERO), "gripper": {"width": 1}},
            percept,
            f"It is just above the {rname}. I open the fingers with the arm still to let it go.",
            info,
        )
        rz = t["z"] - (p["z"] + tg.d_rel)

        def recentre_held():
            act = {
                "arm": {**ZERO, "x": r1(px), "y": r1(py), "z": 3.0 if touching else 0.0},
                "gripper": {"width": 0},
            }
            return (
                "label",
                "carry",
                fix_rot(arm, act),
                percept,
                (
                    f"It is {e_p:.1f} cm off {spot}, so I move it over {spot}"
                    f"{', rising 3 cm off the ' + rname if touching else ''}, with the width unchanged."
                ),
                info,
            )

        if touching and e_p <= RELEASE_TOUCH_E:
            return release
        if rz > LOWER_TOL:
            if (e_p > PLACE_TOL and rz > LOW_ZONE_CM) or e_p > RELEASE_TOUCH_E:
                return recentre_held()
            dz = (p["z"] + tg.d_cmd) - t["z"]
            act = {
                "arm": {**ZERO, "x": r1(px), "y": r1(py), "z": r1(min(dz, -rz))},
                "gripper": {"width": 0},
            }
            return (
                "label",
                "lower",
                fix_rot(arm, act),
                percept,
                (
                    f"It is above the {rname}. I lower it about {rz:.1f} cm, until it is just above or resting on the "
                    f"{rname}, so it can be let go there, with the width unchanged."
                ),
                info,
            )
        if e_p > RELEASE_TOUCH_E:
            return recentre_held()
        return release
    # pre-grasp: (d) twins, then the target, its destination and the grasp point
    twin = ""
    twins = [
        o
        for o in task.movable
        if o != tg.target and objects.kind(o) == objects.kind(tg.target) and o in objs
    ]
    if twins and tg.phrase:
        oth = "; ".join(
            task.twin_names.get(o, "") + f"{_f(objs[o]['x'] - arm['x'])} cm in x and "
            f"{_f(objs[o]['y'] - arm['y'])} cm in y"
            for o in twins
        )
        twin = (
            f" There are {NUMW.get(len(twins) + 1, len(twins) + 1)} {tg.kinds}: the instruction means the one "
            f"{tg.phrase}, {_f(tx)} cm in x and {_f(ty)} cm in y from the tool point; the other "
            f"{'is' if len(twins) == 1 else 'ones are'} {oth}."
        )
    which = "first" if i == 0 else "next"
    percept = (
        head
        + twin
        + f" The object to grasp {which} is the {name}; it goes {prep} the {rname}. From the images, "
        f"it is {_f(tx)} cm in x and {_f(ty)} cm in y from the tool point, and the point to grasp it is {_f(gx)} "
        f"cm in x, {_f(gy)} cm in y and {_f(gz)} cm in z from the tool point."
    )
    if closed:
        if h <= 3.0 and touch:
            return (
                "label",
                "grasp_lift",
                {"arm": {**ZERO, "z": LIFT_CM}, "gripper": {"width": 0}},
                percept,
                (
                    f"The fingers have just closed there, on the {name}, but it is not lifted yet. I lift "
                    f"{LIFT_CM:.0f} cm with the width unchanged and will check whether the {name} rises with them."
                ),
                info,
            )
        if h <= 3.0:
            return (
                "label",
                "regrasp_miss",
                fix_rot(arm, {"arm": {**ZERO, "z": REGRASP_RISE_CM}, "gripper": {"width": 1}}),
                percept,
                (
                    f"The close missed the {name}, so nothing is held. I open the fingers and rise "
                    f"{REGRASP_RISE_CM:.0f} cm to align again."
                ),
                info,
            )
        return (
            "label",
            "regrasp",
            fix_rot(arm, {"arm": {**ZERO, "z": REGRASP_RISE_CM}, "gripper": {"width": 1}}),
            percept,
            (
                f"The fingers are closed, but the {name} stayed down instead of rising with them, so nothing is held. "
                f"I open the fingers and rise {REGRASP_RISE_CM:.0f} cm to align again."
            ),
            info,
        )
    if h <= tg.close_h and e <= tg.close_e:
        return (
            "label",
            "grasp_close",
            {"arm": dict(ZERO), "gripper": {"width": -1}},
            percept,
            (
                f"The open fingers are at that point, around the {name} and low enough to hold it. I close them with "
                f"the arm still."
            ),
            info,
        )
    if e <= max(ALIGN_DESCEND, tg.close_e) and h > tg.close_h:
        return (
            "label",
            "descend",
            fix_rot(arm, move_to(arm, g, width=0)),
            percept,
            "The open gripper is above that point. I lower it to the point, with the width unchanged.",
            info,
        )
    if h < LOW_CM:
        return (
            "label",
            "recentre",
            fix_rot(arm, move_to(arm, {**g, "z": g["z"] + LOW_CM}, width=0)),
            percept,
            (
                f"The fingers are low but {e:.1f} cm off that point, so closing here would miss. I lift a little and "
                f"re-centre above the point."
            ),
            info,
        )
    return (
        "label",
        "hover",
        fix_rot(arm, move_to(arm, {**g, "z": g["z"] + HOVER_CM}, width=0)),
        percept,
        f"I move the open gripper to {HOVER_CM:.0f} cm above that point.",
        info,
    )


def task_oracle(sc, task, only=None):
    """The current pair's label: a held target first, else the first pair not finished (settled); ("done",) when the
    last one is placed and left. only=i: pair i alone (searches)."""
    if only is not None:
        return pair_oracle(sc, task, only)
    objs = sc.objects()
    n = len(task.pairs)
    hold = [i for i in range(n) if held(sc, task.pairs[i], objs)]
    for i in hold + [i for i in range(n) if i not in hold]:
        if i < n - 1 and i not in hold and settled(sc, task.pairs[i], objs):
            continue
        o = pair_oracle(sc, task, i)
        if o[0] == "done":
            continue
        return o
    return ("done",)


def oracle(sc, task, only=None):
    """task_oracle, except that with the arm stretched out (elbow at its limit) a move back toward the base first rises
    (the grasp module’s unstick)."""
    o = task_oracle(sc, task, only)
    if (
        o[0] == "label"
        and o[1] in ("hover", "carry", "recentre")
        and o[2]["arm"]["x"] < -UNSTICK_X
        and elbow_margin(sc) < ELBOW_MIN
    ):
        arm = sc.state()["arm"]
        return (
            "label",
            "unstick",
            fix_rot(arm, {"arm": {**ZERO, "z": UNSTICK_CM}, "gripper": {"width": 0}}),
            o[3],
            (
                f"The arm is stretched far out, where it cannot pull straight back, so I first rise {UNSTICK_CM:.0f} "
                f"cm with the width unchanged."
            ),
            o[5],
        )
    return o


def run_clean(sc, task, max_actions, only=None):
    n = steps = 0
    trace = []
    while n < max_actions:
        o = oracle(sc, task, only)
        if o[0] == "done":
            return True, "done", n, steps, trace
        if o[0] == "fail":
            return False, o[1], n, steps, trace
        trace.append(o[1])
        outcome, k = sc.act(o[2])
        n, steps = n + 1, steps + k
        if outcome == "done":  # the scene's own task fired: an eval episode ends here
            ok = task.all_placed(sc) if only is None else task.pairs[only].placed(sc)
            return ok, "scene task done", n, steps, trace
    return False, "too many actions", n, steps, trace


def verify(sc, task):
    snap = sc.save()
    try:
        return run_clean(sc, task, MAX_BRANCH * len(task.pairs))
    finally:
        sc.restore(snap)


def release_search(sc, task, i, s0):
    tg = task.pairs[i]
    sc.restore(s0)
    tg.d_rel, tg.place_off = 1e9, (0.0, 0.0)
    for _ in range(MAX_BRANCH):
        o = oracle(sc, task, only=i)
        if o[0] != "label":
            return None
        if o[1] in ("lower", "release"):
            break
        outcome, _ = sc.act(o[2])
        if outcome == "done" and not tg.placed(sc):
            return None
    else:
        return None
    above = sc.save()

    def attempt(off, d):
        sc.restore(above)
        objs = sc.objects()
        t, p = objs[tg.target], tg.place.pos(sc, objs)
        if math.hypot(p["x"] + off[0] - t["x"], p["y"] + off[1] - t["y"]) > 0.3:
            sc.act(
                {
                    "arm": {
                        **ZERO,
                        "x": r1(p["x"] + off[0] - t["x"]),
                        "y": r1(p["y"] + off[1] - t["y"]),
                    },
                    "gripper": {"width": 0},
                }
            )
            if not held(sc, tg, sc.objects()):
                return None
        objs = sc.objects()
        t, p = objs[tg.target], tg.place.pos(sc, objs)
        dz = (p["z"] + d) - t["z"]
        if dz > -0.5:
            return None
        out, _ = sc.act({"arm": {**ZERO, "z": r1(dz)}, "gripper": {"width": 0}})
        objs = sc.objects()
        if out not in ("reached", "stopped", "done") or not held(sc, tg, objs):
            return None
        achieved = objs[tg.target]["z"] - tg.place.pos(sc, objs)["z"]
        if sc.env.accept_terminal_placement and out == "done" and task.all_placed(sc):
            return achieved
        out, _ = sc.act({"arm": dict(ZERO), "gripper": {"width": 1}})
        if sc.env.accept_terminal_placement and out == "done" and task.all_placed(sc):
            return achieved
        sc.act({"arm": {**ZERO, "z": RETREAT_CM}, "gripper": {"width": 0}})
        st, objs = sc.state(), sc.objects()
        if (
            tg.placed(sc)
            and not held(sc, tg, objs)
            and st["arm"]["z"] - objs[tg.target]["z"] >= RETREAT_CM
        ):
            return achieved
        return None

    found = []
    for off in tg.release_xy:
        for d in RELEASE_D:
            hh = attempt(off, d)
            if hh is not None:
                found.append((round(hh, 1), math.hypot(*off), off, d))
                break
        if found and found[-1][0] <= RELEASE_GOOD_CM:
            break
    for hh, _, off, d in sorted(found)[:3]:
        k = sum(
            attempt((off[0] + ex, off[1] + ey), d) is not None
            for ex, ey in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
        )
        if k >= 3:
            tg.d_rel, tg.place_off, tg.d_cmd = hh, off, d
            sc.restore(s0)
            return tg.d_rel
    tg.d_rel, tg.place_off = None, (0.0, 0.0)
    sc.restore(s0)
    return None


def new_target(sc, target, place, name, phrase=None, kinds=None):
    objs = sc.objects()
    yaw0, tilt0, _ = yaw_tilt(sc, target)
    return Target(target, place, name, objs[target], yaw0, tilt0, phrase, kinds)


def search_pair(sc, task, i, s0, cache=None):
    """Grasp (cached per target and start snapshot) and release search for pair i from s0: None or the reason."""
    tg = task.pairs[i]
    key = tg.target
    if cache is not None and key in cache:
        tg.off, tg.close_e, tg.close_h, robust = cache[key]
    else:
        objs0 = sc.objects()
        off, _n_ok, robust = grasp.grasp_search(sc, tg, s0, objs0)
        if off is None:
            if cache is not None:
                cache[key] = (None, tg.close_e, tg.close_h, 0)
            return "no grasp point"
        tg.off = off
        if cache is not None:
            cache[key] = (tg.off, tg.close_e, tg.close_h, robust)
    if tg.off is None:
        return "no grasp point"
    if robust < ROBUST_MIN:
        return "fragile grasp"
    if tg.placed(sc):
        return "placed at start"
    if release_search(sc, task, i, s0) is None:
        return "no release"
    return None


# chains
def perturb4(rng, phase, act):
    """The executed action: the label, the label plus noise (the grasp module’s DART), or one of the transport module’s gripper-outcome errors."""
    u = rng.random()
    if phase == "grasp_lift" and u < P_PART_LIFT:
        return {
            "arm": {**ZERO, "z": r1(rng.uniform(1.0, 15.0))},
            "gripper": {"width": 0},
        }, "part_lift"
    if phase == "grasp_close" and u < P_CLOSE_OFF:
        r, a = rng.uniform(1.5, 3.5), rng.uniform(0, 2 * math.pi)
        return {
            "arm": {**ZERO, "x": r1(r * math.cos(a)), "y": r1(r * math.sin(a))},
            "gripper": {"width": -1},
        }, "close_off"
    if phase == "descend" and u < P_EARLY_CLOSE:
        return {"arm": dict(ZERO), "gripper": {"width": -1}}, "early_close"
    if phase in ("carry_up", "carry") and u < P_PUTBACK:
        return {
            "arm": {**ZERO, "z": r1(-rng.uniform(3.0, 12.0))},
            "gripper": {"width": 0},
        }, "put_back"
    return grasp.perturb(rng, phase, act, None)


def chain(sc, task, rng, w, s0, extra, chain_id):
    sc.restore(s0)
    start = "init"
    if rng.random() >= P_START_INIT:
        objs = sc.objects()
        movable = {o: objs[o] for o in task.movable if o in objs}
        sc.act(objects.sample_move(rng, sc.state()["arm"], movable, task.pairs[0].target))
        start = "random"
    prev_ok, prev_clean = None, False
    for step in range(MAX_CHAIN * len(task.pairs)):
        o = oracle(sc, task)
        if o[0] != "label":
            return o[0] if o[0] == "done" else f"fail: {o[1]}", step, start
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
        tg = task.pairs[info["pair_i"]]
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
                "target": tg.target,
                "place": tg.place.key,
                "place_name": tg.place.name,
                "target_start": tg.t0,
                "grasp_offset": list(tg.off),
                "release_d": tg.d_rel,
                "release_off": list(tg.place_off),
                "release_cmd": tg.d_cmd,
                **info,
            }
        )
        w.add(sc, rec)
        executed, kind = perturb4(rng, phase, act)
        rec["executed"] = executed if kind else None
        rec["noise"] = kind
        outcome, _ = sc.act(executed)
        prev_ok, prev_clean = (ok, why, n_left, trace), kind is None
        if outcome == "done":
            return "scene_done", step + 1, start
    return "cap", MAX_CHAIN * len(task.pairs), start


class Writer(grasp.Writer):
    pass


def instruction_of(env):
    return re.sub(
        r"\b(left|right)\b",
        lambda m: env.MIRRORED_SIDE_BY_SIDE[m.group(1)],
        str(env._benchmark().get_task(env.task_id).language),
    )


def body_place(sc, target, body, name=None, prep=None, preds=None):
    """A movable / fixture receptacle given by its body (the grasp module’s predicates unless given)."""
    prep = prep or objects.receptacle(body) or "on"
    return Place(
        body,
        body,
        None,
        name or objects.say(body),
        prep,
        preds or grasp.predicates(sc, target, body),
    )


def groups(records, stats):
    close = {}
    for s in stats:
        if "close" in s:
            close[(s["suite"], s["task_id"], s["trial_id"], s["layout_i"], s["target"])] = s[
                "close"
            ]
    groups = collections.defaultdict(dict)
    for r in records:
        k = (r["suite"], r["task_id"], r["trial_id"])
        g = (r["layout_i"], r["target"])
        if g in groups[k]:
            continue
        groups[k][g] = {
            "layout_i": r["layout_i"],
            "target": r["target"],
            "place": r["place"],
            "instruction": r["instruction"],
            "layout": r["layout"],
            "mode": r["mode"],
            "grasp_offset": r["grasp_offset"],
            "release_d": r["release_d"],
            "release_off": r["release_off"],
            "release_cmd": r["release_cmd"],
            "close": close.get((*k, r["layout_i"], r["target"])),
            "target_start": r["target_start"],
            "kind_held_out": r.get("kind_held_out"),
        }
    return {
        k: sorted(v.values(), key=lambda x: (x["layout_i"], x["target"])) for k, v in groups.items()
    }


def job_A(out_dir, suite, task_id, trial_id, n_chains, candidates):
    rng = random.Random(f"sft4A/{suite}/{task_id}/{trial_id}")
    env = PlacementEnv(suite, task_id, trial_id)
    w = Writer(out_dir, env, f"A_{suite}_{task_id}_{trial_id}")
    stats = []
    movable_names = objects._movable_names(env)
    for gr in candidates.get((suite, task_id, trial_id), []):
        sc = None
        ts = time.time()
        st = {
            "family": "A",
            "suite": suite,
            "task_id": task_id,
            "trial_id": trial_id,
            "layout_i": gr["layout_i"],
            "target": gr["target"],
            "place": gr["place"],
        }
        try:
            env.layout = gr["layout"]
            sc = scene.Scene(env)
            sc.env.scene.env.horizon = 10**9
            s0 = sc.save()
            objs0 = sc.objects()
            drift = math.dist(
                [objs0[gr["target"]][a] for a in "xyz"], [gr["target_start"][a] for a in "xyz"]
            )
            st["start_drift"] = round(drift, 2)
            if drift > 1.0:
                stats.append({**st, "skip": "layout drift", "s": round(time.time() - ts)})
                continue
            movable = [o for o in objs0 if o in (env.layout or {}) or o in movable_names]
            desc = gr["instruction"][len("pick up the ") :].split(" and place it ")[0]
            base = objects.say(gr["target"])
            phrase = desc[len(base) + 1 :] if desc != base and desc.startswith(base + " ") else None
            place = body_place(sc, gr["target"], gr["place"])
            tg = new_target(
                sc, gr["target"], place, base, phrase, base + ("es" if base[-1] in "sx" else "s")
            )
            tg.off = tuple(gr["grasp_offset"])
            tg.d_rel, tg.place_off, tg.d_cmd = (
                gr["release_d"],
                tuple(gr["release_off"]),
                gr["release_cmd"],
            )
            if gr["close"]:
                tg.close_e, tg.close_h = gr["close"]
            task = Task([tg], gr["instruction"], movable)
            extra = {
                "family": "A",
                "suite": suite,
                "task_id": task_id,
                "trial_id": trial_id,
                "layout_i": gr["layout_i"],
                "mode": gr["mode"],
                "layout": env.layout,
                "held_out": False,
                "instruction": gr["instruction"],
                "preds": tg.preds,
                "n_pairs": 1,
                "kind_held_out": gr["kind_held_out"],
            }
            ends = [
                chain(sc, task, rng, w, s0, extra, f"A{gr['layout_i']}_{gr['target']}_{c}")
                for c in range(n_chains)
            ]
            stats.append({**st, "ends": ends, "s": round(time.time() - ts)})
        finally:
            if sc is not None:
                sc.close()
    return w.records, stats


# family B: goal scenes, destinations from the instruction
GOAL_TASKS = [0, 1, 2, 3, 5, 6, 7, 9]  # goal/4 and goal/8 (held out) never opened
GOAL_NAMES = {
    "akita_black_bowl_1": "bowl",
    "cream_cheese_1": "cream cheese",
    "wine_bottle_1": "wine bottle",
}
GOAL_DEST = {  # key: (body, site, name, prep, LIBERO predicate (verb, region), phrase, carry cap)
    "stove": (
        "flat_stove_1",
        "flat_stove_1_cook_region",
        "stove",
        "on",
        ("on", "flat_stove_1_cook_region"),
        "on the stove",
        ARM_Z_MAX,
    ),
    "cabinet": (
        "wooden_cabinet_1",
        "wooden_cabinet_1_top_side",
        "top of the cabinet",
        "on",
        ("on", "wooden_cabinet_1_top_side"),
        "on top of the cabinet",
        ARM_Z_MAX_HIGH,
    ),
    "rack": (
        "wine_rack_1",
        "wine_rack_1_top_region",
        "rack",
        "on",
        ("on", "wine_rack_1_top_region"),
        "on the rack",
        ARM_Z_MAX_HIGH,
    ),
    "bowl": (
        "akita_black_bowl_1",
        None,
        "bowl",
        "in",
        ("on", "akita_black_bowl_1"),
        "in the bowl",
        ARM_Z_MAX,
    ),
    "plate": ("plate_1", None, "plate", "on", ("on", "plate_1"), "on the plate", ARM_Z_MAX),
}
GOAL_REAL = [
    ("akita_black_bowl_1", "stove"),
    ("wine_bottle_1", "cabinet"),
    ("cream_cheese_1", "bowl"),
    ("wine_bottle_1", "rack"),
]  # goal/1, 2, 6, 9
GOAL_CROSS = [
    ("cream_cheese_1", "stove"),
    ("cream_cheese_1", "cabinet"),
    ("cream_cheese_1", "plate"),
    ("wine_bottle_1", "stove"),
    ("wine_bottle_1", "plate"),
]
GOAL_EXCLUDED = {
    ("akita_black_bowl_1", "cabinet"),
    ("akita_black_bowl_1", "plate"),
}  # goal/4, goal/8


def goal_place(dest, target):
    body, site, name, prep, (verb, region), phrase, zmax = GOAL_DEST[
        dest
    ]  # goal/6's bddl: (On cream_cheese_1 bowl)
    return Place(site or body, body, site, name, prep, [[verb, target, region]], zmax), phrase


def job_B(out_dir, suite, task_id, trial_id, n_chains):
    rng = random.Random(f"sft4B/{suite}/{task_id}/{trial_id}")
    env = PlacementEnv(suite, task_id, trial_id)
    w = Writer(out_dir, env, f"B_{suite}_{task_id}_{trial_id}")
    stats = []
    movable_names = objects._movable_names(env)
    li = 0
    mode = "orig"
    if trial_id % 2 == 0:
        mode = "perm" if trial_id % 4 == 0 else "random"
        if env.sample_layout(rng, mode) is None:
            mode = "orig"
    pairs = [GOAL_REAL[(trial_id // 2 + GOAL_TASKS.index(task_id)) % len(GOAL_REAL)]]
    if rng.random() < 0.5:
        pairs.append(rng.choice(GOAL_CROSS))
    sc = None
    try:
        sc = scene.Scene(env)
        sc.env.scene.env.horizon = 10**9
        s0 = sc.save()
        objs0 = sc.objects()
        movable = [o for o in objs0 if o in (env.layout or {}) or o in movable_names]
        cache = {}
        for target, dest in pairs:
            assert (target, dest) not in GOAL_EXCLUDED
            ts = time.time()
            st = {
                "family": "B",
                "suite": suite,
                "task_id": task_id,
                "trial_id": trial_id,
                "layout_i": li,
                "mode": mode,
                "target": target,
                "place": dest,
            }
            sc.restore(s0)
            place, phrase = goal_place(dest, target)
            tg = new_target(sc, target, place, GOAL_NAMES[target])
            instr = f"put the {GOAL_NAMES[target]} {phrase}"
            task = Task([tg], instr, movable)
            why = search_pair(sc, task, 0, s0, cache)
            if why:
                stats.append({**st, "skip": why, "s": round(time.time() - ts)})
                continue
            extra = {
                "family": "B",
                "suite": suite,
                "task_id": task_id,
                "trial_id": trial_id,
                "layout_i": li,
                "mode": mode,
                "layout": env.layout,
                "held_out": False,
                "instruction": instr,
                "preds": tg.preds,
                "n_pairs": 1,
                "real_task": (target, dest) in GOAL_REAL,
                "kind_held_out": False,
            }
            ends = [
                chain(sc, task, rng, w, s0, extra, f"B{li}_{target}_{dest}_{c}")
                for c in range(n_chains)
            ]
            stats.append(
                {
                    **st,
                    "release_d": tg.d_rel,
                    "release_off": tg.place_off,
                    "close": [tg.close_e, tg.close_h],
                    "grasp_off": tg.off,
                    "ends": ends,
                    "s": round(time.time() - ts),
                }
            )
    finally:
        if sc is not None:
            sc.close()
    return w.records, stats


C_TASKS = {  # task -> [(target, place body, place site, place name, prep, predicate region, object name)]
    0: [
        (
            "alphabet_soup_1",
            "basket_1",
            None,
            "basket",
            "in",
            "basket_1_contain_region",
            "alphabet soup",
        ),
        (
            "tomato_sauce_1",
            "basket_1",
            None,
            "basket",
            "in",
            "basket_1_contain_region",
            "tomato sauce",
        ),
    ],
    1: [
        (
            "cream_cheese_1",
            "basket_1",
            None,
            "basket",
            "in",
            "basket_1_contain_region",
            "cream cheese box",
        ),
        ("butter_1", "basket_1", None, "basket", "in", "basket_1_contain_region", "butter"),
    ],
    4: [
        ("porcelain_mug_1", "plate_1", None, "right plate", "on", "plate_1", "white mug"),
        (
            "white_yellow_mug_1",
            "plate_2",
            None,
            "left plate",
            "on",
            "plate_2",
            "yellow and white mug",
        ),
    ],
    6: [
        ("porcelain_mug_1", "plate_1", None, "plate", "on", "plate_1", "white mug"),
        (
            "chocolate_pudding_1",
            None,
            "living_room_table_plate_right_region",
            "spot to the left of the plate",
            "on",
            "living_room_table_plate_right_region",
            "chocolate pudding",
        ),
    ],
    7: [
        (
            "alphabet_soup_1",
            "basket_1",
            None,
            "basket",
            "in",
            "basket_1_contain_region",
            "alphabet soup",
        ),
        (
            "cream_cheese_1",
            "basket_1",
            None,
            "basket",
            "in",
            "basket_1_contain_region",
            "cream cheese box",
        ),
    ],
    8: [
        (
            "moka_pot_1",
            "flat_stove_1",
            "flat_stove_1_cook_region",
            "stove",
            "on",
            "flat_stove_1_cook_region",
            "moka pot",
        ),
        (
            "moka_pot_2",
            "flat_stove_1",
            "flat_stove_1_cook_region",
            "stove",
            "on",
            "flat_stove_1_cook_region",
            "moka pot",
        ),
    ],
}


D_TASKS = [0, 1, 2, 3, 4, 5, 6, 7]  # spatial/8, /9 held out
D_PHRASE = {"from table center": "at the table center"}
