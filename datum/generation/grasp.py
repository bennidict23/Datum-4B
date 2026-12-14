"""Search for reachable grasp points and verify a clean trajectory from each observation."""

import json
import math
import random
import time

from . import objects, scene
from .environment import PlacementEnv

ZERO, move_to, dist_xy = scene.ZERO, scene.move_to, scene.dist_xy
HOVER_CM = 12.0  # hover: the tool point this far above the grasp point
LIFT_CM = 10.0  # lift after closing (and check)
REGRASP_RISE_CM = 5.0
ARM_Z_MAX = 36.0  # the tool point's carry height is capped here (reachable over the whole table)
CLEAR_CM = 22.0  # carry: the target's origin this far above the receptacle's origin (at least)
RETREAT_CM = 10.0
GRID = (-6, -4, -2, 0, 2, 4, 6)
GRASP_DZ = (1.0, 4.0)
GRASP_DZ_MORE = (8.0, 12.0, 16.0)
ROBUST_TOP, ROBUST_CM, ROBUST_MIN = (
    3,
    0.7,
    2,
)  # robustness re-tries of the best grid points; keep only >= ROBUST_MIN of 4  # tried only if the first heights find nothing (mugs: rim / handle)
RELEASE_D = (2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0)
CLOSE_E_MAX, CLOSE_H_MAX = (
    3.0,
    2.5,
)  # (far out, the arm drifts ~2-4 cm outward while descending; the search closed there)
RELEASE_TOUCH_E = 3.0  # held and touching the receptacle within this of the release point: let go
RELEASED_XY, MOVED_XY = (
    3.0,
    5.0,
)  # target let go: within this of the release point, and this far from its start
RISE_SURE = (
    3.0  # closed fingers and the target this far above its start: held even without both pads on it
)
RELEASE_GOOD_CM = 6.0
RELEASE_XY = ((0.0, 0.0), (0.0, 4.0), (0.0, -4.0), (4.0, 0.0), (-4.0, 0.0), (0.0, 7.0), (0.0, -7.0))
ALIGN_CLOSE = 1.5  # (per target raised to where the search's own descent stopped + 0.5, at most CLOSE_E_MAX) at the grasp height: close within this x/y of the grasp point, else lift a bit and re-centre
ALIGN_DESCEND = 2.0  # above it: descend (with the x/y correction) within this, else hover over it
AT_HEIGHT = 2.0  # "at the grasp height": tool point within this above the grasp point
LOW_CM = 5.0  # misaligned below this above the grasp point: re-centre at this height (lift a bit), not hover
LOW_ZONE_CM = 4.0  # held target within this above its release height: "low" (see PLACE_TOL)
PLACE_TOL = 1.0  # held target's origin within this x/y of the receptacle's origin: lower / release, else carry
CARRY_UP_CM = 2.0  # a held target this far below the carry height first rises straight up
NEAR_PLACE = 6.0  # off by PLACE_TOL..this: re-centre at the current height (3 cm up if touching), not a full carry
LOWER_TOL = 2.5

RISE_HELD = 1.0  # with both pads on it and the fingers commanded closed

P_NOISE = 0.5
NOISE_XY = (0.5, 4.0)
P_BAD_CLOSE = (
    0.3  # a misaligned low state: execute a close instead of the re-centre (failed-grasp states)
)
P_START_INIT = 0.5  # a chain starts from the scene's initial arm pose (the eval's first state) instead of a random one
ELBOW_MIN, UNSTICK_CM, UNSTICK_X = 0.05, 8.0, 3.0
MAX_CHAIN = 20
MAX_BRANCH = 20
ROT_TOL = (
    0.1  # rad: a move label also turns the tool back to pointing straight down at yaw 0 beyond this
)
KIND_HELD_OUT = objects.HELD_OUT_KINDS


def r1(v):
    return round(float(v), 1) + 0.0


def yaw_tilt(sc, name):
    """The object's yaw (rad, base frame) and tilt (rad from upright) now."""
    import numpy as np

    p = sc.env.scene.env
    data = p.sim.data
    _, base_rot = scene.MotionController._base(sc.env.scene)
    rot = base_rot.T @ data.body_xmat[p.obj_body_id[name]].reshape(3, 3)
    return (
        math.atan2(rot[1, 0], rot[0, 0]),
        math.acos(max(-1.0, min(1.0, float(rot[2, 2])))),
        np.array(rot),
    )


class Target:
    """One (layout, target, receptacle): names, the grasp offset found at the layout's start, the release height."""

    def __init__(self, target, place, desc, preds, t0, yaw0, tilt0):
        self.target, self.place, self.desc, self.preds = target, place, desc, preds
        self.t0, self.yaw0, self.tilt0 = t0, yaw0, tilt0
        self.off = None  # (dx, dy, dz) from the origin at the start
        self.d_rel = None
        self.place_off = (0.0, 0.0)
        self.d_cmd = None
        self.close_e, self.close_h = ALIGN_CLOSE, AT_HEIGHT
        self.name, self.rname = objects.say(target), (objects.say(place) if place else None)
        self.prep = objects.receptacle(place) if place else None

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


def closed_cmd(sc):
    """The Panda gripper's command (robosuite keeps it: +1 open .. -1 closed) is on the closed side."""
    return float(sc.env.scene.robots[0].gripper.current_action[0]) < 0.0


def grasping(sc, name):
    """Both finger pads touch the object (robosuite's _check_grasp)."""
    p = sc.env.scene.env
    return bool(
        p._check_grasp(gripper=sc.env.scene.robots[0].gripper, object_geoms=p.get_object(name))
    )


def held(sc, tg, objs):
    """Held: the fingers commanded closed, both pads on the target, and the target risen (or resting on the
    receptacle while still gripped)."""
    if not closed_cmd(sc):
        return False
    rise = objs[tg.target]["z"] - tg.t0["z"]
    if not grasping(
        sc, tg.target
    ):  # hooked by one finger (a bowl's rim): held if it rose well up with the hand
        arm = sc.state()["arm"]
        return (
            rise >= RISE_SURE
            and math.dist(
                (arm["x"], arm["y"], arm["z"]),
                (objs[tg.target]["x"], objs[tg.target]["y"], objs[tg.target]["z"]),
            )
            < 15.0
        )
    return rise >= RISE_HELD or (tg.place is not None and sc.contact(tg.target, tg.place))


def fix_rot(arm, act):
    """A move label also turns the tool back toward pointing straight down at yaw 0 if it drifted > ROT_TOL."""
    err = {
        "roll": math.remainder(arm["roll"] - math.pi, 2 * math.pi),
        "pitch": arm["pitch"],
        "yaw": arm["yaw"],
    }
    for k, v in err.items():
        if abs(v) > ROT_TOL:
            act["arm"][k] = round(-v, 2) + 0.0
    return act


def knocked(objs0, objs, skip=(), cm=2.0):
    return (
        max(
            (
                math.dist([objs[o][a] for a in "xyz"], [objs0[o][a] for a in "xyz"])
                for o in objs0
                if o not in skip
            ),
            default=0.0,
        )
        > cm
    )


# the oracle: one label from the current state (privileged), with its percept and reasoning
def _oracle(sc, tg):
    """("label", phase, action, percept, decision) | ("done",) | ("fail", why)."""
    st, objs = sc.state(), sc.objects()
    arm = st["arm"]
    t = objs[tg.target]
    name, rname = tg.name, tg.rname
    tx, ty, tz = t["x"] - arm["x"], t["y"] - arm["y"], t["z"] - arm["z"]
    closed = closed_cmd(sc)
    is_held = held(sc, tg, objs)
    placed = tg.place is not None and not is_held and tg.placed(sc)
    _, tilt, _ = yaw_tilt(sc, tg.target)
    # tipped / fallen counts when it is not in the hand (a held object may tilt against a basket's rim or handle while
    # lowered: the goal predicate after the release decides)
    if (
        not placed
        and not is_held
        and (tilt - tg.tilt0 > math.radians(35) or t["z"] < tg.t0["z"] - 5.0)
    ):
        return ("fail", "target tipped or fell")
    if tg.place is not None and not is_held and not closed and not placed:
        p0 = objs[tg.place]
        rel = math.hypot(p0["x"] + tg.place_off[0] - t["x"], p0["y"] + tg.place_off[1] - t["y"])
        if rel <= RELEASED_XY and math.hypot(t["x"] - tg.t0["x"], t["y"] - tg.t0["y"]) >= MOVED_XY:
            if (
                arm["z"] - t["z"] >= 2 * RETREAT_CM
            ):  # risen twice and still not on / in it (a drop settles meanwhile)
                return ("fail", "not placed after release")
            percept = (
                f"The {name} has just been let go over the {rname}, {-tz:.1f} cm below the tool point, and the "
                f"fingers are open."
            )
            return (
                "label",
                "retreat",
                fix_rot(arm, {"arm": {**ZERO, "z": RETREAT_CM}, "gripper": {"width": 0}}),
                percept,
                f"It is no longer held, so I rise {RETREAT_CM:.0f} cm, clear of it, and let it settle.",
            )
    if placed:
        if not closed and arm["z"] - t["z"] >= RETREAT_CM:
            return ("done",)
        percept = (
            f"The {name} is {tg.prep} the {rname}, {-tz:.1f} cm below the tool point, and the fingers are "
            f"{'closed' if closed else 'open'}."
        )
        if not closed:
            return (
                "label",
                "retreat",
                fix_rot(arm, {"arm": {**ZERO, "z": RETREAT_CM}, "gripper": {"width": 0}}),
                percept,
                f"It has been let go there, so I rise {RETREAT_CM:.0f} cm, clear of it.",
            )
        return (
            "label",
            "retreat",
            fix_rot(arm, {"arm": {**ZERO, "z": RETREAT_CM}, "gripper": {"width": 1}}),
            percept,
            f"I open the fingers and rise {RETREAT_CM:.0f} cm, clear of it.",
        )
    if is_held:
        if tg.place is None:
            return ("done",)
        p0 = objs[tg.place]
        p = {
            "x": p0["x"] + tg.place_off[0],
            "y": p0["y"] + tg.place_off[1],
            "z": p0["z"],
        }  # the release point
        px, py, pz = p["x"] - t["x"], p["y"] - t["y"], t["z"] - p["z"]
        e = math.hypot(px, py)
        spot = (
            f"the {rname}"
            if tg.place_off == (0.0, 0.0)
            else f"the spot to let it go over the {rname}"
        )
        percept = (
            f"The {name} rose with the fingers, so it is held. From the images, {spot} is {px:.1f} cm in x and "
            f"{py:.1f} cm in y from the {name}, and the {name}'s origin is {pz:.1f} cm above the {rname}'s."
        )
        touching = sc.contact(tg.target, tg.place)
        if e > NEAR_PLACE:
            hang = arm["z"] - t["z"]
            goal_z = max(
                arm["z"], min(ARM_Z_MAX, p["z"] + CLEAR_CM + hang)
            )  # (a tall object held low: capped)
            if (
                goal_z - arm["z"] > CARRY_UP_CM
            ):  # first straight up: a diagonal carry drags a tall object into walls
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
            )
        release = (
            "label",
            "release",
            {"arm": dict(ZERO), "gripper": {"width": 1}},
            percept,
            f"It is just above the {rname}. I open the fingers with the arm still to let it go.",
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
                    f"It is {e:.1f} cm off {spot}, so I move it over {spot}"
                    f"{', rising 3 cm off the ' + rname if touching else ''}, with the width unchanged."
                ),
            )

        if (
            touching and e <= RELEASE_TOUCH_E
        ):  # resting on it (as the search's lowering stopped there): let go
            return release
        if rz > LOWER_TOL:
            # aligned within PLACE_TOL while still high (the search lowered straight down from the aligned point);
            # once low, a lowering that swung the object a little is let go within RELEASE_TOUCH_E
            if (e > PLACE_TOL and rz > LOW_ZONE_CM) or e > RELEASE_TOUCH_E:
                return recentre_held()
            dz = (p["z"] + tg.d_cmd) - t[
                "z"
            ]  # the search's commanded height: it stops on contact where it let go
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
            )
        if e > RELEASE_TOUCH_E:
            return recentre_held()
        return release
    g = tg.grasp_point(sc, objs)
    gx, gy, gz = g["x"] - arm["x"], g["y"] - arm["y"], g["z"] - arm["z"]
    e, h = math.hypot(gx, gy), -gz
    percept = (
        f"The object to grasp first is the {name}. From the images, it is {tx:.1f} cm in x and {ty:.1f} cm in y "
        f"from the tool point, and the point to grasp it is {gx:.1f} cm in x, {gy:.1f} cm in y and {gz:.1f} cm "
        f"in z from the tool point."
    )
    if closed:
        if h <= 3.0:
            return (
                "label",
                "grasp_lift",
                {"arm": {**ZERO, "z": LIFT_CM}, "gripper": {"width": 0}},
                percept,
                (
                    f"The fingers have just closed there. I lift {LIFT_CM:.0f} cm with the width unchanged and will "
                    f"check in the images whether the {name} rises with them."
                ),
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
        )
    if e <= max(ALIGN_DESCEND, tg.close_e) and h > tg.close_h:
        return (
            "label",
            "descend",
            fix_rot(arm, move_to(arm, g, width=0)),
            percept,
            "The open gripper is above that point. I lower it to the point, with the width unchanged.",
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
        )
    return (
        "label",
        "hover",
        fix_rot(arm, move_to(arm, {**g, "z": g["z"] + HOVER_CM}, width=0)),
        percept,
        f"I move the open gripper to {HOVER_CM:.0f} cm above that point.",
    )


def elbow_margin(sc):
    """The Panda elbow's (joint 4) distance from its joint limit (rad): ~0 with the arm stretched far out."""
    robot = sc.env.scene.robots[0]
    q = sc.env.scene.sim.data.qpos[robot._ref_joint_pos_indexes][3]
    lo, hi = sc.env.scene.sim.model.jnt_range[robot._ref_joint_indexes][3]
    return float(min(q - lo, hi - q))


def oracle(sc, tg):
    """The label for the current state (_oracle), except that with the arm stretched out (elbow at its limit) a move
    back toward the base first rises: from there the arm cannot pull back level."""
    o = _oracle(sc, tg)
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
        )
    return o


def run_clean(sc, tg, max_actions):
    """Runs the oracle without noise from the current state: (ok, why, actions, native steps). Leaves the scene at
    the chain's end (the caller restores)."""
    n = steps = 0
    trace = []
    while n < max_actions:
        o = oracle(sc, tg)
        if o[0] == "done":
            return True, "done", n, steps, trace
        if o[0] == "fail":
            return False, o[1], n, steps, trace
        trace.append(o[1])
        outcome, k = sc.act(o[2])
        n, steps = n + 1, steps + k
        if outcome == "done":  # the scene's own task fired: an eval episode ends here
            return (tg.place is None or tg.placed(sc)), "scene task done", n, steps, trace
    return False, "too many actions", n, steps, trace


def verify(sc, tg):
    snap = sc.save()
    try:
        return run_clean(sc, tg, MAX_BRANCH)
    finally:
        sc.restore(snap)


# per-(layout, target) searches
def grasp_search(sc, tg, s0, objs0, heights=GRASP_DZ_MORE):
    ok = _grid(sc, tg, s0, objs0, GRASP_DZ)
    if not ok:
        ok = _grid(sc, tg, s0, objs0, heights)
    sc.restore(s0)
    if not ok:
        return None, 0, 0
    s = set(ok)

    def nb(p):
        return sum((p[0] + a, p[1] + b, p[2]) in s for a in (-2, 0, 2) for b in (-2, 0, 2))

    # the middle of the graspable region (most success neighbours, then nearest the origin), checked for robustness:
    # the top candidates are re-tried from approaches ROBUST_CM off in x and y; the most robust one is kept
    ranked = sorted(ok, key=lambda p: (-nb(p), math.hypot(p[0], p[1]), p[2]))[:ROBUST_TOP]
    best, best_key = None, None
    for p in ranked:
        k = sum(
            _try(sc, tg, s0, objs0, p[0] + ex, p[1] + ey, p[2])
            for ex, ey in ((ROBUST_CM, 0), (-ROBUST_CM, 0), (0, ROBUST_CM), (0, -ROBUST_CM))
        )
        key = (k, nb(p))
        if best_key is None or key > best_key:
            best, best_key = p, key
    # a symmetric pair (a bowl's or ramekin's rim at -y / +y, a box's two ends at -x / +x): both grasp, but a label that
    # picks either side at random is bimodal; take the canonical side (-y, then -x) whenever it is also robust
    if (best[0], best[1]) != (0, 0):
        m = (-best[0], -best[1], best[2])
        if m in s and (m[1], m[0]) < (best[1], best[0]):
            k = sum(
                _try(sc, tg, s0, objs0, m[0] + ex, m[1] + ey, m[2])
                for ex, ey in ((ROBUST_CM, 0), (-ROBUST_CM, 0), (0, ROBUST_CM), (0, -ROBUST_CM))
            )
            if k >= ROBUST_MIN:
                best, best_key = m, (k, nb(m))
    # where the oracle's descent to that point stops (contact with a tall object's top or a neighbour): the oracle
    # closes from there, as the search did (_try accepts a stop up to 2 cm above the point)
    stop = _try(sc, tg, s0, objs0, *best, measure=True)
    if isinstance(
        stop, tuple
    ):  # (False when the hover itself missed; the full run lost 3 layouts to this, fixed after)
        tg.close_e = round(min(CLOSE_E_MAX, max(ALIGN_CLOSE, stop[0] + 0.5)), 2)
        tg.close_h = round(min(CLOSE_H_MAX, max(AT_HEIGHT, stop[1] + 0.5)), 2)
    sc.restore(s0)
    return best, len(ok), best_key[0]


def _try(sc, tg, s0, objs0, dx, dy, dz, measure=False):
    """find_grasp_points.try_point with the oracle's approach: from s0, open gripper HOVER_CM above (dx, dy, dz) off
    the origin, straight down, close, lift LIFT_CM: held (risen >= 4 cm, both pads on it) and nothing knocked."""
    sc.restore(s0)
    gp = {"x": tg.t0["x"] + dx, "y": tg.t0["y"] + dy, "z": tg.t0["z"] + dz}
    sc.act(move_to(sc.state()["arm"], {**gp, "z": gp["z"] + HOVER_CM}, width=0))
    arm = sc.state()["arm"]
    if dist_xy(arm, gp) > 1.0 or abs(arm["z"] - gp["z"] - HOVER_CM) > 1.5:
        return False
    sc.act(move_to(arm, gp, width=0))
    arm, objs = sc.state()["arm"], sc.objects()
    if measure:  # (e, h) of the stop from the grasp point as the oracle sees it (the point moves with the object)
        tg.off = (dx, dy, dz)
        g = tg.grasp_point(sc, objs)
        return math.hypot(g["x"] - arm["x"], g["y"] - arm["y"]), arm["z"] - g["z"]
    if arm["z"] - gp["z"] > 2.0 or knocked(objs0, objs) or sc.done_flag:
        return False
    sc.act({"arm": dict(ZERO), "gripper": {"width": -1}})
    sc.act({"arm": {**ZERO, "z": LIFT_CM}, "gripper": {"width": 0}})
    t = sc.objects()[tg.target]
    return t["z"] - tg.t0["z"] >= 4.0 and closed_cmd(sc) and grasping(sc, tg.target)


def _grid(sc, tg, s0, objs0, heights):
    return [
        (dx, dy, dz)
        for dz in heights
        for dx in GRID
        for dy in GRID
        if _try(sc, tg, s0, objs0, dx, dy, dz)
    ]


def release_search(sc, tg, s0):
    """The release point (an x/y offset from the receptacle's origin, centre first: a basket's handle spans its centre)
    and height: from s0 the clean chain up to the first state aligned above the receptacle's centre at carry height,
    then for each offset (moved there at that height) the lowest commanded height from which lowering (reached or
    stopped on contact, still held), opening and rising leaves the goal predicate true. d_rel = the target origin's
    height above the receptacle's origin where it was actually let go. Returns d_rel or None."""
    sc.restore(s0)
    tg.d_rel, tg.place_off = 1e9, (0.0, 0.0)  # lower never fires while searching
    for _ in range(MAX_BRANCH):
        o = oracle(sc, tg)
        if o[0] != "label":
            return None
        if o[1] in ("lower", "release"):
            break
        outcome, _ = sc.act(o[2])
        if outcome == "done":
            return None
    else:
        return None
    above = sc.save()

    def attempt(off, d):
        """From 'above': over the receptacle origin + off at carry height, lower to d (commanded), open, rise.
        Returns the achieved release height if the goal predicate holds afterwards, else None."""
        sc.restore(above)
        objs = sc.objects()
        t, p = objs[tg.target], objs[tg.place]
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
        t, p = objs[tg.target], objs[tg.place]
        dz = (p["z"] + d) - t["z"]
        if dz > -0.5:
            return None
        out, _ = sc.act({"arm": {**ZERO, "z": r1(dz)}, "gripper": {"width": 0}})
        objs = sc.objects()
        if out not in ("reached", "stopped") or not held(sc, tg, objs):
            return None
        achieved = objs[tg.target]["z"] - objs[tg.place]["z"]
        sc.act({"arm": dict(ZERO), "gripper": {"width": 1}})
        sc.act({"arm": {**ZERO, "z": RETREAT_CM}, "gripper": {"width": 0}})
        st, objs = sc.state(), sc.objects()
        if (
            tg.placed(sc)
            and not held(sc, tg, objs)
            and st["arm"]["z"] - objs[tg.target]["z"] >= RETREAT_CM
        ):
            return achieved
        return None

    found = []  # (achieved height, |offset|, offset, commanded d): per offset the lowest commanded height that works
    for off in RELEASE_XY:
        for d in RELEASE_D:
            h = attempt(off, d)
            if h is not None:
                found.append((round(h, 1), math.hypot(*off), off, d))
                break
        if (
            found and found[-1][0] <= RELEASE_GOOD_CM
        ):  # a low release found: no need to look further out
            break
    # the lowest release (a drop from the basket's handle height is fragile), then robust to 1 cm of misalignment
    for h, _, off, d in sorted(found)[:3]:
        k = sum(
            attempt((off[0] + ex, off[1] + ey), d) is not None
            for ex, ey in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
        )
        if k >= 3:
            tg.d_rel, tg.place_off, tg.d_cmd = h, off, d
            sc.restore(s0)
            return tg.d_rel
    tg.d_rel, tg.place_off = None, (0.0, 0.0)
    sc.restore(s0)
    return None


def predicates(sc, target, place):
    """LIBERO goal predicates that count as the target placed (on / in) the receptacle."""
    states = sc.env.scene.env.object_states_dict
    if objects.receptacle(place) == "on":
        return [["on", target, place]]
    regions = [k for k in states if k.startswith(place) and "contain" in k]
    return [["in", target, r] for r in regions] or [["on", target, place]]


def perturb(rng, phase, act, arm):
    """The executed action: the label, or the label plus noise (DART)."""
    if phase == "recentre" and rng.random() < P_BAD_CLOSE:
        return {"arm": dict(ZERO), "gripper": {"width": -1}}, "bad_close"
    if (
        phase not in ("hover", "descend", "recentre", "carry", "carry_up", "lower")
        or rng.random() >= P_NOISE
    ):
        return act, None
    r, a = rng.uniform(*NOISE_XY), rng.uniform(0, 2 * math.pi)
    z = {
        "hover": (-4, 4),
        "descend": (-0.5, 3),
        "recentre": (-1, 3),
        "carry": (-4, 4),
        "carry_up": (-3, 3),
        "lower": (-0.5, 4),
    }[phase]
    if phase == "carry_up":  # straight up stays straight up: height noise only
        r = 0.0
    noisy = json.loads(json.dumps(act))
    noisy["arm"]["x"] = r1(act["arm"]["x"] + r * math.cos(a))
    noisy["arm"]["y"] = r1(act["arm"]["y"] + r * math.sin(a))
    noisy["arm"]["z"] = r1(act["arm"]["z"] + rng.uniform(*z))
    return noisy, "noise"


class Writer:
    def __init__(self, out_dir, env, base):
        self.out_dir, self.env, self.base, self.records = out_dir, env, base, []

    def add(self, sc, rec):
        stem = f"{self.base}_{len(self.records)}"
        paths = []
        for cam, img in zip(self.env.CAMERAS, sc.images() if self.out_dir else ()):
            p = f"{self.out_dir}/img/{stem}_{cam}.png"
            img.save(p)
            paths.append(p)
        rec["images"] = paths
        self.records.append(rec)


def chain(sc, tg, rng, w, s0, extra, chain_id):
    sc.restore(s0)
    start = "init"
    if rng.random() >= P_START_INIT:
        objs = sc.objects()
        movable = {o: objs[o] for o in extra["_movable"]}
        sc.act(objects.sample_move(rng, sc.state()["arm"], movable, tg.target))
        start = "random"
    prev_ok, prev_clean = None, False
    for step in range(MAX_CHAIN):
        o = oracle(sc, tg)
        if o[0] != "label":
            return o[0], step, start
        _, phase, act, percept, decision = o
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
            ok, why, n_left, steps_left, trace = verify(sc, tg)
            by = "branch"
        st, objs = sc.state(), sc.objects()
        rec = {k: v for k, v in extra.items() if not k.startswith("_")}
        rec.update(
            {
                "phase": phase,
                "label": act,
                "think": percept + " " + decision,
                "percept": percept,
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
                "grasp_offset": list(tg.off),
                "release_d": tg.d_rel,
                "release_off": list(tg.place_off),
                "release_cmd": tg.d_cmd,
            }
        )
        w.add(sc, rec)
        executed, kind = perturb(rng, phase, act, st["arm"])
        rec["executed"] = executed if kind else None
        rec["noise"] = kind
        outcome, _ = sc.act(executed)
        prev_ok, prev_clean = (ok, why, n_left, trace), kind is None
        if outcome == "done":
            return "scene_done", step + 1, start
    return "cap", MAX_CHAIN, start


def job(args):
    out_dir, suite, task_id, trial_id, n_layouts, n_targets, n_chains = args
    rng = random.Random(f"sft3/{suite}/{task_id}/{trial_id}")
    env = PlacementEnv(suite, task_id, trial_id)
    w = Writer(out_dir, env, f"{suite}_{task_id}_{trial_id}")
    stats = []
    movable_names = objects._movable_names(env)
    for li in range(n_layouts):
        mode = "perm" if li % 2 == 0 else "random"
        if (
            env.sample_layout(rng, mode) is None
        ):  # scenes whose objects rest on others rarely settle when moved:
            mode = "orig"  # use the trial's own layout there (T1b had almost no elevated targets)
        sc = None
        try:
            sc = scene.Scene(env)
            sc.env.scene.env.horizon = 10**9  # robosuite's horizon (1000) would end a long branch
            s0 = sc.save()
            objs0 = sc.objects()
            movable = {
                o: p for o, p in objs0.items() if o in (env.layout or {}) or o in movable_names
            }
            cands = [
                (o, objects.describe(o, movable)) for o in movable if not objects.receptacle(o)
            ]
            cands = [(o, d) for o, d in cands if d]
            places = [
                o for o in objs0 if objects.receptacle(o)
            ]  # movable or fixture (a desk caddy is a fixture)
            rng.shuffle(cands)
            done_targets = 0
            for target, desc in cands:
                if done_targets >= n_targets:
                    break
                ts = time.time()
                yaw0, tilt0, _ = yaw_tilt(sc, target)
                order = places[:]
                rng.shuffle(order)
                tg = Target(target, None, desc, [], objs0[target], yaw0, tilt0)
                off, n_ok, robust = grasp_search(sc, tg, s0, objs0, heights=(8.0,))
                st = {
                    "suite": suite,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "layout_i": li,
                    "target": target,
                    "grasp_ok": n_ok,
                    "grasp_off": off,
                    "robust": robust,
                }
                if off is None or robust < ROBUST_MIN:
                    stats.append(
                        {
                            **st,
                            "skip": "no grasp point" if off is None else "fragile grasp",
                            "s": round(time.time() - ts),
                        }
                    )
                    continue
                tg.off = off
                place = None
                for pl in order:
                    tg.place, tg.rname, tg.prep = pl, objects.say(pl), objects.receptacle(pl)
                    tg.preds = predicates(sc, target, pl)
                    if tg.placed(sc):
                        continue
                    if release_search(sc, tg, s0) is not None:
                        place = pl
                        break
                if place is None:
                    stats.append(
                        {
                            **st,
                            "skip": "no release" if places else "no receptacle",
                            "s": round(time.time() - ts),
                        }
                    )
                    continue
                instr = f"pick up the {desc} and place it {objects.receptacle(place)} the {objects.say(place)}"
                extra = {
                    "suite": suite,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "layout_i": li,
                    "mode": mode,
                    "layout": env.layout,
                    "held_out": False,
                    "instruction": instr,
                    "target": target,
                    "place": place,
                    "preds": tg.preds,
                    "target_start": objs0[target],
                    "kind_held_out": objects.kind(target) in KIND_HELD_OUT,
                    "_movable": list(movable),
                }
                ends = []
                for c in range(n_chains):
                    ends.append(chain(sc, tg, rng, w, s0, extra, f"{li}_{target}_{c}"))
                done_targets += 1
                stats.append(
                    {
                        **st,
                        "place": place,
                        "release_d": tg.d_rel,
                        "release_off": tg.place_off,
                        "close": [tg.close_e, tg.close_h],
                        "ends": ends,
                        "s": round(time.time() - ts),
                    }
                )
        finally:
            if sc is not None:
                sc.close()
    return w.records, stats
