"""Generate multi-object, relational, and single-object pick and place tasks."""

import collections
import math
import random
import re
import time

import numpy as np

from . import grasp, scene, skills, transport
from .environment import SkillEnv

ZERO, dist_xy = scene.ZERO, scene.dist_xy
HELD_OUT = skills.HELD_OUT
TRIALS = list(range(10, 50))
C_LAYOUTS = 4
HARD_GRASP = {"cream_cheese_1"}
# random layouts turn it (layout yaw); as pair 1 (10/7) its grasp is checked at the start, before pair 0's searches
D_LAYOUTS = 3  # jitter layouts (rule-passing, phrase true) tried per D job
LR_MARGIN_PX = (
    40  # 10/4: the plates' eval-image columns must differ by this (about 7 cm on the table)
)
PHRASE_MARGIN_CM = 3.0
SPOT_CLEAR_CM = (
    7.0  # 10/6: no other movable object (but the pudding and the plate) within this of the spot
)
REACH_X, REACH_Y = (30.0, 80.0), (-40.0, 40.0)  # layouts's reach limits (base frame, cm)
SRC = "placement"


def set_success(sc, fn):
    """The scene's own success check (robosuite's done after every native step) becomes fn()."""
    sc.env.scene.env._check_success = fn


def airborne(sc, name):
    """Every contact of the object is with a gripper geom (and there is one)."""
    p = sc.env.scene.env
    m, d = p.sim.model, p.sim.data
    root = m.body_rootid[p.obj_body_id[name]]
    gg = skills._gripper_geoms(m)
    n = 0
    for c in d.contact[: d.ncon]:
        r_1, r_2 = m.body_rootid[m.geom_bodyid[c.geom1]], m.body_rootid[m.geom_bodyid[c.geom2]]
        if root in (r_1, r_2):
            if (c.geom2 if r_1 == root else c.geom1) not in gg:
                return False
            n += 1
    return n > 0


def held_airborne(sc, tg, objs):
    if not grasp.closed_cmd(sc) or not transport.finger_touch(sc, tg.target):
        return False
    arm, t = sc.state()["arm"], objs[tg.target]
    return math.dist((arm["x"], arm["y"], arm["z"]), (t["x"], t["y"], t["z"])) < 15.0 and airborne(
        sc, tg.target
    )


def preds_success(sc, preds):
    inner = sc.env.scene.env
    return lambda: all(inner._eval_predicate(p) for p in preds)


def eval_col(sc, name, frame_px=512):
    """The object's origin's column in the agentview image as the eval shows it (pinhole projection as
    layouts.visible; the eval image is the render flipped [::-1, ::-1], i.e. mirrored left-right)."""
    p = sc.env.scene.env
    m, d = p.sim.model, p.sim.data
    cam = m.camera_name2id("agentview")
    f = 0.5 * frame_px / math.tan(math.radians(float(m.cam_fovy[cam])) / 2.0)
    x, _y, z = d.cam_xmat[cam].reshape(3, 3).T @ (
        d.body_xpos[p.obj_body_id[name]] - d.cam_xpos[cam]
    )
    return frame_px - (frame_px / 2 + f * x / -z)


def eval_col_point(sc, world, frame_px=512):
    p = sc.env.scene.env
    m, d = p.sim.model, p.sim.data
    cam = m.camera_name2id("agentview")
    f = 0.5 * frame_px / math.tan(math.radians(float(m.cam_fovy[cam])) / 2.0)
    x, _y, z = d.cam_xmat[cam].reshape(3, 3).T @ (np.asarray(world) - d.cam_xpos[cam])
    return frame_px - (frame_px / 2 + f * x / -z)


def site_world(sc, site):
    d = sc.env.scene.sim.data
    return np.array(d.site_xpos[sc.env.scene.sim.model.site_name2id(site)])


# 10/6: the spot to the left of the plate (eval view), moving with the plate
class SpotPlace(transport.Place):
    SITE, INIT = "living_room_table_plate_right_region", "living_room_table_plate_init_region"

    def __init__(self, sc, plate, target):
        self.plate = plate
        self.off_w = site_world(sc, self.SITE) - site_world(
            sc, self.INIT
        )  # bddl: region centre - plate init centre
        self.off_w[2] = 0.0
        super().__init__(
            f"{plate}_left_spot",
            None,
            self.SITE,
            "spot to the left of the plate",
            "on",
            [["on_spot", target, plate, [round(float(v) * 100, 1) for v in self.off_w[:2]]]],
        )

    def centre_w(self, sc):
        p = sc.env.scene.env
        c = np.array(p.sim.data.body_xpos[p.obj_body_id[self.plate]]) + self.off_w
        c[2] = site_world(sc, self.SITE)[2]
        return c

    def pos(self, sc, objs):
        v = skills.to_base(sc, self.centre_w(sc))
        return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}

    def holds(self, sc, target):
        """LIBERO's (On target region) (SiteObjectState.check_ontop) with the region translated to the spot:
        SiteObject.under, and contact with the region's parent object if LIBERO has one (the table: get_object
        returns None for it, so LIBERO checks under() alone there)."""
        p = sc.env.scene.env
        site = p.object_sites_dict[self.SITE]
        mat = p.sim.data.get_site_xmat(self.SITE)
        other = p.sim.data.body_xpos[p.obj_body_id[target]]
        if not site.under(self.centre_w(sc), mat, other):
            return False
        parent = p.get_object(p.object_states_dict[self.SITE].parent_name)
        return parent is None or bool(p.check_contact(parent, p.get_object(target)))


class SpotTarget(transport.Target):
    def placed(self, sc):
        return self.place.holds(sc, self.target)


class WriterPP(skills.Writer):
    def __init__(self, out_dir, env, base, composition=False):
        super().__init__(out_dir, env, base)
        self.composition = composition

    def add(self, sc, rec):
        rec["composition"] = self.composition
        rec["subgoals_done"] = int(rec.get("pair_i") or 0)
        rec["restored_intermediate"] = False
        super().add(sc, rec)


def clean_first_subgoal(sc, task, s0):
    """The clean chain of the whole task from s0 up to its first state whose current pair is the second one; that state
    is a start point if the clean chain from it finishes the task (verified). None otherwise."""
    sc.restore(s0)
    for n in range(transport.MAX_BRANCH * len(task.pairs)):
        o = transport.oracle(sc, task)
        if o[0] != "label":
            return None
        if o[5]["pair_i"] >= 1:
            ok, _, _n_left, _, _ = transport.verify(sc, task)
            return True if ok else None
        outcome, _ = sc.act(o[2])
        if outcome == "done":
            return None
    return None


# family B
GOAL_TASKS5 = [
    t for t in transport.GOAL_TASKS if ("libero_goal", t) not in HELD_OUT
]  # 0, 1, 2, 6, 9


def job_B(out_dir, task_id, trial_id, n_chains):
    suite = "libero_goal"
    rng = random.Random(f"sft5pp/B/{task_id}/{trial_id}")
    env = SkillEnv(suite, task_id, trial_id)
    w = WriterPP(out_dir, env, f"B5_{suite}_{task_id}_{trial_id}")
    lstats = collections.Counter()
    modes = ["perm", "random"] if trial_id % 2 == 0 else ["random", "perm"]
    pairs = [
        transport.GOAL_REAL[(trial_id + GOAL_TASKS5.index(task_id)) % len(transport.GOAL_REAL)]
    ]
    if rng.random() < 0.5:
        pairs.append(rng.choice(transport.GOAL_CROSS))
    base = {"family": "B", "suite": suite, "task_id": task_id, "trial_id": trial_id, "layout_i": 0}
    ts0 = time.time()
    mode = skills.sample_scene(env, rng, modes, lstats)
    if mode is None:
        return [], [
            {
                **base,
                "skip": "no layout passed",
                "layouts": dict(lstats),
                "s": round(time.time() - ts0),
            }
        ]
    stats = []
    sc = None
    try:
        sc = scene.Scene(env)
        sc.env.scene.env.horizon = 10**9
        s0 = sc.save()
        movable = [o for o in sc.objects() if o in env.layout]
        cache = {}
        for target, dest in pairs:
            assert (target, dest) not in transport.GOAL_EXCLUDED
            ts = time.time()
            st = {**base, "mode": mode, "target": target, "place": dest, "layouts": dict(lstats)}
            sc.restore(s0)
            place, phrase = transport.goal_place(dest, target)
            tg = transport.new_target(sc, target, place, transport.GOAL_NAMES[target])
            set_success(sc, preds_success(sc, tg.preds))
            instr = f"put the {transport.GOAL_NAMES[target]} {phrase}"
            task = transport.Task([tg], instr, movable)
            why = transport.search_pair(sc, task, 0, s0, cache)
            if why:
                stats.append({**st, "skip": why, "s": round(time.time() - ts)})
                continue
            extra = {
                **base,
                "mode": mode,
                "layout": env.layout,
                "held_out": False,
                "instruction": instr,
                "preds": tg.preds,
                "goals": tg.preds,
                "n_pairs": 1,
                "real_task": (target, dest) in transport.GOAL_REAL,
                "kind_held_out": False,
                "source": SRC,
            }
            ends = [
                transport.chain(sc, task, rng, w, s0, extra, f"B0_{target}_{dest}_{c}")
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


# family C
C5_TASKS = [0, 1, 4, 6, 7]


def build_c(sc, task_id, objs0, movable, check):
    """The pairs (the transport module’s Targets) for this layout and the success function, or a str: why this layout is skipped."""
    spec = list(transport.C_TASKS[task_id])
    if task_id == 4:
        cols = {p: eval_col(sc, p) for p in ("plate_1", "plate_2")}
        right = max(cols, key=cols.get)
        left = min(cols, key=cols.get)
        check["lr_y_agrees"] = (
            objs0[right]["y"] < objs0[left]["y"]
        )  # the eval's right is the base frame's -y side
        if abs(cols["plate_1"] - cols["plate_2"]) < LR_MARGIN_PX:
            return "plates not clearly left / right"
        spec = [
            ("porcelain_mug_1", right, None, "right plate", "on", right, "white mug"),
            ("white_yellow_mug_1", left, None, "left plate", "on", left, "yellow and white mug"),
        ]
        check["right_plate"] = right
    pairs = []
    for target, body, site, pname, prep, region, oname in spec:
        if task_id == 6 and target == "chocolate_pudding_1":
            place = SpotPlace(sc, "plate_1", target)
            c = place.pos(sc, objs0)
            check["spot_base"] = [round(c["x"], 1), round(c["y"], 1)]
            check["spot_eval_left_of_plate"] = bool(
                eval_col_point(sc, place.centre_w(sc)) < eval_col(sc, "plate_1")
            )
            if not (REACH_X[0] <= c["x"] <= REACH_X[1] and REACH_Y[0] <= c["y"] <= REACH_Y[1]):
                return "spot out of reach"
            near = [
                o
                for o in movable
                if o not in (target, "plate_1") and dist_xy(objs0[o], c) < SPOT_CLEAR_CM
            ]
            if near:
                return f"spot blocked by {near[0]}"
            tg = transport.new_target(sc, target, place, oname)
            tg.__class__ = SpotTarget
        else:
            tg = transport.new_target(
                sc,
                target,
                transport.Place(site or body, body, site, pname, prep, [[prep, target, region]]),
                oname,
            )
        pairs.append(tg)
    inner = sc.env.scene.env
    goals = [p.preds[0] for p in pairs]
    if task_id == 6:
        mug, pud = pairs

        def success():
            return bool(inner._eval_predicate(mug.preds[0])) and pud.placed(sc)
    else:
        success = preds_success(sc, goals)
    return pairs, success, goals


def job_C(out_dir, task_id, trial_id, n_chains):
    suite = "libero_10"
    rng = random.Random(f"sft5pp/C/{task_id}/{trial_id}")
    env = SkillEnv(suite, task_id, trial_id)
    env.accept_terminal_placement = True
    instr = transport.instruction_of(env)
    w = WriterPP(out_dir, env, f"C5_{suite}_{task_id}_{trial_id}", composition=True)
    lstats = collections.Counter()
    modes = ["perm", "random"] if trial_id % 2 == 0 else ["random", "perm"]
    st = {
        "family": "C",
        "suite": suite,
        "task_id": task_id,
        "trial_id": trial_id,
        "instruction": instr,
    }
    tries, checks = [], []
    ts = time.time()
    for k in range(C_LAYOUTS):
        mode = skills.sample_scene(env, rng, modes, lstats)
        if mode is None:
            tries.append("no layout passed")
            break
        sc = None
        try:
            sc = scene.Scene(env)
            sc.env.scene.env.horizon = 10**9
            s0 = sc.save()
            objs0 = sc.objects()
            movable = [o for o in objs0 if o in env.layout]
            check = {"layout_i": k, "mode": mode}
            checks.append(check)
            built = build_c(sc, task_id, objs0, movable, check)
            if isinstance(built, str):
                tries.append(f"{mode}: {built}")
                continue
            pairs, success, goals = built
            set_success(sc, success)
            task = transport.Task(pairs, instr, movable)
            cache1 = None
            if (
                pairs[1].target in HARD_GRASP
            ):  # fail fast: pair 1's grasp from the start state, before pair 0's work
                off, _, robust = grasp.grasp_search(sc, pairs[1], s0, objs0)
                sc.restore(s0)
                if off is None or robust < transport.ROBUST_MIN:
                    tries.append(
                        f"{mode}: pair 1 (checked at the start): "
                        f"{'no grasp point' if off is None else 'fragile grasp'}"
                    )
                    continue
                cache1 = (
                    pairs[1].target,
                    objs0[pairs[1].target],
                    (off, pairs[1].close_e, pairs[1].close_h, robust),
                )
            why = transport.search_pair(sc, task, 0, s0)
            if why:
                tries.append(f"{mode}: pair 0: {why}")
                continue
            sc.restore(s0)
            ok, why, _, _, _ = transport.run_clean(sc, task, transport.MAX_BRANCH, only=0)
            if not ok:
                tries.append(f"{mode}: pair 0 clean chain: {why}")
                continue
            for _ in range(
                3
            ):  # rise clear of it (the chain's own retreat), so pair 1's searches start settled
                if transport.settled(sc, pairs[0], sc.objects()):
                    break
                sc.act({"arm": {**ZERO, "z": transport.RETREAT_CM}, "gripper": {"width": 0}})
            s1 = sc.save()
            p1 = pairs[1]
            t1 = transport.new_target(sc, p1.target, p1.place, p1.name, p1.phrase, p1.kinds)
            t1.__class__ = p1.__class__
            t1.release_xy = p1.release_xy
            task.pairs[1] = t1
            if (
                task_id == 6
            ):  # the success closure holds the old pair-1 Target: rebuild it on the new one
                inner, mug = sc.env.scene.env, task.pairs[0]
                set_success(
                    sc,
                    lambda inner=inner, mug=mug, t1=t1, sc=sc: (
                        bool(inner._eval_predicate(mug.preds[0])) and t1.placed(sc)
                    ),
                )
            cache = None
            if (
                cache1
                and math.dist(
                    [cache1[1][a] for a in "xyz"], [sc.objects()[cache1[0]][a] for a in "xyz"]
                )
                < 0.5
            ):  # unmoved: reuse the grasp
                cache = {cache1[0]: cache1[2]}
            why = transport.search_pair(sc, task, 1, s1, cache)
            if why:
                tries.append(f"{mode}: pair 1: {why}")
                continue
            extra = {
                "family": "C",
                "suite": suite,
                "task_id": task_id,
                "trial_id": trial_id,
                "layout_i": k,
                "mode": mode,
                "layout": env.layout,
                "held_out": False,
                "instruction": instr,
                "preds": [p.preds[0] for p in task.pairs],
                "goals": goals,
                "n_pairs": 2,
                "kind_held_out": False,
                "source": SRC,
                "composition": True,
                "spec": None,
                "joints_start": None,
                "variant": None,
            }
            sp = clean_first_subgoal(sc, task, s0)
            ends = [
                transport.chain(sc, task, rng, w, s0, extra, f"C{k}_{c}") for c in range(n_chains)
            ]
            return w.records, [
                {
                    **st,
                    "layouts": dict(lstats),
                    "tries": tries,
                    "checks": checks,
                    "mode": mode,
                    "clean_subgoal": bool(sp),
                    "layout_i": k,
                    "release_d": [p.d_rel for p in task.pairs],
                    "grasp_off": [p.off for p in task.pairs],
                    "close": [[p.close_e, p.close_h] for p in task.pairs],
                    "ends": ends,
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
            "checks": checks,
            "skip": "no layout passed" if tries == ["no layout passed"] else "no verified scene",
            "s": round(time.time() - ts),
        }
    ]


# family D
D5_TASKS = [0, 1, 2, 3, 4, 5, 6, 7]  # spatial/8, /9 held out


class SpatialEnv(SkillEnv):
    # A bowl resting on the cookie box has its origin only 0.8 cm above the box.
    # Jitter both by the same offset to preserve the spatial relationship.
    support_dz = 0.3
    held_airborne = staticmethod(held_airborne)


B1, B2 = "akita_black_bowl_1", "akita_black_bowl_2"


def _touching_bodies(sc, a):
    p = sc.env.scene.env
    m, d = p.sim.model, p.sim.data
    root = p.obj_body_id[a]
    out = set()
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 == root or b2 == root:
            out.add(m.body_id2name(b2 if b1 == root else b1))
    return out


def _on(sc, objs, a, b):
    """Check contact with the supporting object and clearance from the table."""
    return (
        sc.contact(a, b)
        and objs[a]["z"] > objs[b]["z"] + 0.3
        and "table" not in _touching_bodies(sc, a)
    )


def _seg(p, a, b):
    """(distance of p from segment ab in x/y, position along it 0..1)."""
    ax, ay, bx, by = a["x"], a["y"], b["x"], b["y"]
    vx, vy = bx - ax, by - ay
    t = ((p["x"] - ax) * vx + (p["y"] - ay) * vy) / max(1e-9, vx * vx + vy * vy)
    tc = min(1.0, max(0.0, t))
    return math.hypot(p["x"] - ax - tc * vx, p["y"] - ay - tc * vy), t


def phrase_holds(sc, task_id, objs):
    """Whether LIBERO's phrase of spatial/<task_id> picks bowl 1 (the task's target) and not bowl 2 in this scene:
    (ok, detail). Relational phrases: bowl 1 must be nearer by PHRASE_MARGIN_CM; support phrases: bowl 1 rests on /
    in the named thing, bowl 2 does not."""
    m = PHRASE_MARGIN_CM
    b1, b2 = objs[B1], objs[B2]
    if task_id == 8:  # next to the plate
        d1, d2 = dist_xy(b1, objs["plate_1"]), dist_xy(b2, objs["plate_1"])
        return d1 < d2 - PHRASE_MARGIN_CM, f"{d1:.1f} vs {d2:.1f}"
    if task_id == 9:  # on the wooden cabinet
        o1, o2 = _on(sc, objs, B1, "wooden_cabinet_1"), _on(sc, objs, B2, "wooden_cabinet_1")
        return o1 and not o2, f"on {o1} / {o2}"
    if task_id == 0:  # between the plate and the ramekin
        (d1, t1), (d2, _) = (
            _seg(b1, objs["plate_1"], objs["glazed_rim_porcelain_ramekin_1"]),
            _seg(b2, objs["plate_1"], objs["glazed_rim_porcelain_ramekin_1"]),
        )
        return d1 < d2 - m and 0.15 <= t1 <= 0.85, f"seg {d1:.1f} vs {d2:.1f}, along {t1:.2f}"
    if task_id in (1, 6):  # next to the ramekin / the cookie box
        ref = objs["glazed_rim_porcelain_ramekin_1" if task_id == 1 else "cookies_1"]
        d1, d2 = dist_xy(b1, ref), dist_xy(b2, ref)
        return d1 < d2 - m, f"{d1:.1f} vs {d2:.1f}"
    if task_id == 2:  # at the table center (the scene's main_table_table_center region)
        c = skills.to_base(sc, site_world(sc, "main_table_table_center"))
        c = {"x": float(c[0]), "y": float(c[1])}
        d1, d2 = dist_xy(b1, c), dist_xy(b2, c)
        return d1 < d2 - m, f"{d1:.1f} vs {d2:.1f}"
    if task_id in (3, 5):  # on the cookie box / the ramekin
        ref = "cookies_1" if task_id == 3 else "glazed_rim_porcelain_ramekin_1"
        o1, o2 = _on(sc, objs, B1, ref), _on(sc, objs, B2, ref)
        return o1 and not o2, f"on {o1} / {o2}"
    if task_id == 4:  # in the top drawer of the wooden cabinet
        i1, i2 = (
            sc.pred(["in", B1, "wooden_cabinet_1_top_region"]),
            sc.pred(["in", B2, "wooden_cabinet_1_top_region"]),
        )
        return i1 and not i2, f"in {i1} / {i2}"
    if task_id == 7:  # on the stove
        o1 = sc.pred(["on", B1, "flat_stove_1_cook_region"]) or _on(sc, objs, B1, "flat_stove_1")
        o2 = sc.pred(["on", B2, "flat_stove_1_cook_region"]) or _on(sc, objs, B2, "flat_stove_1")
        return o1 and not o2, f"on {o1} / {o2}"
    raise ValueError(task_id)


def job_D(out_dir, task_id, trial_id, n_chains):
    suite = "libero_spatial"
    rng = random.Random(f"sft5pp/D/{task_id}/{trial_id}")
    env = SpatialEnv(suite, task_id, trial_id)
    instr = transport.instruction_of(env)
    mt = re.match(r"pick up the black bowl (.+?) and place it on the plate$", instr)
    phrase = transport.D_PHRASE.get(mt.group(1), mt.group(1)) if mt else None
    w = WriterPP(out_dir, env, f"D5_{suite}_{task_id}_{trial_id}")
    lstats = collections.Counter()
    st = {
        "family": "D",
        "suite": suite,
        "task_id": task_id,
        "trial_id": trial_id,
        "target": B1,
        "place": "plate_1",
        "instruction": instr,
    }
    tries, phr = [], []
    ts = time.time()
    sc = None
    try:  # sanity check of phrase_holds on the trial's own layout (no records from it)
        env.layout = None
        sc = scene.Scene(env)
        ok0, det0 = phrase_holds(sc, task_id, sc.objects())
        st["phrase_orig"] = [bool(ok0), det0]
    finally:
        if sc is not None:
            sc.close()
    for k in range(D_LAYOUTS):
        mode = skills.sample_scene(env, rng, ["jitter"], lstats)
        if mode is None:
            tries.append("no layout passed")
            break
        sc = None
        try:
            sc = scene.Scene(env)
            sc.env.scene.env.horizon = 10**9
            s0 = sc.save()
            objs0 = sc.objects()
            ok, det = phrase_holds(sc, task_id, objs0)
            phr.append([bool(ok), det])
            if not ok:
                tries.append(f"phrase not true after jitter: {det}")
                continue
            movable = [o for o in objs0 if o in env.layout]
            place = transport.body_place(sc, B1, "plate_1")
            tg = transport.new_target(sc, B1, place, "black bowl", phrase, "black bowls")
            set_success(sc, preds_success(sc, tg.preds))
            task = transport.Task([tg], instr, movable)
            why = transport.search_pair(sc, task, 0, s0)
            if why:
                tries.append(why)
                continue
            extra = {
                "family": "D",
                "suite": suite,
                "task_id": task_id,
                "trial_id": trial_id,
                "layout_i": k,
                "mode": mode,
                "layout": env.layout,
                "held_out": False,
                "instruction": instr,
                "preds": tg.preds,
                "goals": tg.preds,
                "n_pairs": 1,
                "kind_held_out": False,
                "source": SRC,
            }
            ends = [
                transport.chain(sc, task, rng, w, s0, extra, f"D{k}_{c}") for c in range(n_chains)
            ]
            return w.records, [
                {
                    **st,
                    "layouts": dict(lstats),
                    "tries": tries,
                    "phrase": phr,
                    "mode": mode,
                    "layout_i": k,
                    "release_d": tg.d_rel,
                    "grasp_off": tg.off,
                    "close": [tg.close_e, tg.close_h],
                    "ends": ends,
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
            "phrase": phr,
            "skip": "no layout passed" if tries == ["no layout passed"] else "no verified scene",
            "s": round(time.time() - ts),
        }
    ]


CHAINS = {"B": 2, "C": 2, "D": 1}
JOBS = {"B": job_B, "C": job_C, "D": job_D}
TASKS = {
    "B": ("libero_goal", GOAL_TASKS5),
    "C": ("libero_10", C5_TASKS),
    "D": ("libero_spatial", D5_TASKS),
}
