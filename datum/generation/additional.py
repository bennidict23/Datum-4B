"""Include the remaining pick and place templates in the full training mix."""

import collections
import random
import re
import time

from . import objects, placement, scene, skills, transport

TASKS = [
    ("libero_spatial", 8),
    ("libero_spatial", 9),
    ("libero_object", 8),
    ("libero_object", 9),
    ("libero_goal", 4),
    ("libero_goal", 8),
]
assert all(t in placement.HELD_OUT for t in TASKS)
TRIALS = list(range(10, 50))
SRC = "additional"


def single_pair_job(out_dir, fam, suite, task_id, trial_id, n_chains, make_pair):
    """One random layout (perm / random by trial parity), one pair from make_pair(sc, env, movable) -> (target, place,
    name, instruction), the transport module’s search, n_chains noisy chains."""
    rng = random.Random(f"sft5pp-heldout/{fam}/{suite}/{task_id}/{trial_id}")
    env = placement.SkillEnv(suite, task_id, trial_id)
    w = placement.WriterPP(out_dir, env, f"H{fam}_{suite}_{task_id}_{trial_id}")
    lstats = collections.Counter()
    modes = ["perm", "random"] if trial_id % 2 == 0 else ["random", "perm"]
    st = {"family": fam, "suite": suite, "task_id": task_id, "trial_id": trial_id, "layout_i": 0}
    ts = time.time()
    mode = skills.sample_scene(env, rng, modes, lstats)
    if mode is None:
        return [], [
            {
                **st,
                "skip": "no layout passed",
                "layouts": dict(lstats),
                "s": round(time.time() - ts),
            }
        ]
    sc = None
    try:
        sc = scene.Scene(env)
        sc.env.scene.env.horizon = 10**9
        s0 = sc.save()
        movable = [o for o in sc.objects() if o in env.layout]
        target, place, name, instr = make_pair(sc, env, movable)
        tg = transport.new_target(sc, target, place, name)
        placement.set_success(sc, placement.preds_success(sc, tg.preds))
        task = transport.Task([tg], instr, movable)
        why = transport.search_pair(sc, task, 0, s0)
        st.update(
            {
                "mode": mode,
                "target": target,
                "place": place.key,
                "instruction": instr,
                "layouts": dict(lstats),
            }
        )
        if why:
            return [], [{**st, "skip": why, "s": round(time.time() - ts)}]
        extra = {
            **st,
            "layout": env.layout,
            "held_out": True,
            "heldout_tasks": True,
            "instruction": instr,
            "preds": tg.preds,
            "goals": tg.preds,
            "n_pairs": 1,
            "kind_held_out": False,
            "source": SRC,
        }
        extra.pop("layouts")
        ends = [
            transport.chain(sc, task, rng, w, s0, extra, f"H{fam}0_{c}") for c in range(n_chains)
        ]
        return w.records, [
            {
                **st,
                "release_d": tg.d_rel,
                "release_off": tg.place_off,
                "close": [tg.close_e, tg.close_h],
                "grasp_off": tg.off,
                "ends": ends,
                "s": round(time.time() - ts),
            }
        ]
    finally:
        if sc is not None:
            sc.close()


def job_O(out_dir, task_id, trial_id, n_chains):
    def make_pair(sc, env, movable):
        instr = transport.instruction_of(env)
        m = re.match(r"pick up the (.+?) and place it in the basket$", instr)
        target = next(
            o for o in movable if not objects.receptacle(o) and objects.say(o) == m.group(1)
        )
        return target, transport.body_place(sc, target, "basket_1"), objects.say(target), instr

    return single_pair_job(out_dir, "O", "libero_object", task_id, trial_id, n_chains, make_pair)


def job_HB(out_dir, task_id, trial_id, n_chains):
    dest = {4: "cabinet", 8: "plate"}[task_id]

    def make_pair(sc, env, movable):
        place, phrase = transport.goal_place(dest, "akita_black_bowl_1")
        instr = f"put the bowl {phrase}"
        assert instr == transport.instruction_of(env), (instr, transport.instruction_of(env))
        return "akita_black_bowl_1", place, "bowl", instr

    return single_pair_job(out_dir, "B", "libero_goal", task_id, trial_id, n_chains, make_pair)


def job_HD(out_dir, task_id, trial_id, n_chains):
    recs, stats = placement.job_D(out_dir, task_id, trial_id, n_chains)
    for r in recs:
        r["heldout_tasks"] = True
        r["held_out"] = True  # (as skills's HO_TAG)
        r["source"] = SRC
    return recs, stats


JOBS = {"libero_spatial": (job_HD, 1), "libero_object": (job_O, 2), "libero_goal": (job_HB, 2)}
