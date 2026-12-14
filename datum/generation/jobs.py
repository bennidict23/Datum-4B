"""Deterministic units of simulation. Physical trajectories are independent of the manual."""

from dataclasses import dataclass

from . import additional, grasp, layouts, objects, placement, skills, transport
from .environment import PlacementEnv


@dataclass(frozen=True)
class Job:
    family: str
    suite: str
    task: int
    trial: int

    @property
    def key(self):
        return f"{self.family}-{self.suite}-{self.task}-{self.trial}"


def plan(recipe):
    if recipe == "recovery":
        yield Job("recovery", "libero_object", 8, 15)
        return
    if recipe != "full":
        yield Job(recipe, "template", 0, 10)
        return
    # The generator originally collected these pools in separate passes. Use a
    # stable order here so changing the number of workers cannot change the mix.
    for family, (_, indices, _) in skills.JOB_FAMILIES.items():
        if not family.startswith("heldout_"):
            for index, trial in indices():
                yield Job(family, "template", index, trial)
    for suite, task in objects.TASKS:
        if (suite, task) in skills.HELD_OUT:
            continue
        for trial in objects.TRIALS:
            yield Job("search", suite, task, trial)
    for task in transport.GOAL_TASKS:
        if ("libero_goal", task) not in skills.HELD_OUT:
            # Odd trials in this family always reuse the original layout.
            for trial in objects.TRIALS[::2]:
                yield Job("cross", "libero_goal", task, trial)
    for family in ("B", "D", "C"):
        suite, tasks = placement.TASKS[family]
        for task in tasks:
            for trial in objects.TRIALS:
                yield Job(family, suite, task, trial)
    for family in ("heldout_push", "heldout_two_step", "heldout_knob"):
        for index, trial in skills.JOB_FAMILIES[family][1]():
            yield Job(family, "template", index, trial)
    for suite, task in additional.TASKS:
        for trial in objects.TRIALS:
            yield Job("extra", suite, task, trial)


def filter_layouts(rows):
    """Recheck every reused scene after settling, using all movable bodies."""
    decisions = {}
    kept = []
    for row in rows:
        key = row["suite"], row["task_id"], row["trial_id"]
        if key[:2] in skills.HELD_OUT or not row["layout"] or row["mode"] == "orig":
            continue
        if (
            key[0] == "libero_goal"
            and row["target"] == "akita_black_bowl_1"
            and row["place"] in {"plate_1", "wooden_cabinet_1_top_side", "wooden_cabinet_1"}
        ):
            continue
        layout_id = (*key, row["layout_i"])
        if layout_id not in decisions:
            env = PlacementEnv(*key)
            env.layout = row["layout"]
            try:
                env._open_scene()
                positions = layouts.positions(env.scene)
                decisions[layout_id] = skills.rule().match(positions) is None
            finally:
                env._close_scene()
        if decisions[layout_id]:
            kept.append(row)
    return kept


def simulate(job, folder, example=False):
    f, t, tr = job.family, job.task, job.trial
    if f == "recovery":
        return additional.job_O(folder, t, tr, 1)
    if f in ("search", "cross"):
        if f == "search":
            # Find robust grasp offsets before generating the perturbed chains.
            # Search needs physical states but no image files.
            key = (job.suite, t, tr)
            trials, stats = grasp.job((None, *key, 2, 1, 2))
            candidates = transport.groups(trials, stats)
            if not candidates:
                return [], stats
            rows, stats = transport.job_A(folder, *key, 2, candidates)
        else:
            rows, stats = transport.job_B(folder, job.suite, t, tr, 2)
        return filter_layouts(rows), stats
    if f == "extra":
        fn, count = additional.JOBS[job.suite]
        return fn(folder, t, tr, count)
    if f in placement.JOBS:
        return placement.JOBS[f](folder, t, tr, placement.CHAINS[f])
    fn, _, count = skills.JOB_FAMILIES[f]
    rows, stats = fn(folder, t, tr, 1 if example else count)
    if f == "two_step" and t in (5, 6) and any("skip" in s for s in stats):
        rows, stats = skills.job_two_step(folder, t, tr, count, retry=True)
    return rows, stats
