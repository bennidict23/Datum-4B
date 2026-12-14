"""In-process LIBERO environment for generating and checking labels."""

import math
from contextlib import contextmanager
from functools import lru_cache
from typing import ClassVar

import numpy as np
from libero.libero.benchmark import get_benchmark_dict
from libero.libero.envs import OffScreenRenderEnv
from pear.envs.libero.controller import MotionController

from ..libero import BUDGETS, starts
from . import layouts


@lru_cache(maxsize=5)
def benchmark(suite):
    return get_benchmark_dict()[suite]()


@lru_cache(maxsize=16)
def initial_states(suite, task):
    return starts(benchmark(suite), task)


class PlacementEnv:
    CAMERAS = ("agentview", "wrist")
    OBSERVATION_KEY_BY_CAMERA: ClassVar = {
        "agentview": "agentview_image",
        "wrist": "robot0_eye_in_hand_image",
    }
    STABILIZATION_ACTION = np.array([0.0] * 6 + [-1.0])
    MIRRORED_SIDE_BY_SIDE: ClassVar = {"left": "right", "right": "left"}
    MAX_STEP_N_BY_SUITE: ClassVar = {**BUDGETS, "libero_90": 520}
    POSITION_DECIMAL_N = 1
    held_airborne = None
    accept_terminal_placement = False

    def __init__(self, suite, task_id, trial_id):
        self.suite, self.task_id, self.trial_id = suite, task_id, trial_id
        self.layout = None
        self.scene = None
        self._blank = np.zeros((512, 512, 3), dtype=np.uint8)

    def _benchmark(self):
        return benchmark(self.suite)

    def _open_scene(self):
        scene = self.scene = OffScreenRenderEnv(
            bddl_file_name=self._benchmark().get_task_bddl_file_path(self.task_id),
            camera_heights=512,
            camera_widths=512,
            hard_reset=False,
        )
        try:
            scene.seed(7)
            scene.reset()
            scene.set_init_state(initial_states(self.suite, self.task_id)[self.trial_id])
            observation = self._settle(10)
            if self.layout:
                layouts.apply_layout(scene, self.layout)
                observation = self._settle(layouts.SETTLE_STEP_N)
            return observation
        except BaseException:
            self._close_scene()
            raise

    def _settle(self, n):
        with self._no_render():
            for _ in range(n - 1):
                self.scene.step(self.STABILIZATION_ACTION)
        return self.scene.step(self.STABILIZATION_ACTION)[0]

    @contextmanager
    def _no_render(self):
        """Skip expensive camera renders while searching or verifying actions."""
        sim = self.scene.sim
        render = sim.render
        sim.render = lambda *a, **kw: self._blank
        try:
            yield
        finally:
            sim.render = render

    def _step(self, native_action):
        with self._no_render():
            return self.scene.step(native_action)[0]

    def _close_scene(self):
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def _object_positions(self) -> dict[str, dict[str, float]]:
        problem = self.scene.env  # LIBERO's problem env: its objects, fixtures and their body ids
        data = problem.sim.data
        base_pos, base_rot = MotionController._base(self.scene)
        positions = {}
        for name in [*problem.objects_dict, *problem.fixtures_dict]:
            local = base_rot.T @ (data.body_xpos[problem.obj_body_id[name]] - base_pos) * 100.0
            positions[name] = {
                axis: round(float(value), self.POSITION_DECIMAL_N) + 0.0
                for axis, value in zip("xyz", local)
            }
        return positions

    def sample_layout(self, rng, mode: str, tries: int = 10):
        """Draws a layout ("perm" or "random", layouts.propose) that settles cleanly with every object in view, sets
        it as this env's layout and returns it (None after ``tries`` failures; the env then keeps the trial's own)."""

        for _ in range(tries):
            self.layout = None
            self._open_scene()
            try:
                objs = layouts.positions(self.scene)
                radii = {o: layouts.radius(self.scene, o) for o in objs}
                candidate = layouts.propose(rng, objs, radii, mode)
                if candidate is None:
                    continue
                before = layouts.apply_layout(self.scene, candidate)
                for _ in range(layouts.SETTLE_STEP_N):
                    self._step(self.STABILIZATION_ACTION)
                dxy, dz = layouts.drift(
                    self.scene, candidate, before, layouts.positions(self.scene)
                )
                if (
                    dxy <= layouts.DRIFT_CM
                    and dz <= layouts.DRIFT_Z_CM
                    and layouts.visible(self.scene)
                ):
                    self.layout = candidate
                    return candidate
            finally:
                self._close_scene()
        self.layout = None
        return None


class SkillEnv(PlacementEnv):
    support_dz = 1.0
    joints: dict | None = None
    goals: list | None = (
        None  # LIBERO predicates, e.g. [["open", "wooden_cabinet_1_middle_region"]]
    )

    def _open_scene(self):
        obs = super()._open_scene()
        if self.joints:
            sim = self.scene.sim
            for name, q in self.joints.items():
                sim.data.set_joint_qpos(name, q)
                sim.data.set_joint_qvel(name, 0.0)
            sim.forward()
            for _ in range(20):
                self._step(self.STABILIZATION_ACTION)
            obs, _, _, _ = self.scene.step(self.STABILIZATION_ACTION)
        if self.goals is not None:
            inner = self.scene.env
            goals = [list(g) for g in self.goals]
            inner._check_success = lambda: all(inner._eval_predicate(g) for g in goals)
        return obs

    def sample_jitter(self, rng, lo=2.5, hi=5.0, tries=10):
        """A layout that moves every movable object by lo..hi cm in a random direction (an object resting on another
        movable object moves with it, by the same vector); kept only if it settles (environment's checks). None after
        `tries` failures."""

        for _ in range(tries):
            self.layout = None
            saved_joints, self.joints = self.joints, None
            self._open_scene()
            try:
                objs = layouts.positions(self.scene)
                p = self.scene.env
                support = {}
                for a in objs:  # a rests on b: a above b, close in x/y, in contact
                    for b in objs:
                        if (
                            a != b
                            and objs[a]["z"] > objs[b]["z"] + self.support_dz
                            and math.hypot(objs[a]["x"] - objs[b]["x"], objs[a]["y"] - objs[b]["y"])
                            < 6.0
                            and p.check_contact(p.get_object(a), p.get_object(b))
                        ):
                            support[a] = b
                vec = {}
                for o in objs:
                    r, ang = rng.uniform(lo, hi), rng.uniform(0, 2 * math.pi)
                    vec[o] = (r * math.cos(ang), r * math.sin(ang))
                for a, b in support.items():
                    vec[a] = vec[b]
                cand = {
                    o: {
                        "x": round(objs[o]["x"] + vec[o][0], 1),
                        "y": round(objs[o]["y"] + vec[o][1], 1),
                        "yaw": round(rng.uniform(-0.3, 0.3), 2),
                    }
                    for o in objs
                }
                for a, b in support.items():
                    cand[a]["yaw"] = cand[b]["yaw"] = 0.0
                before = layouts.apply_layout(self.scene, cand)
                for _ in range(layouts.SETTLE_STEP_N):
                    self._step(self.STABILIZATION_ACTION)
                dxy, dz = layouts.drift(self.scene, cand, before, layouts.positions(self.scene))
                if (
                    dxy <= layouts.DRIFT_CM
                    and dz <= layouts.DRIFT_Z_CM
                    and layouts.visible(self.scene)
                ):
                    self.layout = cand
                    return cand
            finally:
                self._close_scene()
                self.joints = saved_joints
        self.layout = None
        return None
