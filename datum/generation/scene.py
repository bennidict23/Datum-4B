"""Branch from a simulator snapshot to verify labels before perturbing the rollout."""

from __future__ import annotations

import copy
import math

import numpy as np
from pear.envs.libero.controller import MotionController
from PIL import Image

ZERO = {k: 0 for k in ("x", "y", "z", "roll", "pitch", "yaw")}


class Scene:
    def __init__(self, env):
        self.env = env  # a PlacementEnv (layout already set, or None for the trial's own)
        self.obs = env._open_scene()
        self.steps = 0  # native steps taken since the scene opened (along the current branch)
        self.done_flag = False

    # --- reading -----------------------------------------------------------------------------------------------
    def state(self):
        return MotionController.state(self.env.scene, self.obs)

    def objects(self):
        return self.env._object_positions()

    def images(self):
        obs = self.env.scene.env._get_observations(force_update=True)
        return [
            Image.fromarray(
                np.ascontiguousarray(
                    obs[self.env.OBSERVATION_KEY_BY_CAMERA[c]][::-1, ::-1], dtype=np.uint8
                )
            )
            for c in self.env.CAMERAS
        ]

    def pred(self, predicate):
        return bool(self.env.scene.env._eval_predicate(predicate))

    def contact(self, a, b):
        p = self.env.scene.env
        return bool(p.check_contact(p.get_object(a), p.get_object(b)))

    # --- acting ------------------------------------------------------------------------------------------------
    def act(self, action, budget=100):
        """One protocol action (MotionController), unrendered. Returns (outcome, native steps)."""
        with self.env._no_render():
            obs, actions, _, _done, outcome = MotionController(
                self.env.scene, self.obs, action
            ).move(budget)
        self.obs = obs
        self.steps += len(actions)
        self.done_flag = self.done_flag or (outcome == "done")
        return outcome, len(actions)

    def close(self):
        self.env._close_scene()

    # --- snapshots ---------------------------------------------------------------------------------------------
    def save(self):
        sc = self.env.scene
        sim = sc.sim
        return {
            "flat": np.array(sim.get_state().flatten(), copy=True),
            "grip": np.array(sc.robots[0].gripper.current_action, copy=True),
            "timestep": sc.env.timestep,
            "cur_time": getattr(sc.env, "cur_time", None),
            "obs": {
                k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.copy(v))
                for k, v in self.obs.items()
                if not k.endswith("_image")
            },
            "steps": self.steps,
            "done_flag": self.done_flag,
        }

    def restore(self, snap):
        sc = self.env.scene
        sim = sc.sim
        sim.set_state_from_flattened(snap["flat"])
        sim.forward()
        sc.robots[0].gripper.current_action = np.array(snap["grip"], copy=True)
        sc.env.timestep = snap["timestep"]
        if snap["cur_time"] is not None:
            sc.env.cur_time = snap["cur_time"]
        sc.env.done = False
        obs = dict(self.obs)
        obs.update(
            {
                k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v
                for k, v in snap["obs"].items()
            }
        )
        self.obs = obs
        self.steps, self.done_flag = snap["steps"], snap["done_flag"]


def move_to(arm, goal, width=0):
    """The action that moves the tool point from ``arm`` to ``goal`` (x, y, z in cm), gripper change ``width``."""
    return {
        "arm": {**ZERO, **{a: round(goal[a] - arm[a], 1) for a in "xyz"}},
        "gripper": {"width": width},
    }


def dist_xy(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])
