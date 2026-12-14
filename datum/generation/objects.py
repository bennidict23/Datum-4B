"""Targets, receptacles and randomized initial tool poses."""

import math

TARGETS = {
    ("libero_10", 3): "akita_black_bowl_1",
    ("libero_10", 5): "black_book_1",
    ("libero_10", 9): "white_yellow_mug_1",
    ("libero_goal", 1): "akita_black_bowl_1",
    ("libero_goal", 2): "wine_bottle_1",
    ("libero_goal", 4): "akita_black_bowl_1",
    ("libero_goal", 8): "akita_black_bowl_1",
    **{
        ("libero_object", t): o
        for t, o in [
            (0, "alphabet_soup_1"),
            (1, "cream_cheese_1"),
            (2, "salad_dressing_1"),
            (3, "bbq_sauce_1"),
            (4, "ketchup_1"),
            (6, "butter_1"),
            (7, "milk_1"),
            (8, "chocolate_pudding_1"),
            (9, "orange_juice_1"),
        ]
    },
    **{("libero_spatial", t): "akita_black_bowl_1" for t in (0, 1, 2, 3, 4, 6, 7, 8, 9)},
}
HELD_OUT = {
    ("libero_10", 9),
    ("libero_goal", 4),
    ("libero_goal", 8),
    ("libero_object", 8),
    ("libero_object", 9),
    ("libero_spatial", 8),
    ("libero_spatial", 9),
}
TASKS = sorted(k for k in TARGETS if k not in HELD_OUT and k != ("libero_goal", 1))
TRIALS = range(10, 50)
RECEPTACLES = {"basket": "in", "plate": "on", "caddy": "in", "tray": "on"}
NAMES = {
    "akita_black_bowl": "black bowl",
    "glazed_rim_porcelain_ramekin": "ramekin",
    "cookies": "cookie box",
    "white_yellow_mug": "yellow and white mug",
    "porcelain_mug": "white mug",
    "black_book": "book",
    "desk_caddy": "caddy",
    "new_salad_dressing": "salad dressing",
}
TWIN_MARGIN_CM = 5.0
# the held-out tasks' targets that are not also training targets never become targets here (they stay in scenes as
# distractors), so object/8, object/9 and libero_10/9 test objects the model was never taught to find
HELD_OUT_KINDS = {"white_yellow_mug", "chocolate_pudding", "orange_juice"}


def kind(name):
    return "_".join(w for w in name.split("_") if not w.isdigit())


def say(name):
    k = kind(name)
    return NAMES.get(k, k.replace("_", " "))


def receptacle(name):
    return next((prep for r, prep in RECEPTACLES.items() if r in name), None)


def describe(target, objects):
    """How the instruction names ``target``, or None if it cannot be told apart from a twin."""
    twins = [o for o in objects if o != target and kind(o) == kind(target)]
    if not twins:
        return say(target)
    others = [o for o in objects if kind(o) != kind(target)]
    t = objects[target]
    best, margin = None, TWIN_MARGIN_CM
    for o in others:
        d_t = math.dist([t["x"], t["y"]], [objects[o]["x"], objects[o]["y"]])
        d_w = min(
            math.dist([objects[w]["x"], objects[w]["y"]], [objects[o]["x"], objects[o]["y"]])
            for w in twins
        )
        if d_w - d_t > margin:
            best, margin = o, d_w - d_t
    return None if best is None else f"{say(target)} next to the {say(best)}"


def sample_move(rng, arm, objects, target):
    """A random commanded move of the tool point (cm): near the target (25 cm, or 8 cm), near another object, or
    anywhere over the table; never below 3 cm above the chosen object's origin. Gripper open."""
    u = rng.random()
    if u < 0.45:
        ref, reach = objects[target], 25.0
    elif u < 0.7:
        ref, reach = objects[target], 8.0
    elif u < 0.9:
        ref, reach = objects[rng.choice(list(objects))], 25.0
    else:
        ref, reach = {"x": rng.uniform(35, 75), "y": rng.uniform(-35, 35), "z": 0.0}, 25.0
    r, a = reach * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
    gx, gy = ref["x"] + r * math.cos(a), ref["y"] + r * math.sin(a)
    gz = rng.uniform(max(ref["z"] + 3.0, 2.0), 32.0)
    move = {
        "x": round(gx - arm["x"], 1),
        "y": round(gy - arm["y"], 1),
        "z": round(gz - arm["z"], 1),
        "roll": 0,
        "pitch": 0,
        "yaw": 0,
    }
    return {"arm": move, "gripper": {"width": 0}}


_MOVABLE = {}


def _movable_names(env):
    """The scene's movable objects (LIBERO's objects_dict), read once per task."""
    key = (env.suite, env.task_id)
    if key not in _MOVABLE:
        env._open_scene()
        try:
            _MOVABLE[key] = set(env.scene.env.objects_dict)
        finally:
            env._close_scene()
    return _MOVABLE[key]
