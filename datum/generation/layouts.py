"""Sample object layouts and check visibility and post-settling drift."""

import math

import numpy as np

SETTLE_STEP_N = 40
DRIFT_CM, DRIFT_Z_CM = 1.5, 1.5
X_RANGE, Y_RANGE = (30.0, 80.0), (-40.0, 40.0)  # reach limits of the region (base frame, cm)
MARGIN_CM = (
    8.0  # the region: the initial objects' x/y extent grown by this, inside the reach limits
)
GAP_CM = 1.0
RADIUS_SCALE = 0.6  # geom bounding spheres overstate footprints (a bowl 8.5 cm); real overlaps fail the settle check
VIEW_MARGIN_PX = 24  # every object's origin must project this far inside the agentview frame


def _base(scene):
    from pear.envs.libero.controller import MotionController

    return MotionController._base(scene)


def positions(scene):
    """Movable objects' origins in the base frame (cm)."""
    problem = scene.env
    data = problem.sim.data
    base_pos, base_rot = _base(scene)
    out = {}
    for name in problem.objects_dict:
        local = base_rot.T @ (data.body_xpos[problem.obj_body_id[name]] - base_pos) * 100.0
        out[name] = {"x": float(local[0]), "y": float(local[1]), "z": float(local[2])}
    return out


def radius(scene, name):
    """Horizontal radius (cm) of the object's geoms around its origin (bounding spheres, conservative)."""
    problem = scene.env
    model, data = problem.sim.model, problem.sim.data
    root = problem.obj_body_id[name]
    bodies = {b for b in range(model.nbody) if b == root or _is_descendant(model, b, root)}
    origin = data.body_xpos[root]
    r = 0.0
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in bodies:
            c = data.geom_xpos[g]
            r = max(r, math.hypot(c[0] - origin[0], c[1] - origin[1]) + float(model.geom_rbound[g]))
    return r * 100.0 * RADIUS_SCALE


def _is_descendant(model, b, root):
    while b > 0:
        b = model.body_parentid[b]
        if b == root:
            return True
    return False


def apply_layout(scene, layout, settle=True):
    """Moves the layout's objects (scene open, not stepped since) and settles; returns the movable objects' positions
    before the move (base frame, cm)."""
    problem = scene.env
    sim = problem.sim
    base_pos, base_rot = _base(scene)
    before = positions(scene)
    for name, spot in layout.items():
        joint = problem.objects_dict[name].joints[-1]
        q = sim.data.get_joint_qpos(joint).copy()
        world = base_pos + base_rot @ (
            np.array([spot["x"], spot["y"], before[name]["z"] + 0.5]) / 100.0
        )
        half = spot.get("yaw", 0.0) / 2.0
        qz = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])  # (w, x, y, z) about world z
        q[:3] = world
        q[3:] = _quat_mul(qz, q[3:])
        sim.data.set_joint_qpos(joint, q)
        sim.data.set_joint_qvel(problem.objects_dict[name].joints[-1], np.zeros(6))
    sim.forward()
    return before


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def drift(scene, layout, before, after):
    """Largest x/y and z drift (cm) of the layout's objects from where they were put, and of the others from where
    they were."""
    dxy = dz = 0.0
    for name, p in after.items():
        want = layout.get(name, before[name])
        dxy = max(dxy, math.hypot(p["x"] - want["x"], p["y"] - want["y"]))
        dz = max(dz, abs(p["z"] - (before[name]["z"] + (0.5 if name in layout else 0.0))))
    return dxy, dz


def propose(rng, objs, radii, mode):
    """A candidate layout for the objects in ``objs`` (positions) with x/y footprints ``radii``: "perm" puts each on
    another one's spot (a random permutation) plus up to 5 cm of jitter; "random" anywhere in the region."""
    xs, ys = [p["x"] for p in objs.values()], [p["y"] for p in objs.values()]
    x_lo, x_hi = max(X_RANGE[0], min(xs) - MARGIN_CM), min(X_RANGE[1], max(xs) + MARGIN_CM)
    y_lo, y_hi = max(Y_RANGE[0], min(ys) - MARGIN_CM), min(Y_RANGE[1], max(ys) + MARGIN_CM)
    names = list(objs)
    spots = [objs[n] for n in names]
    rng.shuffle(spots)
    layout = {}
    for name, spot in zip(names, spots):
        for _ in range(50):
            if mode == "perm":
                r, a = 5.0 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
                x, y = spot["x"] + r * math.cos(a), spot["y"] + r * math.sin(a)
            else:
                x, y = rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)
            if all(
                math.hypot(x - q["x"], y - q["y"]) >= radii[name] + radii[o] + GAP_CM
                for o, q in layout.items()
            ):
                layout[name] = {
                    "x": round(x, 1),
                    "y": round(y, 1),
                    "yaw": round(rng.uniform(-math.pi, math.pi), 2),
                }
                break
        else:
            return None
    return layout


def visible(scene, frame_px=512):
    """Whether every movable object's origin projects inside the agentview frame (VIEW_MARGIN_PX from its edges).
    Pinhole projection from MuJoCo's camera (its frame: x right, y up, looking along -z); flips of the image do not
    matter for a symmetric margin."""
    problem = scene.env
    model, data = problem.sim.model, problem.sim.data
    cam = model.camera_name2id("agentview")
    f = 0.5 * frame_px / math.tan(math.radians(float(model.cam_fovy[cam])) / 2.0)
    pos, rot = data.cam_xpos[cam], data.cam_xmat[cam].reshape(3, 3)
    for name in problem.objects_dict:
        x, y, z = rot.T @ (data.body_xpos[problem.obj_body_id[name]] - pos)
        if z >= 0:  # behind the camera
            return False
        col, row = frame_px / 2 + f * x / -z, frame_px / 2 - f * y / -z
        if not (
            VIEW_MARGIN_PX <= col <= frame_px - VIEW_MARGIN_PX
            and VIEW_MARGIN_PX <= row <= frame_px - VIEW_MARGIN_PX
        ):
            return False
    return True
