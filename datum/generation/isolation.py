"""Check settled positions against the archived LIBERO starts in the base frame, in cm."""

import gzip
import json
import math
from importlib.resources import files

REJECT_CM = 2.0


def kind(name):
    return "_".join(w for w in name.split("_") if not w.isdigit())


class Rule:
    def __init__(self):
        data = files(__package__).joinpath("positions.json.gz").read_bytes()
        tables = json.loads(gzip.decompress(data))
        self.groups = {}
        if len(tables) != 70 or any(len(v) != 50 for v in tables.values()):
            raise ValueError("Incomplete LIBERO reference positions")
        for key, trials in tables.items():
            for tr, objs in enumerate(trials):
                self.groups.setdefault(frozenset(objs), []).append((key, tr, objs))

    def inits(self, names):
        return self.groups.get(frozenset(names), [])

    def match(self, positions):
        """The (task key, trial) of the first initial state that every object of `positions` ({name: {x, y, z}}, the
        scene's movable objects after the layout settled) lies within REJECT_CM of (same kind), else None."""
        names = list(positions)
        if not names or not self.known(names):
            raise ValueError(f"Missing reference layouts for object set {sorted(names)}")
        if not all(math.isfinite(p[axis]) for p in positions.values() for axis in "xyz"):
            raise ValueError("Non-finite position after settling")
        for key, tr, init in self.inits(names):
            ok = True
            for n in names:
                p = positions[n]
                d = min(
                    (
                        math.dist((p["x"], p["y"], p["z"]), q)
                        for m, q in init.items()
                        if kind(m) == kind(n)
                    ),
                    default=1e9,
                )
                if d > REJECT_CM:
                    ok = False
                    break
            if ok:
                return key, tr
        return None

    def known(self, names):
        return bool(self.inits(names))
