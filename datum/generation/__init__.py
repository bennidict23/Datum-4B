"""Generate supervised decisions with a privileged controller in LIBERO."""

import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from .render import render


def _episode(item):
    """Publish one complete shard at a time. Failures leave no partial training rows."""
    from .jobs import simulate

    job, output, single = item
    dest = output / "episodes" / job.key
    if dest.exists():
        return
    with TemporaryDirectory(dir=dest.parent) as folder:
        root = Path(folder)
        (root / "img").mkdir()
        rows, stats = simulate(job, folder, example=single)
        verified = [row for row in rows if row["verified"]]
        manifest = []
        for index, row in enumerate(verified):
            if not row.get("layout") or row["mode"] == "orig":
                raise ValueError(f"{job.key} returned an evaluation layout")
            # Physical records retain both the expert target and any action
            # executed instead. Only the target becomes the supervised answer.
            fields = (
                "suite",
                "task_id",
                "trial_id",
                "family",
                "chain",
                "chain_step",
                "phase",
                "instruction",
                "state",
                "label",
                "noise",
                "executed",
                "think",
                "verified",
                "verified_by",
            )
            example = {key: row.get(key) for key in fields}
            example["images"] = []
            for camera, src in zip(("agentview", "wrist"), row["images"], strict=True):
                name = f"{index:04d}_{camera}.png"
                Path(src).rename(root / name)
                example["images"].append(name)
            manifest.append(example)
        # Drop temporary images for states whose clean branch failed.
        for image in (root / "img").glob("*.png"):
            image.unlink()
        (root / "img").rmdir()
        info = {
            "candidates": len(rows),
            "kept": len(manifest),
            "skipped": [st["skip"] for st in stats if "skip" in st],
        }
        (root / "stats.json").write_text(json.dumps(info, indent=2) + "\n")
        with (root / "verified.jsonl").open("w") as stream:
            for example in manifest:
                print(json.dumps(example, allow_nan=False), file=stream)
        root.rename(dest)


def _bucket(row):
    if row["suite"] != "libero_90":
        return row["suite"]
    if row["family"] in ("drawer_open", "drawer_close", "knob", "push"):
        return "libero_goal"
    return "libero_10"


def balance(rows):
    """The four suites contribute equally, with at most two copies of each row."""
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[_bucket(row)].append(index)
    from ..libero import BUDGETS

    if set(groups) != set(BUDGETS):
        raise ValueError(f"Incomplete suite coverage: {sorted(groups)}")
    sizes = list(map(len, groups.values()))
    target = min(max(sizes), 2 * min(sizes))
    rng = random.Random(2)
    result = []
    # Preserve the sampler's original order (goal, libero_10, object, spatial).
    for key in ("libero_goal", "libero_10", "libero_object", "libero_spatial"):
        pool = groups[key]
        if target <= len(pool):
            result.extend(rng.sample(pool, target))
        else:
            copies, rem = divmod(target, len(pool))
            result.extend(pool * copies + rng.sample(pool, rem))
    rng.shuffle(result)
    return result


def assemble(output, jobs, full):
    """Use submission order so worker scheduling never affects convention draws."""
    rows = []
    empty = []
    candidates = 0
    for job in jobs:
        directory = Path("episodes") / job.key
        folder = output / directory
        info = json.loads((folder / "stats.json").read_text())
        candidates += info["candidates"]
        start = len(rows)
        with (folder / "verified.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                paths = [directory / name for name in row["images"]]
                if not all((output / p).is_file() for p in paths):
                    raise ValueError(f"Missing image in {directory}")
                row["images"] = [p.as_posix() for p in paths]
                rows.append(row)
        if len(rows) - start != info["kept"]:
            raise ValueError(f"Incomplete records in {directory}")
        if not info["kept"]:
            empty.append(job.key)
    if not rows:
        raise ValueError("No verified decisions. Check the per-episode stats.")
    selected = balance(rows) if full else range(len(rows))
    with TemporaryDirectory(dir=output) as folder:
        temp = Path(folder)
        with (temp / "physical.jsonl").open("w") as raw, (temp / "train.jsonl").open("w") as train:
            for index, i in enumerate(selected):
                row = rows[i]
                print(json.dumps(row, allow_nan=False), file=raw)
                print(json.dumps(render(row, index), allow_nan=False), file=train)
        summary = {
            "jobs": len(jobs),
            "empty_jobs": empty,
            "candidates": candidates,
            "verified": len(rows),
            "unverified": candidates - len(rows),
            "training_rows": len(selected),
            "by_suite": dict(Counter(_bucket(rows[i]) for i in selected)),
        }
        (temp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        for name in ("physical.jsonl", "train.jsonl", "summary.json"):
            (temp / name).replace(output / name)
    print(
        f"{len(rows)} verified decisions, {len(selected)} training rows in {output / 'train.jsonl'}"
    )


def _version(recipe):
    digest = hashlib.sha256()
    root = Path(__file__).parent
    for file in sorted(root.glob("*.py")) + [
        root / "positions.json.gz",
        root.parent / "libero_prompt.txt",
    ]:
        digest.update(file.read_bytes())
    return {"recipe": recipe, "generator": digest.hexdigest()}


def run(args):
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "osmesa")
    from ..libero import configured, sources

    full = args.recipe == "full"
    if not full and args.workers != 1:
        raise ValueError("--workers applies only to --recipe full")
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(f"choose a new directory or use --resume: {output}")
    signature = _version(args.recipe)
    marker = output / "recipe.json"
    if args.resume and (not marker.is_file() or json.loads(marker.read_text()) != signature):
        raise ValueError("Cannot resume with a missing or different generation recipe")
    root = args.sources.expanduser().resolve()
    sources(root, args.fetch)
    with configured(root):
        from .jobs import plan

        jobs = list(plan(args.recipe))
        if len({j.key for j in jobs}) != len(jobs):
            raise ValueError("Duplicate simulation job")
        if not args.resume:
            output.mkdir(parents=True, exist_ok=False)
            marker.write_text(json.dumps(signature, indent=2) + "\n")
        (output / "episodes").mkdir(exist_ok=True)
        pending = [j for j in jobs if not (output / "episodes" / j.key).exists()]
        print(f"{len(pending)} of {len(jobs)} simulation jobs pending", flush=True)
        work = zip(pending, repeat(output), repeat(not full))
        if args.workers == 1:
            for i, item in enumerate(work, 1):
                print(f"[{i}/{len(pending)}] {item[0].key}", flush=True)
                _episode(item)
        elif pending:
            # Spawn fresh rendering contexts. Each child inherits the temporary
            # LIBERO configuration and the two pinned source directories.
            with get_context("spawn").Pool(args.workers, maxtasksperchild=16) as pool:
                for i, _ in enumerate(pool.imap_unordered(_episode, work), 1):
                    if i % 10 == 0 or i == len(pending):
                        print(f"[{i}/{len(pending)}] completed", flush=True)
        assemble(output, jobs, full)
