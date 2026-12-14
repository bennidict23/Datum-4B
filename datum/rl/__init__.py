"""Single-node reinforcement learning on a dedicated PEAR checkout."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ..sources import SOURCES, checkout
from .recipe import HERE, Recipe, revision, write_configs


def arguments(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="validate and print the recipe offline")
    mode.add_argument("--prepare", action="store_true", help="fetch and verify PEAR and verl only")
    mode.add_argument(
        "--install",
        action="store_true",
        help="build isolated Linux training and simulator environments",
    )
    parser.add_argument(
        "--work-dir", type=Path, default=Path(".datum-rl"), help="dedicated runtime directory"
    )
    parser.add_argument("--model", type=Path, help="merged Qwen3.5-4B SFT directory")
    parser.add_argument("--output", type=Path, help="run directory for checkpoints and exports")
    parser.add_argument(
        "--smoke", action="store_true", help="test two small updates with a restart"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run from its latest checkpoint",
    )


def source_hashes(root):
    names = [
        line[6:]
        for line in (HERE / "pear.patch").read_text().splitlines()
        if line.startswith("+++ b/")
    ]
    names.extend(
        [
            "pear/envs/libero/environment_prompt.md",
            "pear/envs/libero/configs/datum.yaml",
            "pear/agent_loop/datum.yaml",
            "pear/configs/base.yaml",
            "pear/configs/training.yaml",
            "pear/models/qwen3_5/config.yaml",
            "pear/agent_loop/episode.py",
            "pear/envs/tool.py",
        ]
    )
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def prepare(work: Path):
    """Never patch a user's existing simulator checkout or an unrelated directory."""
    root = work / "pear"
    if not work.exists():
        work.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work.parent) as tmp:
            staging = Path(tmp)
            src = staging / "pear"
            src.mkdir()
            checkout(src, "pear")
            subprocess.run(["git", "apply", str(HERE / "pear.patch")], cwd=src, check=True)
            write_configs(src)
            (staging / "sources.json").write_text(json.dumps(source_hashes(src), indent=2) + "\n")
            (staging / "recipe.sha256").write_text(revision() + "\n")
            staging.rename(work)
    verify(work)
    subprocess.run(["bash", "3rdparty/verl/scripts/checkout_verl.sh"], cwd=root, check=True)


def verify(work):
    root = work / "pear"
    marker = work / "recipe.sha256"
    if not marker.is_file() or marker.read_text().strip() != revision():
        raise ValueError(
            f"Missing or different RL runtime. Use --prepare with a new --work-dir: {work}"
        )
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if head != SOURCES["pear"][1]:
        raise ValueError("PEAR revision changed. Choose a new --work-dir.")
    if source_hashes(root) != json.loads((work / "sources.json").read_text()):
        raise ValueError("The RL runtime was modified. Select a new --work-dir.")
    subprocess.run(
        ["git", "apply", "-R", "--check", str(HERE / "pear.patch")], cwd=root, check=True
    )


def install(work):
    env = dict(os.environ, WORK_DIR=str(work))
    env.pop("PYTHONPATH", None)
    if env.get("NO_GPU"):
        raise ValueError(
            "Unset NO_GPU for the GPU installer. Use --prepare for source checks only."
        )
    for target in ("libero", "numactl", "verl"):
        subprocess.run(
            ["bash", "scripts/install.sh", target], cwd=work / "pear", env=env, check=True
        )
    (work / "installed.sha256").write_text(revision() + "\n")


def path(value):
    p = value.expanduser().resolve()
    if not re.fullmatch(r"[a-zA-Z0-9/_.-]+", str(p)):
        raise ValueError(
            f"Use a path with letters, digits, dots, underscores or hyphens for Hydra: {p}"
        )
    return p


def run(args):
    recipe = Recipe(args.smoke)
    if args.plan:
        print(json.dumps(recipe.describe(), indent=2))
        return
    work = path(args.work_dir)
    try:
        if args.prepare or args.install:
            if args.resume or args.output or args.model or args.smoke:
                raise ValueError(
                    "Keep source preparation and installation separate from training options."
                )
            if args.install and sys.platform != "linux":
                raise ValueError(
                    "Install the training stack on Linux. Use --prepare or --plan here."
                )
            prepare(work)
            if args.install:
                install(work)
            print(f"Prepared {work}")
            return
        if not args.model or not args.output:
            raise ValueError("Supply --model and --output to train, or use --plan.")
        if sys.platform != "linux":
            raise ValueError(
                "RL training requires Linux with CUDA. Use --plan to inspect the recipe."
            )
        verify(work)
        stamp = work / "installed.sha256"
        if not stamp.is_file() or stamp.read_text().strip() != revision():
            raise ValueError("Run datum rl --install with the same --work-dir first.")
        from .launch import train

        train(recipe, work, path(args.model), path(args.output), args.resume)
    except subprocess.CalledProcessError as exc:
        raise ValueError(
            f"RL command failed with exit code {exc.returncode}. See the preceding output and run logs."
        ) from exc
