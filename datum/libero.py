"""Local LIBERO runner. Keep simulator internals on the environment side."""

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from PIL import Image

from .protocol import Example, observation, parse_action
from .sources import sources

BUDGETS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


@contextmanager
def configured(root: Path):
    """Give LIBERO a temporary config without changing the user's installation."""
    base = root / "libero" / "libero" / "libero"
    previous = os.environ.get("LIBERO_CONFIG_PATH")
    with TemporaryDirectory() as folder:
        paths = {
            "benchmark_root": str(base),
            "assets": str(base / "assets"),
            "bddl_files": str(base / "bddl_files"),
            "init_states": str(base / "init_files"),
            "datasets": folder,
        }
        (Path(folder) / "config.yaml").write_text(yaml.safe_dump(paths))
        os.environ["LIBERO_CONFIG_PATH"] = folder
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("LIBERO_CONFIG_PATH", None)
            else:
                os.environ["LIBERO_CONFIG_PATH"] = previous


def starts(benchmark, task):
    # The pinned LIBERO starts contain NumPy arrays serialized with PyTorch.
    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
        ]
    ):
        return benchmark.get_task_init_states(task)


def frames(obs):
    return [
        Image.fromarray(np.ascontiguousarray(obs[key][::-1, ::-1]))
        for key in ("agentview_image", "robot0_eye_in_hand_image")
    ]


def episode(benchmark, task, initial, budget, policy, folder=None):
    """A policy sees only the instruction, proprioception and current two images."""
    from libero.libero.envs import OffScreenRenderEnv
    from pear.envs.libero.controller import MotionController

    instruction = re.sub(
        r"\b(left|right)\b",
        lambda m: "left" if m[0] == "right" else "right",
        str(benchmark.get_task(task).language),
    )
    scene = OffScreenRenderEnv(
        bddl_file_name=benchmark.get_task_bddl_file_path(task),
        camera_heights=512,
        camera_widths=512,
        hard_reset=False,
    )
    writer = None
    try:
        scene.seed(7)
        scene.reset()
        scene.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = scene.step([0.0] * 6 + [-1.0])
        if folder:
            names = ["agentview.png", "wrist.png"]
            for img, name in zip(frames(obs), names):
                img.save(folder / name)
            row = {
                "instruction": instruction,
                "state": MotionController.state(scene, obs),
                "images": names,
            }
            (folder / "observation.jsonl").write_text(json.dumps(row) + "\n")
            if policy is None:
                return {"status": "reset", "instruction": instruction}
            import imageio.v2 as imageio

            writer = imageio.get_writer(folder / "decisions.mp4", fps=2, codec="libx264")
        steps, log, reason = 0, [], "budget"
        while steps < budget:
            images = frames(obs)
            if writer is not None:
                writer.append_data(np.hstack(images))
            state = MotionController.state(scene, obs)
            answer = policy(instruction, state, images)
            record = {"state": state, "answer": answer}
            log.append(record)
            try:
                action = parse_action(answer, repair=True)
            except ValueError:
                reason = "invalid_action"
                break
            obs, native, rewards, done, outcome = MotionController(scene, obs, action).move(
                budget - steps
            )
            steps += len(native)
            record.update(command=action, outcome=outcome, steps=len(native))
            if done:
                reason = "success" if any(r > 0 for r in rewards) else "budget"
                break
        if writer is not None:
            writer.append_data(np.hstack(frames(obs)))
            (folder / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in log))
        return {"status": reason, "success": reason == "success", "steps": steps, "turns": len(log)}
    finally:
        if writer is not None:
            writer.close()
        scene.close()


def run(args):
    if args.all and not args.model:
        raise ValueError("--all requires --model")
    if args.output.exists():
        raise FileExistsError(f"choose a new output directory: {args.output}")
    root = args.sources.expanduser().resolve()
    sources(root, args.fetch)
    policy = None
    if args.model:
        from .qwen import decoding_options, generate, load

        decoding = args.decoding or ("sample" if args.all else "greedy")
        model, processor = load(
            args.model, torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        model.eval()
        if decoding == "sample":
            torch.manual_seed(args.seed)

        def policy(instruction, state, images):
            system, content = observation(instruction, state)
            return generate(
                model,
                processor,
                Example(system, content, ()),
                args.max_tokens,
                frames=images,
                decoding=decoding,
            )

    with configured(root):
        from libero.libero.benchmark import get_benchmark_dict

        args.output.mkdir(parents=True, exist_ok=False)
        suites = BUDGETS if args.all else [args.suite]
        solved = count = 0
        scores = {}
        with (args.output / "episodes.jsonl").open("x") as log:
            for suite in suites:
                benchmark = get_benchmark_dict()[suite]()
                score = {"solved": 0, "episodes": 0}
                for task in range(10) if args.all else [args.task]:
                    initial = starts(benchmark, task)
                    for trial in range(50) if args.all else [args.trial]:
                        result = episode(
                            benchmark,
                            task,
                            initial[trial],
                            BUDGETS[suite],
                            policy,
                            None if args.all else args.output,
                        )
                        row = dict(suite=suite, task=task, trial=trial, **result)
                        print(json.dumps(row), file=log, flush=True)
                        print(row, flush=True)
                        if policy is not None:
                            score["episodes"] += 1
                            score["solved"] += int(result["success"])
                scores[suite] = score
                solved += score["solved"]
                count += score["episodes"]
        if args.model:
            summary = {"solved": solved, "episodes": count, "suites": scores}
            summary["decoding"] = {"mode": decoding, **decoding_options(decoding)}
            if decoding == "sample":
                summary["decoding"]["seed"] = args.seed
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"Solved {solved}/{count} episodes")
