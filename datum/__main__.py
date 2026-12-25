"""Command line entry point. Inspection needs only Python."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path

from .data import read_jsonl
from .protocol import convert, parse_action


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected an integer of at least one")
    return n


def positive_float(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return n


def get_example(args):
    records = read_jsonl(args.data, convert)
    example = next(islice(records, args.row - 1, args.row), None)
    if example is None:
        raise ValueError(f"record {args.row} not found")
    for path in example.images:
        if not path.is_file():
            raise FileNotFoundError(path)
    return example


def inspect(args):
    example = get_example(args)
    if args.full:
        print(example.system)
    print("Observation")
    images = iter(example.images)
    for block in example.content:
        if block["type"] == "image":
            print(" ", next(images).name)
        else:
            print(block["text"])
    if example.answer:
        print("\nSupervised target (withheld at inference)")
        print(example.answer)


def predict(args):
    import torch

    from .qwen import generate, load

    example = get_example(args)
    model, processor = load(
        args.model, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    text = generate(model.eval(), processor, example, args.max_tokens)
    if args.raw:
        print(text)
    else:
        print(json.dumps(parse_action(text), indent=2))


def main():
    parser = argparse.ArgumentParser(prog="datum", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("inspect", "View an observation and its target"),
        ("predict", "Predict one action without executing it"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("data", type=Path, help="JSONL manifest")
        command.add_argument("--row", type=positive, default=1, help="one-based example number")
        if name == "inspect":
            command.add_argument("--full", action="store_true", help="include the control manual")
        else:
            command.add_argument(
                "--model", required=True, help="merged checkpoint directory or model ID"
            )
            command.add_argument("--max-tokens", type=positive, default=2048)
            command.add_argument("--raw", action="store_true", help="print the unparsed completion")

    sft = commands.add_parser("sft", help="Train a Qwen 3.5 LoRA and export a merged checkpoint")
    sft.add_argument("data", type=Path, help="robot JSONL manifest")
    sft.add_argument("--base", default="Qwen/Qwen3.5-4B")
    sft.add_argument("--output", type=Path, required=True, help="new directory")
    sft.add_argument("--replay", type=Path, help="optional JSONL with general examples")
    sft.add_argument("--replay-fraction", type=float, default=0.0)
    sft.add_argument("--global-batch", type=positive, default=16)
    sft.add_argument("--epochs", type=positive_float, default=1.5165)
    sft.add_argument("--rank", type=positive, default=64, help="LoRA rank (alpha = twice the rank)")
    sft.add_argument("--lr", type=positive_float, default=5e-5)
    sft.add_argument("--seed", type=int, default=0)
    sft.add_argument("--max-steps", type=positive, help="stop after at most this many updates")

    generate = commands.add_parser("generate", help="Generate supervised examples in LIBERO")
    generate.add_argument(
        "--recipe",
        default="recovery",
        choices=(
            "recovery",
            "drawer_open",
            "drawer_close",
            "knob",
            "push",
            "door_close",
            "two_step",
            "full",
        ),
        help="one example rollout, or the complete robot-data recipe",
    )
    generate.add_argument(
        "--workers", type=positive, default=1, help="CPU workers for the full recipe"
    )
    generate.add_argument(
        "--resume", action="store_true", help="reuse completed jobs in the output directory"
    )
    sim = commands.add_parser("libero", help="Capture an observation or run a simulated episode")
    for command in (generate, sim):
        command.add_argument("--sources", type=Path, default=Path.home() / ".cache" / "datum")
        command.add_argument(
            "--fetch", action="store_true", help="fetch pinned LIBERO and PEAR source checkouts"
        )
        command.add_argument(
            "--output", type=Path, required=True, help="new directory for this run"
        )
    sim.add_argument("--model", help="merged checkpoint, omit to only reset the simulator")
    sim.add_argument(
        "--suite",
        default="libero_object",
        choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
    )
    sim.add_argument("--task", type=int, choices=range(10), default=8)
    sim.add_argument("--trial", type=int, choices=range(50), default=0, metavar="0-49")
    sim.add_argument("--max-tokens", type=positive, default=2048)
    sim.add_argument(
        "--decoding",
        choices=("sample", "greedy"),
        help="sample as in the paper (default with --all) or use greedy decoding (single episode)",
    )
    sim.add_argument("--seed", type=int, default=0, help="PyTorch seed for sampled decoding")
    sim.add_argument(
        "--all", action="store_true", help="run the 2,000 standard starts without videos"
    )

    from . import replay, rl

    replay.arguments(
        commands.add_parser("replay", help="Let a model answer general questions for its own SFT")
    )
    rl.arguments(commands.add_parser("rl", help="Train from a merged SFT checkpoint with PEAR"))
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            inspect(args)
        elif args.command == "predict":
            predict(args)
        elif args.command == "rl":
            rl.run(args)
        elif args.command == "replay":
            replay.run(args)
        elif args.command == "generate":
            from .generation import run

            run(args)
        elif args.command == "libero":
            from .libero import run

            run(args)
        else:
            from .sft import train

            train(args)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
