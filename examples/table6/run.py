"""Run one Appendix A.2 condition on the three LIBERO starts per task."""

import argparse
import json
import os
import subprocess
from pathlib import Path

REVISION = "faff47472fe2a4f66ed6503e9a711fa239ced223"
SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
ENVS = {
    "default": "env.LiberoEnv",
    "rules": "table6.LiberoEnvConventions",
    "positions": "table6.LiberoEnvOracleObjects",
    "rules_and_positions": "table6.LiberoEnvConventionsOracleObjects",
}


def prepare(folder, condition, trial, parser):
    """The episode file and tool config must select the same environment."""
    folder.mkdir(parents=True, exist_ok=False)
    name = "pear.envs.libero." + ENVS[condition]
    episodes = {
        "env_class": name,
        "data_source": "suite",
        "env": {"suite": SUITES, "task_id": "0-9", "trial_id": str(trial)},
    }
    (folder / "episodes.json").write_text(json.dumps(episodes, indent=2) + "\n")
    (folder / "tool.yaml").write_text(
        "tools:\n"
        "  - class_name: pear.envs.tool.EnvironmentTool\n"
        "    config:\n"
        "      type: native\n"
        f"      env_class: {name}\n"
        "      log_dir: ${oc.env:PEAR_LOG_DIR}\n"
    )
    if parser == "paper":
        parser = "strict" if condition == "default" or trial == 0 else "repair"
    (folder / "parser.txt").write_text(parser + "\n")
    return parser


def evaluate(root, model, folder, parser):
    env = dict(
        os.environ,
        GPU=os.environ.get("GPU", "h200_1"),
        ROLLOUT_NNODES="1",
        MODEL=str(model),
        MODEL_FILE=str(root / "examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh"),
        RUN=str(folder),
        EVAL_STEP="0",
        N="1",
        MAX_PROMPT="4096",
        MAX_RESPONSE="256000",
        EPISODES=str(folder / "episodes.json"),
        TOOL_CONFIG=str(folder / "tool.yaml"),
        DATUM_PARSER=parser,
    )
    subprocess.run(["bash", "examples/eval/eval_libero.sh"], cwd=root, env=env, check=True)


def summarize(output):
    """Require one binary outcome for every (suite, task, trial)."""
    totals = {suite: 0 for suite in SUITES}
    for trial in range(3):
        path = output / f"trial{trial}" / "val_dumps" / "eval_0.jsonl"
        pending = {(suite, task, trial) for suite in SUITES for task in range(10)}
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                env = row["extra_fields"]["episode"]["env"]
                key = (env["suite"], int(env["task_id"]), int(env["trial_id"]))
                if key not in pending or row["score"] not in (0, 1):
                    raise ValueError(f"Unexpected, repeated or invalid result for {key} in {path}")
                pending.remove(key)
                totals[key[0]] += int(row["score"])
        if pending:
            raise ValueError(f"Missing {len(pending)} episodes in {path}")
    return {"successes": sum(totals.values()), "episodes": 120, "successes_by_suite": totals}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition", choices=ENVS)
    p.add_argument("--output", required=True, type=Path, help="new directory for this condition")
    p.add_argument("--pear", type=Path, help="patched PEAR checkout")
    p.add_argument("--model", type=Path, help="local checkpoint directory")
    p.add_argument("--parser", choices=["paper", "strict", "repair"], default="paper")
    p.add_argument("--prepare-only", action="store_true", help="write configs without a model or Ray")
    args = p.parse_args()
    if not args.prepare_only:
        if not args.pear or not args.model or not args.model.is_dir():
            p.error("provide --pear and an existing --model directory")
        root = args.pear.resolve()
        if not (root / "pear/envs/libero/table6.py").is_file():
            p.error("apply pear.patch to the PEAR checkout first")
        if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != REVISION:
            p.error(f"expected PEAR at {REVISION}")
        if not os.environ.get("WORK_DIR"):
            p.error("set WORK_DIR to the absolute path of the PEAR installation")
    output = args.output.resolve()
    if output.exists():
        p.error(f"choose a new output directory, {output} already exists")
    for trial in range(3):
        folder = output / f"trial{trial}"
        parser = prepare(folder, args.condition, trial, args.parser)
        print(f"{args.condition} trial {trial} ({parser}) -> {folder}", flush=True)
        if not args.prepare_only:
            evaluate(root, args.model.resolve(), folder, parser)
    if not args.prepare_only:
        result = summarize(output)
        result.update(condition=args.condition, parser=args.parser, checkpoint=args.model.name)
        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{result['successes']}/120", result["successes_by_suite"])


if __name__ == "__main__":
    main()
