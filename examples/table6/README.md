# Prompting Qwen3.8-27B on LIBERO

[Appendix A.2, Table 6](https://arxiv.org/abs/2612.35146) tests what a frozen
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0)
can do with additional information at inference time. All four rows use the
original checkpoint with no robot-specific training. The separate PEAR row
in the paper uses [PEAR LIBERO-only](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only/tree/63e96d966ad0af83f4eb63b79b94cadb06289bea)
with the default prompt.

Each link opens the **logged first input** for the same episode, LIBERO-Goal
task 6, trial 1 (zero-based). The task is to put the cream cheese in the bowl.

| Prompt | Control rules and examples | Object positions at every turn | Successes |
| --- | :---: | :---: | ---: |
| [Default](prompts/default.txt) | | | 1/120 |
| [Rules](prompts/rules.txt) | ✓ | | 20/120 |
| [Positions](prompts/positions.txt) | | ✓ | 40/120 |
| [Rules and Positions](prompts/rules_and_positions.txt) | ✓ | ✓ | 58/120 |

**Rules** adds camera scales, the wrist camera offset, table height, axis and
gripper conventions, and two worked examples to the system message.
**Positions** describes the coordinate frame in the system message and adds
an `objects` field to each observation. At reset and after every action, the
simulator transforms each object and fixture origin into the robot base frame
and rounds to 0.1 cm. These coordinates describe body origins, which can
differ from grasp points.

The files show the decoded input, including the chat template's reasoning
effort prefix and assistant header. The runner applies the template for you.
The labels `[agentview]` and `[wrist]` mark two 512 × 512 images. The simulator
supplies fresh images and state at each turn, and the model retains the
conversation history. The [PEAR patch](pear.patch) contains the prompt
definitions and observation code. The standard Datum-4B evaluator uses
different control instructions and decoding settings.

## Run the evaluation

From the Datum repository root, use a separate checkout of
[PEAR](https://github.com/mit-han-lab/PEAR/tree/faff47472fe2a4f66ed6503e9a711fa239ced223).
The patch adds the three prompt variants, selectable action parsing, and a
single-H200 evaluation profile. The upstream [license and notices](../../THIRD_PARTY_NOTICES.md#pear)
apply to the PEAR code and prompt text.

```bash
export PEAR_ROOT="$PWD/pear-table6"
git clone https://github.com/mit-han-lab/PEAR.git "$PEAR_ROOT"
git -C "$PEAR_ROOT" checkout faff47472fe2a4f66ed6503e9a711fa239ced223
git -C "$PEAR_ROOT" apply "$PWD/examples/table6/pear.patch"
```

Follow the pinned [PEAR installation guide](https://github.com/mit-han-lab/PEAR/blob/faff47472fe2a4f66ed6503e9a711fa239ced223/docs/getting_started/installation.md)
for Linux. Set `WORK_DIR` to an absolute path on a volume with space for the
model and environments. The `libero_run` installer downloads the base model
at the revision linked above.

```bash
export WORK_DIR="$PWD/pear-work"
(cd "$PEAR_ROOT" && bash scripts/install.sh libero_run)
```

Start one rollout node using [PEAR's evaluation setup](https://github.com/mit-han-lab/PEAR/blob/faff47472fe2a4f66ed6503e9a711fa239ced223/docs/getting_started/quickstart.md).
Use the patched checkout for both Ray and the driver. Keep the rollout node
running in a separate terminal. The paper used one H200 per job with 16
sessions and a 128 GB host cache. On a shared network, configure Ray token
authentication in both shells as described in PEAR's launcher.

```bash
(cd "$PEAR_ROOT" && bash scripts/start_ray_node.sh rollout)
```

In the driver terminal, from the Datum root with the same `PEAR_ROOT` and
`WORK_DIR`, run the following for all four conditions. To run only the combined
condition, keep just `rules_and_positions` in the loop.

```bash
export RAY_ADDRESS=auto GPU=h200_1
for condition in rules_and_positions default rules positions; do
  python3 examples/table6/run.py "$condition" \
    --pear "$PEAR_ROOT" --model "$WORK_DIR/models/Qwen3.8-27B" \
    --output "runs/table6/$condition" || break
done
```

For a configuration preview, this command needs only Python 3.10+ and works
without PEAR, Ray or model weights.

```bash
python3 examples/table6/run.py rules_and_positions --prepare-only --output runs/table6-preview
```

## Protocol and outputs

Each condition runs the same 40 tasks at trial indices 0, 1 and 2 with one
rollout per start. PEAR samples with temperature 1.0, top-p 0.95 and no top-k
filter. Individual outcomes can vary across runs.

The default `--parser paper` follows the original runs. Default uses strict
JSON parsing for all three trials. The other three conditions use strict
parsing for trial 0 and format repair for trials 1 and 2. Repair accepts
a missing closing Markdown fence, drops unknown action fields and fills
missing fields with zero. For a uniform parser across all conditions, pass
`--parser strict` or `--parser repair` to every run.

Use a fresh output directory. Each `trial*/` records its episode list, tool
config, parser mode and PEAR's `val_dumps/eval_0.jsonl`. The runner checks
for one result per start before writing counts by suite to `summary.json`.
