# Datum-4B · Before Scaling RL

How far can a general-purpose vision-language model get with supervision from a simulator? Datum learns to control a robot by writing one motion command at a time. At inference it sees the task, a short control manual, the robot state and two camera views.

Generate robot training data in LIBERO, fine-tune Qwen3.5 and run the resulting agent in simulation. The generator uses scripted skills and simulator state. It needs no model weights or recorded demonstrations. [Reinforcement learning](#continue-from-sft-with-rl) is optional and uses a separate environment. This preview does not include the paper checkpoints or archived datasets.

## Start with a missed grasp

The gripper closed 3 cm away from the intended grasp point. The fingers are nearly touching, and the pudding is still on the table. What should the robot do next?

| Third-person camera | Wrist camera |
|:---:|:---:|
| ![Tabletop with the basket and pudding](examples/recovery/agentview.png) | ![Wrist view after the failed grasp](examples/recovery/wrist.png) |

From the repository root, inspect the example with Python alone.

```bash
python -m datum inspect examples/recovery/train.jsonl
```

The target opens the gripper and raises it 5 cm to make room for another attempt. The simulator supplies the target during training. To see exactly what the model receives before it predicts, add `--full` and read everything above **Supervised target**.

## Install

Use Python 3.12 and Git. For data generation alone, install `.[sim]`. For training on your own data, `.[train]` is enough.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[train,sim]'
```

## Generate the missed grasp

Run the example from scratch on CPU. The first run fetches pinned [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [PEAR](https://github.com/mit-han-lab/pear) sources into `~/.cache/datum`. On Linux, the generator defaults to OSMesa for headless rendering. Install the system OSMesa library or set `MUJOCO_GL=egl` on a host with EGL.

```bash
datum generate --fetch --output runs/recovery
datum inspect runs/recovery/train.jsonl --row 4 --full
```

At decision 3 the script deliberately misses the grasp. Decision 4 teaches the recovery. Compare the two rows in `physical.jsonl` to see the intended command (`label`) and what the simulator actually did (`executed`). Only verified decisions enter `train.jsonl`. Each answer follows the control manual shown to the model, so the same motion can have different numerical representations.

To try a different skill, see `datum generate --help`. For the full robot dataset, run

```bash
datum generate --fetch --recipe full --workers 8 --output data/robot
```

The paper run used about 415 CPU core-hours for data generation. Start with the single example above. To continue an interrupted run, repeat the full command with `--resume`. The generator checks the recipe and reuses completed jobs. See `summary.json` for verification counts and the final mix.

The full recipe filters settled layouts against 3,500 reference starts, balances the four suites, then samples a control manual for each training row. It keeps the standard manual with probability 0.25. The remaining draws vary conventions such as the coordinate frame, angle units and field names. Jobs are assembled in a fixed order across workers. The regenerated rows can differ from the historical run.

## Train an agent

The generated `train.jsonl` is ready for SFT. To bring your own examples, use one JSON object per decision as in [train.jsonl](examples/recovery/train.jsonl). Image paths resolve relative to their JSONL file.

| Field | Meaning |
|---|---|
| `instruction` | Task description |
| `images` | Third-person and wrist frames, in that order |
| `state` | Current arm pose and finger gap in cm and radians |
| `label` | Relative arm motion and gripper change. Positive opens, negative closes, zero holds. |
| `think` | Optional explanation supervised alongside the command |

For a different camera setup or action vocabulary, supply your own `system`, ordered `prompt` blocks, `images` and text `answer`. Each `{"type":"image"}` consumes the next frame. Text blocks use `{"type":"text","text":"..."}`. The training loss covers the answer and end token. Keep privileged information out of the prompt. The built-in LIBERO runner expects the standard two-view convention.

First check the training setup with a single update. This downloads [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) unless you supply a local checkpoint with `--base`. The resulting model is only for testing the pipeline.

```bash
datum sft examples/recovery/train.jsonl --global-batch 1 --max-steps 1 --output runs/check
datum predict examples/recovery/train.jsonl --model runs/check --raw
```

For a full run, pass the generated manifest or your own. Each process handles one example per forward pass and accumulates gradients to a global batch of 16. Training updates LoRA adapters on the vision and language layers and saves a merged checkpoint.

```bash
datum sft data/robot/train.jsonl --output runs/agent
```

General replay is optional. The paper uses 98,832 robot examples and 42,357 replay examples. Set the replay fraction as a share of the combined dataset. For example, on eight GPUs with both manifests available, run

```bash
torchrun --standalone --nproc-per-node=8 -m datum sft data/robot/train.jsonl \
  --replay data/replay.jsonl --replay-fraction 0.30 --output runs/mixed
```

## Watch one episode

To test the cameras without a model, run `datum libero --fetch --output runs/start`. For headless rendering on Linux, set `MUJOCO_GL=osmesa` or `MUJOCO_GL=egl` before running the simulator.

```bash
datum libero --fetch --model runs/agent --suite libero_object --task 8 --trial 0 --output runs/episode
```

Open `decisions.mp4` to see the two views at each decision, then inspect `steps.jsonl` for the corresponding model outputs. The video shows decision frames at 2 fps. For all 2,000 standard starts, use `--all` with a fresh output directory. This runs serially, skips videos and saves individual outcomes in `episodes.jsonl` and suite totals in `summary.json`.

This runner uses greedy Transformers generation and keeps one simulator alive per episode. Agreement with the paper's distributed evaluation has yet to be measured. The control prompt and simulator controller build on PEAR. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Continue from SFT with RL

Start with a merged Qwen3.5-4B checkpoint. RL samples eight episodes from each start, keeps groups that contain both successes and failures, and collects 16 such groups per update. Each decision sees only the latest observation and the control manual. The only reward is task success. The paper uses the same 2,000 LIBERO starts for RL training and standard evaluation.

Inspect the schedule offline with Python alone. The optional second command fetches a separate PEAR checkout, applies the Datum changes and verifies the pinned verl patches. It uses Git, Bash and Perl.

```bash
python -m datum rl --plan
python -m datum rl --prepare
```

**GPU validation is pending.** The paper used one Linux node with eight 80 GB A800 GPUs, two for training and six for rollouts, with 48 CPU simulators. The original launcher checked for 450 GiB of available host memory. Reserve a dedicated node with ample shared memory and a CUDA 13 compatible driver. The short test uses the same GPU allocation.

Install the RL stack under `.datum-rl` with the pinned PEAR installer. This builds native GPU packages and a separate LIBERO environment. Pass the same `--work-dir` to every command to use another directory. Use paths without spaces. Set `CUDA_VISIBLE_DEVICES` to the eight GPU indices assigned to this job.

```bash
datum rl --install
datum rl --smoke --model runs/agent --output runs/rl-check
datum libero --fetch --model runs/rl-check/exports/step_2 --output runs/check-episode
```

The short run tests two updates, a restart and export. For the 40-update recipe, supply your SFT checkpoint again.

```bash
datum rl --model runs/agent --output runs/rl
```

Follow `runs/rl/train.log`. Every ten updates the launcher saves a checkpoint and exports a Hugging Face model. It restarts the workers between intervals to bound host memory use. To recover after an interruption, repeat the same command with `--resume`. The launcher checks the input weights, recipe and episode order before continuing. Asynchronous sampling can change the groups selected for each update. The final model is in `runs/rl/exports/step_40`.
