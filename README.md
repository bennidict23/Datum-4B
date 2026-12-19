# Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents

**Datum-4B** is a [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) model that controls a robot by writing its next motion and gripper command in text. It takes two camera views, the robot state, a task and a description of the controls. It needs no external perception tools or skill library at inference.

We trained the agent entirely in simulation. Scripts use object poses and contacts to label each action, including how to recover from a missed grasp. The model never sees those privileged measurements. We used no human demonstrations, teacher distillation or real-robot training data.

| Model | Post-training (H100-equivalent GPU-hours) | LIBERO | Real pick-and-place | Real stacking |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | — | — | 0/20 | 0/5 |
| **Datum-4B-SFT** | **37.5** | **74.3%** | **15/20** | 0/5 |
| **Datum-4B-RL** | 130.1 total | **80.6%** | **15/20** | 1/5 |

On 2,000 LIBERO episodes, the supervised model solved 1,485, compared with 1,480 for PEAR-27B (LIBERO-only, 74.0%) in our evaluation. The SFT layouts were separate from the evaluation starts. RL used the standard starts for 40 updates. The SFT budget includes general replay generation. Generating the robot data took about 415 CPU core-hours separately.

We transferred both checkpoints from a simulated Franka to a different physical arm with fixed weights, camera calibration and a controller mapping. The pick-and-place trials span seven objects. The five stacking trials per model are a separate exploratory test.

**What you can run.** Start with the offline example below. This repository includes data generation, supervised fine-tuning (SFT), reinforcement learning (RL) and LIBERO evaluation. The paper checkpoints and archived data are separate from this source tree. Validation of the GPU training workflow and comparison of this evaluator against the original distributed runs are still pending.

[Inspect a decision](#start-with-a-missed-grasp) · [Run an episode](#run-a-libero-episode) · [Generate data](#generate-the-missed-grasp) · [Train on your data](#train-an-agent) · [Continue with RL](#continue-from-sft-with-rl)

## Start with a missed grasp

The gripper just closed 3 cm away from the intended grasp point. Look at the gap between the fingers. What should the agent do next?

| Third-person camera | Wrist camera |
|:---:|:---:|
| ![Pudding on the table beside the gripper](examples/recovery/agentview.png) | ![Nearly closed fingers after the miss](examples/recovery/wrist.png) |

After cloning the repository, run this from its root with Python 3.12. No model, GPU or simulator is needed for this step.

```bash
python3.12 -m datum inspect examples/recovery/train.jsonl
```

The target opens the gripper and raises it 5 cm to try again. Add `--full` to see the complete manual. Everything below **Supervised target** is withheld at inference. To check this and the example formats offline, run `python -m unittest discover -s tests`.

## Install

Use Python 3.12 and Git. Run the commands below from the repository root. For generation alone, install `.[sim]`. For prediction or training on your own data, use `.[train]`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[train,sim]'
```

On a headless Linux machine, install the OSMesa system library and set `MUJOCO_GL=osmesa`, or use `MUJOCO_GL=egl` on a host with EGL. The first `--fetch` downloads pinned [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [PEAR](https://github.com/mit-han-lab/pear) sources into `~/.cache/datum`. Choose a fresh output directory for each run.

## Run a LIBERO episode

Check both camera views without downloading weights. This saves the initial frames and `observation.jsonl`.

```bash
datum libero --fetch --output runs/start
```

To execute actions, set `MODEL` to a merged Datum checkpoint directory or Hugging Face model ID. The example below uses the output of [training your own agent](#train-an-agent).

```bash
MODEL=runs/agent
datum predict runs/start/observation.jsonl --model "$MODEL" --raw
datum libero --fetch --model "$MODEL" --suite libero_object --task 8 --trial 0 --output runs/episode
```

Open `decisions.mp4` for the two camera views, `steps.jsonl` for the commands and `episodes.jsonl` for the outcome. The video plays decision frames at 2 fps, independent of inference speed.

For all 2,000 standard starts, run `datum libero --fetch --model "$MODEL" --all --output runs/eval`. This uses greedy Transformers generation, runs one episode at a time and writes `episodes.jsonl` and `summary.json` without videos.

## Generate the missed grasp

Recreate the missed grasp on CPU without downloading a model.

```bash
datum generate --fetch --output runs/recovery
datum inspect runs/recovery/train.jsonl --row 4 --full
```

At decision 3 the script shifts the gripper by 2.4 cm along x and −1.8 cm along y before closing. Compare `label` and `executed` in `physical.jsonl`. Decision 4 teaches the recovery from that 3 cm miss. Only verified decisions enter `train.jsonl`. Each answer follows the control manual shown to the model, so the same motion can have different numerical representations.

To try a different skill, change the recipe and choose a fresh output directory, e.g. `datum generate --fetch --recipe drawer_open --output runs/drawer`. See `datum generate --help` for the other skills. For the full robot dataset, run

```bash
datum generate --fetch --recipe full --workers 8 --output data/robot
```

To continue an interrupted run, repeat the full command with `--resume`. The generator checks the recipe and reuses completed jobs. See `summary.json` for verification counts and the final mix.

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

For a robot-only run, pass the manifest from `--recipe full` or substitute your own path. To include general replay as in the paper, use the mixed run below instead. Each process handles one example per forward pass and accumulates gradients to a global batch of 16. Training updates LoRA adapters on the vision and language layers and saves a merged checkpoint.

```bash
datum sft data/robot/train.jsonl --output runs/agent
```

The paper sampled 98,832 robot records from 69,177 distinct decisions across 2,543 layouts. These were mixed with 42,357 draws from a pool of 11,487 general records. This pool included prompts from the [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) test split, so MMLU-Pro is unsuitable as a held-out evaluation for these checkpoints.

To use your own pool, save it as `data/replay.jsonl` in the preformatted schema above. Set the replay fraction as a share of the combined dataset. For example, on eight GPUs, run

```bash
torchrun --standalone --nproc-per-node=8 -m datum sft data/robot/train.jsonl \
  --replay data/replay.jsonl --replay-fraction 0.30 --output runs/mixed
```

## Continue from SFT with RL

Start with a merged Qwen3.5-4B checkpoint. RL samples eight episodes from each start, keeps groups that contain both successes and failures, and collects 16 such groups per update. Each decision sees only the latest observation and the control manual. The only reward is task success.

Inspect the schedule offline with Python alone. The optional second command fetches a separate PEAR checkout, applies the Datum changes and verifies the pinned verl patches. It uses Git, Bash and Perl.

```bash
python -m datum rl --plan
python -m datum rl --prepare
```

**GPU validation is pending.** The paper used one Linux node with eight 80 GB A800 GPUs, two for training and six for rollouts, with 48 CPU simulators. The short test uses the same GPU allocation. The original launcher checked for 450 GiB of available host memory. Use a dedicated node with a CUDA 13 compatible driver and at least 16 GiB free in `/dev/shm`.

Use a trained SFT checkpoint. Set `SFT` to `runs/agent` for the robot-only run, `runs/mixed` for the mixed run, or your own merged checkpoint directory. The one-update installation check may never produce a successful rollout.

Install the RL stack under `.datum-rl` with the pinned PEAR installer. This builds native GPU packages and a separate LIBERO environment. Pass the same `--work-dir` to every command to use another directory. Use paths without spaces. Set `CUDA_VISIBLE_DEVICES` to the eight GPU indices assigned to this job.

```bash
SFT=runs/agent
datum rl --install
datum rl --smoke --model "$SFT" --output runs/rl-check
datum libero --fetch --model runs/rl-check/exports/step_2 --output runs/check-episode
```

The short run uses four episodes per start and two mixed groups per update. It tests two updates, a restart and export. For the 40-update recipe, supply your SFT checkpoint again.

```bash
datum rl --model "$SFT" --output runs/rl
```

Follow `runs/rl/train.log`. Every ten updates the launcher saves a checkpoint and exports a Hugging Face model. It restarts the workers between intervals to bound host memory use. To recover after an interruption, repeat the same command with `--resume`. The launcher checks the input weights, recipe and episode order before continuing. Asynchronous sampling can change the groups selected for each update. The final model is in `runs/rl/exports/step_40`.

## Acknowledgments

Datum builds on Qwen3.5, LIBERO and PEAR. The control prompt, simulator controller and RL stack use PEAR components. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.
