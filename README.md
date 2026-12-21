<div align="center">
  <img src="assets/datum.svg" alt="Datum" width="222">
  <h3>A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents</h3>
  <p>Chubin Zhang · Zhibin Wang · He Zhu · Xingrui Yu · Yikai Zhao · Yuhan Chen · Bo An · Lingkai Kong</p>
  <p>
    <a href="https://github.com/bennidict23/Datum-4B/tree/project-page">Project page source</a> &nbsp;·&nbsp;
    <a href="#checkpoints"><strong>Checkpoints</strong></a> &nbsp;·&nbsp;
    <a href="#install">Quickstart</a> &nbsp;·&nbsp;
    <a href="examples/real_robot/">Real robot</a> &nbsp;·&nbsp;
    <a href="#run-a-libero-episode">LIBERO</a> &nbsp;·&nbsp;
    <a href="#generate-the-missed-grasp">Generate data</a> &nbsp;·&nbsp;
    <a href="#train-an-agent">SFT</a> &nbsp;·&nbsp;
    <a href="#continue-from-sft-with-rl">RL</a> &nbsp;·&nbsp;
    <a href="#citation">Cite</a>
  </p>
</div>

**Datum** is a training method for native robot-use agents (RUAs). Given two camera views, the robot state and instructions, a vision–language model explains its next move and writes the arm and gripper commands directly in text. Scripts in simulation supply both the explanations and the actions. No human demonstrations, teacher distillation or real-robot training data are needed.

We fine-tuned [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) to give reinforcement learning (RL) a better starting point. **Supervised fine-tuning alone** was enough for **Datum-4B-SFT** to match [PEAR-27B](https://arxiv.org/abs/2611.18562) on LIBERO (74.3% vs. 74.4%) in **37.5 H100-equivalent GPU-hours**. The same checkpoint transferred from a simulated Franka to a different physical arm and completed **15 of 20** pick-and-place trials across seven objects. Another 40 RL updates brought **Datum-4B-SFT+RL** to **80.6%** on LIBERO.

## Checkpoints

> **Private preview.** Both checkpoints require access until release. You can [inspect a training example](#start-with-a-missed-grasp) or [replay a real observation](#try-a-real-observation) without weights.

| Checkpoint in the paper | Hugging Face ID | LIBERO | LIBERO-Plus | LIBERO-Pro | GPU-hours¹ |
|:---|:---|---:|---:|---:|---:|
| **Datum-4B-SFT** | [`benni23/Datum-4B-SFT`](https://huggingface.co/benni23/Datum-4B-SFT) | 74.3% | 63.6% | 63.4% | 37.5 |
| **Datum-4B-SFT+RL** | [`benni23/Datum-4B-RL`](https://huggingface.co/benni23/Datum-4B-RL) | **80.6%** | **73.2%** | **68.3%** | 130.1 |

¹ Cumulative H100-equivalent GPU-hours, including the cost of generating answers for general replay. LIBERO-Plus covers seven perturbations (784 trials). LIBERO-Pro covers four (448 trials), excluding unmodified trials. [Results and trial counts (CSV)](https://github.com/bennidict23/Datum-4B/blob/project-page/results.csv)

Use **SFT** to start a new RL run or study the supervised policy. Use **SFT+RL** for the final policy after 40 RL updates. Each checkpoint loads independently. Pass the Hugging Face ID or a local directory to `--model`. Evaluation does not require the RL stack.

<details>
<summary>Evaluation, inference cost and real-robot results</summary>

The paper evaluates each agent on 2,000 LIBERO episodes. SFT solved 1,485 and SFT+RL solved 1,612. The largest gain came on multi-stage tasks in LIBERO-10 (42.4% to 55.4%). SFT used separate training layouts. The main RL run sampled the standard evaluation starts. In a separate 20-update run, success rose from 74.4% to 80.3% on 800 starts held out from RL.

Since the scripts cover all 40 LIBERO tasks, we also tested what happens when the goal changes in a familiar scene. Datum-4B-SFT solved 73 of 112 such trials on LIBERO-Pro.

On a shared subset of standard LIBERO, mean inference cost was **86 GPU-seconds per episode** for SFT, **84** for SFT+RL and **948** for PEAR-27B (LIBERO-only). This measures GPU time across devices, including failed episodes.

| Real-robot task | Qwen3.5-4B | SFT | SFT+RL |
|:---|---:|---:|---:|
| Pick-and-Place | 0/20 | 15/20 | 15/20 |
| Color-Matched Pick-and-Place · Yellow block named | 0/5 | 5/5 | 5/5 |
| Color-Matched Pick-and-Place · Yellow basket named | 0/5 | 5/5 | 5/5 |
| Color-Matched Pick-and-Place · Neither named | 0/10 | 2/10 | 4/10 |

Without a color cue, the robot had to find the only matching pair among four blocks and two baskets. We also varied the block positions across trials in this condition. The [deployment guide](examples/real_robot/) describes camera calibration and the controller mapping.

Generating the robot demonstrations took another 415 CPU core-hours. These scores come from the original experiments. We have not rerun the full GPU pipeline with the release code.

</details>

## Install

For a single prediction, use Python 3.12 and Git. The example uses the two images below. It does not start a simulator or execute the predicted action.

```bash
git clone https://github.com/bennidict23/Datum-4B.git
cd Datum-4B
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[inference]'

MODEL=benni23/Datum-4B-SFT
datum predict examples/recovery/train.jsonl --model "$MODEL" --raw
```

For **Datum-4B-SFT+RL**, set `MODEL=benni23/Datum-4B-RL` and repeat the prediction. To download a local copy first, run `hf download "$MODEL" --local-dir "checkpoints/${MODEL##*/}"`.

## Start with a missed grasp

The fingers closed 3 cm away from the intended grasp point. What should the robot do next?

| Third-person camera | Wrist camera |
|:---:|:---:|
| ![Pudding on the table beside the gripper](examples/recovery/agentview.png) | ![Nearly closed fingers after the miss](examples/recovery/wrist.png) |

The simulator reports that the fingers closed on empty space. The script fills in a template explaining the miss and gives the next command to reopen the fingers and lift the gripper 5 cm. We keep the correction only if the script then completes the task without further perturbations. The model must predict the explanation and action from the two images, robot state and instructions alone.

Inspect the input and reference action offline with Python alone, even before installing dependencies.

```bash
python3.12 -m datum inspect examples/recovery/train.jsonl --full
```

The model never sees the **Supervised target** during prediction. Run `python -m unittest discover -s tests` to check the example formats offline.

## Try a real observation

Four blocks and two baskets appear in the camera views. Which block matches a basket? [Replay the first move](examples/real_robot/) without hardware or weights, then try your own arm with the same two-view interface.

```bash
python -m pip install '.[robot]'
python examples/real_robot/replay.py
```

The [deployment guide](examples/real_robot/) covers camera alignment, tool calibration and the three methods your driver supplies. The default mode only previews a command.

## Run a LIBERO episode

On a Linux host with EGL, install the simulator and run one task. For software rendering, install the OSMesa system library and set `MUJOCO_GL=osmesa` instead.

```bash
python -m pip install '.[inference,sim]'
export MUJOCO_GL=egl
MODEL=benni23/Datum-4B-RL
datum libero --fetch --model "$MODEL" --suite libero_object --task 8 --trial 0 --output runs/episode
```

The first `--fetch` downloads pinned [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [PEAR](https://github.com/mit-han-lab/pear) sources into `~/.cache/datum`. Choose a fresh output directory for each run.

| Output in `runs/episode/` | Contents |
|---|---|
| `decisions.mp4` | Both camera views at each decision, played at 2 fps |
| `steps.jsonl` | Predicted commands |
| `episodes.jsonl` | Episode outcome |

To check the camera setup without weights, run `datum libero --fetch --output runs/start`. This saves the initial frames and `observation.jsonl`.

<details>
<summary>Evaluate both checkpoints on all 2,000 starts</summary>

```bash
for stage in SFT RL; do
  datum libero --fetch --model "benni23/Datum-4B-$stage" --all \
    --decoding sample --seed 0 --output "runs/eval-$stage"
done
```

With `--all`, the evaluator uses the paper's LIBERO sampling settings by default (temperature 1.0, top-p 1.0, no top-k filtering). The single-episode example uses greedy decoding. Use `--decoding sample` or `--decoding greedy` to override either default.

This runner uses Transformers one episode at a time. The paper used parallel vLLM inference, so individual actions and scores can differ. `--seed` sets the PyTorch sampling seed for the run. The evaluator writes per-episode results to `episodes.jsonl` and records scores and decoding settings in `summary.json`. Full evaluation skips video recording.

</details>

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

**Why vary the controls?** Both agents in the paper learned the same commands for opening and closing the gripper. We varied how one agent expressed arm movements. When the prompt reversed the gripper commands at test time, this agent succeeded in 94 of 100 trials. The agent trained with a fixed representation succeeded once.

## Train an agent

Install the training dependencies with `python -m pip install '.[train]'`.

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

To preserve general abilities during SFT, we mixed in the base model’s answers to general questions. Across four general benchmarks, mean accuracy went from 70.4% for the base model to 69.5% after SFT and 67.9% after RL.

The paper sampled 98,832 robot records from 69,177 distinct decisions across 2,543 layouts. These were mixed with 42,357 draws from a pool of 11,487 general records. This pool included prompts from the [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) test split, so MMLU-Pro is unsuitable as a held-out evaluation for these checkpoints.

To use your own pool, save it as `data/replay.jsonl` in the preformatted schema above. Set the replay fraction as a share of the combined dataset. For example, on eight GPUs, run

```bash
torchrun --standalone --nproc-per-node=8 -m datum sft data/robot/train.jsonl \
  --replay data/replay.jsonl --replay-fraction 0.30 --output runs/mixed
```

## Continue from SFT with RL

Start with a merged SFT checkpoint that covers the skills you want to improve. For example, we trained two agents with and without demonstrations of how to turn a stove knob. After 20 RL updates, the first agent improved from 8/20 to 16/20 on held-out stove trials. The second stayed at 0/20.

RL samples eight episodes from each start, keeps groups that contain both successes and failures, and collects 16 such groups per update. Each decision uses the latest observation, task instruction and control manual. The only reward is task success.

Inspect the schedule offline with Python alone. The optional second command fetches a separate PEAR checkout, applies the Datum changes and verifies the pinned verl patches. It uses Git, Bash and Perl.

```bash
python -m datum rl --plan
python -m datum rl --prepare
```

**GPU validation is pending.** The paper used one Linux node with eight 80 GB A800 GPUs, two for training and six for rollouts, with 48 CPU simulators. The short test uses the same GPU allocation. The original launcher checked for 450 GiB of available host memory. Use a dedicated node with a CUDA 13 compatible driver and at least 16 GiB free in `/dev/shm`.

Use a trained SFT checkpoint. Set `SFT` to `runs/agent` for the robot-only run, `runs/mixed` for the mixed run, or your own merged checkpoint directory. The one-update installation check may never produce a successful rollout.

Install the RL stack under `.datum-rl` with the pinned PEAR installer. This builds native GPU packages and a separate LIBERO environment. Pass the same `--work-dir` to every command to use another directory. Use paths without spaces. Set `CUDA_VISIBLE_DEVICES` to the eight GPU indices assigned to this job.

```bash
SFT=checkpoints/Datum-4B-SFT
hf download benni23/Datum-4B-SFT --local-dir "$SFT"
datum rl --install
datum rl --smoke --model "$SFT" --output runs/rl-check
datum libero --fetch --model runs/rl-check/exports/step_2 --output runs/check-episode
```

The short run uses four episodes per start and two mixed groups per update. It tests two updates, a restart and export. For the 40-update recipe, supply your SFT checkpoint again.

```bash
datum rl --model "$SFT" --output runs/rl
```

Follow `runs/rl/train.log`. Every ten updates the launcher saves a checkpoint and exports a Hugging Face model. It restarts the workers between intervals to bound host memory use. To recover after an interruption, repeat the same command with `--resume`. The launcher checks the input weights, recipe and episode order before continuing. Asynchronous sampling can change the groups selected for each update. The final model is in `runs/rl/exports/step_40`.

## Citation

For the paper citation, see [CITATION.cff](CITATION.cff) or copy the BibTeX entry below.

```bibtex
@unpublished{zhangDatum,
  title = {{Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents}},
  author = {Zhang, Chubin and
            Wang, Zhibin and
            Zhu, He and
            Yu, Xingrui and
            Zhao, Yikai and
            Chen, Yuhan and
            An, Bo and
            Kong, Lingkai},
  note = {Research manuscript}
}
```

## License and acknowledgments

We release the Datum code under the [Apache License 2.0](LICENSE).

Datum builds on Qwen3.5, LIBERO and PEAR. The control prompt, simulator controller and RL stack use PEAR components. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.
