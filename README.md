<div align="center">
  <img src="assets/datum.svg" alt="Datum" width="222">
  <h3>A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents</h3>
  <p>Chubin Zhang · Zhibin Wang · He Zhu · Xingrui Yu · Yikai Zhao · Yuhan Chen · Bo An · Lingkai Kong</p>
  <p>
    <a href="https://arxiv.org/abs/2612.35146">arXiv</a> &nbsp;·&nbsp;
    <a href="https://bennidict23.github.io/Datum-4B/">Project page</a> &nbsp;·&nbsp;
    <a href="#see-datum-in-action">Demos</a> &nbsp;·&nbsp;
    <a href="#key-results">Results</a> &nbsp;·&nbsp;
    <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;·&nbsp;
    <a href="#checkpoints">Checkpoints</a> &nbsp;·&nbsp;
    <a href="https://huggingface.co/datasets/benni23/Datum-LIBERO">Dataset</a> &nbsp;·&nbsp;
    <a href="#train-your-own-agent">Training</a> &nbsp;·&nbsp;
    <a href="#citation">Cite</a>
  </p>
</div>

**Datum** teaches vision–language models to control robots **without human demonstrations or a stronger teacher model**. We use scripts to generate demonstrations from simulator state. At each step, the script explains how to choose the next move and gives the corresponding command for the arm and gripper.

With **supervised fine-tuning (SFT) alone**, Datum-4B achieved a **74.3% success rate on LIBERO**. That matches the **74.4%** achieved by [PEAR-27B](https://arxiv.org/abs/2611.18562), a larger robot agent trained with online reinforcement learning (RL). Datum-4B used about **1/880 of PEAR’s estimated training compute** on LIBERO. The same model controlled a real robot without further training. Adding online RL raised its LIBERO success rate to **80.6%**.

[![Three real robot trials. From left to right, Datum-4B picks up a strawberry, a bowl and a tube of toothpaste and places each in a basket.](assets/pick-and-place.gif)](https://bennidict23.github.io/Datum-4B/#demos)

*Trained in simulation, tested on a real arm. These sped-up clips show three successful trials with Datum-4B-SFT.* [Watch the full videos](https://bennidict23.github.io/Datum-4B/#demos)

## See Datum in Action

### Reasoning and acting in simulation

> Pick up the chocolate pudding and place it in the basket.

Where should the gripper move first? Datum-4B uses two camera views, the robot’s state and the instructions to reason about its next move. It writes a JSON command, observes the result and decides what to do next.

<p align="center">
  <a href="https://bennidict23.github.io/Datum-4B/#datum-motion"><img src="assets/libero-reach.gif" alt="First reach toward the chocolate pudding in LIBERO, with the external camera on the left and wrist camera on the right" width="576"></a>
</p>

**Reasoning from the scripted demonstration** (abridged)

The grasp point is 9.8 cm along +x, 1.6 cm along −y and 23.3 cm below the open gripper. To line up 12 cm above the box, the gripper needs to move down **11.3 cm**. A width change of zero keeps it open.

**Robot command**

```json
{
  "arm": {"x": 9.8, "y": -1.6, "z": -11.3, "roll": 0, "pitch": 0, "yaw": 0},
  "gripper": {"width": 0}
}
```

[Rotate the coordinate axes](https://bennidict23.github.io/Datum-4B/#datum-motion) to see how the command changes for the same motion, or [run a LIBERO episode](#run-a-libero-episode) to inspect the model’s own reasoning and actions.

### Zero-shot transfer to a real robot

We transferred Datum-4B from a simulated Franka arm to a different physical robot **without further training**. We calibrated the cameras and mapped the commands to the new arm’s controls.

**Pick-and-place.** In the [three clips above](https://bennidict23.github.io/Datum-4B/#demos), the instruction names the object. Across seven objects, Datum-4B-SFT completed **15 of 20** trials. The base model, [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), completed none.

**Color matching.** What if the instruction leaves the choice to the robot? Four blocks and two baskets are on the table. Only one block matches a basket in color. The robot has to find the pair and put the block in the matching basket.

<p align="center">
  <a href="https://bennidict23.github.io/Datum-4B/media/match-pair-sft.mp4"><img src="assets/color-matching.gif" alt="In a successful trial, Datum-4B-SFT selects the yellow block and puts it into the yellow basket. External and wrist views are shown side by side." width="576"></a>
</p>

Here, Datum-4B-SFT chose the yellow pair even though the instruction never mentioned yellow. Without a color cue, it succeeded in **2 of 10** trials. After RL, it succeeded in **4 of 10**. [Compare the trials](https://bennidict23.github.io/Datum-4B/#color-matching) or [replay the first move](#quickstart) on your computer.

## Key Results

| Agent | LIBERO | LIBERO-Plus | LIBERO-Pro | Training GPU-hours¹ |
|:---|---:|---:|---:|---:|
| [PEAR-27B](https://arxiv.org/abs/2611.18562) (LIBERO only) | 74.4% | 60.3% | 61.8% | ≈33,000 |
| **Datum-4B-SFT** | 74.3% | 63.6% | 63.4% | **37.5** |
| **Datum-4B-SFT+RL** | **80.6%** | **73.2%** | **68.3%** | 130.1 |

¹ Cumulative H100-equivalent GPU-hours. We [estimated PEAR’s cost for LIBERO](https://bennidict23.github.io/Datum-4B/#results) from its reported training budget. Datum’s cost includes generating answers for general replay. The scripts used a separate 415 CPU core-hours to generate the robot demonstrations.

**Where did RL help most?** On LIBERO-10, where the robot needs to combine several skills, success rose from **42.4% to 55.4%** after 40 online RL updates. [See the breakdown by task](https://bennidict23.github.io/Datum-4B/#skills) · [Download the results and trial counts](https://bennidict23.github.io/Datum-4B/results.csv)

<details>
<summary>Evaluation settings, inference cost and real-robot results</summary>

Each agent faced 2,000 LIBERO episodes. Datum-4B solved 1,485 after SFT and 1,612 after RL. SFT used separate training layouts. The main RL run sampled the standard evaluation starts. In a separate 20-update run, success rose from 74.4% to 80.3% on 800 starts held out from RL.

We evaluated seven types of changes on LIBERO-Plus (784 trials) and four on LIBERO-Pro (448 trials, excluding unmodified trials). The scripts cover all 40 LIBERO tasks. When we changed the goal in a familiar scene on LIBERO-Pro, Datum-4B-SFT solved 73 of 112 trials.

On the same 200 LIBERO episodes, inference took an average of **86 GPU-seconds per episode** for SFT, **84** for SFT+RL and **948** for PEAR-27B (LIBERO only). We counted GPU time across devices, including failed episodes.

| Real-robot task | Qwen3.5-4B | SFT | SFT+RL |
|:---|---:|---:|---:|
| Pick-and-place | 0/20 | 15/20 | 15/20 |
| Color matching with the yellow block named | 0/5 | 5/5 | 5/5 |
| Color matching with the yellow basket named | 0/5 | 5/5 | 5/5 |
| Color matching without a color cue | 0/10 | 2/10 | 4/10 |

In the trials without a color cue, we also varied the positions of the blocks. These scores come from the original experiments. We have not rerun the full GPU pipeline with the release code.

</details>

<a id="install"></a>

## Quickstart

<a id="try-a-real-observation"></a>

### Replay a recorded move

With Python 3.12 and Git, replay the first move from the color-matching task. You don’t need a robot, a simulator or model weights.

```bash
git clone https://github.com/bennidict23/Datum-4B.git
cd Datum-4B
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[robot]'
python examples/real_robot/replay.py
```

The replay converts the recorded command into a target position of **(65.6, −8.2, 15.0) cm** and keeps the gripper open. It only previews the move. The [real-robot guide](examples/real_robot/) shows the camera views and explains how to connect your own arm.

### Checkpoints

| Model | Hugging Face ID | When to use it |
|:---|:---|:---|
| Datum-4B-SFT | [`benni23/Datum-4B-SFT`](https://huggingface.co/benni23/Datum-4B-SFT) | Study what the model learned from demonstrations or start an RL run. |
| Datum-4B-SFT+RL | [`benni23/Datum-4B-RL`](https://huggingface.co/benni23/Datum-4B-RL) | Run the final policy after 40 online RL updates. |

Both checkpoints work independently. Pass either ID or a local checkpoint directory to `--model`. You can evaluate both without installing the RL software.

### Predict a new move

Now give the model the same two images, robot state and instructions. Use `--raw` to see its reasoning and JSON command. This command does not move a robot.

```bash
python -m pip install '.[inference]'
MODEL=benni23/Datum-4B-SFT
datum predict examples/real_robot/observation.jsonl --model "$MODEL" --raw
```

To compare the two models, set `MODEL=benni23/Datum-4B-RL` and repeat the prediction. To download the weights first, run `hf download "$MODEL" --local-dir "checkpoints/${MODEL##*/}"`.

### Run a LIBERO episode

On Linux with EGL, run one complete task in simulation. For software rendering, install the OSMesa system library and set `MUJOCO_GL=osmesa` instead.

```bash
python -m pip install '.[inference,sim]'
export MUJOCO_GL=egl
MODEL=benni23/Datum-4B-RL
datum libero --fetch --model "$MODEL" --suite libero_object --task 8 --trial 0 --output runs/episode
```

Open `runs/episode/decisions.mp4` to see both camera views at each step. In `steps.jsonl`, each `answer` contains the model’s response and `command` gives the parsed action when available. Check `episodes.jsonl` for the outcome.

The first `--fetch` downloads pinned versions of [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [PEAR](https://github.com/mit-han-lab/pear) into `~/.cache/datum`. Choose a fresh output directory for each run. To check the cameras without weights, run `datum libero --fetch --output runs/start`. This saves the initial frames and `observation.jsonl`.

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

**Appendix A.2, Table 6.** See the [four prompts and evaluation code](examples/table6) for the frozen Qwen3.8-27B experiments on LIBERO.

## How Datum Works

**1. Generate reasoning and actions from simulator state.** A script reads the positions of the gripper and the objects, calculates the next move and fills in a template that explains the calculation. We fine-tune the model to predict both the explanation and the command. At inference, it must locate the objects from the camera images.

**2. Vary the control instructions.** Changing the coordinate frame changes how the model must describe the same movement. We trained two agents with identical gripper commands but varied how one agent expressed arm movements. When we [reversed the gripper commands](https://bennidict23.github.io/Datum-4B/#controls) at evaluation, that agent succeeded in **94 of 100** trials. The agent trained with fixed controls succeeded in **1 of 100**.

**3. Teach the model to correct mistakes.** We deliberately move the gripper off target during some demonstrations. For example, after it [closes on empty space](https://bennidict23.github.io/Datum-4B/#recovery), the script reopens the fingers and lifts the gripper 5 cm to try again. We exclude the action that caused the miss and keep the correction only if the script finishes the task. Adding these examples raised LIBERO-Plus success from **59.6% to 63.6%**.

<a id="start-with-a-missed-grasp"></a>

<details>
<summary>Inspect the two camera views and the reference answer for a missed grasp</summary>

| External camera | Wrist camera |
|:---:|:---:|
| ![The pudding is still on the table beside the gripper](examples/recovery/agentview.png) | ![The fingers have closed on empty space](examples/recovery/wrist.png) |

From the repository root, inspect the training example with Python alone. The model never sees the supervised target during prediction.

```bash
python -m datum inspect examples/recovery/train.jsonl --full
python -m unittest discover -s tests
```

</details>

<a id="train-an-agent"></a>

## Train Your Own Agent

Start with the [Quickstart](#quickstart) environment. You can download the original robot examples or generate your own, then fine-tune a model and optionally continue with RL. If you already have a trained SFT checkpoint, you can [go straight to RL](#continue-from-sft-with-rl).

### Download the robot demonstrations

[Datum-LIBERO](https://huggingface.co/datasets/benni23/Datum-LIBERO) contains all 98,832 robot training records used for Datum-4B-SFT, including both camera views, the control instructions and the scripted explanations and actions. You can skip the simulator. From the repository root, run the following commands with an empty `data/robot` directory and about 45 GB of free disk space.

```bash
python -m pip install "huggingface_hub>=1" pyarrow
hf download benni23/Datum-LIBERO --repo-type dataset --local-dir data/robot
python data/robot/prepare.py
python -m datum inspect data/robot/train.jsonl --row 32464 --full
```

The last command shows how the robot recovers after missing a mug. You can now skip the generation step. To preserve general abilities as in the paper, also [generate general replay](#generate-general-replay).

<a id="generate-the-missed-grasp"></a>

### Generate demonstrations

To generate training data on a Linux host with EGL, install the simulator and choose a recipe. The scripts run without model weights.

```bash
python -m pip install '.[sim]'
export MUJOCO_GL=egl
datum generate --fetch --recipe full --workers 8 --output data/robot
```

Use `data/robot/train.jsonl` for SFT. To resume an interrupted run, repeat the command with `--resume`. The generator checks the recipe and reuses completed jobs. See `summary.json` for verification counts and the final mix.

<details>
<summary>Generate a single example or change the recipe</summary>

To try one example first, run the default recipe. It recreates the missed grasp from the training example above.

```bash
datum generate --fetch --output runs/recovery
datum inspect runs/recovery/train.jsonl --row 4 --full
```

At decision 3 the script shifts the gripper by 2.4 cm along x and −1.8 cm along y before closing. Compare `label` and `executed` in `physical.jsonl`. Decision 4 teaches the recovery from that 3 cm miss. Only verified decisions enter `train.jsonl`.

To try a different skill, run `datum generate --fetch --recipe drawer_open --output runs/drawer`. See `datum generate --help` for the other skills.

The full recipe checks settled layouts against 3,500 reference starts, balances the four suites and samples a control manual for each training example. It keeps the standard manual 25% of the time. Other manuals vary the coordinate frame, angle units and field names. Jobs are assembled in a fixed order across workers. The regenerated rows can differ from the original run.

</details>

<a id="generate-general-replay"></a>

### Generate general replay

Training on robot data alone can erode a model's general abilities. We therefore mix in general questions that the base model answers itself before fine-tuning. `datum replay` downloads our 12,400 questions and collects the answers from a [vLLM](https://docs.vllm.ai) or SGLang server. Serve the same model that you plan to fine-tune. It can be any vision–language model of any size.

```bash
vllm serve Qwen/Qwen3.5-4B --max-model-len 25600 --limit-mm-per-prompt '{"image": 2}'
```

Leave out the server's reasoning parser, so that each answer keeps its reasoning as written. Once the server is up, run the generator in a second terminal. The questions need about 7 GB of downloads.

```bash
python -m pip install '.[replay]'
datum replay --limit 20 --output runs/replay-check
datum replay --output data/replay
```

The first run tries 20 questions. The second writes the full pool to `data/replay/replay.jsonl`, ready for [mixed training](#mixed-training), with counts in `summary.json`. For the 4B model this took about 2.5 hours on one H200. Repeat the command with `--resume` after an interruption.

<details>
<summary>Questions, filtering and other models</summary>

| Type | Questions | Sources |
|---|---:|---|
| Math | 1,600 | GSM8K, MATH |
| Conversation | 1,300 | No Robots |
| Code | 1,200 | MBPP, Magicoder |
| Knowledge | 1,000 | MMLU-Pro |
| Instruction following | 900 | Tülu 3 Persona IF |
| Images | 6,400 | 18 subsets of [The Cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron): AI2D, A-OKVQA, ChartQA, CLEVR, DocVQA, GeomVerse, IconQA, InfographicVQA, Inter-GPS, Localized Narratives, NLVR2, ScienceQA, TallyQA, TextVQA, TQA, Visual7W, VQAv2, VSR |

[questions.csv.gz](datum/replay/questions.csv.gz) lists every question by dataset file and row. Dataset revisions are pinned and each question is checked against its hash. We removed duplicates and questions whose text or images closely match AIME 2026, ERQA, GPQA Diamond, IFBench, LiveCodeBench v6, MMMU, MMMU-Pro or RealWorldQA.

An answer is kept exactly as the model wrote it if it ends on its own, closes its reasoning once and contains a reply. In our run, 888 questions got no complete answer within 16,384 tokens and 25 had malformed reasoning, which left 11,487. We do not filter by correctness, because the goal is to preserve the model's own behavior.

Many image questions ask for a single word or letter. For 1,778 of them the generator also requests a layout, such as a final `Answer:` line or a JSON object. If the reply misses the layout, the plain question is asked instead. In our pool, 1,694 answers follow a requested layout.

The sampling defaults are temperature 1.0, top-p 0.95 and top-k 20. Change them to match your model with `--temperature`, `--top-p` and `--top-k`. Use `--no-thinking` for a model without reasoning, or `--end-of-thinking` if its reasoning does not end with `</think>`. With another trainer, append `answer` and the end-of-turn token directly after the chat template's generation prompt. `datum sft` trains Qwen3.5 models and expects answers with reasoning.

To add your own questions, pass a JSONL file with `--questions`. Each row needs `prompt` blocks and `images` as described under [custom examples](#custom-examples), without an `answer`. Keep your evaluation questions out of it.

</details>

### Fine-tune a vision–language model

The following command trains [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) on robot demonstrations alone. It updates LoRA adapters on the vision and language layers and saves a merged checkpoint in `runs/agent`. To include general questions as in the paper, use the mixed training recipe below instead.

```bash
python -m pip install '.[train]'
datum sft data/robot/train.jsonl --output runs/agent
```

<a id="custom-examples"></a>

<details>
<summary>Check the installation or train on your own data</summary>

Run a single update on the bundled example to check the installation. The resulting checkpoint is only for testing. Use `--base` to supply a local base model.

```bash
datum sft examples/recovery/train.jsonl --global-batch 1 --max-steps 1 --output runs/check
datum predict examples/recovery/train.jsonl --model runs/check --raw
```

The generated `train.jsonl` is ready for SFT. To bring your own examples, use one JSON object per decision as in [train.jsonl](examples/recovery/train.jsonl). Image paths resolve relative to their JSONL file.

| Field | Meaning |
|---|---|
| `instruction` | Task description |
| `images` | Third-person and wrist frames, in that order |
| `state` | Current arm pose and finger gap in cm and radians |
| `label` | Relative arm motion and gripper change. Positive opens, negative closes, zero holds. |
| `think` | Optional explanation supervised alongside the command |

For a different camera setup or action vocabulary, supply your own `system`, ordered `prompt` blocks, `images` and text `answer`. Each `{"type":"image"}` consumes the next frame. Text blocks use `{"type":"text","text":"..."}`. The training loss covers the answer and end token. Keep privileged information out of the prompt. The built-in LIBERO runner expects the standard two-view convention.

</details>

<a id="mixed-training"></a>

<details>
<summary>Mix robot demonstrations with general questions as in the paper</summary>

To preserve general abilities during SFT, we mixed in the base model’s answers to general questions. Across four general benchmarks, mean accuracy went from 70.4% for the base model to 69.5% after SFT and 67.9% after RL.

Our scripts generated 69,177 decisions across 2,543 layouts. After balancing, 68,705 decisions contributed 98,832 robot training records. These were mixed with 42,357 draws from a pool of 11,487 general records. This pool included prompts from the [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) test split, so MMLU-Pro is unsuitable as a held-out evaluation for these checkpoints.

[Generate general replay](#generate-general-replay) with your base model first. Set the replay fraction as a share of the combined dataset. The following example uses eight GPUs. Each process handles one example per forward pass and accumulates gradients to a global batch of 16.

```bash
torchrun --standalone --nproc-per-node=8 -m datum sft data/robot/train.jsonl \
  --replay data/replay/replay.jsonl --replay-fraction 0.30 --output runs/mixed
```

</details>

### Continue from SFT with RL

Start with a checkpoint that already covers the skills you want to improve. In our [stove experiment](https://bennidict23.github.io/Datum-4B/#skills), an agent that saw knob-turning demonstrations improved from 8/20 to 16/20 on held-out trials after 20 RL updates. An agent trained without those demonstrations stayed at 0/20.

RL samples eight episodes from each start, keeps groups that contain both successes and failures, and collects 16 such groups per update. Each decision uses the latest observation, task instruction and control manual. The only reward is task success. Inspect the schedule offline with Python alone.

```bash
python -m datum rl --plan
```

**GPU validation of the release code is pending.** The original experiments used eight 80 GB A800 GPUs on a single Linux node. The short test uses the same GPU allocation.

<details>
<summary>Prepare the RL environment, test two updates and run all 40 updates</summary>

The paper used two GPUs for training, six for rollouts and 48 CPU simulators. The original launcher checked for 450 GiB of available host memory. Use a dedicated node with a CUDA 13 compatible driver and at least 16 GiB free in `/dev/shm`.

You can run `python -m datum rl --prepare` to fetch a separate PEAR checkout, apply the Datum changes and verify the pinned verl patches. This step uses Git, Bash and Perl.

Use a trained SFT checkpoint. Set `SFT` to `runs/agent` for the robot-only run, `runs/mixed` for the mixed run, or your own merged checkpoint directory. The one-update installation check may never produce a successful rollout.

The first command installs the Hugging Face CLI and LIBERO evaluator in your current environment. The example downloads the published SFT checkpoint. The pinned PEAR installer builds the RL software and a separate LIBERO environment under `.datum-rl`. Pass the same `--work-dir` to every command to use another directory. Use paths without spaces. Set `CUDA_VISIBLE_DEVICES` to the eight GPU indices assigned to this job.

```bash
python -m pip install '.[inference,sim]'
export MUJOCO_GL=egl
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

</details>

## Citation

For the paper citation, see [CITATION.cff](CITATION.cff) or copy the BibTeX entry below.

```bibtex
@misc{zhang2026datum,
  title = {{Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents}},
  author = {Zhang, Chubin and
            Wang, Zhibin and
            Zhu, He and
            Yu, Xingrui and
            Zhao, Yikai and
            Chen, Yuhan and
            An, Bo and
            Kong, Lingkai},
  year = {2026},
  eprint = {2612.35146},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.35146}
}
```

## License and acknowledgments

We release the Datum code under the [Apache License 2.0](LICENSE).

Datum builds on Qwen3.5, LIBERO and PEAR. The control prompt, simulator controller and RL stack use PEAR components. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.
