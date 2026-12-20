# Run Datum on your arm

Which of the four blocks matches a basket? In this trial the instruction never named the color. Datum-4B-SFT had to spot the yellow pair from these two views.

| Front | Wrist |
|:---:|:---:|
| ![Four blocks and two baskets](agentview.png) | ![View between the open fingers](wrist.png) |

## Replay the first move

From the repository root with Python 3.12, run

```bash
python -m pip install '.[robot]'
python examples/real_robot/replay.py
```

You should see a tool target of **(65.6, −8.2, 15.0) cm** with the gripper held open. [Replay](replay.py) uses the recorded action and rounded state in a neutral arm frame. It needs no weights or hardware. Both images are already aligned.

To inspect the prompt and predict a new move from the same observation, run

```bash
python -m pip install '.[robot,inference]'
datum inspect examples/real_robot/observation.jsonl --full
python examples/real_robot/replay.py --model benni23/Datum-4B-SFT
```

You can also pass a local checkpoint directory. The policy sees only the instruction, state, camera images and control manual.

## Connect another arm

Keep the model and [control manual](../../datum/libero_prompt.txt) unchanged. Supply a driver and calibrate the two views and the point between the fingertips. Use your measurements for the variables in the snippets below.

### 1. Connect your controller

Implement the three methods in [Arm](../../datum/real_robot/__init__.py) with your SDK. Use metres and a unit quaternion in **(x, y, z, qx, qy, qz, qw)** order for both poses. Convert the gripper reading to centimetres.

| Method | What your driver does |
|---|---|
| `read()` | Return `Reading(pose, gap_cm, agentview, wrist)` at rest. Synchronize the measured pose and finger gap with both upright RGB images (H × W × 3, uint8). |
| `move(start, target)` | Reject stale or unsafe moves. Apply `target.pose` and `target.gripper` (open, close or hold) together. Wait for the arm to settle. Return `True` only to request another step. |
| `stop()` | Cancel motion and enter the controller's safe hold state. |

### 2. Map the tool point

On a level table with robot +z up, measure three tool positions in metres. Choose a center, a point farther from the robot (+x) and a point to its left (+y). Record the reported orientation with the gripper pointing down and the fingers closing along y.

```python
from datum.real_robot import Calibration, Camera, Limits, fit_shifts, load_policy, run

calibration = Calibration(
    center_m=center,
    forward_m=forward,
    left_m=left,
    down_xyzw=down,
    center_cm=reference,
    tool_offset_m=offset,
)
```

- `reference` gives the same center in Datum cm. A point 1 cm above a table at z = −1.2 cm can map to `(45, 0, -0.2)`.
- `offset` goes from the reported pose to the tool point in the moving hand frame, in metres. Use zeros if the driver reports the tool point directly.

Check `calibration.to_model(arm.read().pose)` at known positions. The first three values are in cm. The last three are roll, pitch and yaw in radians. Straight down should read roughly (±π, 0, 0).

### 3. Align the views

Each camera takes a square crop `(left, top, side)` in raw pixels. The adapter resizes to 512 × 512 and mirrors horizontally. Set `mirror=False` for an already mirrored stream.

| View | +x | +y |
|---|---|---|
| Front, facing the base | Down | Left |
| Wrist, facing down at yaw zero | Up | Right |

Check `camera.frame(rgb, height_cm)` against the views above. For a wrist offset, compare a marker's pixel location after cropping, resizing and mirroring with its expected location in the simulated view.

```python
front = Camera(front_crop)
# Rows of (tool height in cm, observed u, observed v, desired u, desired v)
wrist = Camera(wrist_crop, shifts=fit_shifts(measurements))
```

One height gives a fixed shift. Several heights give a linearly interpolated shift using the median offset at each height. Omit `shifts` when the views already match. A translation cannot correct large perspective differences.

### 4. Preview a command

Set three (min, max) pairs for x, y, z in Datum cm. Choose a translation cap in metres. Set the maximum tilt from vertical and the maximum rotation per step in radians.

```python
limits = Limits(xyz_cm=bounds, max_step_m=step, max_tilt_rad=tilt, max_turn_rad=turn)
policy = load_policy("benni23/Datum-4B-SFT")
task = "pick up the yellow block, then put it into the basket that is the same color as this block"
setup = {"calibration": calibration, "limits": limits, "agentview": front, "wrist": wrist}
proposal = run(arm, policy, task, **setup)
print(proposal)
```

The default call reads once and never calls `move`. Check the pose, gripper and `limited` flag. The adapter clips workspace targets, caps travel, retains the current orientation on excessive tilt and rejects excessive turns.

**Before motion**, enforce reachability, joint and speed limits, collision checks and protective stops in your controller. See [robot system safeguards](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4).

For supervised execution pass `approve=review` and `steps=40` to `run`. Your `review(reading, command)` must return `True` before each move. The next decision uses fresh measurements. In execution mode the loop calls `stop()` on exit, including after errors.

<details>
<summary>Settings used in the paper</summary>

[Camera profiles](cameras.json) list the crops and alignments. Each shift row is `[height_cm, dx_px, dy_px]`. Positive shifts move right and down. Pick-and-place used height-dependent alignment, except for yellow-block trials with a crop alone. All three color-matching prompts used a 46 px downward shift.

We lowered the mapped origin by 1 cm for both observation and control. Account for your own offset once in `reference`. The model workspace was x = 25–80 cm for pick-and-place and 40–80 cm for color matching, y = −32–32 cm and z = 3.5–45 cm. We allowed up to 40 actions and 0.6 rad of tilt. The hardware controller handled pose tracking and arm deflection.

The adapter adds a configurable per-step turn limit. We checked its pose conversion against recorded trials. Each new arm needs its own controller and calibration.

</details>
