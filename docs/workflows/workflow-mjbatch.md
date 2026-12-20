# Workflow: MJWP scenes on the CPU (mjbatch)

SPIDER's physics-based retargeting, the loop of `examples/run_mjwp.py`, on CPU worlds: `examples/run_mjbatch.py`
with `spider/simulators/mjbatch.py`. Same scenes, same robots, same references, same optimizer
(`spider/optimizers/sampling.py`) and same rewards as the [MJWP workflow](./workflow-mjwp.md); no GPU and no Warp.
The worlds are those of MuJoCo's own batch API, `mujoco.batch` (`simulator=mjbatch`, the default: MuJoCo is all it
needs), or [UniSim](./workflow-unisim.md)'s (`simulator=unisim`). Use it to run the MJWP workflow's scenes on a
machine without a CUDA device (`run_mjwp.py` records a CUDA graph and does not start without one), or as a second
simulator to hold a result of MJWP against.

It is not the [CPU workflow](./workflow-cpu.md) (`simulator=cpu`, `examples/run_cpu.py`), SPIDER's default. That
one retargets ARCTIC scenes exported from FlashCHORD onto Sharpa hands, with a scene format and a control law of
its own (`scene.xml` with a `scene.npz`; the control is a residual on the reference and one step is a control
frame) and its own recipe and recovery. This one takes the trial folder that the MJWP preprocessing writes, for
any dataset and robot of that workflow (the controls are the scene's position targets, one step is a physics
step), and follows `run_mjwp.py`. Both step their worlds with `mujoco.batch`, and SPIDER's sampler drives both.

Everything before the physics step is the MJWP workflow's: dataset processing, decomposition, contact detection,
scene generation and IK produce the trial folder (`scene.xml`, `trajectory_kinematic.npz`, `task_info.json`) that
this runner reads.

## Install

`mujoco.batch` and the contact this simulator is written for need MuJoCo 4.0 or later; SPIDER's own environment
(the one `uv sync` makes) pins MuJoCo 3.7.0 for MuJoCo Warp. The CPU workflow's environment serves this workflow
too, with `pandas` added (the post-processing imports it) and a MuJoCo of 4.0 or later:

```bash
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python "mujoco>=4.0" numpy scipy pandas loguru hydra-core tyro \
    opencv-python-headless "imageio[ffmpeg]" "rerun-sdk==0.26.2" viser trimesh pytest
# the CPU build of torch is enough
uv pip install --python .venv-cpu/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-cpu/bin/python --no-deps -e .
.venv-cpu/bin/python -c "import mujoco; from mujoco import batch; print('mujoco', mujoco.__version__)"
.venv-cpu/bin/python -c "from spider.simulators import mjbatch; import spider.viewers"
```

Expected today: `mujoco 4.2.0`. On a machine with a display, `opencv-python` may take the place of
`opencv-python-headless`. The tables of this page and its twenty-, thirty- and sixty-seed figures were made in
this environment (MuJoCo 4.2.0, torch 2.16.0 for the CPU); the search behind the lighter budget ran with MuJoCo
4.0.1, and the page says where a figure is the search's.

MuJoCo 4.0.1, the version UniSim pins, serves as well, so the line above leaves the version open. The two were
compared on thirty seeds of each clip with the default budget, on one machine, in two environments that differ
in the MuJoCo packages only. GigaHands lost 0 of 30 runs with 4.0.1 and 1 with 4.2.0, and 2 and 1 runs were lost
or more than 35 mm off in the mean; ARCTIC lost none and had 1 and 2 runs more than 30 mm off; OakInk-v2 had
neither (Fisher's exact test gives p = 1.0 on each count). The mean object error is 25.5, 9.3 and 20.6 mm with
4.0.1 against 24.0, 9.2 and 21.3 mm with 4.2.0. A seed's digits differ between the two versions; the ten-seed
rows with 4.0.1 are on [UniSim's page](./workflow-unisim.md#numbers).

The example dataset is the README's (`git clone https://huggingface.co/datasets/retarget/retarget_example
example_datasets`). If it is fetched file by file with `huggingface_hub` instead, the links
`processed/oakinkv2/assets/robots` and `processed/arcticv2/assets/robots` (to `../../oakink/assets/robots`) arrive
as text files that hold their target; make them links again.

## Run

```bash
# GigaHands, both hands pour tea
.venv-cpu/bin/python examples/run_mjbatch.py +override=gigahand \
    task=p36-tea embodiment_type=bimanual data_id=0 robot_type=xhand

# OakInk-v2, the right hand picks a spoon
.venv-cpu/bin/python examples/run_mjbatch.py +override=oakinkv2 \
    task=pick_spoon_bowl embodiment_type=right data_id=0 robot_type=xhand
```

`examples/config/mjbatch.yaml` is the default configuration with `simulator: mjbatch` and `device: cpu`;
everything else is set as for `run_mjwp.py` (`+override=...`, `seed=...`, `save_video=false`; the viewer options
go to the same functions of `spider.viewers`). `simulator=unisim` runs the same on UniSim's worlds, in
[its environment](./workflow-unisim.md). The [DexRetargetBench workflow](./workflow-h2r.md) uses the same two
words for the planner worlds of its own runner (`examples/run_h2r.py` with `spider/simulators/h2r.py` and
`h2r_unisim.py`); with this runner `simulator=mjbatch` is `spider/simulators/mjbatch.py` and `simulator=unisim`
adds `spider/simulators/unisim.py`. Neither workflow imports the other's simulator modules.

With the defaults the Viser viewer opens at `http://localhost:8080` and, as with `run_mjwp.py`, the process stays
up after the run until Ctrl+C. For a run that ends by itself (in a script, on a machine without a browser) add
`show_viewer=false`, or `+wait_on_finish=false` to keep the viewer during the run. The video needs an OpenGL
context: on a machine without a display set `MUJOCO_GL=egl` (or `osmesa`), or pass `save_video=false`.

The worlds step on one thread per CPU the process may run on; bound it with `taskset -c 0-23`.
On 24 cores the GigaHands clip (7.5 s of motion, 1,024 samples) takes about 52 s, and 28 s with the
lighter budget below.

**Output**, in the trial's folder, beside what MJWP writes there:

```
example_datasets/processed/gigahand/xhand/bimanual/p36-tea/0/
├── trajectory_mjbatch.npz      # qpos, qvel, ctrl, time per control tick, and the optimizer's records
├── visualization_mjbatch.mp4   # the run with the reference drawn over it in green (save_video)
└── config_mjbatch.yaml         # the processed configuration
```

With `simulator=unisim` the three are named `..._unisim`. The trajectory file has the layout of
`trajectory_mjwp.npz`, so the post-processing reads it by name:

```bash
.venv-cpu/bin/python spider/postprocess/get_success_rate.py --dataset-name=gigahand --robot-type=xhand \
    --embodiment-type=bimanual --data-type=mjbatch
```

The script prints each trial's mean object error and whether it counts as a success: the object within 0.1 m and
0.5 rad of the reference in the mean. The GigaHands clip sits at that rotation threshold on every simulator (the
Success column under [Numbers](#numbers)), so a single run can read as failed: the run of the first command
above does, at 0.57 rad.

## A lighter budget

`examples/config/override/light.yaml` is laid over a dataset's override: half the samples (`num_samples: 512`)
and nothing else.

```bash
.venv-cpu/bin/python examples/run_mjbatch.py "+override=[gigahand,light]" \
    task=p36-tea embodiment_type=bimanual data_id=0 robot_type=xhand
```

On sixty seeds of each of the three clips it loses no run and is level with the default budget by SPIDER's
success script: 43 against 45 of 60 runs on GigaHands (Fisher's exact test, p = 0.84), 60 of 60 with either on
OakInk-v2; the script does not process ARCTIC (see Numbers). **Its price** is on OakInk-v2: the object is 2.1 mm
further from the reference (11.4 against 9.3 mm, 1.8 times the default's seed spread) and varies more from seed
to seed (a spread of 5.6 against 1.2 mm); one of the sixty runs lets the spoon go in the clip's last second
(0.94 s beyond 10 cm, just under this page's rule for a lost object). On ARCTIC the wrists are 0.8 mm further
from theirs, 0.5 of a seed spread, and the object is level; on GigaHands no measure differs beyond chance.
Seconds per clip by the number of cores (`show_viewer=false save_video=false`; a machine with two Xeon 6975P-C,
nothing else on the cores; the median of seeds 0 to 2 only, and a seed's time goes with the iterations it
takes):

| Clip | Budget | 4 cores | 8 cores | 16 cores | 24 cores |
|---|---|---|---|---|---|
| GigaHands `p36-tea` (7.5 s) | default | 143 | 86 | 57 | 52 |
|  | `light` | 76 | 46 | 31 | 28 |
| OakInk-v2 `pick_spoon_bowl` (4.5 s) | default | 55 | 32 | 20 | 17 |
|  | `light` | 39 | 24 | 16 | 14 |
| ARCTIC `s01-box_use_01` (3.0 s) | default | 57 | 35 | 23 | 20 |
|  | `light` | 29 | 18 | 12 | 10 |

**Which budget for how many cores.** `light`, on any machine. How many samples a clip needs is set by the clip
and not by the cores, so there is nothing for the runner to choose by them; the cores set the time. For a second
of motion expect `light` to compute 3 to 4 s on 24 cores, 4 s on 16, 5 to 6 s on 8 and 9 to 10 s on 4 (the
default budget: 4 to 7, 4 to 8, 7 to 12 and 12 to 19 s). More cores help less than their number: from 8 to 24 a
clip takes 39 to 43 percent less time with `light` (40 to 48 with the default budget), and 48 gained little over
24 on this machine (26, 14 and 11 s for `light` on the three clips). Only the worlds' step uses the cores: in
the first two control ticks of the GigaHands clip with `light` it took 15 s on 8 cores, 6 s on 24 and 4 s on 48,
and the reward, the terminate rule and the trace that follow every step, in torch, 7, 7 and 10 s. Fewer than 512
samples are not offered: see the floor below.

How it was chosen, and where the floor is. A search on `mujoco.batch` with MuJoCo 4.0.1 (UniSim's
environment), with the default randomization, ten seeds a cell, some 2,000 runs: samples from 1,024 down to 64
against `max_num_iterations` from 32 down to 2; then, at the reduced sample counts, the temperature, the noise
scale, the threshold that ends a tick's iterations early (`improvement_threshold`) and the planning horizon.
Then the candidates on twenty seeds a clip in this page's environment, and what twenty seeds left open on
sixty. Of the figures below, those on fewer than 256 samples, on the iteration cap and on the horizon are the
search's; the others are the twenty- and sixty-seed runs'.

- **Fewer samples is the saving, down to 512.** At 256 samples (with the softer weighting of the next point,
  twenty seeds) OakInk-v2 is 3.1 mm worse, nearly three times its seed spread, and loses one run. Below 256
  GigaHands loses runs (at the override's iteration cap one of ten at 128 samples and three at 64; more
  iterations do not bring them back) and OakInk-v2 doubles its error. Between 512 and the default, 768 samples
  (twenty seeds) have GigaHands at 13 of 20 a success against 14 of 20 and OakInk-v2 1.2 mm further off, 1.03
  times its seed spread.
- **A softer weighting of the best samples does not pay for itself.** With `temperature=3.0` beside the 512
  samples, OakInk-v2 is back within its seed spread (twenty seeds: 9.7 against 9.1 mm), and that was this page's
  first lighter budget. Sixty seeds of the GigaHands clip showed what it costs there: 32 runs a success by
  SPIDER's rule against 45 with the default budget, 13 fewer (Fisher's exact test, p = 0.02). On twenty seeds 12
  against 14 had not been beyond chance. Temperatures of 1.5 and 2.0 shift the teapot's rotation in the same way
  (twenty seeds: 11 of 20 and 12 of 20 a success).
- **A lower `max_num_iterations` is not a saving.** It also sets how fast the sampling noise shrinks from one
  iteration to the next, and the early stop ends most ticks before the cap anyway. At half the override's cap
  GigaHands is 8 degrees worse for 31 iterations a clip in the place of 37, ARCTIC 2.8 mm worse, and OakInk-v2
  loses one run of ten; lower caps are worse on all three.
- **A shorter horizon is not a saving either.** A tick's work goes with the horizon it plans: 3.0 s in the three
  overrides, of which 1.5 s are carried out. At 2.0 s and 1,024 samples GigaHands loses the teapot at the lift
  in ten of ten seeds and OakInk-v2 is 3 to 5 mm worse; only ARCTIC holds. Ending the noise ramp where the
  shorter horizon ends, or carrying out 1.0 s of it (tried at 512 samples), does not change that.
- **More iterations buy object accuracy at the hands' cost.** With `improvement_threshold=0.003` and 256 samples
  the GigaHands teapot is 3 degrees closer to the reference than with the default, for 60 iterations a clip in
  the place of 36, but the wrists are 5 mm further from theirs; on twenty seeds that is beyond the default's
  seed spread, so it is not the lighter budget of this page.

## How the worlds are used

`spider/simulators/mjbatch.py` has the simulator interface once, for both kinds of worlds: the runtime scene, the
contact settings below, the rewards and the function set. A set of worlds has **one stepped world**, the
trajectory that is saved, which is only ever stepped (bit for bit what plain MuJoCo gives on the same model), and
`num_samples` **rollout worlds** that restart from it.

With `simulator=mjbatch` all of them are one `mujoco.batch.Batch`. When a rollout starts, the stepped world's
whole state is copied to the rollout worlds (double precision, the solver's warm start, the time), the group's
pair margins are written per world and the objects get the randomization's offset; nothing is compiled again.
UniSim cannot set a state without a reset or vary a model per world, so `simulator=unisim` keeps the stepped
world apart and compiles rollout worlds per margin ([its page](./workflow-unisim.md)).

The runner builds the randomization groups as `run_mjwp.py` does. With the default `num_dr: 1` that is one group
at the lower end of `pair_margin_range` and `xy_offset_range`: every rollout runs with a pair margin of -5 mm and
the objects moved by -5 mm in x and y, and the stepped world with neither.

**Contact is made as the MJWP workflow makes it.** SPIDER's settings were found with MuJoCo Warp 3.7, and
MuJoCo 4.0 changed two defaults that matter for fingers on a mesh object:

- *Contact points per pair of convex geoms.* MuJoCo 3.7 and MuJoCo Warp 3.7 make one point unless a model asks
  for more (an enable flag); MuJoCo 4.0 makes several unless a model turns that off (a disable flag).
- *A negative pair margin where a sphere or capsule meets a mesh*, which is what the finger-object pairs of these
  scenes are. MuJoCo 3.7 and MuJoCo Warp 3.7 let the two sink into each other by half of it, MuJoCo 4.0 by all of
  it (a capsule resting on a mesh at -5 mm: 2.5 mm and 5 mm).

The simulator therefore writes `<flag multiccd="disable"/>` into the runtime scene and halves a rollout group's
negative margin on those pairs (`_CONTACT_FLAGS` and `_ROUND_ON_MESH_MARGIN` in `spider/simulators/mjbatch.py`),
so that `pair_margin_range` means the same in both workflows. That is why it asks for MuJoCo 4.0 or later; a test
checks the two facts on the installed MuJoCo. Positive margins are written as they are: the default range reaches
+5 mm, which is used only with `num_dr` above 1, and there MuJoCo Warp 3.7 acts differently again from both C
engines. The simulator does not imitate that, and no number of this page uses it.

Measured from eight grasp states of recorded runs (five of the GigaHands clip, two of OakInk-v2, one of ARCTIC)
with the controls held for 0.6 s: how far from MuJoCo Warp's object pose MuJoCo 4.0.1 ends, mean position and
rotation.

| MuJoCo 4.0.1 | The scene's margins (stepped world) | -5 mm on every pair (rollouts of the default group) |
|---|---|---|
| as it comes | 3.0 mm, 2.2 deg | 9.2 mm, 3.7 deg |
| one contact point per pair | 0.1 mm, 0.0 deg | 26.4 mm, 8.9 deg |
| half the margin on those pairs | 3.0 mm, 2.2 deg | 1.9 mm, 1.3 deg |
| both (the simulator) | 0.1 mm, 0.0 deg | 0.3 mm, 0.1 deg |

In closed loop the two settings are what brings the GigaHands clip to MJWP's level: without them ten seeds on
UniSim's worlds gave 47.4 mm and 39.3 degrees of object error (six seeds ended at 52 to 61 mm and 44 to 47
degrees, one at 42 mm), with them 24.5 mm and 27.9 degrees. Either setting alone left seeds of one clip or
another behind.

The worlds compile the trial's `scene.xml` as a runtime scene: the asset folders made absolute, the solver
settings that `mjwp.setup_mj_model` puts on its compiled model written into `<option>`, and the contact flag.

| Function of the simulator interface | What it does |
|---|---|
| `setup_env` | the stepped world at the reference's first state, one step in (as MJWP) |
| `step_env` | one physics step of the active worlds; `perturb_force` / `perturb_torque` as a wrench on the object bodies |
| `save_state`, `load_state` | the stepped world's state; rollout worlds put back to it |
| `save_env_params`, `load_env_params` | switch between the stepped world and the rollout worlds under a group's `pair_margin` (written as described above); `xy_offset` moves every object in x and y |
| `get_reward`, `get_terminal_reward`, `get_terminate` | MJWP's formulas (tested against them); the tracking error, which the reward and the terminate mask of a step both read, is computed once per state |
| `get_trace` | site positions as MuJoCo leaves them after a step |
| `copy_sample_state` | rollout worlds take the state of other rollout worlds |
| `sync_env` | nothing to do: rollout worlds restart from the stepped world |

## What runs

The shipped overrides of the README's clips, as they are, with `examples/run_mjbatch.py` (one control tick each,
`simulator=mjbatch`):

| Override | Clip | Runs |
|---|---|---|
| `gigahand` | GigaHands `p36-tea`, xhand, both hands | yes |
| `gigahand_fast` | the same | yes, with this runner's loop: the retry settings of `run_mjwp_fast.py` in the file are not read |
| `gigahand_origin` | the same | yes with `data_id=0` (the file names trial 10, which the example dataset does not hold) |
| `gigahand_act` | the same | no: contact guidance |
| `oakinkv2` | OakInk-v2 `pick_spoon_bowl`, xhand, right hand | yes |
| `oakinkv2_fast` | the same | yes, as `gigahand_fast` |
| `arcticv2` | ARCTIC `s01-box_use_01`, xhand, both hands | yes |
| `arcticv2_fast` | the same | yes, as `gigahand_fast` |
| `light` over `gigahand`, `oakinkv2`, `arcticv2` | the three clips | yes |

Other hands: the GigaHands clip was also run for one control tick with `robot_type=allegro`, `inspire`, `ability`
and `schunk`.

Not carried over from `run_mjwp.py`:

- **contact guidance** (`contact_guidance=true`, the `*_act` overrides and `scene_act.xml`): it anneals gains on
  object actuators per iteration, which is not built here. The run stops with a message;
- **Gibbs sampling** and the **initial-state sanity check** of the MJWP runner;
- `scene_eq.xml` (`num_dyn > 1`) and the humanoid embodiments were not tried: the reward and terminate rules
  have their branches, no humanoid scene was loaded.

## What differs from MJWP

- **The engine.** The model constants are the scene's in both; MJWP steps them with MuJoCo Warp 3.7 on the GPU
  in single precision, this workflow with MuJoCo 4.0 or later on the CPU in double precision. With the contact
  settings above the two agree closely, not bit for bit. The controls of whole MJWP runs replayed open loop in
  MuJoCo 4.0.1, largest distance of the object from the GPU recording over the clip: GigaHands, two runs with
  both randomization ranges zero, 2.4 and 1.3 mm in 7.5 s (18 and 88 mm without the settings); three runs with
  the default ranges, 5 and 11 mm and one that parts from the recording at the pour; ARCTIC, two runs, 8 and 12
  mm. The OakInk-v2 clip does not replay: its first step already differs by 5 mm. Compare runs over seeds, not
  steps.
- **What changes a run's digits.** On one machine and in one environment a run repeats to the bit, on any number
  of cores. Another CPU model gives other digits for the same seed, and so do `torch.compile` on or off
  (`+use_torch_compile=false`) and another MuJoCo version; the runs are of the same quality, like another seed.
  MuJoCo is not the source of the difference between machines: the same 750 controls replayed on an Intel and on
  an AMD machine give the same states to the bit. torch's elementary functions are one: with torch 2.16 `exp`,
  `acos`, `sqrt` and others differ in their last bits between the two CPU models, and the rewards and the sample
  weights go through them.
- **The object offset of the domain randomization** moves x and y of every object; MJWP's bimanual branch
  addresses other entries of the first object's pose (`mjwp.load_env_params`).

## Numbers

Object and hand against the reference with the README's settings: how many runs lose the object, and over the
runs that hold it the mean (smallest to largest) of the object's position and rotation error and of the wrist's
position error over the clip. A run **loses the object** when the object is more than 10 cm from the reference
for more than a second in all. **Success** is SPIDER's own rule, as `spider/postprocess/get_success_rate.py`
prints it for a run: the object within 0.1 m and 0.5 rad of the reference in the mean over the motion. "Default"
is the randomization of `examples/config/default.yaml` (see above), "none" is `pair_margin_range=[0,0]
xy_offset_range=[0,0]`; `light` is the lighter budget.

| Clip | Randomization | Simulator | Seeds | Lose the object | Object mm | Object deg | Wrist mm | Success | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| GigaHands `p36-tea` (7.5 s) | default | mjbatch | 0-59 | 1 of 60 | 24.2 (20.2-32.1) | 26.1 (22.0-31.4) | 44.1 | 45 of 60 | 52 |
|  |  | mjbatch, `light` | 0-59 | 0 of 60 | 25.2 (19.5-44.0) | 26.4 (16.0-33.3) | 44.3 | 43 of 60 | 28 |
|  |  | MJWP | 0-59 | 0 of 60 | 23.6 (18.4-50.8) | 25.4 (18.3-36.4) | 43.6 | 50 of 60 | 52 |
|  | none | mjbatch | 0-9 | 2 of 10 | 22.5 (21.2-24.1) | 24.9 (24.3-25.3) | 40.1 | 10 of 10 |  |
|  |  | MJWP | 0-9 | 2 of 10 | 22.1 (17.8-27.9) | 21.1 (7.4-25.6) | 40.4 | 10 of 10 |  |
| OakInk-v2 `pick_spoon_bowl` (4.5 s) | default | mjbatch | 0-59 | 0 of 60 | 9.3 (7.0-12.6) | 9.6 (7.5-17.9) | 12.9 | 60 of 60 | 17 |
|  |  | mjbatch, `light` | 0-59 | 0 of 60 | 11.4 (7.0-50.1) | 10.1 (7.2-43.4) | 13.3 | 60 of 60 | 14 |
|  |  | MJWP | 0-9 | 3 of 10 | 21.3 (14.7-43.7) | 41.4 (22.5-57.0) | 17.1 | 2 of 10 | 42 |
|  | none | mjbatch | 0-9 | 0 of 10 | 8.0 (6.8-8.9) | 6.7 (6.3-7.2) | 11.2 | 10 of 10 |  |
|  |  | MJWP | 0-9 | 0 of 10 | 9.7 (7.9-14.2) | 8.9 (8.0-10.5) | 16.2 | 10 of 10 |  |
| ARCTIC `s01-box_use_01` (3.0 s) | default | mjbatch | 0-59 | 0 of 60 | 20.8 (16.9-44.3) | 6.2 (4.5-13.2) | 42.6 | not processed | 20 |
|  |  | mjbatch, `light` | 0-59 | 0 of 60 | 20.4 (16.6-28.2) | 6.1 (4.6-8.7) | 43.5 | not processed | 10 |
|  |  | MJWP | 0-9 | 0 of 10 | 19.2 (16.6-21.7) | 5.6 (5.0-6.3) | 43.5 | not processed | 21 |
|  | none | mjbatch | 0-9 | 0 of 10 | 21.1 (18.5-23.0) | 4.9 (4.4-5.9) | 43.9 | not processed |  |
|  |  | MJWP | 0-9 | 0 of 10 | 21.2 (17.8-24.7) | 5.1 (4.3-6.5) | 43.7 | not processed |  |

How the rows were run. mjbatch: the commands above with `seed=N show_viewer=false save_video=false`, in the
environment of this page, on one machine; seconds are the median of seeds 0 to 2 on 24 cores with nothing else on
them. MJWP: `examples/run_mjwp.py` with the same words on one L40S GPU, with the versions `uv.lock` pins (MuJoCo
3.7.0, MuJoCo Warp 3.7.0.1), at the public main `1d607af`; of the GigaHands row with the default randomization,
seeds 0 to 9 two commits before it (`4471700`: the MJWP path differs there in one viewer line) and seeds 10 to
59 on a second L40S; the OakInk-v2 rows with `+sanity_check_seconds=0.0` (see the notes below).

The GigaHands clip's rotation error as SPIDER's script computes it, on the same sixty seeds of the default
randomization (UniSim's worlds: the first thirty), with the softer weighting that was tried for the lighter
budget (`temperature=3.0` beside its 512 samples) as a row of its own:

| Simulator | Seeds | Success | Rotation error rad, mean | Median (quartiles) | Lose the object | Object mm | Object deg |
|---|---|---|---|---|---|---|---|
| MJWP | 0-59 | 50 of 60 | 0.465 | 0.455 (0.440, 0.488) | 0 of 60 | 23.6 (18.4-50.8) | 25.4 (18.3-36.4) |
| mjbatch | 0-59 | 45 of 60 | 0.482 | 0.468 (0.450, 0.508) | 1 of 60 | 24.2 (20.2-32.1) | 26.1 (22.0-31.4) |
| mjbatch, `light` | 0-59 | 43 of 60 | 0.484 | 0.474 (0.456, 0.521) | 0 of 60 | 25.2 (19.5-44.0) | 26.4 (16.0-33.3) |
| mjbatch, `light` with `temperature=3.0` | 0-59 | 32 of 60 | 0.508 | 0.496 (0.468, 0.550) | 0 of 60 | 25.9 (20.2-49.2) | 27.9 (17.9-37.4) |
| UniSim's worlds | 0-29 | 21 of 30 | 0.483 | 0.467 (0.447, 0.527) | 0 of 30 | 25.6 (20.2-49.4) | 26.5 (23.3-34.5) |

What the rows say:

- **Default randomization.** GigaHands: one of sixty mjbatch seeds loses the teapot (MJWP: none of sixty); the
  others are 0.6 mm and 0.7 degrees behind MJWP in the mean. ARCTIC: nobody loses the box, but two of sixty
  mjbatch seeds are at 38 and 44 mm, where the box stays above the reference while it is lowered in the last
  control tick; the other 58 are within 16.9 to 28.9 mm, MJWP's ten within 16.6 to 21.7 mm. OakInk-v2: mjbatch
  holds and tracks the spoon in all sixty seeds; MJWP loses it in three of ten and turns it in the others.
- **No randomization.** GigaHands loses the teapot at the lift in two of ten seeds on both simulators; OakInk-v2
  and ARCTIC are level.
- **The lighter budget** loses no run in its 180 and is level with the default budget by SPIDER's rule; its
  price is the OakInk-v2 object, 2.1 mm further off ([above](#a-lighter-budget)).
- **SPIDER's success.** The GigaHands clip sits at the rule's 0.5 rad on every simulator (the second table), so
  its runs fall on either side of it. With the default budget MJWP and mjbatch are level: by a rule fixed before
  thirty fresh seeds were run (a permutation test on their mean rotation error) p = 0.46, with 24 against 24 of
  30 runs a success. Pooled over the sixty seeds the counts are 50 and 45 (Fisher's exact test, p = 0.37) and
  the mean rotation error is 1.0 degrees lower on MJWP (p = 0.049), carried by the first thirty. UniSim's worlds
  have 21 of 30 on the first thirty seeds, as mjbatch has. `light` is level with the default budget: 43 of 60 (p
  = 0.84). The softer weighting that was tried with it is not: 32 of 60 (p = 0.02; against MJWP p = 0.001). The
  runs that are not a success are mostly those in which the teapot is turned further at the lift and the carry:
  30 degrees or more off the reference between 2 and 4 s, against 20 to 29 in the other runs. That happens in
  14, 20, 22 and 29 of the sixty runs on MJWP, on mjbatch, with `light` and with the softer weighting, and 9 of
  10, 15 of 15, 16 of 17 and 25 of 28 of the runs that are not a success are among them. Without randomization
  every run of both simulators is a success, the two of ten that lose the teapot for a while included: the rule
  reads the mean. OakInk-v2: every mjbatch run with either budget; MJWP 2 of 10 with the default randomization.
  The script processes no run of the ARCTIC clip (see the notes below).

## Notes on the MJWP workflow

Seen while making the MJWP rows above, at the public main `1d607af` with the versions `uv.lock` pins:

- With the default randomization group `run_mjwp.py` turned the spoon of the OakInk-v2 clip in every one of ten
  seeds (object rotation error 22 to 73 degrees, 8.0 to 10.5 with both ranges zero) and lost it in three.
- The README's command for the OakInk-v2 clip stops at the initial-state sanity check of `run_mjwp.py`; the MJWP
  rows of that clip were run with `+sanity_check_seconds=0.0`.
- `num_dr=0` does not run with `run_mjwp.py` (no randomization group is built); "none" above sets both ranges to
  zero.
- `spider/postprocess/get_success_rate.py` processes no run of the ARCTIC clip, of any simulator: the clip's
  reference is at 30 Hz, and the script stops at "ref_dt/sim_dt must be a positive integer" and prints "No valid
  trajectory files found!".
- In MuJoCo Warp 3.7 a negative pair margin acts by half where a sphere or capsule meets a mesh, not at all
  between two meshes or a mesh and a box, and in full between capsules, a capsule and a box, and a mesh and a
  plane (a body resting on a slab at -5 mm), so `pair_margin_range` acts differently per kind of pair.
- MuJoCo 4.0 changes the two contact defaults named under "How the worlds are used" beneath an unchanged
  configuration; a move of the MJWP workflow to it would need the same two settings to keep its behaviour (seen
  here in the C engine; a newer MuJoCo Warp was not tried).

## Tests

```bash
.venv-cpu/bin/python -m pytest spider/simulators/mjbatch_test.py
```

The tests write a small scene themselves. They check the runtime scene, the contact settings and the rewards
everywhere; the worlds of each kind where they can be built (`mjbatch` with MuJoCo 4.0 or later, `unisim` where
UniSim is installed); and, where `warp` and `mujoco_warp` are installed (SPIDER's own environment), the rewards,
the terminate rule and the solver settings against `spider/simulators/mjwp.py`.

## Note for maintainers

- The tracking error, its weights and the terminate rule are written a second time in `mjbatch.py`, as each
  simulator module has its own: `mjwp.py` imports Warp at the top, so they cannot be imported from it without
  Warp. Moving those Warp-free functions into a module of their own would let the backends share them.
- The runner sets `OMP_WAIT_POLICY=passive` before torch is imported, unless the variable is set already: torch's
  idle OpenMP threads spin by default and so starve the worlds' worker threads on the same cores. One control
  tick of the OakInk-v2 clip on 24 cores took 14.4 s without it and 5.2 s with it (means of two runs), with the
  same states to the bit; on UniSim's worlds 16.8 s and 6.8 s.
- When MuJoCo moves on, rerun the tests: the stepped world is compared with plain MuJoCo bit for bit, and the two
  contact facts are checked on the installed version.
