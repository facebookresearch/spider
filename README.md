<div align="center">

# 🕸️ SPIDER: Scalable Physics-Informed DExterous Retargeting

<p align="center">

  <a href="https://creativecommons.org/licenses/by-nc/4.0/">
    <img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg" alt="License: CC BY-NC 4.0">
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+">
  </a>
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch">
  </a>
  <a href="https://arxiv.org/abs/2511.09484">
    <img src="https://img.shields.io/badge/arXiv-2406.12345-b31b1b.svg" alt="arXiv">
  </a>

</p>

<p align="center">

  <a href="https://jc-bao.github.io/spider-project/"><b>Project Website</b></a> •
  <a href="https://facebookresearch.github.io/spider/"><b>Documentation</b></a> •
  <a href="https://huggingface.co/datasets/retarget/retarget_example"><b>Example Dataset</b></a> •
  <a href="https://huggingface.co/datasets/retarget/retarget_full"><b>Full Dataset</b></a>

</p>

![logo](figs/teaser.png)

</div>

## News

- **2026-12-20:** SPIDER on [DexRetargetBench](https://dexretargetbench.github.io/): the sampling MPC runs as a closed-loop controller of the benchmark's evaluation server, on CPU only. Set 1 (all 50 cases): SR-Mean / SR-Max **99.9 / 98.3** against the benchmark's Baseline at 31.4 / 18.6; Set 3 test split (all 1,311 cases): **98.5 / 95.1** against 76.7 / 69.5. See the [DexRetargetBench workflow](#dexretargetbench-workflow).
- **2026-11-17:** New [CPU workflow](docs/workflows/workflow-cpu.md), now the default (`simulator=cpu`): SPIDER's sampling MPC on MuJoCo's CPU batch API, no GPU needed. It retargets **267 of 277 [ARCTIC](https://arctic.is.tue.mpg.de) sequences** onto two Sharpa hands, goes back and plans again when the object slips, and shows the motion being optimized and its planned traces in Viser. The scenes and runs are in the [example dataset](https://huggingface.co/datasets/retarget/retarget_example) (`processed/chord`); a [FlashCHORD GPU twin](docs/workflows/workflow-chord.md) runs the same loop on NVIDIA's FlashCHORD environment. [Try it](#cpu-workflow).
- **2026-09-22:** Released [SPIDER retarget_full](https://huggingface.co/datasets/retarget/retarget_full): **7,876 successful trajectories** from 2,885 source episodes across four datasets and four robot hands. [Download and inspect with Viser](#released-dataset).

## Overview

Scalable Physics-Informed DExterous Retargeting (SPIDER) is a general framework for physics-based retargeting from human to diverse robot embodiments, including both dexterous hand and humanoid robot.
It is designed to be a minimum, flexible and extendable framework for human2robot retargeting.
This code base provides the following pipeline from human video to robot actions:

![pipeline](figs/pipeline_animation.gif)


## Gallery

### Simulation results:

| Inspire Pick Tea Pot (Gigahands Dataset) | Xhand Play Glass (Hot3D dataset) | Schunk Pick Board (Oakink dataset)  | Allegro Pick Cat Toy (Reconstructed from single RGB video) |
| ---------------------------------------- | -------------------------------- | ----------------------------------- | ---------------------------------------------------------- |
| ![](figs/sim/inspire_pick_pot.gif)       | ![](figs/sim/xhand_glass.gif)    | ![](figs/sim/schunk_move_board.gif) | ![](figs/sim/allegro_pick_cat.gif)                         |


| G1 Pick                   | G1 Run                   | H1 Kick                   | T1 skip                   |
| ------------------------- | ------------------------ | ------------------------- | ------------------------- |
| ![](figs/sim/g1_pick.gif) | ![](figs/sim/g1_run.gif) | ![](figs/sim/h1_kick.gif) | ![](figs/sim/t1_skip.gif) |


### Multiple viewer support:
| Mujoco                              | Rerun                              |
| ----------------------------------- | ---------------------------------- |
| ![](figs/viewers/mujoco_viewer.gif) | ![](figs/viewers/rerun_viewer.gif) |


### Multiple simulators support:

| Genesis                      | Mujoco Warp              | IsaacGym              |
| ---------------------------- | ------------------------ | ---------------------- |
| ![](figs/sim/dexmachina.gif) | ![](figs/sim/mjwarp.gif) | ![](figs/sim/maniptrans.gif) |

### Deployment to real-world robots:

| Pick Cup                         | Rotate Bulb                         | Unplug Charger                 | Pick Duck                         |
| -------------------------------- | ----------------------------------- | ------------------------------ | --------------------------------- |
| ![](figs/real/pick_cup_real.gif) | ![](figs/real/rotate_bulb_real.gif) | ![](figs/real/unplug_real.gif) | ![](figs/real/pick_duck_real.gif) |


## Features

- First general **physics-based** retargeting pipeline for both dexterous hand and humanoid robot.
- Supports 9+ robots and 6+ datasets out of the box.
- Seemless integration with RL training and data augmentation for BC pipeline.
- Native support for multiple simulators (MuJoCo on the CPU, Mujoco Wrap, Genesis, FlashCHORD, UniSim) and multiple downstream training pipelines (HDMI, DexMachina).
- Runs as a closed-loop controller of an external physics server ([DexRetargetBench](https://dexretargetbench.github.io/)), CPU only.
- Sim2real ready.

![](figs/embodiment_support.png)

## Quickstart

Clone example datasets:

```bash
sudo apt install git-lfs
git lfs install
git clone https://huggingface.co/datasets/retarget/retarget_example example_datasets
```

No GPU? The [CPU workflow](#cpu-workflow) runs the demo on the CPU.

### (Option 1) Quickstart with uv:

Create env and install (make sure `uv` uses Python 3.12, which is what the project targets):

```bash
uv sync
```

If you already have the example datasets cloned, you can skip the preprocessing step where we convert the human data to robot kinematic trajectories.
Pick one of the three reference tasks below — each picks the right
``+override=…`` Hydra config and the right ``task`` / ``embodiment_type``
for that dataset:

```bash
uv run examples/run_mjwp_fast.py +override=gigahand_fast    task=p36-tea          embodiment_type=bimanual data_id=0 robot_type=xhand
uv run examples/run_mjwp_fast.py +override=arcticv2_fast    task=s01-box_use_01   embodiment_type=bimanual data_id=0 robot_type=xhand
uv run examples/run_mjwp_fast.py +override=oakinkv2_fast    task=pick_spoon_bowl  embodiment_type=right    data_id=0 robot_type=xhand

# To use the original (slower) config from the paper, add the _origin
# suffix to the override (gigahand only ships _origin currently):
uv run examples/run_mjwp.py +override=gigahand_origin task=p36-tea embodiment_type=bimanual
```

> Note: ``oakinkv2`` is the recommended OakInk pipeline. It loads directly
> from the official OakInk-v2 raw data, crops each clip to a short window
> centered on the grasp moment (default: 1.5s pre-grasp + 2.5s post-grasp),
> and uses the maniptrans-derived right-hand object as the manipulation
> target. The legacy ``oakink`` pipeline (which consumes the
> already-baked maniptrans pickles starting after the grasp) is still
> available via ``+override=oakink``, but for new work prefer ``oakinkv2``.

> Note: ``arcticv2`` reads Arctic raw_seqs and clips to a 4 s window
> centered on the object's motion onset (default 2 s pre / 2 s post). Only
> the object's bottom part is kept (rigid). Tasks are named
> ``<subject>-<sequence>``, e.g. ``s01-box_use_01``,
> ``s01-ketchup_use_01``, ``s01-laptop_use_01`` — see ``ARCTIC_OBJECTS`` in
> ``spider/process_datasets/arcticv2.py`` for the supported objects.

For full workflow, please refer to the [Workflow](#workflow) section.

### (Option 2) Quickstart with conda:

```bash
conda create -n spider python=3.12
conda activate spider
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Run MJWP on a processed trial:

```bash
python examples/run_mjwp.py
```

## Released dataset

[SPIDER retarget_full](https://huggingface.co/datasets/retarget/retarget_full) contains
**7,876 successful right-hand trajectories** from DexYCB, HOT3D v2, HRDexDB, and
OakInk, retargeted to Allegro, Xhand, Inspire, and Sharpa. It follows the existing
`retarget/retarget_example` directory convention and includes portable scenes,
meshes, human keypoints, IK references, and recorded robot trajectories.

The downloader and Viser inspector are included in SPIDER. From the repository root:

```bash
uv sync --frozen
uv run -m examples.lifted_bench.download_release --output-dir example_datasets/retarget_full
uv run examples/inspect_dataset.py --dataset-dir example_datasets/retarget_full
```

Open `http://localhost:8080` to select a trial, scrub frames, and play trajectories.
The bulk downloader verifies the archive and extracted file checksums. Public
downloads and inspection do not require access to the internal source archive.

All 7,876 trajectories passed checks after download; 35 default-render checks
passed. See the [release report](https://huggingface.co/datasets/retarget/retarget_full/blob/main/FULL_RELEASE.md),
[loading and inspection guide](docs/usage/lifted-datasets.md), and
[conversion and release plan](docs/development/dataset-release-plan.md).
Verification covers saved-state replay; it does not establish control-replay dynamics equivalence.

## Workflow

SPIDER is designed to support multiple workflows depending on your simulator of choice and downstream tasks.
- The CPU workflow is the default (`simulator=cpu`): MuJoCo's CPU batch API, no GPU, two Sharpa hands on ARCTIC scenes.
- Native Mujoco Wrap (MJWP) is the GPU workflow and supports dexterous hand and humanoid robot retargeting.
- The [FlashCHORD](https://nvidia-isaac.github.io/video_to_data/) workflow is the GPU twin of the CPU workflow on FlashCHORD's environment.
- We also support [Genesis](https://genesis.github.io/) simulator with [DexMachina](https://github.com/MandiZhao/dexmachina), workflow is useful for further training a policy with RL for dexterous hand.
- [HDMI](https://github.com/lecar-lab/hdmi) workflow supports humanoid robot retargeting + RL workflow with humanoid-object interaction tasks. It use [MjLab](https://github.com/mujocolab/mjlab) as its backend simulator.
- [ManipTrans](https://github.com/ManipTrans/ManipTrans) workflow supports dexterous hand retargeting with IsaacGym.
- The mjbatch workflow runs the retargeting loop and the scenes of the MJWP workflow on CPU threads, without a GPU: on MuJoCo's batch API or on [UniSim](https://github.com/unilabsim/unisim), chosen by name.
- [DexRetargetBench](https://dexretargetbench.github.io/) (H2R) workflow runs SPIDER as a closed-loop controller of the benchmark's evaluation server. It needs no GPU: the planner's worlds are MuJoCo's CPU batch API or [UniSim](https://github.com/unilabsim/unisim), chosen by name behind one interface.

### CPU Workflow

Please refer to [CPU workflow](docs/workflows/workflow-cpu.md) for details.

- SPIDER's sampling MPC on MuJoCo's CPU batch API (`mujoco.batch`): no GPU and no external library
- the same simulator interface as MJWP (`spider/simulators/cpu.py`), runner `examples/run_cpu.py`, recipe `examples/config/cpu.yaml`
- goes back and plans again when the object slips; the Viser viewer shows the motion being optimized and the planned traces

It needs MuJoCo 3.17 or later, and SPIDER's own environment pins MuJoCo 3.7 for MuJoCo Warp, so it gets a small
environment of its own. The scenes of 277 ARCTIC sequences are in the example dataset
(`example_datasets/processed/chord/sharpa/bimanual/<subject>-<object>-<use|grab>/<take>/`).

```bash
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python "mujoco>=3.17" torch numpy scipy loguru hydra-core tyro \
    opencv-python-headless "imageio[ffmpeg]" "rerun-sdk==0.26.2" viser trimesh
uv pip install --python .venv-cpu/bin/python --no-deps -e .

# open the viewer at http://localhost:8080, pick a task, press Start
.venv-cpu/bin/python examples/run_cpu.py
# start one clip at once (ARCTIC s01/laptop_use_02), still with the viewer
.venv-cpu/bin/python examples/run_cpu.py task=s01-laptop-use data_id=2 autostart=true
# headless, on 16 threads
.venv-cpu/bin/python examples/run_cpu.py show_viewer=false num_threads=16
```

A run writes `trajectory_cpu.npz`, `metrics.json` and `visualization_cpu.mp4` (the motion with the reference in
green) into the scene's directory, or into `output_dir`.

### FlashCHORD (GPU) Workflow

Please refer to [FlashCHORD workflow](docs/workflows/workflow-chord.md) for details.

- the GPU twin of the CPU workflow: the same loop, recovery and viewer on the environment of [FlashCHORD](https://nvidia-isaac.github.io/video_to_data/) (its physics and control law)
- exports FlashCHORD scenes for the CPU workflow

```bash
# in FlashCHORD's environment, with SPIDER installed into it without its dependencies
pip install --no-deps -e .
python examples/run_chord.py "data_path='REFERENCE_DIR'" output_dir=OUT autostart=true
# export a scene for the CPU workflow
python -m spider.simulators.chord_export --parquet REFERENCE_DIR \
    --out example_datasets/processed/chord/sharpa/bimanual/TASK/DATA_ID
```

### Native Mujoco Wrap Workflow

Please refer to [Native Mujoco Wrap workflow](docs/workflows/workflow-mjwp.md) for details.

- supports dexterous hand and humanoid robot retargeting

The pipeline is the same for every dataset:
``process_datasets → decompose(_fast) → [detect_contact] → generate_xml →
ik(_fast) → run_mjwp(_fast) → [read_to_robot]``. Only step 1 (the dataset
processor) is dataset-specific. Below, one canonical task per dataset.

```bash
TASK=p36-tea
HAND_TYPE=bimanual
DATA_ID=0
ROBOT_TYPE=xhand
DATASET_NAME=gigahand

# raw data lives under ${dataset_dir}/raw/gigahand/

# 1. read raw dataset → unified NPZ schema
# Gigahand — bimanual tea-pot pour (p36-tea)
uv run examples/run_mjwp.py +override=gigahand \
    task=p36-tea embodiment_type=bimanual data_id=0 robot_type=xhand

# Arctic-v2 — bimanual box pick (s01/box_use_01)
uv run examples/run_mjwp.py +override=arcticv2 \
    task=s01-box_use_01 embodiment_type=bimanual data_id=0 robot_type=xhand

# OakInk-v2 — right-hand spoon pick (pick_spoon_bowl)
uv run examples/run_mjwp.py +override=oakinkv2 \
    task=pick_spoon_bowl embodiment_type=right data_id=0 robot_type=xhand

# 2. decompose object
# default uses CoACD (accurate but slow); decompose_fast.py is a heuristic alternative
uv run spider/preprocess/decompose.py     --task=${TASK} --dataset-name=${DATASET_NAME} --data-id=${DATA_ID} --embodiment-type=${HAND_TYPE}

# 3. (optional) detect contact
uv run spider/preprocess/detect_contact.py --task=${TASK} --dataset-name=${DATASET_NAME} --data-id=${DATA_ID} --embodiment-type=${HAND_TYPE}

# 4. generate scene XML
uv run spider/preprocess/generate_xml.py   --task=${TASK} --dataset-name=${DATASET_NAME} --data-id=${DATA_ID} --embodiment-type=${HAND_TYPE} --robot-type=${ROBOT_TYPE}

# 5. kinematic retargeting (mink-based fast IK; ik.py is the slower paper version)
uv run spider/preprocess/ik_fast.py        --task=${TASK} --dataset-name=${DATASET_NAME} --data-id=${DATA_ID} --embodiment-type=${HAND_TYPE} --robot-type=${ROBOT_TYPE}

# 6. physics retargeting
uv run examples/run_mjwp.py      +override=${DATASET_NAME}      task=${TASK} data_id=${DATA_ID} robot_type=${ROBOT_TYPE} embodiment_type=${HAND_TYPE}
# faster, sampling-based variant:
uv run examples/run_mjwp_fast.py +override=${DATASET_NAME}_fast task=${TASK} data_id=${DATA_ID} robot_type=${ROBOT_TYPE} embodiment_type=${HAND_TYPE}

# 7. (optional) export for robot deployment
uv run spider/postprocess/read_to_robot.py --task=${TASK} --dataset-name=${DATASET_NAME} --data-id=${DATA_ID} --robot-type=${ROBOT_TYPE} --embodiment-type=${HAND_TYPE}
```

> Headless rendering: ``ik_fast.py`` and ``run_mjwp_fast.py`` save MP4
> previews via ``mujoco.Renderer``. On a machine without a display, prefix
> the command with ``MUJOCO_GL=egl`` (or ``osmesa``) — otherwise GLFW
> fails to init and the run aborts before saving.

### DexMachina Workflow

Please refer to [DexMachina workflow](docs/workflows/workflow-dexmachina.md) for details.

```bash
# install dexmachina conda environment following their official instructions: https://mandizhao.github.io/dexmachina-docs/0_install.html
conda activate dexmachina
# note: install spider only without mujoco warp since we only use the optimization part
pip install --ignore-requires-python --no-deps -e .
# run retargeting
python examples/run_dexmachina.py
```

### HDMI Workflow

Please refer to [HDMI workflow](docs/workflows/workflow-hdmi.md) for details.

```bash
# install HDMI uv environment following their official instructions:
# go to hdmi folder, install SPIDER with
uv pip install --no-deps -e ../spider
```

### ManipTrans Workflow

Please refer to [ManipTrans workflow](docs/workflows/workflow-maniptrans.md) for details.

```bash
# install maniptrans conda environment following their official instructions: https://github.com/ManipTrans/ManipTrans
conda activate maniptrans
# note: install spider only without mujoco warp since we only use the optimization part
pip install --ignore-requires-python --no-deps -e .
# run retargeting
python examples/run_maniptrans.py
```

### MJWP Scenes on the CPU (mjbatch) Workflow

Please refer to [mjbatch workflow](docs/workflows/workflow-mjbatch.md) for details.

- the retargeting loop of the MJWP workflow on CPU worlds: same scenes, robots, references, optimizer and rewards;
  no GPU and no Warp
- worlds by name: `simulator=mjbatch` (MuJoCo's batch API, the default: MuJoCo is all it needs) or
  `simulator=unisim` ([UniSim](https://github.com/unilabsim/unisim), see the
  [UniSim workflow](docs/workflows/workflow-unisim.md))
- not the [CPU workflow](#cpu-workflow) above (Sharpa hands on FlashCHORD-exported scenes, with a control law of
  its own): this one takes the trial folders of any dataset and robot of the MJWP workflow
- contact guidance is not supported

```bash
# environment: the CPU workflow's with MuJoCo 4.0 or later and pandas, see the workflow page
.venv-cpu/bin/python examples/run_mjbatch.py +override=gigahand \
    task=p36-tea embodiment_type=bimanual data_id=0 robot_type=xhand
# a lighter budget, half the samples: about 28 s instead of 52 s for this clip on 24 cores
# (both timed with show_viewer=false save_video=false; rendering the video adds to either)
.venv-cpu/bin/python examples/run_mjbatch.py "+override=[gigahand,light]" \
    task=p36-tea embodiment_type=bimanual data_id=0 robot_type=xhand
# the viewer stays up after a run; add show_viewer=false for a run that ends by itself
```

### DexRetargetBench Workflow

Please refer to [DexRetargetBench workflow](docs/workflows/workflow-h2r.md) for details.

- the benchmark's server owns the physics; `examples/run_h2r.py` reads the true state every control tick, plans
  from it in a batch of planner worlds and sends joint targets (two Sharpa Wave hands on free wrists)
- CPU only; planner worlds by name: `simulator=mjbatch` (MuJoCo's CPU batch API, the default) or
  `simulator=unisim` (the benchmark's own engine)

```bash
# the benchmark (https://github.com/DexRetargetBench/h2r-bench) keeps its own environment;
# the controller runs in a second one with MuJoCo 4.0.1, apart from the environment of `uv sync`
uv venv --python 3.12 .venv-h2r
uv pip install --python .venv-h2r/bin/python "mujoco==4.0.1" numpy scipy omegaconf loguru tyro
uv pip install --python .venv-h2r/bin/python <bench>/packages/h2r-io
uv pip install --python .venv-h2r/bin/python --no-deps -e .

# Set 3 (online): start the benchmark's evaluate-server on a task, then
.venv-h2r/bin/python examples/run_h2r.py --socket <socket> --task <task> +override=h2r_set3 output_dir=<out>

# Set 1 (a plan of the case is built first, then replayed or tracked)
.venv-h2r/bin/python -m spider.preprocess.h2r_reference --task <task> --output <builds> --config.initial-search 32
.venv-h2r/bin/python examples/plan_h2r.py --task <task> +override=h2r_set1 reference_dir=<builds> output_dir=<builds>
.venv-h2r/bin/python examples/run_h2r.py --socket <socket> --task <task> +override=h2r_set1 \
    reference_dir=<builds> plan_dir=<builds> output_dir=<out>
```

Success rates and AUC in %, ten evaluation seeds per case, benchmark commit `95f0c91`. The Baseline is the
benchmark's own on the same cases; both suites are run in full.

| Suite | Method | SR-Mean | SR-Max | SR-Obj-Mean | SR-Obj-Max | AUC10 |
| --- | --- | --- | --- | --- | --- | --- |
| Set 1 `v0.4`, all 50 cases | Baseline | 31.4 | 18.6 | 70.0 | 45.0 | 72.5 |
| | SPIDER `+override=h2r_set1` | **99.9** | **98.3** | **99.9** | **98.3** | **92.4** |
| Set 3 `set3-v0.1` test, all 1,311 cases | Baseline | 76.7 | 69.5 | 83.0 | 71.1 | 82.5 |
| | SPIDER `+override=h2r_set3` | **98.5** | 95.1 | **98.5** | 95.4 | **93.7** |
| | SPIDER `+override=h2r_set3_loop` | 98.4 | **95.4** | 98.4 | **95.6** | **93.7** |

The Set 1 row is the mean over three planner seeds (0, 10, 20; SR-Max between 96.8 and 99.6): a single build
gives one of the three. The Set 3 recipes were tuned on the train split's cases without HOT3D only; the test
split and the HOT3D cases of both splits were run once. Still behind the Baseline: contact chattering on Set 1
and, on the Set 3 test split, for `h2r_set3`; and wrist smoothness on Set 3, where the loop variant brings
wrist rotation jerk under the Baseline's and angular acceleration close to it but leaves wrist acceleration and
jerk above. The per-case tables of every row, and the recorded rollouts with one video per case of Set 1 and of
the Set 3 test split, are in the example dataset under `processed/dexretargetbench/`.

## Remote Development

```bash
# start rerun server
uv run rerun --serve-web --port 9876

# run SPIDER only with rerun viewer
uv run examples/run_mjwp.py viewer="rerun"
```

## License

SPIDER is released under the Creative Commons Attribution-NonCommercial 4.0 license. See `LICENSE` for details.

## Code of Conduct

We expect everyone to follow the Contributor Covenant Code of Conduct in `CODE_OF_CONDUCT.md` when participating in this project.

## Acknowledgments

- Thanks Mandi Zhao for the help with the [DexMachina workflow](https://github.com/MandiZhao/dexmachina) for SPIDER + Genesis.
- Thanks Taylor Howell for the help in the early stages of integrating [Mujoco Wrap](https://github.com/google-deepmind/mujoco_warp) for SPIDER + MJWP.
- Thanks Haoyang Weng for the help with the [HDMI workflow](https://github.com/lecar-lab/hdmi) for SPIDER + Sim2real RL.
- Inverse kinematics design is ported from [GMR](https://github.com/YanjieZe/GMR) and [LocoMujoco](https://github.com/robfiras/loco-mujoco).
- Dataset processing is ported from [Hot3D](https://github.com/facebookresearch/hot3d), [Oakinkv2](https://github.com/oakink/OakInk2), [Maniptrans](https://github.com/ManipTrans/ManipTrans), [Gigahands](https://github.com/Gigahands/Gigahands).
- The DexRetargetBench workflow is written against [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench) and [UniSim](https://github.com/unilabsim/unisim); thanks to their authors for the benchmark, its baselines and the simulator.
- Visualization inspired by other good sampling repo like [Hydrax](https://github.com/vincekurtz/hydrax) and [Judo](https://github.com/bdaiinstitute/judo).


## Citation

```bibtex
@article{pan2025spiderscalablephysicsinformeddexterous,
      title={SPIDER: Scalable Physics-Informed Dexterous Retargeting},
      author={Chaoyi Pan and Changhao Wang and Haozhi Qi and Zixi Liu and Homanga Bharadhwaj and Akash Sharma and Tingfan Wu and Guanya Shi and Jitendra Malik and Francois Hogan},
      year={2025},
      eprint={2511.09484},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2511.09484},
}
```
