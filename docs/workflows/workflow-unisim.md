# Workflow: UniSim (CPU)

The [MJWP scenes on the CPU](./workflow-mjbatch.md) workflow with the worlds of
[UniSim](https://github.com/unilabsim/unisim) in the place of MuJoCo's own batch API:
`examples/run_mjbatch.py simulator=unisim`. The runner, the simulator interface
(`spider/simulators/mjbatch.py`), the contact settings, the rewards and what runs are that page's; this page has
what is UniSim's: its environment, how its worlds are used (`spider/simulators/unisim.py`), and its numbers beside
the others'.

## Install

UniSim's MuJoCo backend needs MuJoCo 4.0.1, so it gets an environment of its own:

```bash
uv venv --python 3.12 .venv-unisim
uv pip install --python .venv-unisim/bin/python "mujoco==4.0.1" "mjbatch-uni==0.3.4" \
    "unisim-core[mujoco] @ git+https://github.com/unilabsim/unisim.git@4473cb37ae87a24193840f7a5c6cda2c8b400daa"
# UniSim's tensor interface takes torch tensors and does not install torch; the CPU build is enough
uv pip install --python .venv-unisim/bin/python torch --index-url https://download.pytorch.org/whl/cpu
# what the runner, the viewers and the post-processing import
uv pip install --python .venv-unisim/bin/python numpy scipy pandas loguru tyro hydra-core omegaconf \
    loop-rate-limiters matplotlib "imageio[ffmpeg]" opencv-python "rerun-sdk==0.26.2" viser trimesh pytest
uv pip install --python .venv-unisim/bin/python --no-deps -e .
.venv-unisim/bin/python -c "import importlib.metadata as m; print(*(f'{p} {m.version(p)}' for p in ('unisim-core', 'mjbatch-uni', 'mujoco')))"
.venv-unisim/bin/python -c "from spider.simulators import mjbatch, unisim; import spider.viewers"
```

Expected: `unisim-core 2.9.2 mjbatch-uni 0.3.4 mujoco 4.0.1`. On a machine without a display, install
`opencv-python-headless` in the place of `opencv-python`. The module was written against these versions (UniSim
at the commit above); it uses UniSim's public interface only. `simulator=mjbatch` runs in this environment too.

## Run

```bash
# GigaHands, both hands pour tea
.venv-unisim/bin/python examples/run_mjbatch.py simulator=unisim +override=gigahand \
    task=p36-tea embodiment_type=bimanual data_id=0 robot_type=xhand

# OakInk-v2, the right hand picks a spoon
.venv-unisim/bin/python examples/run_mjbatch.py simulator=unisim +override=oakinkv2 \
    task=pick_spoon_bowl embodiment_type=right data_id=0 robot_type=xhand
```

Everything else is as on the [other page](./workflow-mjbatch.md#run): the viewer (add `show_viewer=false` for a
run that ends by itself), the video, the lighter budget. The outputs carry the simulator's name
(`trajectory_unisim.npz`, `visualization_unisim.mp4`, `config_unisim.yaml`; post-processing with
`--data-type=unisim`). UniSim starts one worker per CPU the process may run on; bound it with `taskset -c 0-23`.

The lighter budget was run on UniSim's worlds as well (`simulator=unisim "+override=[gigahand,light]"` and the
like): on ten seeds of each clip it lost no run, with a mean object error of 24.6, 10.9 and 21.2 mm where the
default budget has 24.0, 9.3 and 23.0 mm on the same seeds (the largest difference per clip, in the default's
seed spreads: GigaHands +0.2 (mm); OakInk-v2 +1.8 (jitter); ARCTIC +0.1 (jitter)); by SPIDER's success rule 9 of
10 GigaHands runs are a success (6 with the default budget) and 10 of 10 on OakInk-v2. Ten seeds a clip carry no
more than that; the [other page](./workflow-mjbatch.md#a-lighter-budget) has sixty on `mujoco.batch` worlds.

## How UniSim's worlds are used

UniSim sets a state only as a reset in single precision (time, warm start and controls are cleared), and has no
per-world contact margin. So `spider/simulators/unisim.py` keeps two kinds of worlds:

- **one stepped world**, the trajectory that is saved. It is only ever stepped: double precision, the solver's
  warm start kept, bit for bit what plain MuJoCo gives on the same model;
- **rollout worlds**, `num_samples` per pair margin of the domain randomization, compiled with that margin. When
  a rollout starts they are reset to the stepped world's state, with the randomization's object offset. So a
  rollout starts from that state rounded to single precision, with a cold solver.

UniSim compiles a scene from a file, so each kind gets a copy of the runtime scene in a temporary folder, with
one `framepos` sensor per named site (UniSim hands out sensors, not site positions). UniSim drops the visual
geoms; joints, actuators, sites and contact pairs are the scene's.

That start of a rollout is the only difference between the two kinds of worlds: with it imitated in the
`mujoco.batch` worlds by a test driver (a reset to the state in single precision), `simulator=mjbatch` gave the
runs of `simulator=unisim` to the digit on the three clips.

## Numbers

UniSim's worlds beside the `mujoco.batch` worlds in the same environment (MuJoCo 4.0.1, torch 2.16.0 for the
CPU) and beside MJWP, ten seeds a row, as on the [other page](./workflow-mjbatch.md#numbers): how many runs lose
the object (more than 10 cm from the reference for more than a second in all), and over the runs that hold it
the mean (smallest to largest) of the object's position and rotation error and of the wrist's position error.
Success is SPIDER's own rule, as on the other page.

| Clip | Randomization | Worlds | Seeds | Lose the object | Object mm | Object deg | Wrist mm | Success | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| GigaHands `p36-tea` (7.5 s) | default | UniSim | 0-9 | 0 of 10 | 24.0 (20.2-29.0) | 26.9 (23.6-30.1) | 43.6 | 6 of 10 | 96 |
|  |  | mjbatch | 0-9 | 0 of 10 | 24.5 (20.8-32.3) | 24.3 (18.3-28.3) | 46.0 | 8 of 10 | 62 |
|  |  | MJWP | 0-9 | 0 of 10 | 22.5 (21.4-25.7) | 25.2 (23.8-28.5) | 42.6 | 9 of 10 |  |
|  | none | UniSim | 0-9 | 2 of 10 | 21.0 (20.0-22.7) | 24.9 (24.1-25.6) | 39.9 | 10 of 10 |  |
|  |  | mjbatch | 0-9 | 2 of 10 | 22.2 (21.1-23.2) | 24.8 (24.1-25.6) | 39.4 | 10 of 10 |  |
|  |  | MJWP | 0-9 | 2 of 10 | 22.1 (17.8-27.9) | 21.1 (7.4-25.6) | 40.4 | 10 of 10 |  |
| OakInk-v2 `pick_spoon_bowl` (4.5 s) | default | UniSim | 0-9 | 0 of 10 | 9.3 (8.0-11.4) | 8.9 (7.6-12.7) | 12.7 | 10 of 10 | 29 |
|  |  | mjbatch | 0-9 | 0 of 10 | 9.2 (7.2-10.9) | 8.5 (7.5-9.2) | 12.6 | 10 of 10 | 21 |
|  |  | MJWP | 0-9 | 3 of 10 | 21.3 (14.7-43.7) | 41.4 (22.5-57.0) | 17.1 | 2 of 10 |  |
|  | none | UniSim | 0-9 | 0 of 10 | 8.0 (6.6-8.9) | 6.7 (6.2-7.2) | 11.2 | 10 of 10 |  |
|  |  | mjbatch | 0-9 | 0 of 10 | 8.0 (6.7-8.9) | 6.7 (6.3-7.2) | 11.2 | 10 of 10 |  |
|  |  | MJWP | 0-9 | 0 of 10 | 9.7 (7.9-14.2) | 8.9 (8.0-10.5) | 16.2 | 10 of 10 |  |
| ARCTIC `s01-box_use_01` (3.0 s) | default | UniSim | 0-9 | 0 of 10 | 23.0 (16.9-46.8) | 6.5 (5.0-13.5) | 43.0 | not processed | 37 |
|  |  | mjbatch | 0-9 | 0 of 10 | 20.4 (18.0-27.8) | 5.9 (4.7-7.4) | 42.5 | not processed | 25 |
|  |  | MJWP | 0-9 | 0 of 10 | 19.2 (16.6-21.7) | 5.6 (5.0-6.3) | 43.5 | not processed |  |
|  | none | UniSim | 0-9 | 0 of 10 | 21.7 (19.3-24.7) | 5.2 (4.5-6.7) | 44.2 | not processed |  |
|  |  | mjbatch | 0-9 | 0 of 10 | 21.9 (19.3-26.0) | 5.2 (4.6-5.9) | 43.3 | not processed |  |
|  |  | MJWP | 0-9 | 0 of 10 | 21.2 (17.8-24.7) | 5.1 (4.3-6.5) | 43.7 | not processed |  |

The UniSim rows were run with `simulator=unisim seed=N show_viewer=false save_video=false`. Seconds: the median
of seeds 0 to 2 on 24 cores with nothing else on them. The two kinds of worlds are level on every row (the
success counts of the GigaHands clip, 6 of 10 and 8 of 10, do not differ beyond chance: the clip sits at
the rule's rotation threshold; on thirty seeds UniSim's worlds have 21 of 30, as `mujoco.batch` has
on the same seeds in the [other page](./workflow-mjbatch.md#numbers)'s environment); on these
clips UniSim takes 96, 29 and 37 s where `mujoco.batch` takes 62, 21 and 25 s.
The MJWP rows are those of the other page.

## UniSim against MuJoCo's own batch API

Measured on the three clips' scenes with recorded states and controls, 1,024 and 2,048 worlds on 24 cores, 100
steps through contact, MuJoCo 4.0.1 in both: the states of the two are equal to the bit, with and without the
contact flag. World-steps per second with one step per call and the state read after it, as SPIDER's loop does,
at 1,024 and at 2,048 worlds: `mujoco.batch` 300,000 on the GigaHands scene, 530,000 on OakInk-v2 and 360,000 to
370,000 on ARCTIC; UniSim 100,000 and 160,000 on GigaHands, 360,000 and 210,000 on OakInk-v2, 120,000 and
180,000 on ARCTIC. For these scenes nothing measured here speaks for UniSim over MuJoCo's own batch API; what
UniSim offers is one interface over several simulators, which this workflow does not use.

## Tests

```bash
.venv-unisim/bin/python -m pytest spider/simulators/mjbatch_test.py
```

In this environment the tests build both kinds of worlds: the stepped world of each against plain MuJoCo bit for
bit, and UniSim's rollout worlds against plain MuJoCo from the reset state on the model compiled with the
group's margins.

## Note for maintainers

- When UniSim's pin moves, rerun the tests.
- UniSim (Apache License 2.0) is installed by the reader; SPIDER carries no code of it.
