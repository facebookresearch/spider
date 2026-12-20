# Workflow: DexRetargetBench (H2R)

SPIDER's sampling MPC as a closed-loop controller of [DexRetargetBench](https://dexretargetbench.github.io/)
(`h2r-bench`), a benchmark that scores how well two Sharpa Wave hands on free wrists reproduce a human
demonstration of hands and objects. Unlike the other workflows, the physics is not ours: the benchmark's
`evaluate-server` steps it, and `examples/run_h2r.py` is a client that reads the true state of every episode at each
control tick, plans from it in a batch of planner worlds, and sends joint targets. Nothing here needs a GPU.

## Overview

- A **task** is one demonstration (MANO hands and object poses at 30 Hz) with the robot assembled into one MuJoCo
  model, stepped at 300 Hz. A **case** is a task of a suite; every case is evaluated on ten seeds, and each seed
  pushes the objects with a small random force the controller does not know.
- The controller sends targets only: a position per finger joint and a pose per wrist, which soft servos follow.
  It cannot set or reset the state. The server waits for the controller, so planning is not bound to real time.
- The scores: an object must stay within 5 cm and 30 degrees of the demonstration at every frame (SR-Obj-Max) and
  within 2.5 cm and 15 degrees on average (SR-Obj-Mean); SR-Max and SR-Mean also ask the robot's fingertips and
  wrists to stay near the human's. Where a suite allows a build before the evaluation, its wall time is reported
  as the processing time.
- **Set 1** (suite `v0.4`) allows a build: a plan of each case is made beforehand and replayed or tracked
  (`+override=h2r_set1`). **Set 3** (suite `set3-v0.1`, with a train and a test split) is online only: the
  controller plans every control tick (`+override=h2r_set3`, or `+override=h2r_set3_loop`).

**Versions the numbers below were made with:** benchmark `github.com/DexRetargetBench/h2r-bench` at commit
`95f0c91` (`95f0c917f6a375586bf9d03b8a9b928362c76279`), MuJoCo 4.0.1, UniSim 2.9.2 with mjbatch-uni 0.3.4 for the
optional backend. In the controller's environment only MuJoCo is pinned; the rest was what the install lines
gave at the time: Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, OmegaConf 2.3.1, loguru 0.8.0, tyro 1.0.17 and the
benchmark's `h2r-io` 0.3.0. The HOT3D cases were run on 2026-12-20 in environments made by the same lines: Set
3's with OmegaConf 2.4.0 and the rest as named; for Set 1's, MuJoCo, NumPy, SciPy and UniSim's two packages were
recorded, at the versions named. Suites, both run here in full: `v0.4` (released suite id `069350517d35...`, 50
cases) and `set3-v0.1` (released suite id `345287cd9167...`, 10,037 cases: 8,726 train and 1,311 test).

**Data.** The suites are built from the raw datasets with the benchmark's own tools (its `docs/suites/` and
`docs/preprocess.md`; ARCTIC and MANO need their owners' registration, HOT3D its own). The numbers here cover
every case of both suites. Both suites were built at the benchmark's tags (`suite/v0.4`, `suite/set3-v0.1`) and
evaluated at `95f0c91`; their task ids are those of the release records either way. The cases without HOT3D were
run on 2026-12-17 and 18 from suites built without it, the HOT3D cases on 2026-12-20 from the full suites built
that day; every file of the earlier cases' task and demonstration folders has the same sha256 in both (Set 1: 40
cases, 2,304 files; Set 3: 9,392 cases, 327,739 files). A build is typed in a second clone of the benchmark at
the suite's tag, with the environment of that tag (its lock file is not the evaluation commit's):

```bash
git clone https://github.com/DexRetargetBench/h2r-bench.git <bench-suite>
git -C <bench-suite> checkout suite/set3-v0.1    # suite/v0.4 for Set 1
(cd <bench-suite> && uv sync --locked --extra evaluation --extra preprocess --extra viser --extra video --extra data)
```

(About a minute and 7.5 GB; the benchmark's lock takes the CUDA build of torch.)

- **Set 1.** At the tag `suite/v0.4`, with `<bench-suite>/.venv/bin/h2r-bench`: `h2r-bench prepare-suite
  suite_version=v0.4 suite.name=<name> workers=<n>`, then `h2r-bench check-suite <the path it prints>`. With
  HOT3D's data in place (fetched as the benchmark's `docs/datasets/hot3d.md` says, with its `H2R_HOT3D_ROOT` set;
  about 8.4 GB) the check prints "50 of 50 cases of suite v0.4 match the release record (identical to the
  official suite)". Without HOT3D, `'~suite.datasets.hot3d'` added to the first command gives 40 of the release's
  50 task ids ("40 of 50 cases of suite v0.4 match the release record").
- **Set 3.** At the tag `suite/set3-v0.1`, `h2r-bench prepare-suite suite_version=set3-v0.1 workers=<n>` builds
  the released suite of 10,037 cases and needs HOT3D. Here the 645 HOT3D clips were preprocessed first, by the
  tag's own per-sequence function into the benchmark's cache (31 minutes with at most 96 workers), where the
  9,392 packages of the earlier build lay; the command then assembled the suite in 20 minutes: the release's
  10,037 task ids, its split (8,726 train, 1,311 test) and its suite id. `check-suite` prints "10037 of 10037
  cases of suite set3-v0.1 match the release record (identical to the official suite)" and ends with status 1 and
  "The suite was built with other code than the release; build it from the tag suite/set3-v0.1 in the locked
  environment": the tag is six commits after the commit the release record was built at, and the two differ in
  six files of the benchmark's evaluation code and in none of the suite builder's. Without the HOT3D dataset the
  command stops at its split step, because HOT3D's test objects then have no case; the block below builds the
  9,392 cases without HOT3D instead (the release's task ids, 8,154 train and 1,238 test) by calling the
  benchmark's own functions, with the version's split rule (a case is a test case when it scores a test object)
  applied to the cases at hand. That is a large build: about 109 GB of raw data, about 1.5 hours for the
  demonstrations on a 128-CPU machine with 45 to 60 workers (a worker holds up to 3.7 GB), 27 minutes to assemble
  the suite. A reader who has the released suite runs the same tasks: give `evaluate-suite` the case ids of the
  published tables with `--cases-file`.

**Set 3 without HOT3D.** The benchmark's suite command with that one rule replaced, typed in `<bench-suite>` at
the tag `suite/set3-v0.1`, with the raw-data roots of its `docs/preprocess.md` set
(its `download-data` fetches TACO, OakInk2 and DexterHand; DexCanvas and HRDexDB are fetched as its
`docs/datasets/` say):

```bash
cat > <tmp>/set3_without_hot3d.py <<'SUITE'
import sys

from omegaconf import OmegaConf

from h2r_bench import suite as bench
from h2r_bench.config import suite_version_directory


def split_of_held_cases(version, built):
    """The version's rule on the cases at hand: a case that scores a test object is a test case."""
    listed = OmegaConf.load(suite_version_directory(version) / "suite" / bench.SPLIT_SETTING)
    test = set(listed.test_objects)
    kind = {case.case_id: "test" if bench.scored_objects(case) & test else "train" for case in built.cases}
    return {"format": bench.SPLIT_FORMAT, "test_objects": sorted(test), "cases": kind}


if __name__ == "__main__":  # the benchmark's worker processes import this file again
    bench.version_split = split_of_held_cases   # the stock rule also asks that every test object has a case
    bench.main(["suite_version=set3-v0.1", "~suite.datasets.hot3d", *sys.argv[1:]])
SUITE
.venv/bin/python <tmp>/set3_without_hot3d.py suite.name=<name> workers=<n>
```

It prints the suite's folder on its last line. Typed as it stands for HRDexDB alone (the other datasets
removed the same way), from the raw data in a new clone, it gave the 192 task ids, the split and the files of
the suite used here. `workers`: without it the benchmark takes at most 8, which is safe and slow (HRDexDB's 192
clips took 43 minutes with 32); a worker holds up to about 4 GB, so keep workers times 4 GB under half the
machine's memory. `h2r-bench check-suite` on such a suite ends with status 1 and these lines, the first because
it compares the split as a whole with the released suite's (192 for HRDexDB alone; 9392 for the whole):

```
The suite's train/test split differs from the release record
192 of 10037 cases of suite set3-v0.1 match the release record
0 cases are identical to the maintainers' build bit for bit (information only: processors differ in the last digits)
```

**What you need:** Linux, `git`, [`uv`](https://docs.astral.sh/uv/), and for the suite blocks `flock` and
`taskset` (util-linux). No GPU. Memory: a case with its ten seeds took 6 to 7 GB in runs of this page's
blocks; with six Set 3 cases at a time, 66 GB were in use at one time and 87 GB at another, when a plan build
ran beside them (11 to 15 GB a case); a plan build alone stays under 1 GB.

## Install

The benchmark keeps its own environment (Python 3.11, for `h2r-bench` and its server), made as its README says
and left as its lock file makes it. `<bench>` is where you put it:

```bash
git clone https://github.com/DexRetargetBench/h2r-bench.git <bench>
git -C <bench> checkout 95f0c917f6a375586bf9d03b8a9b928362c76279
(cd <bench> && uv sync --locked --extra evaluation --extra preprocess --extra viser)
```

The controller runs in a second environment that has the benchmark's `h2r-io` package, MuJoCo 4.0.1 (which has
`mujoco.batch`) and this repository. From this repository's root:

```bash
uv venv --python 3.12 .venv-h2r
uv pip install --python .venv-h2r/bin/python "mujoco==4.0.1" numpy scipy omegaconf loguru tyro
uv pip install --python .venv-h2r/bin/python <bench>/packages/h2r-io
uv pip install --python .venv-h2r/bin/python --no-deps -e .
# only for the tests (one compares with spider.optimizers.sampling, which imports torch) and the option below;
# the CPU build of torch is enough
uv pip install --python .venv-h2r/bin/python pytest
uv pip install --python .venv-h2r/bin/python torch --index-url https://download.pytorch.org/whl/cpu
```

That is all the controller, the plan build and the reference module import. SPIDER's own environment (`uv sync`)
pins MuJoCo 3.7.0 for MuJoCo Warp, so do not install this into it: like the [CPU workflow](workflow-cpu.md),
this one keeps a small environment of its own. The two can share one: the CPU page's install lines with
`mujoco==4.0.1`, and the benchmark's `h2r-io` added. Tried once: this workflow's tests pass in it and it builds
the same reference file byte for byte, and the CPU workflow's 48 tests pass (two of them once `matplotlib` is
installed). The numbers below were made in the small environment.

**Optional backend (`simulator=unisim`).** The planner worlds can be UniSim, the engine the server runs on,
instead of `mujoco.batch`. Take the pins from the benchmark checkout (`unisim-core` under `[tool.uv.sources]` of
its `pyproject.toml`, `mjbatch-uni` in its `uv.lock`); at commit `95f0c91`:

```bash
uv pip install --python .venv-h2r/bin/python "mjbatch-uni==0.3.4" \
    "unisim-core[mujoco] @ git+https://github.com/unilabsim/unisim.git@4473cb37ae87a24193840f7a5c6cda2c8b400daa"
# UniSim's tensor interface takes torch tensors and does not install torch (nothing to do if the test lines
# above were run)
uv pip install --python .venv-h2r/bin/python torch --index-url https://download.pytorch.org/whl/cpu
.venv-h2r/bin/python -c "import importlib.metadata as m; print(*(f'{p} {m.version(p)}' for p in ('unisim-core', 'mjbatch-uni', 'mujoco')))"
.venv-h2r/bin/python -c "from spider.simulators import h2r, h2r_unisim"
```

Expected: `unisim-core 2.9.2 mjbatch-uni 0.3.4 mujoco 4.0.1`. The option is not needed to reproduce the numbers
below; it shows that a result does not depend on our own worlds. Rerun its tests when the benchmark moves its pin.

## The pieces

| File | |
|---|---|
| `examples/run_h2r.py` | the controller: a client of `evaluate-server` |
| `examples/plan_h2r.py` | Set 1: a plan of a task made before the evaluation, in the planner's own world |
| `examples/rehearse_h2r.py` | a plan replayed under other seed disturbances, scored by the benchmark's rules |
| `examples/config/h2r.yaml` | every setting with its default |
| `examples/config/override/h2r_set1.yaml`, `h2r_set3.yaml`, `h2r_set3_loop.yaml` | the three recipes |
| `spider/simulators/h2r.py` | planner worlds that step as the server does, on `mujoco.batch` (`simulator=mjbatch`, the default) |
| `spider/simulators/h2r_unisim.py` | the same interface on UniSim (`simulator=unisim`) |
| `spider/simulators/h2r_loop.py` | the loop on the targets that makes the wrist servos act more stiffly |
| `spider/preprocess/h2r_reference.py` | the kinematic reference of a task, `reference.npz` |
| `spider/preprocess/h2r_hold.py` | the hold of objects that cannot stand (`hold_unsupported`) |
| `*_test.py` beside each of them | tests |

The plan is a residual on the reference's targets (per wrist 3 position and 3 rotation residuals, per finger joint
one), sampled at knots, rolled out in the planner worlds from the server's state and weighed by SPIDER's tracking
reward, every control tick (30 Hz). One idea is added to SPIDER's reward: the hand is held to its places on the
object it touches, wherever the object now is. No setting is a field of `spider.config.Config`.

## Simulator backends

SPIDER plans in a batch of simulated worlds. Which simulator steps them is one setting, and the workflow asks the
same small interface of every backend: `PlannerWorlds` in `spider/simulators/h2r.py` (`initial_state`,
`set_state`, `get_state`, `step`, `body_poses`, `set_gain_scale`, `gain_scale`, `servo_gains`, `close`, with the
array shapes in its docstrings). The default backend runs on `mujoco.batch`, as the CPU workflow's
`spider/simulators/cpu.py` does; its worlds are its own, built to step as the benchmark's server does.

| `simulator=` | The planner's worlds | Needs |
|---|---|---|
| `mjbatch` (default) | `spider/simulators/h2r.py`: MuJoCo's CPU batch API, `mujoco.batch` | the install above |
| `unisim` | `spider/simulators/h2r_unisim.py`: UniSim, the engine the benchmark's server runs on | the optional install above |
| `none` | no planner: the reference's targets, or a plan's, are sent unchanged | |

What a backend must reproduce to be used for this benchmark is the server's own step: the task's model as the
server compiles it, a command treated as the server treats it (rounded to float32, quaternions normalised, finger
targets clipped to their range) and the wrist servo's wrench. The controller plans from the server's true state at
every tick, so worlds that step differently plan for another robot. Both backends are tested against that: from
the same state and commands they give the same states in float32 (`h2r_unisim_test.py`), and each replays a
rollout recorded by the benchmark bit for bit (`H2R_ROLLOUT`). The recipes' numbers were made with `mjbatch`;
`unisim` shows that they do not depend on SPIDER's own worlds (Expected results, "Either simulator").

The two differ in two conveniences: only `mjbatch` can leave a hand that takes no part in the task out of the
planner's model (`planner_idle_hand=false`, which the Set 3 recipes set: add `planner_idle_hand=true` with
`unisim`), and only `mjbatch` rolls a whole horizon out in one call.

**Adding a backend.** Write a module whose `Worlds` class provides the members of `PlannerWorlds` with the same
shapes and is made as `Worlds(task_dir, num_worlds, num_threads=0, physics_dt=None, loop=None, gain_scale=None)`,
and name it in `SIMULATORS` of `examples/run_h2r.py`, the one place a backend is registered. A test in
`examples/run_h2r_test.py` checks every registered backend against the interface; `h2r_unisim_test.py` is the
model for the tests that compare a new backend with an existing one.

**Maintenance note for `unisim`.** `h2r_unisim.py` reaches past UniSim's public interface in four places, at the
commit the benchmark pins (the model export is patched to put back what it loses, as the benchmark's server
does, the worker count set before the pool is built, failed worlds read from the executor's warning counters,
scaled gains written to the executor's per-world arrays); when the benchmark moves its UniSim pin, run
`h2r_unisim_test.py` with `H2R_ROLLOUT` before using the backend.

## The reference and the hold

The controller does not track the human demonstration itself but a robot motion made from it once, before the
episode: `python -m spider.preprocess.h2r_reference --task <task> --output <out> [--config.<setting> VALUE]
[--workers N] [--hold]`. The controller builds the same file itself when it is not given one.

1. The human hand as the benchmark scores it (wrist, fingertips, the last two joints of every finger), with
   fingertips within 5 mm of an object put onto its surface, smoothed at 6 Hz.
2. A fit of each robot wrist and its 22 finger joints to those points, then a second pass that carries a pose
   that penetrates nothing through the clip (`robot_ref`).
3. A grip: each touching finger is set a little inside the object, as deep as the soft servo gives way under
   three times its share of the force that holds the object by friction, at most 15 mm (`robot_grip`).
4. Set 3's recipes add two grasps the recorded hand does not show: on an object the demonstration lifts with
   that hand, a thumb and one finger that alone touch a part thinner than 3 cm go onto its two faces, and where
   the human hand is wrapped around the object with its palm within 3 cm, the robot's palm is drawn onto it.
5. A first pose the benchmark admits: of a few candidates, each held for 0.3 s in the scene, the one under which
   an object that is in the hand at frame 0 moves least (searched further with `initial_search: 32`, Set 1's
   recipe).
6. Targets that make the soft servos follow that motion (`robot_targets`; the motion they are computed for is
   `robot_followed`, the set-points of the loop recipe).

**The hold (`hold_unsupported`).** Some objects cannot stand where the demonstration leaves them (a cylinder on
end falls within half a second), and fall whenever no hand is on them. The reference builder tests each object
alone in the planner's worlds under the seed disturbance, before the first grip and after the last. Where it
falls, the fingertips that grip it stay on it through that phase, as many as 85 % of the benchmark's per-frame
hand limits allow; where none may, the hand lets go if the object alone then outlasts the clip; otherwise the
whole hand stays while that keeps it within 95 % of the limits, else it lets go. A task whose objects stand is
untouched: same reference, same episodes.

A reference that is given (`reference_dir`, `reference_root`) must be the one the run would build: the file
records the task, the settings, MuJoCo's version, whether the hold is on (with the hold's revision) and the
module's revision, and the controller stops before it connects when they differ (`reference_check`). References
are therefore built by the tree that uses them, with the recipe's options: `--config.initial-search 32` for
`h2r_set1`; `--hold --config.pinch-thickness 0.03 --config.palm-reach 0.03 --config.palm-joints 2` for
`h2r_set3`; the same and `--config.servo-wrist-rotation-hz 2 --config.servo-wrist-position-hz 2` for
`h2r_set3_loop`.

## The recipes

- **`+override=h2r_set1`** (Set 1, plan ahead). The planner steps at 1/150 s; the reward adds the norms of the
  tracked groups and keeps the hand links on the object where the reference touches it. `plan_h2r.py` runs the
  controller against a planner world with a seed disturbance of its own and goes back when an object slips; a
  tick whose best plan expects the object more than 2 cm or 0.2 rad off is planned again, up to 4 times. Up to 3
  plans are made, each rehearsed under 64 other disturbances, until one is replayable or passes the benchmark's
  rules in its own run with half their margin to spare; an attempt that has planned more than 4 times the clip's
  ticks makes no further return. At the evaluation a plan whose rehearsals all pass is replayed, any other is
  tracked closed loop; for a plan that fails in its own run the build records whether to track it or to plan
  online with the `fallback` settings.
- **`+override=h2r_set3`** (Set 3, the headline recipe). No build. Every fingertip the demonstration has on the
  object is held, at its pad point, to its place on the object; retries as above, not for an object already 15 cm
  or 1.5 rad off; when a tick is planned again, half of the first samples are drawn around a plan found in worlds
  whose wrist servos are 8 times as stiff; the hold is on.
- **`+override=h2r_set3_loop`** (Set 3, variant). The same with a loop on the targets: they are computed from the
  benchmark's state at 30 Hz so that the wrist servos act with 4 times their stiffness. A smoother wrist than
  `h2r_set3`; on success the two are within 0.3 points of each other on both splits (tables below).

The runs behind the numbers were made before the overlays had these names:

| Name in the runs of record | Name in this tree |
|---|---|
| `h2r_set1_plus` + `build.max_work=4` | `h2r_set1` |
| `h2r_set3_plus gain_wrist=8 gain_when=retry hold_unsupported=true` | `h2r_set3` |
| `h2r_set3_plus inner_hz=30 wrist_gain_scale=4 wrist_damping_scale=2 loop_follow=followed wrist_action_ema=0.35 update_rate=0.5 reference.servo_wrist_rotation_hz=2 reference.servo_wrist_position_hz=2 gain_wrist=2 gain_when=retry hold_unsupported=true` | `h2r_set3_loop` |
| `simulator=ours` (the default), `simulator=theirs` | `simulator=mjbatch` (the default), `simulator=unisim` |

## Commands

Every block is typed in this repository's root and sets what it uses in its first line. The placeholders:

- `<bench>`: the benchmark's checkout with its environment (Install); its command is `<bench>/.venv/bin/h2r-bench`;
- `<suite>`: a built suite, a folder with `suite.json`, `tasks/<case_id>/` and, for Set 3, `split.json`;
- `<task>`: one task directory: a suite's `tasks/<case_id>`, or the benchmark's Quickstart task (step 1 of the
  Quickstart in the benchmark's README, typed in `<bench>`: its `$BATCH/inputs/tasks/pour`);
- `<name>`: a name for one run, of letters, digits, `.`, `_` and `-`. A case id has slashes and is not one; the
  benchmark itself names a suite's case by its id with `/` written as `-` and `+` as `_`;
- `<socket>`: a path for the server's Unix socket, a file that does not exist yet (at most about 100 characters);
- `<batches>`: a folder for the benchmark's evaluation batches; `<builds>`, `<out>` and `<tmp>`: folders of
  yours; `<repository>`: this repository's absolute path.

No Hydra is needed: `+override=NAME` and `key=value` are read by the controller itself. `--method` is `spider`
unless given, and has to be the method the run was declared with.

### One case, online

```bash
BENCH=<bench>/.venv/bin/h2r-bench; PY=.venv-h2r/bin/python
# the benchmark's side: a batch, the case's metrics, the declaration, the server
BATCH=$("$BENCH" create-evaluation-batch --label spider --root <batches> | tail -1)
"$BENCH" prepare-metrics task=<task> batch="$BATCH" name=<name>
"$BENCH" declare-evaluation --batch "$BATCH" --method spider --case <name> --task <task> \
    --spec inputs/metric-specs/<name> --run-prefix <name>-spider --backend mujoco --modes sim \
    --seeds 0 1 2 3 4 5 6 7 8 9
"$BENCH" evaluate-server task=<task> spec="$BATCH/inputs/metric-specs/<name>" mode=sim backend=mujoco \
    "seeds=[0,1,2,3,4,5,6,7,8,9]" socket=<socket> batch="$BATCH" name=<name>-spider-sim video.enabled=false &
until [ -S <socket> ] || ! kill -0 $! 2> /dev/null; do sleep 1; done    # the server listens
# our side: the reference is built at start, into <out>/reference; then the ten episodes
$PY examples/run_h2r.py --socket <socket> --task <task> +override=h2r_set3 output_dir=<out>
wait                                                # the server ends when the controller has left
"$BENCH" summarize-evaluations --batch "$BATCH"     # the benchmark's report of the batch
```

`--spec` is relative to the batch. The report is `$BATCH/reports/<report_id>/` with `results.md`, `summary.json`
and `episodes.jsonl.gz`. The controller writes `settings.json`, `summary.json`, one `episode_<id>.npz` per seed
and `reference/` into `<out>`. A run can be declared once in a batch: for another one take a new batch, or
another `<name>`.

### One case, with a plan

```bash
BENCH=<bench>/.venv/bin/h2r-bench; PY=.venv-h2r/bin/python
# before the server is started: the reference and the plan (planner seed 0)
$PY -m spider.preprocess.h2r_reference --task <task> --output <builds> --config.initial-search 32
$PY examples/plan_h2r.py --task <task> +override=h2r_set1 reference_dir=<builds> output_dir=<builds>
# the evaluation, as above
BATCH=$("$BENCH" create-evaluation-batch --label spider --root <batches> | tail -1)
"$BENCH" prepare-metrics task=<task> batch="$BATCH" name=<name>
"$BENCH" declare-evaluation --batch "$BATCH" --method spider --case <name> --task <task> \
    --spec inputs/metric-specs/<name> --run-prefix <name>-spider --backend mujoco --modes sim \
    --seeds 0 1 2 3 4 5 6 7 8 9
"$BENCH" evaluate-server task=<task> spec="$BATCH/inputs/metric-specs/<name>" mode=sim backend=mujoco \
    "seeds=[0,1,2,3,4,5,6,7,8,9]" socket=<socket> batch="$BATCH" name=<name>-spider-sim video.enabled=false &
until [ -S <socket> ] || ! kill -0 $! 2> /dev/null; do sleep 1; done
$PY examples/run_h2r.py --socket <socket> --task <task> +override=h2r_set1 \
    reference_dir=<builds> plan_dir=<builds> output_dir=<out>
wait
"$BENCH" summarize-evaluations --batch "$BATCH"
```

A plan, like a run, is a function of the task, the reference file, the settings and the seed: the thread count
does not change it (measured by a reader on `taco/seq_20231103_190` of Set 1: the plan built with `--threads 8`
on 8 CPUs has the sha256 of the Set 1 block's build on 128 CPUs with the default). `plan_h2r.py` gives its
planner worlds `--threads N` threads; without that, `num_threads`, and with that at 0 (the default) as many as
the process has CPUs; on a large machine it keeps only some tens of them busy. `build.seed=N` on its line is
another planner seed. This short form declares no build record, so the report carries no processing time; the
Set 1 block below records the build.

Options on any controller or plan line: `simulator=unisim planner_idle_hand=true` (UniSim's worlds; they have no
model without the idle hand, which the Set 3 recipes leave out), `hold_unsupported=false`.

### Set 1: build the cases, then evaluate

Each case is built in two stages, each timed by the benchmark's `time-stage`: the reference, then the plan. The
record gives the processing time, and the plan's hash in it is what the benchmark compares with the plan the
controller reports.

```bash
BENCH=<bench>/.venv/bin/h2r-bench; PY=$PWD/.venv-h2r/bin/python; SUITE=<suite>; BUILDS=<builds>
# every case of the suite; for a few cases write their ids into this file instead, one per line
$PY -c 'import json, sys
print("\n".join(c["case_id"] for c in json.load(open(sys.argv[1] + "/suite.json"))["cases"]))' "$SUITE" \
    > <tmp>/set1_cases.txt
for case in $(cat <tmp>/set1_cases.txt); do
    task=$SUITE/tasks/$case; out=$BUILDS/$case; mkdir -p "$out"
    has() { grep -q "\"stage\": \"$1\".*\"status\": \"succeeded\"" "$out/build.jsonl" 2> /dev/null; }
    has prepare || "$BENCH" time-stage --record "$out/build.jsonl" --stage prepare --artifact "$out/reference.npz" -- \
        $PY -m spider.preprocess.h2r_reference --task "$task" --output "$out" --config.initial-search 32
    has train || "$BENCH" time-stage --record "$out/build.jsonl" --stage train --artifact "$out/plan.npz" -- \
        $PY examples/plan_h2r.py --task "$task" +override=h2r_set1 reference_dir="$out" output_dir="$out"
done
```

The loop can be stopped and started again: a stage with a succeeded record is skipped. The plans are made with
planner seed 0 (the table below is the mean over seeds 0, 10 and 20: add `build.seed=10` to the plan's line, in
other build folders, for another). **Both stages need a record.** For a case whose record has no succeeded
`train` stage the benchmark counts the reference alone as the whole build, reports the build as complete and
marks the plan as unverified; nothing fails. After the evaluation, check it in the report's `summary.json`:
every entry of `inputs` must have `resources.build.verification` equal to `checkpoint_sha256` (the line after
the next block prints it).

```bash
BENCH=<bench>/.venv/bin/h2r-bench; PY=$PWD/.venv-h2r/bin/python; SUITE=<suite>; BUILDS=<builds>
BATCH=$("$BENCH" create-evaluation-batch --label spider-set1 --root <batches> | tail -1)
"$BENCH" evaluate-suite --batch "$BATCH" --suite "$SUITE" --method spider --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 1 \
    --cases-file <tmp>/set1_cases.txt --build-record "$BUILDS/{case_id}/build.jsonl" \
    --server-option timeout_s=900 \
    --controller-command "$PY $PWD/examples/run_h2r.py --socket {socket} --case {case_id} --method {method} \
--task {task} +override=h2r_set1 reference_dir=$BUILDS/{case_id} plan_dir=$BUILDS/{case_id} \
output_root=<out> num_threads=6"
```

The command writes its declaration of all cases before it starts any, so a case that fails is still in the table;
the report is `$BATCH/reports/<report_id>/results.md` with `summary.json` beside it. The benchmark runs the
controller command through a shell, once per case. `--case <case_id>` (repeatable) in place of `--cases-file`
names cases on the command line; `--resume` continues an interrupted run. Without `output_root` (or
`output_dir`) a controller writes its records into `outputs/h2r/` of the folder it is started in. With its output
redirected to a file, the command's lines about finished cases arrive in blocks, minutes late; each case's
server and controller logs in `$BATCH/logs/` are written while it runs.

Each case's build verification, from the batch's newest report (every line must end with `checkpoint_sha256`):

```bash
$PY -c 'import glob, json, sys
report = sorted(glob.glob(sys.argv[1] + "/reports/*/summary.json"))[-1]
for entry in json.load(open(report))["inputs"]:
    print(entry["case_id"], ((entry.get("resources") or {}).get("build") or {}).get("verification"))' "$BATCH"
```

### Set 3: online, no build

```bash
BENCH=<bench>/.venv/bin/h2r-bench; SUITE=<suite>
mkdir -p <tmp>/slots
# SLOTS cases at a time, each controller on WIDTH CPUs of its own, counted from CPU FIRST (here six cases on
# CPUs 0-119): a controller takes a free slot and keeps to its CPUs; num_threads=0 divides them among its seeds
cat > <tmp>/controller.sh <<'CONTROLLER'
SLOTS=6; WIDTH=20; FIRST=0
pin() {    # keep to $2 CPUs from CPU $1 on; fails unless all of them are there
    taskset -pc $1-$(($1 + $2 - 1)) $$ > /dev/null 2>&1 &&
        [ "$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)" = "$2" ]
}
if [ "$1" = --check ]; then    # before a run: does the machine have the slots' CPUs?
    pin $FIRST $((SLOTS * WIDTH)) && exit 0
    echo "this machine does not have $((SLOTS * WIDTH)) CPUs from CPU $FIRST on" >&2
    exit 1
fi
slot=
for k in $(seq 0 $((SLOTS - 1))); do exec 9> "<tmp>/slots/$k.lock"; flock -n 9 && { slot=$k; break; }; done
[ -n "$slot" ] || { echo "no free slot: --jobs is larger than SLOTS=$SLOTS" >&2; exit 1; }
pin $((FIRST + slot * WIDTH)) $WIDTH || { echo "slot $slot: its CPUs are not on this machine" >&2; exit 1; }
exec <repository>/.venv-h2r/bin/python <repository>/examples/run_h2r.py --socket "$1" --case "$2" \
    --method "$3" --task "$4" +override=h2r_set3 num_threads=0 output_root=<out>
CONTROLLER
bash <tmp>/controller.sh --check &&
BATCH=$("$BENCH" create-evaluation-batch --label spider-set3 --root <batches> | tail -1) &&
"$BENCH" evaluate-suite --batch "$BATCH" --suite "$SUITE" --method spider --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 6 \
    --server-option timeout_s=900 \
    --controller-command 'bash <tmp>/controller.sh {socket} {case_id} {method} {task}'
```

`--jobs` is the number of slots. On another machine change `SLOTS`, `WIDTH` and `FIRST` (and `--jobs`): the
results do not depend on them, the time does. The `--check` line stops the block before anything runs when the
machine does not have the slots' CPUs. A controller that finds no free slot stops with a message in its log
(`$BATCH/logs/`), and the benchmark reports the case with "controller exit 1" and its episodes as timed out
after `timeout_s`; the command's own exit status stays 0, so read its last lines. `+override=h2r_set3_loop` in
place of `+override=h2r_set3` is the loop variant. There is no build record, so the benchmark's report has no
processing time for these runs. Use one `--method` name for everything that is to be one leaderboard entry: the
benchmark records it in every rollout.

One split, or a few cases: give `evaluate-suite` a file of case ids with `--cases-file`. The suite's `split.json`
says which case is in which split:

```bash
.venv-h2r/bin/python -c 'import json, sys
print("\n".join(c for c, s in json.load(open(sys.argv[1] + "/split.json"))["cases"].items() if s == sys.argv[2]))' \
    <suite> test > <tmp>/set3_test_cases.txt
```

**The Set 3 rule.** Everything in these recipes was built and tuned on the train split only. The test split was
run once, with the recipes fixed beforehand.

## Expected results

Success rates and AUC in %; ten evaluation seeds per case; the Baseline is the benchmark's on the same cases.

**Set 1** (all 50 cases; mean and lowest-highest over planner seeds 0, 10, 20):

| | SR-Mean | SR-Max | SR-Obj-Mean | SR-Obj-Max | AUC10-All | Processing time (x) |
|---|---|---|---|---|---|---|
| Baseline | 31.4 | 18.6 | 70.0 | 45.0 | 72.5 | 452.5 |
| `h2r_set1` | 99.9 (99.8-100.0) | 98.3 (96.8-99.6) | 99.9 (99.8-100.0) | 98.3 (96.8-99.6) | 92.4 (92.3-92.5) | 35.1 (30.9-39.1) |
| `h2r_set1 simulator=unisim` | 99.3 (98.2-99.8) | 97.9 (96.2-99.2) | 99.3 (98.2-99.8) | 97.9 (96.2-99.2) | 92.4 (92.3-92.4) | 38.6 (34.3-43.4) |

The Baseline's row is the leaderboard's own for the 50 cases (its public submission scored again on them gives
31.8 / 18.4 / 70.0 / 44.8). Most of the spread between planner seeds is one case, the tubes (an OakInk2 clip of
7.7 s): its ten episodes pass SR-Mean / SR-Max 10 / 10, 9 / 4 and 10 / 10 times at the three planner seeds; the
other 49 cases give 100.0 / 98.7 with a range of 0.0 / 1.6 points. At planner seed 0, 12 plans are replayed and
38 tracked.

The ten HOT3D cases were built and run on 2026-12-20, once per planner seed and simulator, with the recipe as it
was fixed before they existed here; nothing was tuned on them. With the default worlds every one of their
episodes passes SR-Mean and SR-Max at every planner seed; with UniSim's all pass SR-Mean and 297 of 300 SR-Max
(Baseline: 20 and 0 of 100). The forty other cases are the runs of record of 2026-12-17 and 18 and were not run
again; this tree gave three of them again at planner seed 0 with either simulator, 60 of 60 episodes equal to the
rows of record in every column.

**Set 3** (train split 8,726 cases, test split 1,311 cases). The recipes were built and tuned on the train
split's 8,154 cases without HOT3D only. The test rows of the cases without HOT3D were declared before any test
number of these recipes existed and were run once; nothing was tuned, rerun or dropped on them. The 645 HOT3D
cases (572 train, 73 test) were run on 2026-12-20, once, with the two recipes as they stood; nothing was tuned on
them on either split. The last nine columns are the benchmark's ranked action-quality columns (lower is better):
wrist acceleration [m/s²] and angular acceleration [rad/s²], wrist jerk [m/s³] and rotation jerk [rad/s³], finger
acceleration [rad/s²] and jerk [rad/s³], hand keypoint jerk [m/s³], contact chattering rate, contact force
fluctuation [1/s].

| | | SR-Mean | SR-Max | SR-Obj-Mean | SR-Obj-Max | AUC10 | wrist acc | wrist ang acc | wrist jerk | wrist rot jerk | finger acc | finger jerk | keypoint jerk | CCR | force fluct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | Baseline | 71.4 | 73.4 | 81.8 | 75.6 | 81.6 | 1.63 | 7.84 | 31.3 | 121 | 26.7 | 911 | 87.7 | 0.31 | 6.27 |
| train | `h2r_set3` | 96.8 | 92.8 | 97.0 | 93.5 | 93.2 | 2.14 | 12.12 | 39.1 | 207 | 19.7 | 802 | 80.4 | 0.31 | 6.19 |
| train | `h2r_set3_loop` | 96.8 | 92.5 | 96.9 | 93.2 | 93.0 | 1.90 | 7.59 | 35.4 | 104 | 13.2 | 493 | 57.9 | 0.23 | 5.30 |
| test | Baseline | 76.7 | 69.5 | 83.0 | 71.1 | 82.5 | 1.33 | 7.13 | 28.4 | 113 | 25.4 | 873 | 80.5 | 0.31 | 6.60 |
| test | `h2r_set3` | 98.5 | 95.1 | 98.5 | 95.4 | 93.7 | 1.63 | 11.17 | 32.2 | 188 | 19.0 | 781 | 72.9 | 0.33 | 6.39 |
| test | `h2r_set3_loop` | 98.4 | 95.4 | 98.4 | 95.6 | 93.7 | 1.49 | 7.23 | 30.8 | 98 | 12.3 | 468 | 51.7 | 0.25 | 5.49 |

The cases without HOT3D are the runs of record of 2026-12-17 and 18 and were not run again; this tree gave twelve
of them again with each recipe, 240 of 240 episodes equal to the rows of record in every column.

Two options of `h2r_set3` were run on the cases without HOT3D only (train 8,154, test 1,238 cases); their rows
stand here beside the recipe's row on the same cases:

| | | SR-Mean | SR-Max | SR-Obj-Mean | SR-Obj-Max | AUC10 | wrist acc | wrist ang acc | wrist jerk | wrist rot jerk | finger acc | finger jerk | keypoint jerk | CCR | force fluct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | `h2r_set3` | 96.8 | 93.0 | 97.0 | 93.8 | 93.3 | 2.16 | 12.10 | 39.6 | 207 | 19.9 | 807 | 81.1 | 0.29 | 6.20 |
| train | `h2r_set3 hold_unsupported=false` | 96.1 | 92.2 | 96.1 | 92.4 | 93.1 | 2.13 | 11.59 | 38.9 | 193 | 19.6 | 808 | 81.3 | 0.29 | 6.22 |
| test | `h2r_set3` | 98.5 | 95.3 | 98.5 | 95.6 | 93.8 | 1.64 | 11.19 | 32.5 | 188 | 19.1 | 787 | 73.5 | 0.33 | 6.45 |
| test | `h2r_set3 hold_unsupported=false` | 98.4 | 95.5 | 98.4 | 95.5 | 93.7 | 1.63 | 11.09 | 32.3 | 185 | 19.1 | 787 | 73.6 | 0.32 | 6.46 |
| test | `h2r_set3`, hold beyond the hand limits (cut) | 98.4 | 95.2 | 98.5 | 95.6 | 93.8 | 1.63 | 11.17 | 32.5 | 188 | 19.1 | 786 | 73.4 | 0.33 | 6.45 |

The last row is an option that was declared for the test split with the others and is not in this tree: the hold
kept on however far the human hand goes. It was not run over the train split with this recipe; on test it changed
two cases, both for the worse (SR-Mean -0.08 ± 0.08 points per case over the 1,238 cases, SR-Max -0.16 ± 0.11),
and was cut.

| SR-Mean / SR-Max by dataset | train cases | Baseline | `h2r_set3` | `h2r_set3_loop` | test cases | Baseline | `h2r_set3` | `h2r_set3_loop` |
|---|---|---|---|---|---|---|---|---|
| DexCanvas | 5,594 | 66.6 / 72.0 | 95.9 / 92.2 | 95.8 / 92.3 | 482 | 81.1 / 80.2 | 100.0 / 99.0 | 100.0 / 99.2 |
| HOT3D | 572 | 51.2 / 41.8 | 97.1 / 89.0 | 96.9 / 89.7 | 73 | 38.2 / 20.3 | 97.3 / 91.6 | 96.8 / 91.8 |
| HRDexDB | 161 | 84.5 / 85.2 | 98.8 / 89.8 | 98.9 / 89.1 | 31 | 91.3 / 93.9 | 100.0 / 99.7 | 100.0 / 100.0 |
| OakInk2 | 376 | 84.2 / 80.1 | 98.9 / 97.3 | 98.8 / 96.8 | 189 | 73.1 / 65.4 | 96.0 / 90.7 | 95.9 / 90.4 |
| TACO | 2,023 | 87.2 / 84.3 | 98.7 / 94.8 | 98.8 / 93.4 | 536 | 78.5 / 66.7 | 98.0 / 93.4 | 97.9 / 93.9 |

On both splits both recipes are ahead of the Baseline on every dataset and in all four rates. What the test split
says against the train split, as it is:

- The two recipes are level on success on test (SR-Max 95.1 and 95.4; per case the loop variant is -0.08 ± 0.11
  points in SR-Mean and +0.24 ± 0.22 in SR-Max); on train the headline led (92.8 against 92.5). The loop variant
  is the smoother one on both.
- **The hold gains on train and not on test.** Among the cases without HOT3D, on train it changes 605 of the
  8,154 cases and raises their SR-Mean / SR-Max from 59.4 / 35.3 to 69.6 / 46.8 with `h2r_set3` (+0.7 / +0.8 over
  the 8,154 cases). On test it changes 15 cases: their SR-Mean rises from 84.0 to 90.7 and SR-Obj-Max from 74.0
  to 79.3, and their SR-Max falls from 74.0 to 58.7: the object is kept, and the hand that keeps it is further
  from the human's (mean fingertip distance 1.8 -> 2.5 cm, wrist rotation error 5 -> 14 deg on those cases). Over
  the 1,238 cases that is a tie: SR-Mean +0.08 ± 0.07 points per case, SR-Max -0.19 ± 0.14. On the held train
  cases the same cost is 1.9 -> 2.5 cm and 4 -> 9 deg, and wrist angular acceleration is +55 % without the loop
  and +17 to +20 % with it. Of HOT3D's references the hold edits none, on either split and with either recipe.
- `h2r_set3`'s contact chattering rate is level with the Baseline's on train (0.31 for both; without the HOT3D
  cases 0.29 against 0.30) and above it on test (0.33 against 0.31).

**Checking a run of yours.** The tables of every row above, one line per case and evaluation seed (the four
success flags, AUC10, the action-quality columns), are in the example dataset
(`https://huggingface.co/datasets/retarget/retarget_example`), in the csv files of the folder
`processed/dexretargetbench/tables/`; `processed/dexretargetbench/README.md`, one folder above them, says which
file is which row. The HOT3D cases of a row are in a file of their own, the row's file name with `_hot3d`
before `.csv`. To fetch the tables and that README alone into `<dataset>`:

```bash
uvx --from huggingface_hub hf download retarget/retarget_example --repo-type dataset --local-dir <dataset> \
    --include "processed/dexretargetbench/tables/*" --include "processed/dexretargetbench/README.md"
```

The benchmark's report has the same per episode, in
`$BATCH/reports/<report_id>/episodes.jsonl.gz`: `mean_success_rate_pct`, `max_success_rate_pct`,
`object_mean_success_rate_pct` and `success_rate_pct` under `metrics` are the tables' `sr_mean`, `sr_max`,
`sr_obj_mean` and `sr_obj_max`, and `add_auc_10_pct` is theirs. To print a batch's episodes:

```bash
.venv-h2r/bin/python - "$BATCH" <<'EPISODES'
import glob, gzip, json, sys
report = sorted(glob.glob(sys.argv[1] + "/reports/*/"))[-1]
cases = {entry["id"]: entry["case_id"] for entry in json.load(open(report + "summary.json"))["inputs"]}
rates = ("mean_success_rate_pct", "max_success_rate_pct", "object_mean_success_rate_pct", "success_rate_pct")
for line in gzip.open(report + "episodes.jsonl.gz", "rt"):
    episode = json.loads(line)
    flags = "".join(str(round(episode["metrics"][rate]["value"] / 100)) for rate in rates)
    auc = episode["metrics"]["add_auc_10_pct"]["value"]
    print(cases[episode["input_id"]], episode["seed"], flags, f"{auc:.6g}")
EPISODES
```

What to expect:

- **On the same suite files** a rerun gives the tables' rows to their digits. Checked by a reader who had this
  page only, on another machine (384 CPUs; the Install lines gave the versions above except OmegaConf 2.4.0):
  980 of 980 episodes had the tables' flags and the tables' 13 numeric columns to their six printed digits,
  with 8, 10, 16, 20, 64, 128 or all 384 CPUs to a controller or a plan build. In three parts:
  - a first pass over an earlier form of this page, 740 episodes: one case online, one case with a plan, 60
    Set 3 cases with `h2r_set3` and 12 with `h2r_set3_loop` (20 CPUs to a controller, or unpinned);
  - a sample of 12 Set 1 cases built and evaluated with the Set 1 block, 120 episodes: every build verified, the
    sample's SR-Mean / SR-Max 100.0 / 96.7 on both sides;
  - a second pass over this page from an empty folder, 120 episodes: the three cases below, two Set 1 cases with
    their builds, six Set 3 cases with 10 CPUs to a controller and one planner thread per seed, where the
    tables were made with two, and one more on a single slot of 8 CPUs.
- **A suite built elsewhere** has the same task ids but may not have the same bits. Two builds of ours from
  the raw data on one processor model gave the same bytes. A third on another vendor's processor (the 192
  HRDexDB cases) gave the same `task.json`, `scene.xml` and `compiled.json` byte for byte and demonstrations
  whose human hand keypoints differ by up to 3.6e-7 m. Against the build of the benchmark's maintainers the
  files differ in their last digits, as the benchmark's `check-suite` says of every case ("processors differ in
  the last digits"). What such a difference does to results was measured twice:
  - On one case, the Quickstart pair. The Quickstart task carries the maintainers' build of its demonstration:
    an object's inertia differs from ours by 1e-15, the reference then by 1e-8 to 5e-6, and the closed loop
    amplifies it. All ten seeds keep the tables' flags, and the numeric columns agree with the tables' to two
    or three digits (AUC10 of seed 0: 94.7 in the tables, 95.1 on the Quickstart task).
  - On the 192 cases of the other-processor build, by the same reader with `h2r_set3` and ten seeds, against
    the tables' rows of those cases: none of the 1,920 episodes has the tables' numeric columns to their digits;
    1,885 (98.2 %) have the tables' flags, and the 35 others lie in 14 cases; AUC10 differs by 0.3 in the
    median, 1.2 at the 90th percentile and 28.6 at most. The rates are SR-Mean / SR-Max 98.7 / 91.2 against the
    tables' 99.0 / 91.4: per case SR-Mean -0.31 ± 0.16 points (10 episodes lost, 4 gained), SR-Max -0.16 ± 0.19
    (12 lost, 9 gained), AUC10 -0.05 ± 0.03. For comparison, two numerically equivalent arms (the two
    simulators below) differ by SR-Mean +0.25 ± 0.31 and SR-Max -0.54 ± 0.32 on 280 cases.

Three cases to try first, with what the tables say of their ten seeds (flags in the order SR-Mean, SR-Max,
SR-Obj-Mean, SR-Obj-Max). The first needs no suite: the benchmark's Quickstart task is that case of Set 1 (the
same task id), so "One case, with a plan" on the Quickstart task can be held against it.

| Recipe | Case | Table | Seeds 0 to 9 |
|---|---|---|---|
| `h2r_set1`, planner seed 0 | `taco/seq_20230930_121/vw_free_sharpa_wave` of Set 1 = the benchmark's Quickstart task | `set1_recipe_a_mjbatch_planner_seed_0.csv` | `1111` at every seed, AUC10 93.9 to 95.1 (seed 0: 94.7442). On the Quickstart task itself, whose demonstration is the one the benchmark ships and differs from the suite's in its last bits: `1111` at every seed, AUC10 94.2 to 95.2 (seed 0: 95.0641) |
| `h2r_set3` | `dexcanvas/dc_dc_cylinder7_traj_00003812/vw_free_sharpa_wave` of Set 3 (train; a cylinder the hold keeps) | `set3_train_headline.csv` | `1111` at every seed; AUC10 of seed 0: 84.8153 |
| `h2r_set3` | `dexcanvas/dc_dc_cube1_traj_00037127/vw_free_sharpa_wave` of Set 3 (train; a case near its limits) | `set3_train_headline_without_hold.csv` | `1111` at seeds 1, 6 and 7, `0000` at the others; AUC10 of seed 0: 52.5902 |

**Either simulator.** On a 280-case train sample (ten seeds, 2,800 episodes per arm) the loop recipe without the
hold scores SR-Mean / SR-Max 96.9 / 90.5 with the default worlds and 97.1 / 90.0 with UniSim's: SR-Mean +0.25 ±
0.31 points, SR-Max -0.54 ± 0.32, neither significant; the nine ranked action-quality columns differ by at most
3 %. The default arm planned without the idle hand, UniSim's with it. A reader who had this page only ran
UniSim's worlds with the loop recipe on eight more cases, one per split and dataset (80 episodes): the four
rates equal those of the default worlds' published rows (SR-Mean / SR-Max 100.0 / 93.8), and 76 of the 80
episodes have the same flags (two gained SR-Max, two lost it). The headline recipe was not run as a paired
sample with UniSim's worlds (both recipes were checked with them on two cases, where this tree sends the same
targets as the tree of the runs of record), and of the test split only those four cases were run with them.

## Compute

Measured on machines with 128 CPUs (64 cores), no GPU.

- **Set 1, the 40 cases without HOT3D (640 s of demonstration):** build one case at a time with 60 planner
  threads (`plan_h2r.py --threads 60`; the plan does not depend on the number): reference 9.5 s per case, plan
  507 s per case on average (median 345 s, longest 1,951 s), 5.7 machine-hours for the forty. Evaluation one case
  at a time, its ten seeds at once with 6 planner threads each: the server waits for the controller 780 s per
  case on average (median 690 s; 48.8 s per second of motion), about 8.7 machine-hours for the forty. A reader's
  sample of 12 cases, on 128 CPUs of a larger machine beside other jobs: processing time 34.5 times the motion's
  length (32.3 for the 40 cases at planner seed 0 here), evaluation 51 s per second of motion. The ten HOT3D
  cases (68.8 s of demonstration), built and evaluated the same way: references 58 s and plans 1,183 s in all at
  planner seed 0, evaluation 194 s per case on average (28.3 s per second of motion); with them the suite's
  processing time at that seed is 30.9 times the motion's length (21,919 s for 709 s).
- **Set 3, online, the cases without HOT3D:** six cases at a time, each on about 20 CPUs with 2 planner threads
  per seed: 566 s per case on average (median 416 s; the cases average 3.4 s of motion, 176 s per second of
  motion). The train split's 8,154 cases took about 214 machine-hours. On the test split's 1,238 cases the server
  waited for the controller 15.3 s per second of motion and episode with `h2r_set3` and 13.8 s with
  `h2r_set3_loop`: 212 h and 192 h summed over their 12,380 episodes, about 35 and 32 machine-hours at six cases
  a machine. The HOT3D cases were run on machines with 384 CPUs, up to nine cases at a time with the CPUs divided
  among them (42 to a controller with nine, more with fewer; `num_threads=0`): the server waited 12.8 s per
  second of motion and episode with `h2r_set3` and 13.3 s with `h2r_set3_loop` on the 73 test cases, 14.5 s and
  14.4 s on the 572 train cases.
- With `simulator=unisim planner_idle_hand=true` the controller took 1.25 times as long as the default on the
  same machines and threads (Set 3 train sample, loop recipe without the hold; 1.11 times on the eight cases of
  "Either simulator"); UniSim's worlds carry the idle hand, which the default leaves out.

## Known limits

- **Still worse than the Baseline:** Set 1's contact chattering rate (0.63 against 0.22). For `h2r_set3` the
  four wrist smoothness columns (acceleration, angular acceleration, jerk, rotation jerk) on both splits, and on
  test the contact chattering rate. `h2r_set3_loop` brings wrist rotation jerk under the Baseline's on both splits
  and wrist angular acceleration on train (on test 7.23 against 7.13), and leaves wrist acceleration and jerk
  above.
- Only the benchmark's `sharpa_wave` hands on free wrists are supported.
- A prebuilt reference belongs to the tree and recipe that built it: a file built by another revision of the
  module, with other settings, with another MuJoCo version or without the recipe's hold is refused
  (`reference_check`) and has to be built again.

## Notes for later versions

Things that were tried and are not in this tree:

- **A payload lead in the reference** (targets that lead the object's weight): level on the success rates of Set
  1's forty cases without HOT3D over three planner seeds (99.0 / 97.9 against 99.9 / 97.9) with a higher AUC
  (92.6 against 92.1); one more code path for no change in success.
- **An alternative grip for lifts**, offered to a tick that is planned again: it helps where the default grip
  loses the object and costs where the default passes; under the loop its switch must be eased in, since a stiff
  wrist takes a jump of its set-point in one tick.
- **A residual limit that follows the loop's gain**: it gains on TACO's tool cases and costs on DexCanvas.
- **The reference's 2 Hz wrist servo filter under the loop** is a possible cause of the loop variant's losses on
  some DexCanvas cases; it was not screened.

## What follows the benchmark and UniSim

To plan for the benchmark's robot, the planner's worlds have to behave as its server does, so several places of
this workflow reproduce a behaviour of h2r-bench (commit `95f0c91`) or of UniSim (2.9.2), each in SPIDER's own
statements and named in the docstring of the function that does it:

- the model the server compiles: `authored_scene`, `bench_xml` and `restore_export` in
  `spider/simulators/h2r.py` (the scene h2r-bench's `PhysicsBatch` prepares, UniSim's load of it, h2r-bench's
  `preserve_xml_physics`);
- the wrist servo: `Worlds._servo` in `spider/simulators/h2r.py` (UniSim's floating-root servo:
  `FloatingRootServo` of `mjbatch-uni` 0.3.4, whose law is `FloatingRootServo.evaluate` of unisim-core 2.9.2),
  and the treatment of a command and the initialisation of an episode in the same class (h2r-bench's
  `PhysicsBatch`);
- the seed disturbance and the success rules of the rehearsals: `Disturbance` and `Score` in
  `examples/rehearse_h2r.py` (h2r-bench's `evaluation/randomization.py` and `evaluation/metrics.py`, with the
  default sizes and thresholds of its `conf/evaluation/evaluate.yaml` and `conf/evaluation/metrics/default.yaml`);
  the monitor of the hand's distance from the human's, `HandFidelity` in `examples/run_h2r.py`
  (`human_hand_errors`);
- in `spider/preprocess/h2r_reference.py`: the human hand as the benchmark scores it (`Scene.hand_errors`), the
  servo's law and the treatment of a command for the reference's targets (`ServoRobot`), the benchmark's rule
  for an initial pose (`Scene.initial_check`); in `spider/preprocess/h2r_hold.py` the hand limits and the seed
  disturbance's default sizes, restated as constants, and the disturbance on an object left alone (`alone_test`;
  h2r-bench's `PhysicsBatch._disturbance_wrenches`);
- `spider/simulators/h2r_unisim.py` drives UniSim itself, through its Python interface.

Shared with the benchmark as plain names of its schema: the four keys of a wrist servo's gains (`SERVO_GAINS`),
the names of its metrics and task files, and the command lines of its CLI in this page. Statements that any
client of it writes the same way are left as they are: imports, one-line reads of a task through `h2r_io`'s
layout, one- or two-statement calls of MuJoCo, ElementTree, NumPy and Python's socket interface, the handshake
and the error check of the benchmark's protocol as its example client shows them, and the lines of an argument
parser. The quaternion product (`quat_mul`) is the formula of SPIDER's own `spider.math.mul_quat`, in NumPy.

**Licences.** UniSim and the benchmark (h2r-bench) are under the Apache License 2.0 and are installed by the
reader from their own repositories. No code of the benchmark or of UniSim is carried in SPIDER. One table is:
the hand's correspondence values of the benchmark's configuration
(`conf/evaluation/hands/sharpa_wave/correspondence.yaml` at commit `95f0c91`; in `HAND_MODELS` of
`spider/preprocess/h2r_reference.py`, cited there with its copyright and licence), because they are the values
the benchmark scores against. The names of their data format and calls of their interfaces are used, and the
functions listed above reproduce their behaviour in SPIDER's own statements and say so. SPIDER itself is CC
BY-NC 4.0.

## Tests

```bash
H2R_TASK=<task> H2R_REFERENCE=<reference.npz of that task> H2R_HOLD_TASK=<a task with an object that falls> \
    H2R_ROLLOUT=<a rollout of that task> H2R_BENCH=<bench> \
    .venv-h2r/bin/python -m pytest examples/run_h2r_test.py examples/plan_h2r_test.py \
    spider/simulators/h2r_test.py spider/simulators/h2r_loop_test.py spider/simulators/h2r_unisim_test.py \
    spider/preprocess/h2r_reference_test.py spider/preprocess/h2r_hold_test.py
```

With the five variables and the optional backend installed: 104 passed. Tests that need a file are skipped
without it:

- `H2R_TASK`: a task directory whose objects rest at the start: the benchmark's Quickstart task (see
  `<task>` under Commands);
- `H2R_REFERENCE`: the `reference.npz` this tree builds for that task with the default settings:
  `.venv-h2r/bin/python -m spider.preprocess.h2r_reference --task <task> --output <out>` writes it into `<out>`;
- `H2R_HOLD_TASK`: a task with an object that cannot stand. The two tests of a hand that stays as it is say
  something only where the hand reaches the benchmark's limits while it holds, as in Set 3's
  `<suite>/tasks/dexcanvas/dc_dc_cylinder7_traj_00003812/vw_free_sharpa_wave`;
- `H2R_ROLLOUT`: a rollout of `H2R_TASK` recorded by the benchmark with its seed disturbance off, which the two
  backends replay and compare bit for bit (the block below);
- `H2R_BENCH`: the benchmark's checkout; one test compares the hand's correspondence table with its file.

Measured, passed and skipped (an empty cell was not run):

| What is set | With the optional backend | Without it |
|---|---|---|
| all five | 104 passed | 84 passed, 1 skipped |
| all but `H2R_BENCH` | 103, 1 | |
| all but `H2R_ROLLOUT` | 102, 2 | |
| all but those two | 101, 3 | 82, 3 |
| all but `H2R_HOLD_TASK` | 98, 6 | |
| `H2R_TASK` alone | 94, 10 | |
| none | 36, 68 | 36, 49 |

Without the optional backend `h2r_unisim_test.py` is skipped as one. A few tests drive a world into an invalid
state on purpose; MuJoCo writes its warning about each ("Nan, Inf or huge value in QVEL") into
`MUJOCO_LOG.TXT` in the folder the tests are started in, which git ignores.

A rollout with the seed disturbance off, with the benchmark's own example controller, which holds the hands
above the table. The switch goes to `declare-evaluation` and to `evaluate-server`, not to `prepare-metrics`:

```bash
BENCH=<bench>/.venv/bin/h2r-bench
BATCH=$("$BENCH" create-evaluation-batch --label rollout --root <batches> | tail -1)
"$BENCH" prepare-metrics task=<task> batch="$BATCH" name=quickstart
"$BENCH" declare-evaluation --batch "$BATCH" --method hold-pose --case quickstart --task <task> \
    --spec inputs/metric-specs/quickstart --run-prefix hold --backend mujoco --modes sim --seeds 0 \
    --override disturbance.enabled=false
"$BENCH" evaluate-server task=<task> spec="$BATCH/inputs/metric-specs/quickstart" mode=sim backend=mujoco \
    "seeds=[0]" socket=<socket> batch="$BATCH" name=hold-sim video.enabled=false disturbance.enabled=false &
until [ -S <socket> ] || ! kill -0 $! 2> /dev/null; do sleep 1; done
<bench>/.venv/bin/python <bench>/examples/clients/hold_pose.py --socket <socket> --method hold-pose
wait
echo "H2R_ROLLOUT=$BATCH/rollouts/hold-sim"
```
