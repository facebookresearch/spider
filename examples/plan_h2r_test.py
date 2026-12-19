# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of ``plan_h2r.py`` and ``rehearse_h2r.py`` on a benchmark task.

They need a task package of the benchmark whose objects rest at the start
(the bench's Quickstart task), read its path from ``H2R_TASK`` and are skipped
without it:

    H2R_TASK=TASK_DIR pytest examples/plan_h2r_test.py

The plans are of the whole clip, with a few samples and one iteration.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import h2r_io
import mujoco
import numpy as np
import pytest
from plan_h2r import plan_task
from rehearse_h2r import FLAGS, Score, rehearsal, scoring_frames
from run_h2r import (
    Layout,
    Reference,
    load_settings,
    make_reference,
    plan_clean,
    plan_verified,
    resolve_paths,
    worlds_class,
)

TASK = os.environ.get("H2R_TASK")
pytestmark = pytest.mark.skipif(not TASK, reason="H2R_TASK is not set")


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The task's ``reference.npz``, built once for the module."""
    output = tmp_path_factory.mktemp("reference")
    make_reference(Path(TASK), output, 8)
    return output / "reference.npz"


def test_score_applies_the_bench_limits_with_a_margin() -> None:
    """Objects on their reference pass; 4.5 cm off passes only without margin."""
    score = Score(TASK)
    scene = score.scene
    layout = Layout.from_task(h2r_io.load_task(TASK), scene.model)
    if not layout.roots:
        pytest.skip("the task has no free object")
    qpos = np.asarray(scene.qpos[:4], dtype=np.float64)
    frames = np.arange(4)
    same = score(qpos, qpos, frames)
    assert same["sr_obj_mean"] and same["sr_obj_max"]
    np.testing.assert_allclose(same["auc10"], 100.0)
    moved = qpos.copy()
    for _, address, _ in layout.roots:
        moved[:, address] += 0.045  # every free object 4.5 cm along x
    off = score(moved, qpos, frames)
    assert off["sr_obj_max"] and not off["sr_obj_mean"]  # under 5 cm, over 2.5 cm
    assert not score(moved, qpos, frames, 0.8)["sr_obj_max"]  # over 0.8 x 5 cm
    assert max(off["object_distance_cm_max"]) == pytest.approx(4.5, abs=0.01)
    assert off["auc10"] < 100.0


def test_rehearsal_replays_a_plan_under_other_disturbances(reference: Path) -> None:
    """Held targets from the start: every replay is scored, the objects stay."""
    settings = load_settings(["rehearse.count=3"])
    task = h2r_io.load_task(TASK)
    world = worlds_class("mjbatch")(TASK, 1, 1, None)
    layout = Layout.from_task(task, world.model)
    with np.load(reference) as archive:
        initial = archive["initial_robot"]
        targets = np.repeat(archive["robot_targets"][:1], 3, axis=0)
    qpos, qvel = world.initial_state(initial)
    ctrl_ticks = int(round(settings["ctrl_dt"] / world.dt))
    world.close()
    arguments = (
        Score(TASK),
        layout,
        targets,
        qpos,
        qvel,
        np.repeat(qpos[None], 4, axis=0),
        scoring_frames(task, 0, 3, ctrl_ticks * task.timestep_s),
        0,
        ctrl_ticks,
    )
    record = rehearsal(*arguments, settings["rehearse"], 3)
    assert record["count"] == 3 and len(record["verified"]) == 3
    assert all(len(flags) == len(FLAGS) for flags in record["verified"])
    # A tenth of a second of resting objects: the object rules pass in every replay.
    assert record["passes"][2:] == [3, 3]
    # With a disturbance of no size the replays are one and the same run.
    still = {**settings["rehearse"], "linear_std": 0.0, "angular_std": 0.0}
    quiet = rehearsal(*arguments, still, 3)
    assert len(set(quiet["verified_auc10"])) == 1


def test_plan_is_recorded_and_read_as_a_plan(reference: Path, tmp_path: Path) -> None:
    """The clip planned once, rehearsed, recorded, and read by the controller."""
    settings = load_settings(
        [
            "build.attempts=1",
            "build.max_returns=0",
            "rehearse.count=2",
            "num_samples=16",
            "max_num_iterations=1",
            "physics_dt=0.006666666666666667",
            f"reference_dir={reference.parent}",
            f"output_dir={tmp_path}",
        ]
    )
    paths = resolve_paths(settings, TASK, None)
    summary = plan_task(settings, paths, 4)
    plan = tmp_path / "plan.npz"
    with np.load(plan) as archive:
        targets, states = archive["targets"], archive["qpos"]
        ctrl_dt = float(archive["ctrl_dt"])
    task = h2r_io.load_task(TASK)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    layout = Layout.from_task(task, model)
    # The clip's length on the physics clock, as the build takes it.
    steps = int(round((task.demo.time_s[-1] - task.demo.time_s[0]) / task.timestep_s))
    duration = steps * task.timestep_s
    plain = Reference(reference, layout, model, ctrl_dt, duration, 1)
    ticks = plain.num_ticks
    assert summary["ticks"] == [0, ticks]
    assert targets.shape == (ticks, layout.width)
    assert states.shape == (ticks + 1, layout.nq)
    # The record of the build is what decides how the plan is used.
    chosen = summary["chosen"]
    assert summary["finished"] and len(summary["attempts"]) == 1
    assert chosen["returns"] == 0 and chosen["planned_ticks"] == ticks
    assert len(chosen["flags"]) == len(FLAGS) and len(chosen["verified"]) == 2
    assert json.loads((tmp_path / "summary.json").read_text())["chosen"] == chosen
    assert plan_clean(plan) == (chosen["flags"] == "YYYY")
    assert plan_verified(plan) == all(flags == "YYYY" for flags in chosen["verified"])
    # Given to the controller, the plan's targets replace the reference's and
    # its states are what is tracked; the demo's states stay what is scored.
    planned = Reference(reference, layout, model, ctrl_dt, duration, 1, plan_path=plan)
    np.testing.assert_array_equal(planned.targets[:ticks], targets)
    np.testing.assert_array_equal(planned.qpos[: ticks + 1], states)
    np.testing.assert_array_equal(planned.demo_qpos, plain.qpos)
    held = planned.targets[ticks:]  # beyond the clip the plan's last target is held
    assert len(held) > 0
    np.testing.assert_array_equal(held, np.broadcast_to(targets[-1], held.shape))


def test_work_budget_ends_the_returns(reference: Path, tmp_path: Path) -> None:
    """``build.max_work`` ends an attempt's returns once it has planned enough."""
    common = [
        "build.attempts=1",
        "rehearse.count=0",
        "num_samples=16",
        "max_num_iterations=1",
        "physics_dt=0.006666666666666667",
        # Every tick counts as a slip that began at that tick: the run plans one
        # tick, goes back one tick, and so on for as long as it may.
        "build.back_tolerance=-1.0",
        "build.back_frames=2",
        "build.onset_seconds=0.0",
        "build.backtrack_seconds=0.03",
        "build.backtrack_growth=0.0",
        "build.max_backtracks=100",
        "build.max_returns=12",
        f"reference_dir={reference.parent}",
    ]

    def build(name: str, extra: list[str]) -> tuple[dict, int]:
        """One build; its only attempt's record and the plan's length in ticks."""
        output = tmp_path / name
        settings = load_settings([*common, *extra, f"output_dir={output}"])
        summary = plan_task(settings, resolve_paths(settings, TASK, None), 4)
        with np.load(output / "plan.npz") as archive:
            return summary["attempts"][0], archive["targets"].shape[0]

    # Without a budget every allowed return is made: twelve ticks planned for
    # nothing, then the clip's.
    free, ticks = build("free", [])
    assert free["returns"] == 12
    assert free["planned_ticks"] == ticks + 12
    # With a budget of six and a half ticks the returns end when it is used up:
    # six are made, the seventh tick planned is over it. The plan is whole.
    held, length = build("held", [f"build.max_work={6.5 / ticks}"])
    assert length == ticks
    assert held["returns"] == 6
    assert held["planned_ticks"] == ticks + 6
