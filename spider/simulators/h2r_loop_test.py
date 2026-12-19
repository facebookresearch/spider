# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the loop on the targets (:mod:`spider.simulators.h2r_loop`).

They need a task package of the benchmark and ``h2r_io``; they read the task's
path from ``H2R_TASK`` and are skipped without it.

    H2R_TASK=<task directory> pytest spider/simulators/h2r_loop_test.py
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from spider.simulators import h2r
from spider.simulators.h2r_loop import InnerLoop, quat_mul, rotvec_to_quat

TASK = os.environ.get("H2R_TASK")
pytestmark = pytest.mark.skipif(not TASK, reason="H2R_TASK is not set")

STIFF = {"period_s": 1 / 300, "wrist_gain_scale": 8.0, "wrist_damping_scale": 2.0}


def _law(worlds: h2r.Worlds, **scales: float) -> InnerLoop:
    import h2r_io

    task = h2r_io.load_task(TASK)
    return InnerLoop(
        worlds.model, task.robot.semantics, task.hand_sides, **{**STIFF, **scales}
    )


def _lifted(worlds: h2r.Worlds, height: float = 0.3) -> np.ndarray:
    """The task's initial robot row with every wrist raised, hands as they are."""
    row = worlds.get_state()[0][0, worlds.q_indices]
    for column in _law(worlds).pose_columns:
        row[column + 2] += height
    return row


def test_no_scale_sends_the_set_points() -> None:
    """Scales of one leave every row as it is, to the last bit."""
    worlds = h2r.Worlds(TASK, 2, 1)
    law = _law(worlds, wrist_gain_scale=1.0, wrist_damping_scale=1.0)
    assert not law.active
    rng = np.random.default_rng(0)
    desired = rng.normal(size=(2, worlds.width))
    robot_q = rng.normal(size=(2, worlds.width))
    robot_dq = rng.normal(size=(2, len(worlds.dq_indices)))
    assert np.array_equal(law.targets(desired, robot_q, robot_dq), desired)
    worlds.close()


def test_law_gives_the_scaled_servo_force() -> None:
    """The server's servo on the loop's target pushes as the stiff servo would."""
    worlds = h2r.Worlds(TASK, 1, 1)
    law = _law(worlds)
    rng = np.random.default_rng(1)
    robot_q = _lifted(worlds)[None]
    robot_dq = 0.2 * rng.normal(size=(1, len(worlds.dq_indices)))
    desired = robot_q.copy()
    columns = law.scalar_columns
    desired[:, columns] += 0.02 * rng.normal(size=len(columns))
    sent = law.targets(desired, robot_q, robot_dq)
    # The loop is on the wrists: a finger's target is its set-point.
    assert np.array_equal(sent[:, columns], desired[:, columns])
    for column, speed in zip(law.pose_columns, law.pose_speeds, strict=True):
        if law.gain[column] == 0.0:
            continue
        turn = np.array([0.03, -0.02, 0.05])
        desired[:, column : column + 3] += [0.01, -0.02, 0.03]
        desired[:, column + 3 : column + 7] = quat_mul(
            robot_q[:, column + 3 : column + 7], rotvec_to_quat(turn)[None]
        )
        sent = law.targets(desired, robot_q, robot_dq)
        offset = sent[:, column : column + 3] - robot_q[:, column : column + 3]
        force = law.kp[column] * offset
        force -= law.kd[column] * robot_dq[:, speed : speed + 3]
        wanted = 8 * law.kp[column] * np.array([0.01, -0.02, 0.03])
        wanted = wanted - 2 * law.kd[column] * robot_dq[:, speed : speed + 3]
        assert np.allclose(force, wanted, atol=1e-9)
        # The servo's torque: kp rotvec(conj(q) q*) - kd w, in the body frame.
        conj = robot_q[:, column + 3 : column + 7] * np.array([1.0, -1, -1, -1])
        relative = quat_mul(conj, sent[:, column + 3 : column + 7])
        angle = 2 * np.arctan2(np.linalg.norm(relative[:, 1:]), relative[:, 0])
        rotvec = relative[:, 1:] / np.linalg.norm(relative[:, 1:]) * angle
        spin = robot_dq[:, speed + 3 : speed + 6]
        torque = law.kp[column + 3] * rotvec - law.kd[column + 3] * spin
        wanted = 8 * law.kp[column + 3] * turn - 2 * law.kd[column + 3] * spin
        assert np.allclose(torque, wanted, atol=1e-9)
    worlds.close()


def test_set_points_keep_the_force_along_the_motion() -> None:
    """Soft targets and their stiff set-points push alike along the motion."""
    worlds = h2r.Worlds(TASK, 1, 1)
    law = _law(worlds)
    rng = np.random.default_rng(2)
    followed = _lifted(worlds)[None]
    soft = followed.copy()
    columns = law.scalar_columns
    soft[:, columns] += 0.05 * rng.normal(size=len(columns))
    turn = np.array([0.03, -0.02, 0.05])
    for column in law.pose_columns:
        soft[:, column : column + 3] += [0.01, -0.02, 0.03]
        soft[:, column + 3 : column + 7] = quat_mul(
            followed[:, column + 3 : column + 7], rotvec_to_quat(turn)[None]
        )
    velocity = 0.3 * rng.normal(size=(1, len(worlds.dq_indices)))
    points = law.setpoints(soft, followed, velocity)
    # On the motion, the loop's target for the set-point is the soft target.
    sent = law.targets(points, followed, velocity)
    assert np.allclose(sent[:, columns], soft[:, columns], atol=1e-12)
    for column in law.pose_columns:
        place = slice(column, column + 3)
        assert np.allclose(sent[:, place], soft[:, place], atol=1e-12)
        conj = followed[:, column + 3 : column + 7] * np.array([1.0, -1, -1, -1])
        relative = quat_mul(conj, sent[:, column + 3 : column + 7])
        angle = 2 * np.arctan2(np.linalg.norm(relative[:, 1:]), relative[:, 0])
        rotvec = relative[:, 1:] / np.linalg.norm(relative[:, 1:]) * angle
        assert np.allclose(rotvec, turn, atol=1e-9)
    worlds.close()


def test_worlds_with_the_loop_are_the_loop_outside() -> None:
    """Worlds that run the loop equal plain worlds given the law's targets."""
    inside = h2r.Worlds(TASK, 2, 1, loop=STIFF)
    outside = h2r.Worlds(TASK, 2, 1)
    law = _law(outside)
    row = _lifted(outside, 0.05)
    desired = np.stack([row, row])
    desired[1, law.scalar_columns] += 0.05
    for column in law.pose_columns:
        desired[1, column] += 0.02
    for _ in range(40):
        inside.step(desired, 1)
        qpos, qvel = outside.get_state()
        frame_q = qpos[:, outside.q_indices].astype(np.float32).astype(np.float64)
        frame_dq = qvel[:, outside.dq_indices].astype(np.float32).astype(np.float64)
        outside.step(law.targets(desired, frame_q, frame_dq), 1)
    for a, b in zip(inside.get_state(), outside.get_state(), strict=True):
        assert np.array_equal(a, b)
    inside.close()
    outside.close()


def test_stiff_wrist_settles_sooner() -> None:
    """A wrist 2 cm from its set-point is back much sooner with the loop."""
    left = {}
    for name, loop in (("soft", None), ("stiff", STIFF)):
        worlds = h2r.Worlds(TASK, 1, 1, loop=loop)
        law = _law(worlds)
        row = _lifted(worlds)
        qpos, qvel = worlds.initial_state(row)
        worlds.set_state(qpos, qvel)
        column = int(law.pose_columns[law.gain[law.pose_columns] != 0.0][0])
        desired = row.copy()
        desired[column] += 0.02
        worlds.step(desired, 30)  # 0.1 s
        moved = worlds.get_state()[0][0, worlds.q_indices][column] - row[column]
        left[name] = 0.02 - moved
        worlds.close()
    assert left["stiff"] < 0.3 * left["soft"]
