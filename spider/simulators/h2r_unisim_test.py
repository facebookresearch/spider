# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the planner worlds on UniSim (:mod:`spider.simulators.h2r_unisim`).

They need UniSim and ``h2r_io`` (``docs/workflows/workflow-h2r.md``) and a
DexRetargetBench task package, whose path they take from ``H2R_TASK``; without
any of them every test is skipped. With ``H2R_ROLLOUT`` set to a rollout the
benchmark recorded on that task with the seed disturbance off, the replay test
checks the recorded states too::

    H2R_TASK=<task> H2R_ROLLOUT=<batch>/rollouts/<name>-sim \
        pytest spider/simulators/h2r_unisim_test.py

The tests against :mod:`spider.simulators.h2r` are skipped where
``mujoco.batch`` is missing.
"""

import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

h2r_io = pytest.importorskip("h2r_io")
pytest.importorskip("unisim")

from spider.simulators import h2r_unisim  # noqa: E402

TASK = Path(os.environ.get("H2R_TASK", "")).expanduser()
pytestmark = pytest.mark.skipif(
    not (os.environ.get("H2R_TASK") and (TASK / "task.json").is_file()),
    reason="H2R_TASK is not set to a task package",
)
NUM_WORLDS = 4


@pytest.fixture(scope="module")
def task():
    """The task package."""
    return h2r_io.load_task(TASK)


@pytest.fixture(scope="module")
def worlds():
    """A few planner worlds on two threads, shared by the tests."""
    worlds = h2r_unisim.Worlds(str(TASK), NUM_WORLDS, 2)
    yield worlds
    worlds.close()


@pytest.fixture(scope="module")
def scene(task, worlds):
    """A start above the objects, pressing targets, and a moving state in contact."""
    layout = h2r_io.joint_layout(task.robot.semantics)
    roots = sorted(task.initial_object_state["object_roots"].values())
    start = np.zeros(worlds.width)
    press = np.zeros(worlds.width)
    wrists = [q for q in layout.values() if q[0].stop - q[0].start == 7]
    for k, (q, _) in enumerate(wrists):
        centre = np.asarray(roots[k % len(roots)][:3])
        start[q] = [*(centre + [0.0, 0.0, 0.15]), 1.0, 0.0, 0.0, 0.0]
        press[q] = [*(centre + [0.0, 0.0, 0.02]), 1.0, 0.0, 0.0, 0.0]
    for name, (q, _) in layout.items():
        if q.stop - q.start == 1:
            low, high = worlds.model.joint(name).range
            start[q] = min(max(0.0, low), high)
            press[q] = start[q.start] + 0.4 * (high - start[q.start])
    worlds.set_state(*worlds.initial_state(start))
    worlds.step(press, 150)
    qpos, qvel = worlds.get_state()
    return {"start": start, "press": press, "qpos": qpos[0], "qvel": qvel[0]}


def _contacts(model: mujoco.MjModel, qpos: np.ndarray) -> int:
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    return data.ncon


def test_interface(task, worlds):
    """The attributes and array shapes of the shared interface."""
    semantics = task.robot.semantics
    assert worlds.num_worlds == NUM_WORLDS
    assert worlds.dt == pytest.approx(task.timestep_s)
    assert worlds.model.opt.timestep == pytest.approx(task.timestep_s)
    assert worlds.joint_names == list(semantics["joint_names"])
    poses = sum(unit == "pose_wxyz" for unit in semantics["joint_units"])
    assert worlds.width == len(worlds.joint_names) + 6 * poses
    assert len(worlds.q_indices) == worlds.width
    assert len(worlds.dq_indices) == worlds.width - poses
    qpos, qvel = worlds.get_state()
    assert qpos.shape == (NUM_WORLDS, worlds.model.nq)
    assert qvel.shape == (NUM_WORLDS, worlds.model.nv)
    position, quaternion = worlds.body_poses()
    assert position.shape == (NUM_WORLDS, worlds.model.nbody, 3)
    assert quaternion.shape == (NUM_WORLDS, worlds.model.nbody, 4)


def test_initial_state_is_the_servers(task, worlds, scene):
    """Robot at the proposed pose, objects at the first reference frame, at rest."""
    qpos, qvel = worlds.initial_state(scene["start"])
    assert not qvel.any()
    np.testing.assert_array_equal(
        qpos[worlds.q_indices], scene["start"].astype(np.float32).astype(np.float64)
    )
    for name, root in task.object_binding["roots"].items():
        address = worlds.model.joint(root["joint"]).qposadr[0]
        expected = np.float32(task.initial_object_state["object_roots"][name])
        np.testing.assert_array_equal(qpos[address : address + 7], expected)


def test_scene_is_in_contact_and_moving(worlds, scene):
    """The state the other tests start from has contacts and velocities."""
    assert _contacts(worlds.model, scene["qpos"]) > 10
    assert np.abs(scene["qvel"]).max() > 1e-3


def test_set_state_round_trip_and_subset(worlds, scene):
    """A state set on one world reads back in float32; the others are untouched."""
    worlds.set_state(*worlds.initial_state(scene["start"]))
    before = worlds.get_state()
    worlds.set_state(scene["qpos"], scene["qvel"], [2])
    qpos, qvel = worlds.get_state()
    np.testing.assert_array_equal(qpos[2], scene["qpos"].astype(np.float32))
    np.testing.assert_array_equal(qvel[2], scene["qvel"].astype(np.float32))
    for world in (0, 1, 3):
        np.testing.assert_array_equal(qpos[world], before[0][world])
        np.testing.assert_array_equal(qvel[world], before[1][world])


def test_set_state_leaves_no_history(worlds, scene):
    """After set_state a used world behaves as a new one, bit for bit."""
    # Worlds 0 and 1 carry other targets, a held wrench and their own motion.
    worlds.set_state(*worlds.initial_state(scene["start"]))
    other = np.repeat(scene["press"][None], NUM_WORLDS, axis=0)
    other[:2, worlds.width - 5 :] += 0.3
    wrench = np.zeros((NUM_WORLDS, worlds.model.nbody, 6))
    wrench[:2, 1, :3] = 2.0
    worlds.step(other, 40, xfrc_applied=wrench)
    worlds.set_state(scene["qpos"], scene["qvel"])
    worlds.step(scene["press"], 20)
    qpos, qvel = worlds.get_state()
    position, quaternion = worlds.body_poses()
    for world in range(1, NUM_WORLDS):
        np.testing.assert_array_equal(qpos[world], qpos[0])
        np.testing.assert_array_equal(qvel[world], qvel[0])
        np.testing.assert_array_equal(position[world], position[0])
        np.testing.assert_array_equal(quaternion[world], quaternion[0])
    fresh = h2r_unisim.Worlds(str(TASK), 1, 1)
    try:
        fresh.set_state(scene["qpos"], scene["qvel"])
        fresh.step(scene["press"], 20)
        np.testing.assert_array_equal(fresh.get_state()[0][0], qpos[0])
        np.testing.assert_array_equal(fresh.get_state()[1][0], qvel[0])
    finally:
        fresh.close()


def test_one_call_equals_single_steps(worlds, scene):
    """Ten steps in one call are ten calls of one step."""
    worlds.set_state(scene["qpos"], scene["qvel"])
    worlds.step(scene["press"], 10)
    together = worlds.get_state()
    worlds.set_state(scene["qpos"], scene["qvel"])
    for _ in range(10):
        worlds.step(scene["press"], 1)
    single = worlds.get_state()
    np.testing.assert_array_equal(together[0], single[0])
    np.testing.assert_array_equal(together[1], single[1])


def test_body_poses_are_the_current_kinematics(worlds, scene):
    """Body poses belong to the state after the last step, not the one before."""
    worlds.set_state(scene["qpos"], scene["qvel"])
    worlds.step(scene["press"], 7)
    qpos, _ = worlds.get_state()
    position, quaternion = worlds.body_poses()
    data = mujoco.MjData(worlds.model)
    data.qpos[:] = qpos[0]
    mujoco.mj_kinematics(worlds.model, data)
    np.testing.assert_allclose(position[0], data.xpos, atol=2e-6)
    sign = np.sign((quaternion[0] * data.xquat).sum(axis=1, keepdims=True))
    np.testing.assert_allclose(quaternion[0] * sign, data.xquat, atol=2e-6)


def test_command_is_what_the_server_executes(task, worlds, scene):
    """Float32 rounding, quaternion normalisation, clipping to the control range."""
    layout = h2r_io.joint_layout(task.robot.semantics)
    targets = scene["press"].copy()
    wrist = next(q for q, _ in layout.values() if q.stop - q.start == 7)
    finger = next(q.start for q, _ in layout.values() if q.stop - q.start == 1)
    targets[wrist.start + 3 : wrist.stop] = [2.0, 0.0, 0.0, 0.2]
    targets[finger] = 100.0
    targets[wrist.start] = 0.1  # not a float32 value
    command = worlds.command(targets)
    assert command.shape == (NUM_WORLDS, worlds.width)
    assert command[0, wrist.start] == np.float32(0.1)
    assert np.linalg.norm(command[0, wrist.start + 3 : wrist.stop]) == pytest.approx(1)
    name = next(n for n, (q, _) in layout.items() if q.start == finger)
    joint = worlds.model.joint(name).id
    actuator = int(np.flatnonzero(worlds.model.actuator_trnid[:, 0] == joint)[0])
    # The server reads the control range through UniSim, in float32.
    high = np.float32(worlds.model.actuator_ctrlrange[actuator, 1])
    assert command[0, finger] == high


def test_invalid_world_fails_alone(worlds, scene):
    """A world MuJoCo resets is reported until set_state; the others go on."""
    worlds.set_state(scene["qpos"], scene["qvel"])
    worlds.step(scene["press"], 10)
    expected = worlds.get_state()
    worlds.set_state(scene["qpos"], scene["qvel"])
    wild = scene["qvel"].copy()
    wild[:3] = 1e30
    worlds.set_state(scene["qpos"], wild, [1])
    failed = worlds.step(scene["press"], 10)
    assert failed.tolist() == [False, True, False, False]
    assert worlds.step(scene["press"], 1).tolist() == [False, True, False, False]
    worlds.set_state(scene["qpos"], scene["qvel"])
    assert not worlds.step(scene["press"], 10).any()
    np.testing.assert_array_equal(worlds.get_state()[0], expected[0])


def test_held_wrench_pushes_a_body(task, worlds, scene):
    """xfrc_applied acts on its world for its call only."""
    body = worlds.model.body(
        next(iter(task.object_binding["roots"].values()))["body"]
    ).id
    wrench = np.zeros((NUM_WORLDS, worlds.model.nbody, 6))
    wrench[1, body, 0] = 5.0
    worlds.set_state(scene["qpos"], scene["qvel"])
    worlds.step(scene["press"], 30, xfrc_applied=wrench)
    position, _ = worlds.body_poses()
    assert position[1, body, 0] > position[0, body, 0]
    np.testing.assert_array_equal(position[2], position[0])
    # The wrench is not held beyond its call.
    worlds.set_state(scene["qpos"], scene["qvel"])
    worlds.step(scene["press"], 30)
    np.testing.assert_array_equal(worlds.body_poses()[0][1], position[0])


def test_same_states_as_the_mjbatch_backend(worlds, scene):
    """The mujoco.batch worlds reach the same state, compared in float32."""
    h2r = pytest.importorskip("spider.simulators.h2r")
    pytest.importorskip("mujoco.batch")
    mjbatch = h2r.Worlds(str(TASK), 1, 1)
    try:
        for both in (mjbatch, worlds):
            both.set_state(scene["qpos"], scene["qvel"])
            both.step(scene["press"], 30)
        for one, other in zip(mjbatch.get_state(), worlds.get_state(), strict=True):
            np.testing.assert_array_equal(one[0].astype(np.float32), other[0])
    finally:
        mjbatch.close()


def test_same_layout_and_shapes_as_the_mjbatch_backend(worlds):
    """Both backends report the same task and return the interface's shapes."""
    h2r = pytest.importorskip("spider.simulators.h2r")
    pytest.importorskip("mujoco.batch")
    mjbatch = h2r.Worlds(str(TASK), NUM_WORLDS, 2)
    try:
        assert mjbatch.joint_names == worlds.joint_names
        assert (mjbatch.width, mjbatch.dt) == (worlds.width, worlds.dt)
        np.testing.assert_array_equal(mjbatch.q_indices, worlds.q_indices)
        np.testing.assert_array_equal(mjbatch.dq_indices, worlds.dq_indices)
        for one, other in zip(mjbatch.servo_gains(), worlds.servo_gains(), strict=True):
            np.testing.assert_array_equal(one, other)
        sizes = []
        for backend in (mjbatch, worlds):
            model = backend.model
            sizes.append((model.nq, model.nv, model.nbody))
            qpos, qvel = backend.get_state()
            assert qpos.shape == (NUM_WORLDS, model.nq)
            assert qvel.shape == (NUM_WORLDS, model.nv)
            position, quaternion = backend.body_poses()
            assert position.shape == (NUM_WORLDS, model.nbody, 3)
            assert quaternion.shape == (NUM_WORLDS, model.nbody, 4)
        assert sizes[0] == sizes[1]
    finally:
        mjbatch.close()


def test_replays_a_bench_rollout(task, worlds):
    """Recorded commands from the recorded start give the recorded robot joints."""
    rollout = os.environ.get("H2R_ROLLOUT")
    if not rollout:
        pytest.skip("H2R_ROLLOUT is not set")
    from h2r_io.arrays import read_arrays

    seed = sorted(Path(rollout).glob("seed-*"))[0]
    controls = read_arrays(seed / "controls.npz")
    physical = read_arrays(seed / "physical.npz")
    worlds.set_state(*worlds.initial_state(controls["initial"]))
    ticks = controls["tick"]
    end = round(task.duration_s / task.timestep_s)
    recorded = dict(zip(physical["tick"].tolist(), physical["robot_q"], strict=True))
    for k, tick in enumerate(ticks):
        after = int(ticks[k + 1]) if k + 1 < len(ticks) else end
        failed = worlds.step(controls["targets"][k], after - int(tick))
        assert not failed.any()
        if after in recorded:
            np.testing.assert_array_equal(
                worlds.get_state()[0][0, worlds.q_indices], recorded[after]
            )


STIFF = {"kp_translation": 8.0, "kd_translation": 2.0, "kp_rotation": 8.0}
STIFF |= {"kd_rotation": 2.0, "kp_finger": 4.0, "kd_finger": 2.0}


def test_gain_scale_one_is_the_server(worlds, scene):
    """No scale, a scale of ones, a scale taken back: the same states, bit for bit."""
    worlds.set_state(scene["qpos"], scene["qvel"])
    worlds.step(scene["press"], 30)
    expected = worlds.get_state()
    worlds.set_gain_scale(STIFF)
    assert np.array_equal(
        worlds.gain_scale, np.tile([8, 2, 8, 2, 4, 2], (NUM_WORLDS, 1))
    )
    worlds.set_state(scene["qpos"], scene["qvel"])
    assert not worlds.step(scene["press"], 30).any()
    stiff = worlds.get_state()
    assert np.abs(stiff[0] - expected[0]).max() > 1e-3  # the gains act
    for scale in (None, np.ones(6)):
        worlds.set_gain_scale(scale)
        worlds.set_state(scene["qpos"], scene["qvel"])
        worlds.step(scene["press"], 30)
        np.testing.assert_array_equal(worlds.get_state()[0], expected[0])
        np.testing.assert_array_equal(worlds.get_state()[1], expected[1])


def test_gain_scale_per_world_between_steps_and_across_set_state(worlds, scene):
    """Each world takes its own multipliers, from the next step on, until changed."""
    scales = np.ones((NUM_WORLDS, 6))
    scales[1, :4] = scales[3, :4] = [8, 2, 8, 2]  # wrists
    scales[2, 4:] = scales[3, 4:] = [4, 2]  # fingers
    worlds.set_gain_scale(scales)
    worlds.set_state(scene["qpos"], scene["qvel"])  # must not put the gains back
    worlds.step(scene["press"], 20)
    mixed = worlds.get_state()[0]
    assert len({row.tobytes() for row in mixed}) == NUM_WORLDS
    for k, scale in enumerate(scales):
        worlds.set_gain_scale(scale)
        worlds.set_state(scene["qpos"], scene["qvel"])
        worlds.step(scene["press"], 20)
        np.testing.assert_array_equal(worlds.get_state()[0][0], mixed[k])
    # Stiff for ten steps, the server's gains for the rest: no state is touched.
    worlds.set_gain_scale(STIFF)
    worlds.set_state(scene["qpos"], scene["qvel"])
    worlds.step(scene["press"], 10)
    middle = worlds.get_state()
    worlds.set_gain_scale(None)
    np.testing.assert_array_equal(worlds.get_state()[0], middle[0])
    worlds.step(scene["press"], 10)
    annealed = worlds.get_state()[0]
    worlds.set_state(scene["qpos"], scene["qvel"])
    worlds.step(scene["press"], 20)
    assert np.abs(annealed - worlds.get_state()[0]).max() > 1e-4


def test_servo_gains_are_the_servers(task, worlds):
    """The server's gains per column of a target row, and what a scale may be."""
    stiffness, damping = worlds.servo_gains()
    assert stiffness.shape == damping.shape == (worlds.width,)
    layout = h2r_io.joint_layout(task.robot.semantics)
    servos = task.robot.semantics["pose_servos"]
    for name, (q, _) in layout.items():
        if name in servos:
            gains = [np.float32(servos[name][key]) for key in h2r_unisim.SERVO_GAINS]
            assert (stiffness[q.start : q.start + 3] == gains[0]).all()
            assert (damping[q.start : q.start + 3] == gains[1]).all()
            assert (stiffness[q.start + 3 : q.stop] == gains[2]).all()
            assert (damping[q.start + 3 : q.stop] == gains[3]).all()
        else:
            joint = worlds.model.joint(name).id
            actuator = int(
                np.flatnonzero(worlds.model.actuator_trnid[:, 0] == joint)[0]
            )
            bias = worlds.model.actuator_biasprm[actuator]
            assert (stiffness[q.start], damping[q.start]) == (-bias[1], -bias[2])
    with pytest.raises(ValueError):
        worlds.set_gain_scale({"kp_wrist": 2.0})
    with pytest.raises(ValueError):
        worlds.set_gain_scale(np.ones(4))
    with pytest.raises(ValueError):
        worlds.set_gain_scale(-np.ones(6))
    worlds.set_gain_scale(None)


def test_scaled_gains_give_the_states_of_the_mjbatch_backend(worlds, scene):
    """The same multipliers in both twins: the same states, compared in float32."""
    h2r = pytest.importorskip("spider.simulators.h2r")
    pytest.importorskip("mujoco.batch")
    if not hasattr(h2r.Worlds, "set_gain_scale"):
        pytest.skip("spider.simulators.h2r has no gain scale")
    scales = np.ones((NUM_WORLDS, 6))
    scales[1] = [8, 2, 8, 2, 4, 2]
    scales[2] = [3, 1.5, 5, 1.7, 2.5, 1.3]  # products that are not float32 numbers
    scales[3] = [0.5, 1, 16, 4, 12, 3]
    mjbatch = h2r.Worlds(str(TASK), NUM_WORLDS, 2, gain_scale=scales)
    try:
        np.testing.assert_array_equal(mjbatch.servo_gains()[0], worlds.servo_gains()[0])
        np.testing.assert_array_equal(mjbatch.servo_gains()[1], worlds.servo_gains()[1])
        worlds.set_gain_scale(scales)
        for both in (mjbatch, worlds):
            both.set_state(scene["qpos"], scene["qvel"])
        for steps in (1, 9, 110):
            for both in (mjbatch, worlds):
                assert not both.step(scene["press"], steps).any()
            for one, other in zip(mjbatch.get_state(), worlds.get_state(), strict=True):
                np.testing.assert_array_equal(one.astype(np.float32), other)
        # A new scale between the steps, then a new state under it.
        for both in (mjbatch, worlds):
            both.set_gain_scale(scales[::-1])
            both.step(scene["press"], 20)
            both.set_state(scene["qpos"], scene["qvel"])
            both.step(scene["press"], 20)
        for one, other in zip(mjbatch.get_state(), worlds.get_state(), strict=True):
            np.testing.assert_array_equal(one.astype(np.float32), other)
    finally:
        mjbatch.close()
        worlds.set_gain_scale(None)


LOOP = {"wrist_gain_scale": 8.0, "wrist_damping_scale": 2.0}


@pytest.mark.parametrize("period", [1, 3])
def test_loop_inside_is_the_law_applied_outside_and_the_mjbatch_backend(
    worlds, scene, period
):
    """Worlds with a loop = the same law on every frame, sent as commands; in both twins."""
    h2r_loop = pytest.importorskip("spider.simulators.h2r_loop")
    settings = {"period_s": period * worlds.dt, **LOOP}
    looped = h2r_unisim.Worlds(str(TASK), NUM_WORLDS, 2, loop=settings)
    law = h2r_loop.InnerLoop(
        worlds.model,
        h2r_io.load_task(TASK).robot.semantics,
        h2r_io.load_task(TASK).hand_sides,
        **settings,
    )
    desired = np.repeat(scene["press"][None], NUM_WORLDS, axis=0)
    desired[1:, worlds.width - 5 :] += 0.1 * np.arange(1, NUM_WORLDS)[:, None]
    try:
        for both in (looped, worlds):
            both.set_state(scene["qpos"], scene["qvel"])
        assert not looped.step(desired, 10 * period).any()
        for _ in range(10):  # a controller: the law on the frame, held for the period
            qpos, qvel = worlds.get_state()
            sent = law.targets(
                desired, qpos[:, worlds.q_indices], qvel[:, worlds.dq_indices]
            )
            worlds.step(sent, period)
        np.testing.assert_array_equal(looped.get_state()[0], worlds.get_state()[0])
        np.testing.assert_array_equal(looped.get_state()[1], worlds.get_state()[1])
        # The loop acts: the bench's servos alone end elsewhere.
        worlds.set_state(scene["qpos"], scene["qvel"])
        worlds.step(desired, 10 * period)
        assert np.abs(looped.get_state()[0] - worlds.get_state()[0]).max() > 1e-4
        # A call that ends inside a period, then a new state: the clock restarts.
        looped.step(desired, 2)
        looped.set_state(scene["qpos"], scene["qvel"])
        looped.step(desired, 7)
        after = looped.get_state()
        h2r = pytest.importorskip("spider.simulators.h2r")
        pytest.importorskip("mujoco.batch")
        mjbatch = h2r.Worlds(str(TASK), NUM_WORLDS, 2, loop=settings)
        try:
            mjbatch.set_state(scene["qpos"], scene["qvel"])
            mjbatch.step(desired, 7)
            for one, other in zip(mjbatch.get_state(), after, strict=True):
                np.testing.assert_array_equal(one.astype(np.float32), other)
            for both in (mjbatch, looped):
                both.step(desired, 113)
            for one, other in zip(mjbatch.get_state(), looped.get_state(), strict=True):
                np.testing.assert_array_equal(one.astype(np.float32), other)
        finally:
            mjbatch.close()
    finally:
        looped.close()


def test_gain_scale_on_a_loop_gives_the_states_of_the_mjbatch_backend(worlds, scene):
    """A loop on the targets and scaled gains together: per world, the same in both twins."""
    h2r = pytest.importorskip("spider.simulators.h2r")
    pytest.importorskip("mujoco.batch")
    settings = {"period_s": 5 * worlds.dt, **LOOP}
    scales = np.ones((NUM_WORLDS, 6))
    scales[1] = [2.0, 2.0**0.5, 2.0, 2.0**0.5, 1.0, 1.0]  # the wrists alone
    scales[2] = [1.0, 1.0, 1.0, 1.0, 2.0, 1.3]  # the fingers alone
    scales[3] = [3.0, 1.7, 0.6, 0.8, 1.9, 1.1]
    both = [
        module.Worlds(str(TASK), NUM_WORLDS, 2, loop=settings, gain_scale=scales)
        for module in (h2r, h2r_unisim)
    ]
    desired = np.repeat(scene["press"][None], NUM_WORLDS, axis=0)
    try:
        for steps in (1, 9, 110):
            for twin in both:
                if steps == 1:
                    twin.set_state(scene["qpos"], scene["qvel"])
                assert not twin.step(desired, steps).any()
            for one, other in zip(*(twin.get_state() for twin in both), strict=True):
                np.testing.assert_array_equal(one.astype(np.float32), other)
        assert len({row.tobytes() for row in both[1].get_state()[0]}) == NUM_WORLDS
    finally:
        for twin in both:
            twin.close()
