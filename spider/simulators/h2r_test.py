# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the DexRetargetBench worlds (:mod:`spider.simulators.h2r`).

Most tests need a task package of the benchmark and ``h2r_io``; they read the
task's path from ``H2R_TASK`` and are skipped without it. ``H2R_ROLLOUT``, a
rollout directory of the benchmark's ``evaluate-server`` on that task recorded
with the seed disturbance off, adds the replay of its recorded commands against
its recorded states.

    H2R_TASK=<task directory> pytest spider/simulators/h2r_test.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from spider.simulators import h2r

TASK = os.environ.get("H2R_TASK")
ROLLOUT = os.environ.get("H2R_ROLLOUT")
needs_task = pytest.mark.skipif(not TASK, reason="H2R_TASK is not set")

SCENE = """
<mujoco>
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <body name="box" pos="0 0 1">
      <freejoint/>
      <inertial pos="0.0123456789012345 0 0" mass="0.123456789012345"
        diaginertia="0.00123456789012345 0.002 0.003"/>
      <geom name="collision" type="box" size="0.1 0.1 0.1"/>
      <geom name="visual" type="sphere" size="0.2" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_bench_model_follows_the_server(tmp_path: Path) -> None:
    """The step is set, visual geometry dropped, inertials kept to the last digit."""
    scene = tmp_path / "scene.xml"
    scene.write_text(SCENE)
    direct = mujoco.MjModel.from_xml_path(str(scene))
    model = h2r.bench_model(scene, 1 / 300)
    assert model.opt.timestep == 1 / 300
    assert model.opt.integrator == direct.opt.integrator
    assert (direct.ngeom, model.ngeom) == (2, 1)
    assert model.body_mass[1] == direct.body_mass[1] == 0.123456789012345
    assert np.array_equal(model.body_ipos, direct.body_ipos)
    assert np.array_equal(model.body_inertia, direct.body_inertia)


def test_cyclic_components() -> None:
    """Shifted components are slices of the extended array."""
    vector = np.arange(12.0).reshape(3, 2, 2)
    out = h2r._cyclic(vector)
    assert out.shape == (5, 2, 2)
    assert np.array_equal(out[1:4], vector[[1, 2, 0]])
    assert np.array_equal(out[2:5], vector[[2, 0, 1]])


def _lifted(worlds: h2r.Worlds, height: float = 0.3) -> np.ndarray:
    """An initial robot row with every wrist above the table, hands open."""
    import h2r_io

    table = h2r_io.load_task(TASK).demo.environment["table"]["pos_m"]
    row = np.zeros(worlds.width)
    poses = [c for c in range(worlds.width) if _is_pose_start(worlds, c)]
    for k, column in enumerate(poses):
        offset = 0.3 * (k - (len(poses) - 1) / 2)
        row[column : column + 7] = [
            table[0],
            table[1] + offset,
            table[2] + height,
            1,
            0,
            0,
            0,
        ]
    return row


def _pose_starts(worlds: h2r.Worlds) -> list[int]:
    starts, column = [], 0
    for name in worlds.joint_names:
        free = worlds.model.joint(name).type[0] == mujoco.mjtJoint.mjJNT_FREE
        if free:
            starts.append(column)
        column += 7 if free else 1
    return starts


def _is_pose_start(worlds: h2r.Worlds, column: int) -> bool:
    return column in _pose_starts(worlds)


def _targets(worlds: h2r.Worlds, seed: int = 0) -> np.ndarray:
    """Per-world targets: wrists pushed down onto the table, turned; fingers closing."""
    rng = np.random.default_rng(seed)
    rows = np.tile(_lifted(worlds), (worlds.num_worlds, 1))
    rows += 0.2 * rng.uniform(0.0, 1.0, rows.shape)
    for column in _pose_starts(worlds):
        rows[:, column + 2] -= 0.3  # onto the table and the objects
        quat = np.array([1.0, 0.0, 0.0, 0.0]) + 0.2 * rng.standard_normal(
            (len(rows), 4)
        )
        rows[:, column + 3 : column + 7] = quat / np.linalg.norm(
            quat, axis=1, keepdims=True
        )
    return rows


def _start(worlds: h2r.Worlds) -> None:
    worlds.set_state(*worlds.initial_state(_lifted(worlds)))


def _rollout(worlds: h2r.Worlds, targets: np.ndarray, periods: int = 12) -> np.ndarray:
    _start(worlds)
    for _ in range(periods):
        worlds.step(targets, nstep=10)
    return np.concatenate(worlds.get_state(), axis=1)


@needs_task
def test_interface_and_shapes() -> None:
    """The attributes and array shapes of the interface shared with h2r_unisim."""
    import h2r_io

    task = h2r_io.load_task(TASK)
    worlds = h2r.Worlds(TASK, 3, num_threads=2)
    model = worlds.model
    assert isinstance(model, mujoco.MjModel)
    assert worlds.dt == task.timestep_s == model.opt.timestep
    assert worlds.num_worlds == 3
    assert worlds.joint_names == task.robot.semantics["joint_names"]
    poses = len(_pose_starts(worlds))
    assert worlds.width == len(worlds.joint_names) + 6 * poses
    assert worlds.q_indices.shape == (worlds.width,)
    assert worlds.dq_indices.shape == (len(worlds.joint_names) + 5 * poses,)
    qpos, qvel = worlds.get_state()
    assert qpos.shape == (3, model.nq) and qvel.shape == (3, model.nv)
    assert qpos.dtype == qvel.dtype == np.float64
    row = _lifted(worlds)
    for targets in (row, np.tile(row, (3, 1))):
        failed = worlds.step(targets, nstep=2)
        assert failed.shape == (3,) and failed.dtype == bool and not failed.any()
    position, quaternion = worlds.body_poses()
    assert position.shape == (3, model.nbody, 3) and quaternion.shape == (
        3,
        model.nbody,
        4,
    )
    with pytest.raises(ValueError):
        worlds.step(row[:-1])
    worlds.close()


@needs_task
def test_close_releases_the_threads() -> None:
    """Planner processes build and drop worlds; their threads must not pile up."""
    status = Path("/proc/self/status")
    if not status.is_file():
        pytest.skip("needs /proc")

    def threads() -> int:
        line = next(
            x for x in status.read_text().splitlines() if x.startswith("Threads")
        )
        return int(line.split()[1])

    before = threads()
    for _ in range(3):
        worlds = h2r.Worlds(TASK, 8, num_threads=6)
        worlds.step(_lifted(worlds), nstep=2)
        assert threads() > before
        worlds.close()
    assert threads() == before


@needs_task
def test_other_physics_step() -> None:
    """A coarser planner step is compiled into the model and runs."""
    worlds = h2r.Worlds(TASK, 2, num_threads=2, physics_dt=1 / 150)
    assert worlds.dt == worlds.model.opt.timestep == 1 / 150
    assert not _rollout_failed(worlds)
    worlds.close()


def _rollout_failed(worlds: h2r.Worlds) -> bool:
    _start(worlds)
    return bool(worlds.step(_targets(worlds), nstep=30).any())


@needs_task
def test_initial_state_is_the_servers() -> None:
    """Float32 entries, except where the float32 value is the model default's."""
    worlds = h2r.Worlds(TASK, 1, num_threads=1)
    row = _lifted(worlds) + 0.1234567891234
    for column in _pose_starts(worlds):
        row[column + 3 : column + 7] = [0.7, 0.1, -0.5, 0.5]
    qpos, qvel = worlds.initial_state(row)
    default = worlds.model.qpos0
    single = qpos.astype(np.float32)
    assert np.all((qpos == single) | (qpos == default))
    assert np.array_equal(single[worlds.q_indices][:1], row.astype(np.float32)[:1])
    for column in _pose_starts(worlds):
        quat = qpos[worlds.q_indices][column + 3 : column + 7]
        assert abs(np.linalg.norm(quat) - 1.0) < 1e-6
    assert not qvel.any()
    worlds.close()


@needs_task
def test_set_state_get_state_round_trip() -> None:
    """States are written as given, for all worlds or for chosen ones in any order."""
    worlds = h2r.Worlds(TASK, 4, num_threads=2)
    rng = np.random.default_rng(1)
    _start(worlds)
    worlds.step(_targets(worlds), nstep=20)
    qpos, qvel = worlds.get_state()
    qvel = qvel + 1e-3 * rng.standard_normal(qvel.shape)
    order = np.array([2, 0, 3])
    worlds.set_state(qpos[order] + 0.0, qvel[order], worlds=order)
    new_qpos, new_qvel = worlds.get_state()
    assert np.array_equal(new_qpos, qpos) and np.array_equal(
        new_qvel[order], qvel[order]
    )
    worlds.set_state(qpos[1], qvel[1])  # one state for every world
    new_qpos, new_qvel = worlds.get_state()
    assert np.array_equal(new_qpos, np.tile(qpos[1], (4, 1)))
    assert np.array_equal(new_qvel, np.tile(qvel[1], (4, 1)))
    worlds.close()


@needs_task
def test_set_state_resets_everything() -> None:
    """A used world set back to a state continues as a fresh one from it."""
    fresh = h2r.Worlds(TASK, 2, num_threads=2)
    used = h2r.Worlds(TASK, 2, num_threads=2)
    targets = _targets(fresh)
    _start(used)
    used.step(targets[::-1], nstep=40)
    used.body_poses()
    assert np.array_equal(_rollout(fresh, targets), _rollout(used, targets))
    fresh.close()
    used.close()


@needs_task
def test_threads_and_worlds_do_not_matter() -> None:
    """Bit-identical at any thread count; a world depends on its own targets only."""
    reference = None
    for threads in (1, 2, 5):
        worlds = h2r.Worlds(TASK, 5, num_threads=threads)
        state = _rollout(worlds, _targets(worlds))
        worlds.close()
        reference = state if reference is None else reference
        assert np.array_equal(state, reference)
    alone = h2r.Worlds(TASK, 1, num_threads=1)
    state = _rollout(alone, _targets(h2r.Worlds(TASK, 5, num_threads=1))[3])
    assert np.array_equal(state[0], reference[3])
    assert not np.array_equal(reference[3], reference[2])
    alone.close()


@needs_task
def test_targets_are_treated_as_the_server_treats_them() -> None:
    """Float32 rounding, quaternion normalisation, clipping to the control range."""
    worlds = h2r.Worlds(TASK, 3, num_threads=3)
    model = worlds.model
    targets = np.tile(_targets(worlds)[:1], (3, 1))
    starts = _pose_starts(worlds)
    scalar = [c for c in range(worlds.width) if not any(s <= c < s + 7 for s in starts)]
    # World 1: the same targets after rounding to float32 and normalising.
    targets[1] = targets[1].astype(np.float32)
    for column in starts:
        targets[0, column + 3 : column + 7] *= 1.0004
    # World 2: beyond the control range where world 0 is clipped to it.
    names = [
        n
        for n in worlds.joint_names
        if model.joint(n).type[0] != mujoco.mjtJoint.mjJNT_FREE
    ]
    actuator = {
        model.joint(int(j)).name: a for a, j in enumerate(model.actuator_trnid[:, 0])
    }
    low, high = np.array([model.actuator_ctrlrange[actuator[n]] for n in names]).T
    limited = np.array(
        [model.actuator_ctrllimited[actuator[n]] for n in names], dtype=bool
    )
    assert limited.any()
    targets[0, scalar] = np.where(limited, high, targets[0, scalar])
    targets[1, scalar] = targets[0, scalar]
    targets[2] = targets[0]
    targets[2, scalar] = np.where(limited, high + 0.5, targets[0, scalar])
    state = _rollout(worlds, targets, periods=6)
    assert np.array_equal(state[0], state[1])
    assert np.array_equal(state[0], state[2])
    # The control is the float32 target, clipped to the range read in float32.
    expected = np.clip(
        targets[2, scalar].astype(np.float32),
        np.where(limited, low, -np.inf).astype(np.float32),
        np.where(limited, high, np.inf).astype(np.float32),
    )
    ctrl = worlds._ctrl[2, [actuator[n] for n in names]]
    assert np.array_equal(ctrl, expected.astype(np.float64))
    worlds.close()


@needs_task
def test_servo_wrench_is_the_pose_spring_damper() -> None:
    """The applied wrench against the law written out with rotation matrices."""
    import h2r_io
    from scipy.spatial.transform import Rotation

    semantics = h2r_io.load_task(TASK).robot.semantics
    worlds = h2r.Worlds(TASK, 4, num_threads=2)
    model = worlds.model
    targets = _targets(worlds, seed=3)
    _start(worlds)
    worlds.step(targets, nstep=25)
    qpos, qvel = worlds.get_state()
    worlds.step(
        targets, nstep=1
    )  # leaves the wrench of the state above in xfrc_applied
    wrench = worlds._xfrc.copy()
    starts = _pose_starts(worlds)
    pose_joints = [n for n in worlds.joint_names if n in semantics["pose_servos"]]
    for column, name in zip(starts, pose_joints, strict=True):
        servo = semantics["pose_servos"][name]
        body = model.body(servo["body"]).id
        gains = [np.float32(servo[key]).astype(float) for key in h2r.SERVO_GAINS]
        q_adr, v_adr = worlds.q_indices[column], model.joint(name).dofadr[0]
        position, quat = qpos[:, q_adr : q_adr + 3], qpos[:, q_adr + 3 : q_adr + 7]
        linear, angular = qvel[:, v_adr : v_adr + 3], qvel[:, v_adr + 3 : v_adr + 6]
        goal = targets[:, column : column + 7].astype(np.float32).astype(float)
        rotation = Rotation.from_quat(quat, scalar_first=True)
        goal_rotation = Rotation.from_quat(goal[:, 3:], scalar_first=True)
        force = gains[0] * (goal[:, :3] - position) - gains[1] * linear
        torque = (
            gains[2] * (rotation.inv() * goal_rotation).as_rotvec() - gains[3] * angular
        )
        arm = rotation.apply(model.body_ipos[body])  # origin -> centre of mass
        expected = np.concatenate(
            [force, rotation.apply(torque) - np.cross(arm, force)], 1
        )
        assert np.abs(wrench[:, body] - expected).max() < 1e-6 * np.abs(expected).max()
    others = np.delete(
        wrench, [model.body(s["body"]).id for s in semantics["pose_servos"].values()], 1
    )
    assert not others.any()
    worlds.close()


@needs_task
def test_body_poses_are_current_and_harmless() -> None:
    """Poses are the current state's; asking for them leaves the rollout alone."""
    watched = h2r.Worlds(TASK, 2, num_threads=2)
    plain = h2r.Worlds(TASK, 2, num_threads=2)
    targets = _targets(watched)
    _start(watched)
    _start(plain)
    data = mujoco.MjData(watched.model)
    for _ in range(12):
        watched.step(targets, nstep=10)
        plain.step(targets, nstep=10)
        position, quaternion = watched.body_poses()
        qpos, _ = watched.get_state()
        for world in range(2):
            data.qpos[:] = qpos[world]
            mujoco.mj_kinematics(watched.model, data)
            assert np.allclose(position[world], data.xpos, rtol=0, atol=1e-12)
            assert np.allclose(quaternion[world], data.xquat, rtol=0, atol=1e-12)
    for a, b in zip(watched.get_state(), plain.get_state(), strict=True):
        assert np.array_equal(a, b)
    watched.close()
    plain.close()


@needs_task
def test_failed_worlds_are_flagged_and_do_not_stall_the_batch() -> None:
    """An invalid world is flagged until set_state; the others run as without it."""
    worlds = h2r.Worlds(TASK, 4, num_threads=2)
    healthy = h2r.Worlds(TASK, 4, num_threads=2)
    targets = _targets(worlds)
    _start(worlds)
    _start(healthy)
    qpos, qvel = worlds.get_state()
    broken = qvel[2].copy()
    broken[0] = np.nan
    worlds.set_state(qpos[2], broken, worlds=[2])
    failed = worlds.step(targets, nstep=10)
    healthy.step(targets, nstep=10)
    assert failed.tolist() == [False, False, True, False]
    # A state that becomes invalid while stepping: a huge velocity.
    broken[0] = 1e12
    worlds.set_state(qpos[2], broken, worlds=[2])
    assert worlds.step(targets, nstep=1).tolist() == [False, False, True, False]
    healthy.step(targets, nstep=1)
    worlds.step(targets, nstep=9)
    healthy.step(targets, nstep=9)
    ours, theirs = worlds.get_state()[0], healthy.get_state()[0]
    assert np.array_equal(ours[[0, 1, 3]], theirs[[0, 1, 3]])
    # set_state fully resets the failed world: it then runs like any other.
    for batch in (worlds, healthy):
        batch.set_state(qpos[2], qvel[2], worlds=[2])
    assert not worlds.step(targets, nstep=10).any()
    healthy.step(targets, nstep=10)
    assert np.array_equal(worlds.get_state()[0][2], healthy.get_state()[0][2])
    worlds.close()
    healthy.close()


@needs_task
def test_held_wrenches_act_on_the_objects() -> None:
    """A wrench is applied for the steps of its call only, in float32."""
    worlds = h2r.Worlds(TASK, 3, num_threads=3)
    model = worlds.model
    row = _lifted(worlds)
    _start(worlds)
    body = int(np.flatnonzero(model.body_jntadr >= 0)[0])
    for candidate in range(1, model.nbody):  # a free body that is not the robot's
        joint = model.body_jntadr[candidate]
        name = model.joint(joint).name if joint >= 0 else None
        if joint >= 0 and model.jnt_type[joint] == 0 and name not in worlds.joint_names:
            body = candidate
            break
    wrench = np.zeros((3, model.nbody, 6))
    wrench[1, body, 2] = 0.3 * model.body_subtreemass[body] * 9.81
    wrench[2, body, 2] = np.float32(wrench[1, body, 2])
    worlds.step(row, nstep=20, xfrc_applied=wrench)
    qpos, _ = worlds.get_state()
    assert np.array_equal(qpos[1], qpos[2]) and not np.array_equal(qpos[0], qpos[1])
    assert not worlds._xfrc[:, body].any() or worlds._external
    worlds.step(row, nstep=1)
    assert not worlds._xfrc[:, body].any()
    worlds.close()


@pytest.mark.skipif(
    not (TASK and ROLLOUT), reason="H2R_TASK and H2R_ROLLOUT are not set"
)
def test_replay_of_a_server_rollout_is_bit_identical() -> None:
    """Recorded commands from the recorded initial pose give the recorded states."""
    from h2r_io.arrays import read_arrays

    run = json.loads((Path(ROLLOUT) / "run.json").read_text())
    if run["disturbance"]["enabled"]:
        pytest.skip("the rollout was recorded with the seed disturbance on")
    seeds, stride = run["seeds"], run["record_stride_ticks"]
    worlds = h2r.Worlds(TASK, len(seeds), num_threads=min(4, len(seeds)))
    controls = [
        read_arrays(Path(ROLLOUT) / f"seed-{s}" / "controls.npz") for s in seeds
    ]
    records = [read_arrays(Path(ROLLOUT) / f"seed-{s}" / "physical.npz") for s in seeds]
    targets = np.zeros((len(seeds), worlds.width))
    for world, control in enumerate(controls):
        worlds.set_state(*worlds.initial_state(control["initial"]), worlds=[world])
        targets[world] = control["initial"]
    end = max(int(record["tick"][-1]) for record in records)
    cursor = [0] * len(seeds)
    robot = np.zeros((end // stride + 1, len(seeds), worlds.width), dtype=np.float32)
    robot[0] = worlds.get_state()[0][:, worlds.q_indices]
    for tick in range(end):
        for world, control in enumerate(controls):
            if (
                cursor[world] < len(control["tick"])
                and control["tick"][cursor[world]] == tick
            ):
                targets[world] = control["targets"][cursor[world]]
                cursor[world] += 1
        worlds.step(targets, nstep=1)
        if (tick + 1) % stride == 0:
            robot[(tick + 1) // stride] = worlds.get_state()[0][:, worlds.q_indices]
    for world, record in enumerate(records):
        frames = len(record["tick"])
        assert np.array_equal(robot[:frames, world], record["robot_q"])
    worlds.close()


# --
# Worlds for planning: every option is the server's physics by default
# --


def _sequence(worlds: h2r.Worlds, periods: int = 6) -> np.ndarray:
    """Per-world targets changing every period, (N, periods, width)."""
    return np.stack([_targets(worlds, seed) for seed in range(periods)], axis=1)


@needs_task
def test_rollout_is_the_steps_in_one_call() -> None:
    """``rollout`` returns the states and poses of one ``step`` per target."""
    for options in ({}, {"idle_hand": False}):
        worlds = h2r.Worlds(TASK, 4, num_threads=2, **options)
        targets = _sequence(worlds)
        _start(worlds)
        states, poses = [], []
        for k in range(targets.shape[1]):
            worlds.step(targets[:, k], nstep=5)
            states.append(worlds.get_state())
            poses.append(worlds.body_poses())
        _start(worlds)
        qpos, qvel, failed = worlds.rollout(targets, nstep=5)
        assert not failed.any()
        for k, (step_qpos, step_qvel) in enumerate(states):
            assert np.array_equal(qpos[:, k], step_qpos)
            assert np.array_equal(qvel[:, k], step_qvel)
        assert np.array_equal(worlds.get_state()[0], qpos[:, -1])
        _start(worlds)
        again = worlds.rollout(targets, nstep=5, poses=True)
        assert np.array_equal(again[0], qpos) and np.array_equal(again[1], qvel)
        for k, (step_xpos, step_xquat) in enumerate(poses):
            assert np.array_equal(again[3][:, k], step_xpos)
            assert np.array_equal(again[4][:, k], step_xquat)
        worlds.close()


@needs_task
def test_idle_hand_left_out_changes_nothing_else() -> None:
    """Without the hand that takes no part: the same motion, that hand held."""
    import h2r_io

    task = h2r_io.load_task(TASK)
    whole = h2r.Worlds(TASK, 3, num_threads=3)
    reduced = h2r.Worlds(TASK, 3, num_threads=3, idle_hand=False)
    targets = _targets(whole)
    start = whole.initial_state(_lifted(whole))
    states = []
    for worlds in (whole, reduced):
        worlds.set_state(*start)
        for _ in range(3):
            worlds.step(targets, nstep=10)
        states.append((worlds.get_state(), worlds.body_poses()))
    (qpos, qvel), poses = states[0]
    (reduced_qpos, reduced_qvel), reduced_poses = states[1]
    assert reduced_qpos.shape == qpos.shape and reduced_qvel.shape == qvel.shape
    assert reduced_poses[0].shape == poses[0].shape
    if len(task.hand_sides) == 2:  # nothing to leave out: the same worlds
        assert np.array_equal(reduced_qpos, qpos)
    else:
        roles = h2r_io.joint_roles(task.robot.semantics)
        used = np.zeros(whole.model.nq, dtype=bool)
        for j in range(whole.model.njnt):
            name = whole.model.joint(j).name
            side = roles.get(name, {}).get("side")
            if side is None or side in task.hand_sides:
                address = whole.model.jnt_qposadr[j]
                used[address : address + (7 if whole.model.jnt_type[j] == 0 else 1)] = (
                    True
                )
        assert used.sum() < whole.model.nq
        assert np.allclose(reduced_qpos[:, used], qpos[:, used], atol=1e-6)
        assert np.array_equal(reduced_qpos[:, ~used], np.tile(start[0][~used], (3, 1)))
    for worlds in (whole, reduced):
        worlds.close()


STIFF = {"kp_translation": 8.0, "kd_translation": 2.0, "kp_rotation": 8.0}
STIFF |= {"kd_rotation": 2.0, "kp_finger": 4.0, "kd_finger": 2.0}


@needs_task
def test_gain_scale_one_is_the_server() -> None:
    """No scale, a scale of ones, a scale taken back: the same worlds, bit for bit."""
    for options in ({}, {"idle_hand": False}):
        plain = h2r.Worlds(TASK, 4, num_threads=2, **options)
        targets = _sequence(plain)
        _start(plain)
        expected = plain.rollout(targets, nstep=5)
        plain.close()
        ones = h2r.Worlds(TASK, 4, num_threads=2, gain_scale=np.ones(6), **options)
        back = h2r.Worlds(TASK, 4, num_threads=2, **options)
        _start(back)
        back.set_gain_scale(STIFF)
        assert np.array_equal(back.gain_scale, np.tile([8, 2, 8, 2, 4, 2], (4, 1)))
        stiff = back.rollout(targets, nstep=5)
        assert not stiff[2].any()
        assert np.abs(stiff[0] - expected[0]).max() > 1e-3  # the gains act
        back.set_gain_scale(None)
        for worlds in (ones, back):
            _start(worlds)
            qpos, qvel, _ = worlds.rollout(targets, nstep=5)
            assert np.array_equal(qpos, expected[0])
            assert np.array_equal(qvel, expected[1])
            worlds.close()


@needs_task
def test_gain_scale_per_world_and_between_steps() -> None:
    """Each world takes its own multipliers, from the next step on."""
    scales = np.ones((4, 6))
    scales[1, :4] = scales[3, :4] = [8, 2, 8, 2]  # wrists
    scales[2, 4:] = scales[3, 4:] = [4, 2]  # fingers
    mixed = h2r.Worlds(TASK, 4, num_threads=2, gain_scale=scales)
    targets = np.tile(_sequence(mixed)[:1], (4, 1, 1))  # the same in every world
    _start(mixed)
    qpos = mixed.rollout(targets, nstep=5)[0]
    assert len({row.tobytes() for row in qpos}) == 4
    alike = h2r.Worlds(TASK, 2, num_threads=2)
    for k, scale in enumerate(scales):
        alike.set_gain_scale(scale)
        _start(alike)
        assert np.array_equal(alike.rollout(targets[:2], nstep=5)[0][0], qpos[k])
    # Stiff for the first periods, the server's gains for the rest.
    alike.set_gain_scale(STIFF)
    _start(alike)
    first = alike.rollout(targets[:2, :3], nstep=5)[0]
    alike.set_gain_scale(None)
    rest = alike.rollout(targets[:2, 3:], nstep=5)[0]
    mixed.set_gain_scale(STIFF)
    _start(mixed)
    for k in range(targets.shape[1]):
        if k == 3:
            mixed.set_gain_scale(None)
        mixed.step(targets[:, k], nstep=5)
        both = np.concatenate([first, rest], axis=1)[0, k]
        assert np.array_equal(mixed.get_state()[0][0], both)
    for worlds in (mixed, alike):
        worlds.close()


@needs_task
def test_gain_scale_is_the_force_of_a_scaled_offset() -> None:
    """From rest, S times the stiffness acts as S times the target's offset."""
    factor = 4.0
    worlds = h2r.Worlds(TASK, 3, num_threads=2)
    scales = np.ones((3, 6))
    scales[0, [0, 2, 4]] = factor  # stiffness only: damping acts within the step
    worlds.set_gain_scale(scales)
    lifted = _lifted(worlds)
    rows = np.tile(lifted, (3, 1))
    poses = _pose_starts(worlds)
    fingers = np.setdiff1d(
        np.arange(worlds.width), np.add.outer(poses, np.arange(7)).ravel()
    )
    for world, offset in enumerate((1.0, factor, 1.0)):
        rows[world, fingers] += 0.02 * offset
        for column in poses:
            rows[world, column] += 0.01 * offset
            half = 0.5 * 0.02 * offset  # a turn about z
            rows[world, column + 3 : column + 7] = [
                np.cos(half),
                0.0,
                0.0,
                np.sin(half),
            ]
    _start(worlds)
    worlds.step(rows, nstep=1)
    stiff, scaled_offset, soft = worlds.get_state()[1]
    assert np.abs(stiff).max() > 1e-3
    assert np.allclose(stiff, scaled_offset, rtol=1e-3, atol=1e-6)
    assert not np.allclose(stiff, soft, rtol=0.5, atol=1e-6)
    worlds.close()


@needs_task
def test_servo_gains_are_the_servers() -> None:
    """The gains per column of a target row, and what a scale may be."""
    import h2r_io

    worlds = h2r.Worlds(TASK, 2, num_threads=1)
    stiffness, damping = worlds.servo_gains()
    assert stiffness.shape == damping.shape == (worlds.width,)
    assert (stiffness > 0.0).all() and (damping > 0.0).all()
    servos = h2r_io.load_task(TASK).robot.semantics["pose_servos"]
    poses = [n for n in worlds.joint_names if n in servos]
    for name, column in zip(poses, _pose_starts(worlds), strict=True):
        for k, key in enumerate(h2r.SERVO_GAINS):
            columns = slice(column + 3 * (k // 2), column + 3 + 4 * (k // 2))
            values = (stiffness, damping)[k % 2][columns]
            assert (values == np.float32(servos[name][key])).all()
    model = worlds.model
    for actuator in range(model.nu):  # one position actuator per finger joint
        name = model.joint(model.actuator_trnid[actuator, 0]).name
        before = worlds.joint_names[: worlds.joint_names.index(name)]
        column = sum(7 if n in servos else 1 for n in before)
        bias = model.actuator_biasprm[actuator]
        assert (stiffness[column], damping[column]) == (-bias[1], -bias[2])
        assert model.actuator_gainprm[actuator, 0] == -bias[1]
    with pytest.raises(ValueError):
        worlds.set_gain_scale({"kp_wrist": 2.0})
    with pytest.raises(ValueError):
        worlds.set_gain_scale(np.ones(4))
    with pytest.raises(ValueError):
        worlds.set_gain_scale(-np.ones(6))
    worlds.close()


@needs_task
def test_gain_scale_multiplies_the_gains_of_a_loop() -> None:
    """Under a loop: ones change nothing; a scale is of the loop's gains."""
    loop = {"period_s": 1 / 300, "wrist_gain_scale": 4.0, "wrist_damping_scale": 2.0}
    plain = h2r.Worlds(TASK, 4, num_threads=2, loop=loop)
    rows = np.tile(_lifted(plain), (4, 1))
    rows[:, [c + 1 for c in _pose_starts(plain)]] += 0.05  # a step of the set-points

    def follow(worlds: h2r.Worlds) -> np.ndarray:
        _start(worlds)
        for _ in range(12):
            worlds.step(rows, nstep=10)
        return worlds.get_state()[0]

    expected = follow(plain)
    plain.set_gain_scale(STIFF)
    assert np.abs(follow(plain) - expected).max() > 1e-4  # the scale acts under a loop
    plain.set_gain_scale(None)
    assert np.array_equal(follow(plain), expected)
    # Twice the loop's stiffness with the damping of that stiffness is a loop of
    # twice the stiffness: the loop's law adds its damping less the server's per
    # unit of stiffness, which the scale of the worlds' own damping takes back.
    root = 2.0**0.5
    damping = root * 2.0 - 2.0 * (2.0 - 1.0)
    plain.set_gain_scale([2.0, damping, 2.0, damping, 1.0, 1.0])
    scaled = follow(plain)
    plain.close()
    twice = {**loop, "wrist_gain_scale": 8.0, "wrist_damping_scale": 2.0 * root}
    direct = h2r.Worlds(TASK, 4, num_threads=2, loop=twice)
    moved = np.abs(expected - plain.initial_state(_lifted(direct))[0]).max()
    assert moved > 0.01
    assert np.abs(follow(direct) - scaled).max() < 1e-3 * moved
    direct.close()
