# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the kinematic reference for DexRetargetBench tasks.

The helpers are tested on their own. The tests of the reference itself need a
bench task (``h2r_io`` and a task directory): they run on the task named by
``H2R_TASK`` (the bench's Quickstart task) and are skipped without one. With
``H2R_BENCH``, the bench's checkout, its own correspondence file is compared
with the copy used here::

    H2R_TASK=<task> H2R_BENCH=<bench> pytest spider/preprocess/h2r_reference_test.py
"""

import inspect
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("h2r_io")
import h2r_io  # noqa: E402
import mujoco  # noqa: E402

from spider.preprocess import h2r_reference as hr  # noqa: E402

TASK = Path(os.environ.get("H2R_TASK", "/nonexistent"))
BENCH = Path(os.environ.get("H2R_BENCH", "/nonexistent"))
needs_task = pytest.mark.skipif(
    not (TASK / "task.json").is_file(), reason="H2R_TASK is not a task"
)


@pytest.fixture(scope="module")
def scene():
    """The task, loaded once."""
    return hr.Scene(TASK)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The reference of the task and its report."""
    output = tmp_path_factory.mktemp("reference")
    reference = hr.build_reference(TASK, output, hr.ReferenceConfig())
    report = reference.pop("report")
    written = dict(np.load(output / "reference.npz"))
    assert written.keys() == reference.keys()
    for name, value in reference.items():
        np.testing.assert_array_equal(written[name], value)
    return written, report


def test_box_solve_matches_the_constrained_minimum():
    """The box solver finds the minimum that projected gradient descent finds."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        factor = rng.normal(size=(12, 6))
        hessian = factor.T @ factor + 0.1 * np.eye(6)
        gradient = rng.normal(size=6)
        lower, upper = np.full(6, -0.05), np.full(6, 0.05)
        step = hr._box_solve(hessian, gradient, lower, upper)
        assert ((step >= lower) & (step <= upper)).all()
        reference = np.zeros(6)
        rate = 1.0 / np.linalg.eigvalsh(hessian).max()
        for _ in range(5000):
            slope = hessian @ reference + gradient
            reference = np.clip(reference - rate * slope, lower, upper)
        np.testing.assert_allclose(step, reference, atol=1e-6)
    # Without active bounds it is the plain solution.
    free = hr._box_solve(hessian, gradient, np.full(6, -1e3), np.full(6, 1e3))
    np.testing.assert_allclose(free, np.linalg.solve(hessian, -gradient), atol=1e-10)


def test_rotvec_is_the_body_frame_difference():
    """``_rotvec`` inverts a rotation applied in the body frame."""
    rng = np.random.default_rng(1)
    reference = Rotation.random(random_state=2)
    delta = 0.3 * rng.normal(size=3)
    quat = hr._quat(reference * Rotation.from_rotvec(delta))
    np.testing.assert_allclose(hr._rotvec(quat, hr._quat(reference)), delta, atol=1e-9)


def test_offset_rows_shifts_turns_and_stays_in_range():
    """A change of a hand's targets: wrist shift and turn, finger targets."""
    from types import SimpleNamespace

    hand = SimpleNamespace(
        columns=np.arange(9), lower=np.full(2, -0.1), upper=np.full(2, 0.1)
    )
    rows = np.zeros((3, 9))
    rows[:, 3] = 1.0
    offsets = [(np.array([0.01, 0, 0]), np.array([0, 0, 0.2]), np.array([0.05, 0.5]))]
    out = hr._offset_rows(rows, [hand], offsets, np.array([1.0, 0.5, 0.0]))
    np.testing.assert_allclose(out[:, 0], [0.01, 0.005, 0.0])
    np.testing.assert_allclose(out[:, 7], [0.05, 0.025, 0.0])
    np.testing.assert_allclose(out[:, 8], [0.1, 0.1, 0.0])
    turned = hr._rotation(out[:, 3:7]).as_rotvec()
    np.testing.assert_allclose(turned[:, 2], [0.2, 0.1, 0.0], atol=1e-12)
    np.testing.assert_allclose(hr._offset_rows(rows, [hand], offsets)[0], out[0])


def test_lowpass_keeps_slow_motion_and_removes_fast_motion():
    """The low-pass keeps 0.5 Hz, removes 12 Hz and ignores quaternion signs."""
    time = np.arange(300) / 30.0
    slow, fast = np.sin(2 * np.pi * 0.5 * time), 0.1 * np.sin(2 * np.pi * 12 * time)
    filtered = hr._lowpass((slow + fast)[:, None], 30.0, 6.0)[:, 0]
    assert np.abs(filtered - slow)[30:-30].max() < 0.02
    quat = hr._quat(Rotation.from_rotvec(np.outer(slow, [0.0, 0.0, 1.0])))
    quat[100:] *= -1  # the same rotations, other sign
    smooth = hr._lowpass_quat(quat, 30.0, 6.0)
    np.testing.assert_allclose(np.linalg.norm(smooth, axis=1), 1.0, atol=1e-12)
    angle = (Rotation.from_quat(smooth, scalar_first=True).as_rotvec())[:, 2]
    assert np.abs(angle - slow)[30:-30].max() < 0.02


def test_sample_targets_interpolates_rows_and_wrist_rotations():
    """Rows are interpolated linearly, wrist quaternions on the sphere."""
    layout = {"wrist": (slice(0, 7), slice(0, 6)), "finger": (slice(7, 8), slice(6, 7))}
    clock = np.array([0.0, 0.4, 1.0])
    rows = np.zeros((3, 8))
    rows[:, 1] = [0.2, 0.6, -0.4]  # the wrist's y
    turns = np.array([[0.3], [-0.5], [0.9]])  # one angle about x per row
    rows[:, 3:7] = hr._quat(Rotation.from_euler("x", turns))
    rows[:, 7] = [1.0, 0.0, 0.5]  # the finger joint
    # Halfway through the second interval.
    row = hr.sample_targets(clock, rows, 0.7, layout)
    np.testing.assert_allclose(row[:3], [0.0, 0.1, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        Rotation.from_quat(row[3:7], scalar_first=True).as_rotvec(),
        [0.2, 0.0, 0.0],
        atol=1e-12,
    )
    assert row[7] == pytest.approx(0.25)
    # At the knots, and held at the ends outside the clock.
    ends = hr.sample_targets(clock, rows, [-2.0, 0.4, 3.0], layout)
    np.testing.assert_allclose(ends, rows, atol=1e-12)


def test_correspondence_is_the_bench_file():
    """The correspondence used here is the bench's."""
    path = BENCH / "conf/evaluation/hands/sharpa_wave/correspondence.yaml"
    if not path.is_file():
        pytest.skip("H2R_BENCH is not the bench's checkout")
    yaml = pytest.importorskip("yaml")
    bench = yaml.safe_load(path.read_text())
    ours = hr.HAND_MODELS["sharpa_wave"]
    assert (
        bench["wrist"]["mano_axes_in_wrist_frame"] == ours["mano_axes_in_wrist_frame"]
    )
    vertices = bench["fingertips"]["mano_vertices"]
    assert tuple(vertices[f] for f in hr.FINGERS) == ours["mano_vertices"]
    for finger in hr.FINGERS:
        body, point = ours["fingertips"][finger]
        assert bench["fingertips"]["robot"][finger]["body"] == body
        np.testing.assert_allclose(bench["fingertips"]["robot"][finger]["xyz"], point)


@needs_task
def test_scene_layout_is_the_bench_layout(scene):
    """Rows use the bench's target layout and joint addresses."""
    task = h2r_io.load_task(TASK)
    layout = h2r_io.joint_layout(task.robot.semantics)
    assert scene.width == max(columns.stop for columns, _ in layout.values())
    for hand in scene.hands.values():
        assert len(hand.columns) == len(hand.qpos) == 7 + len(hand.lower)
        assert len(hand.dofs) == 6 + len(hand.lower)
    # A row written into qpos is read back through the bench's addresses.
    data = mujoco.MjData(scene.model)
    row = np.arange(scene.width, dtype=float)
    scene.set_robot(data, row)
    for name, (columns, _) in layout.items():
        address = scene.model.joint(name).qposadr[0]
        width = columns.stop - columns.start
        np.testing.assert_array_equal(
            data.qpos[address : address + width], row[columns]
        )


@needs_task
def test_wrist_on_the_human_wrist_scores_zero(scene):
    """A robot wrist frame on ``wrist_ref`` has no wrist error by the bench's measure."""
    rows = np.zeros((len(scene.time_s), scene.width))
    for hand in scene.hands.values():
        rows[:, hand.columns[3]] = 1.0
    for hand in scene.active:
        human = scene.human[hand.side]
        rows[:, hand.columns[:3]] = human["wrist_pos"]
        rows[:, hand.columns[3:7]] = hr._quat(Rotation.from_matrix(human["wrist_mat"]))
    errors = scene.hand_errors(rows[::20], np.arange(len(rows))[::20])
    for hand in scene.active:
        assert errors[hand.side][1].max() < 1e-9
        assert errors[hand.side][2].max() < 1e-5
        # The MANO axes of that frame are the human's: the bench's formula.
        mano = Rotation.from_quat(
            scene.task.demo.hands[hand.side].mano_quat[:, 0], scalar_first=True
        ).as_matrix()
        np.testing.assert_allclose(
            scene.human[hand.side]["wrist_mat"] @ hand.mano_axes, mano, atol=1e-9
        )


@needs_task
def test_initial_check_follows_the_bench_rule(scene, built):
    """Deep contacts and out-of-range joints are found as the bench finds them."""
    reference, _ = built
    good = scene.initial_check(reference["initial_robot"])
    assert good["joints_in_range"] and good["penetration_m"] < 0.02
    # Three centimetres into the table is rejected; a joint past its range too.
    table = scene.task.demo.environment["table"]
    sunk = reference["initial_robot"].copy()
    hand = scene.active[0]
    top = table["pos_m"][2] + 0.5 * table["size_m"][2]
    sunk[hand.columns[:2]] = table["pos_m"][:2]
    sunk[hand.columns[2]] = top - 0.005
    assert scene.initial_check(sunk)["robot_penetration_m"] > 0.02
    bent = reference["initial_robot"].copy()
    bent[hand.columns[7]] = hand.upper[0] + 0.01
    assert not scene.initial_check(bent)["joints_in_range"]


@needs_task
def test_servo_targets_make_the_robot_follow_a_motion(scene, built):
    """The robot alone follows a smooth motion far better with the compensated targets."""
    reference, _ = built
    time = scene.time_s
    rows = np.tile(reference["robot_ref"][0], (len(time), 1))
    wave = np.sin(2 * np.pi * 1.0 * time)
    for hand in scene.hands.values():
        wrist, fingers = hand.columns[:7], hand.columns[7:]
        rows[:, wrist[:3]] += 0.05 * np.outer(wave, [1.0, 0.5, 0.3])
        turn = Rotation.from_rotvec(0.5 * np.outer(wave, [0.3, 1.0, 0.5]))
        rows[:, wrist[3:]] = hr._quat(hr._rotation(rows[:, wrist[3:]]) * turn)
        middle = 0.5 * (hand.lower + hand.upper)
        rows[:, fingers] = middle + 0.3 * np.outer(wave, hand.upper - middle)
    rows = hr.start_at_rest(scene, rows, 0.3)
    targets, actual = hr.servo_targets(scene, rows, hr.ReferenceConfig())
    np.testing.assert_array_equal(targets[0], rows[0])
    lagging = hr.ServoRobot(scene).rollout(time, rows, rows[0])
    error = {
        "reference_as_targets": hr.tracking_error(scene, lagging, rows),
        "compensated_targets": hr.tracking_error(scene, actual, rows),
    }
    for side in scene.hands:
        plain, good = (
            error["reference_as_targets"][side],
            error["compensated_targets"][side],
        )
        assert plain["fingertip_mm"][0] > 20.0
        assert good["fingertip_mm"][1] < 1.0
        assert good["wrist_position_mm"][1] < 0.5
        assert good["wrist_rotation_deg"][1] < 0.2
    # At rest the robot stays where it is (every body is gravity compensated).
    robot = hr.ServoRobot(scene)
    still = np.tile(rows[0], (10, 1))
    actual = robot.rollout(time[:10], still, rows[0])
    np.testing.assert_allclose(actual, still, atol=1e-6)


@needs_task
def test_reference_file(scene, built):
    """The file has the agreed arrays, and the reference its properties."""
    reference, report = built
    count, hands = len(scene.time_s), len(scene.hand_sides)
    shapes = {
        "time_s": (count,),
        "joint_names": (len(scene.joint_names),),
        "robot_ref": (count, scene.width),
        "robot_targets": (count, scene.width),
        "robot_grip": (count, scene.width),
        "qpos_ref": (count, scene.model.nq),
        "initial_robot": (scene.width,),
        "fingertip_ref": (count, hands, 5, 3),
        "wrist_ref": (count, hands, 7),
        "hand_sides": (hands,),
        "contact_ref": (count, hands, 5),
        "contact_distance_m": (count, hands, 5),
        "object_names": (len(scene.objects),),
        "fingertip_bodies": (hands, 5),
        "fingertip_points": (hands, 5, 3),
    }
    assert {name: reference[name].shape for name in shapes} == shapes
    assert list(reference["joint_names"]) == scene.joint_names
    np.testing.assert_array_equal(reference["time_s"], scene.time_s)
    np.testing.assert_array_equal(
        reference["qpos_ref"][:, scene.q_indices], reference["robot_ref"]
    )
    np.testing.assert_array_equal(
        reference["robot_grip"][0], reference["initial_robot"]
    )
    # The human side is the demo's, as the bench scores it.
    for index, side in enumerate(scene.hand_sides):
        demo = scene.task.demo.hands[side]
        np.testing.assert_array_equal(
            reference["fingertip_ref"][:, index],
            demo.vertices_m[:, [766, 327, 442, 578, 694]],
        )
        np.testing.assert_array_equal(
            reference["wrist_ref"][:, index, :3], demo.mano_trans
        )
    for hand in scene.hands.values():
        for name in ("robot_ref", "robot_targets", "robot_grip"):
            quat = reference[name][:, hand.columns[3:7]]
            np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-9)
            fingers = reference[name][:, hand.columns[7:]]
            assert (fingers >= hand.lower - 1e-9).all()
            assert (fingers <= hand.upper + 1e-9).all()
    # Near the human hand by the bench's measure, far inside its success limits
    # (5 cm / 10 cm / 45 deg on task means, 10 cm / 20 cm / 90 deg at every frame).
    errors = scene.hand_errors(reference["robot_ref"])
    for side in scene.hand_sides:
        tips, wrist, turn = errors[side]
        assert tips.mean() < 0.02 and tips.max() < 0.05
        assert wrist.mean() < 0.05 and wrist.max() < 0.10
        assert turn.mean() < 15.0 and turn.max() < 45.0
        assert report["fidelity"][side]["fingertip_cm"][0] == pytest.approx(
            100 * tips.mean()
        )
    # The reference penetrates nothing; the pressed motion only the objects.
    depth = scene.penetration(reference["robot_ref"])
    assert max(value.max() for value in depth.values()) < 1e-3
    pressed = scene.penetration(reference["robot_grip"])
    assert pressed["environment"].max() < 1e-3
    assert pressed["object"].max() < hr.ReferenceConfig().grip_depth + 1e-3
    assert report["initial"]["admissible"]
    # The targets make the robot alone follow the pressed motion.
    for side in scene.hand_sides:
        assert report["servo"]["compensated_targets"][side]["fingertip_mm"][0] < 2.0


def test_supports_are_boxes_and_cylinders():
    """The table comes first; a cylinder gives its radius twice and half its length."""
    from types import SimpleNamespace

    environment = {
        "floor": {"shape": "plane", "contact_role": "environment"},
        "support_a": {
            "shape": "box",
            "contact_role": "table",
            "pos_m": [1, 0, 0.5],
            "quat_wxyz": [1, 0, 0, 0],
            "size_m": [0.2, 0.4, 0.1],
        },
        "table": {
            "shape": "cylinder",
            "contact_role": "table",
            "pos_m": [0, 0, 0.7],
            "quat_wxyz": [1, 0, 0, 0],
            "radius_m": 0.6,
            "length_m": 0.04,
        },
    }
    scene = SimpleNamespace(
        task=SimpleNamespace(demo=SimpleNamespace(environment=environment))
    )
    table, support = hr.supports(scene)
    np.testing.assert_allclose(table[2], [0.6, 0.6, 0.02])
    assert table[3] and not support[3]
    np.testing.assert_allclose(support[2], [0.1, 0.2, 0.05])
    np.testing.assert_allclose(support[0], [1, 0, 0.5])


@needs_task
def test_workers_do_not_change_the_reference(built):
    """A build with worker processes gives the same arrays as one without."""
    reference, _ = built
    parallel = hr.build_reference(TASK, workers=4, details=False)
    assert "fidelity" not in parallel.pop("report")
    for name, value in reference.items():
        np.testing.assert_array_equal(parallel[name], value)


def test_built_with_tells_builds_apart(tmp_path):
    """The record of a build is equal for equal builds only, as JSON reads it."""
    (tmp_path / "task.json").write_text(json.dumps({"task_id": "a"}))
    config = hr.ReferenceConfig()
    record = hr.built_with(tmp_path, config)
    assert record == json.loads(json.dumps(record))
    assert (record["revision"], record["task"]) == (hr.REVISION, "a")
    assert record["mujoco"] == mujoco.__version__
    assert record["config"] == json.loads(json.dumps(asdict(config)))
    assert record["hold"] is False
    held = hr.built_with(tmp_path, config, True)
    others = (hr.built_with(tmp_path, replace(config, pinch_thickness=0.03)), held)
    assert all(other != record for other in others)
    assert "hold_revision" in held
    assert "hold_revision" not in record
    (tmp_path / "task.json").write_text(json.dumps({"task_id": "b"}))
    assert hr.built_with(tmp_path, config) != record


@needs_task
def test_build_is_the_reference_with_its_record(built, tmp_path):
    """``build`` writes what ``build_reference`` makes, and what it was built with."""
    config = hr.ReferenceConfig()
    reference = hr.build(TASK, tmp_path, config, details=False)
    written = dict(np.load(tmp_path / "reference.npz"))
    assert written.keys() == built[0].keys() | {"built_with"}
    for name, value in built[0].items():
        np.testing.assert_array_equal(written[name], value)
    record = json.loads(str(written["built_with"]))
    assert (
        record
        == hr.built_with(TASK, config)
        == json.loads(str(reference["built_with"]))
    )
    assert (tmp_path / "reference_report.json").is_file()


def _nap(scene, config, seconds: float) -> int:
    """A job that takes ``seconds``; the process that did it."""
    time.sleep(seconds)
    return os.getpid()


def test_a_slow_job_is_not_a_dead_pool(monkeypatch):
    """A job is waited for; only past the wait is it done in this process."""
    if "fork" not in hr.multiprocessing.get_all_start_methods():
        pytest.skip("the job is given to the workers by forking")
    # The wait covers a search's job on a loaded machine (seconds to a minute).
    wait = inspect.signature(hr.Workers.__init__).parameters["timeout"].default
    assert wait >= 600.0
    monkeypatch.setitem(hr._JOBS, "nap", _nap)
    workers = hr.Workers(None, hr.ReferenceConfig(), 1)
    try:
        assert workers.timeout == wait and workers.pool is not None
        workers.timeout = 20.0
        assert workers.submit("nap", 0.5).result() != os.getpid()
        assert workers.pool is not None and workers.count == 1
        # A wait shorter than the job drops the workers: the job is done here.
        workers.timeout = 0.1
        assert workers.submit("nap", 0.5).result() == os.getpid()
        assert workers.pool is None and workers.count == 0
    finally:
        workers.close()
