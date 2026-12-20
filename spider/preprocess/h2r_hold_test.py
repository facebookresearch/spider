# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the hold on objects that cannot stand (:mod:`spider.preprocess.h2r_hold`).

The helpers are tested on their own. The tests of the edit need bench tasks
(``h2r_io`` and task directories) and are skipped without them: ``H2R_TASK``,
a task whose objects stand (the bench's Quickstart task), and
``H2R_HOLD_TASK``, a task with an object that falls over when no hand is on
it (a DexCanvas cylinder on end)::

    H2R_TASK=<task> H2R_HOLD_TASK=<suite>/tasks/<case> \
        pytest spider/preprocess/h2r_hold_test.py

The two tests of a hand that stays as it is say something only on a task whose
hand reaches the bench's limits while it holds (Set 3's
``dexcanvas/dc_dc_cylinder7_traj_00003812`` does, ``dc_dc_cylinder3_traj_00003109``
does not): run them on one that does.
"""

import copy
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("h2r_io")

from spider.preprocess import h2r_hold as hh  # noqa: E402
from spider.preprocess import h2r_reference as hr  # noqa: E402

TASK = Path(os.environ.get("H2R_TASK", "/nonexistent"))
HOLD_TASK = Path(os.environ.get("H2R_HOLD_TASK", "/nonexistent"))
needs_task = pytest.mark.skipif(
    not (TASK / "task.json").is_file(), reason="H2R_TASK is not a task"
)
needs_hold_task = pytest.mark.skipif(
    not (HOLD_TASK / "task.json").is_file(), reason="H2R_HOLD_TASK is not a task"
)


def _edit(task: Path, **settings):
    """The targets of a task before and after the edit, and the edit's report."""
    scene, config = hr.Scene(task), hr.ReferenceConfig()
    targets, contact = hr.human_targets(scene, config)
    before = (list(targets), copy.deepcopy(contact), scene.qpos.copy())
    report = hh.hold_targets(
        task, scene, config, targets, contact, hh.HoldConfig(**settings), 2
    )
    return scene, before, (targets, contact), report


def test_runs_keep_the_long_contacts():
    """Contact runs, with and without the brushes."""
    on = np.array([0, 1, 0, 0, 1, 1, 1, 0, 1, 1], dtype=bool)
    assert hh._runs(on, 3) == [(4, 7)]
    assert hh._runs(on, 2) == [(4, 7), (8, 10)]
    # Brushes are all there is: they count.
    assert hh._runs(on, 5) == [(1, 2), (4, 7), (8, 10)]
    assert hh._runs(np.zeros(4, dtype=bool), 3) == []


def test_rest_is_where_the_reference_stays():
    """The first frame from which a pose series stays at its last pose."""
    pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (10, 1))
    pose[:4, 0] = [0.3, 0.2, 0.1, 0.05]
    assert hh._rest(pose, 0, 0.02, 10.0) == 4
    assert hh._rest(pose, 6, 0.02, 10.0) == 6
    # Still turning at the end: no rest.
    turning = pose.copy()
    turning[:9, 3:] = Rotation.from_euler("z", 30, degrees=True).as_quat(
        scalar_first=True
    )
    assert hh._rest(turning, 0, 0.02, 10.0) is None


def test_pinch_is_the_most_opposed_pair():
    """Two fingertips pinch when the surface normals at them are opposed."""
    angles = np.array([[180.0], [0.0], [40.0], [80.0], [0.0]])
    turn = Rotation.from_euler("z", angles, degrees=True)
    normals = turn.apply([1.0, 0.0, 0.0])
    touching = np.array([True, True, True, True, False])
    assert hh._pinch(normals, touching, 0.5).tolist() == [1, 1, 0, 0, 0]
    # Fingers on one side do not pinch; neither do two alone.
    assert hh._pinch(normals, np.array([0, 1, 1, 1, 0], dtype=bool), 0.5) is None
    assert hh._pinch(normals, np.array([1, 1, 0, 0, 0], dtype=bool), 0.5) is None


def test_prop_is_the_fingertip_the_object_falls_against():
    """The prop is on the side the object tips over to."""
    # An object standing at the origin, fingertips on its +x and -x sides; in
    # every draw it tips over towards +x about its foot.
    pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (5, 1))
    points = np.array(
        [[-0.02, 0, 0.1], [0.02, 0, 0.1], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    )
    normals = np.array([[-1.0, 0, 0], [1.0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]])
    touching = np.array([True, True, False, False, False])
    fallen = np.r_[
        0.0,
        0.0,
        0.0,
        Rotation.from_euler("y", 25, degrees=True).as_quat(scalar_first=True),
    ]
    test = (np.full(4, 0.3), np.tile(fallen, (4, 1)), np.full(4, 3))
    prop, straight = hh._prop(pose, 0, points, normals, touching, test)
    assert prop.tolist() == [0, 1, 0, 0, 0]
    assert straight > 0.9
    # It stands in most draws: nothing to tell.
    stands = (np.r_[0.3, np.full(3, np.inf)], test[1], test[2])
    assert hh._prop(pose, 0, points, normals, touching, stands)[1] == 0.0


@needs_task
def test_a_task_whose_objects_stand_is_not_touched():
    """No target, contact or object pose changes when nothing falls."""
    scene, before, after, report = _edit(TASK)
    assert not report["changed"]
    assert all(a is b for a, b in zip(before[0], after[0], strict=True))
    for name, values in before[1].items():
        assert np.array_equal(values, after[1][name])
    assert np.array_equal(before[2], scene.qpos)


@needs_task
def test_a_reference_that_leaves_a_standing_object_is_no_fall():
    """Before the first grip an object is lost when it leaves where it stood.

    A reference turned away before the human hand is found on the object (a
    round bowl turned by its tracker, a hand the data sees late) leaves an
    object that stands: nothing to hold.
    """
    scene, config = hr.Scene(TASK), hr.ReferenceConfig()
    targets, contact = hr.human_targets(scene, config)
    starts = []
    for number, obj in enumerate(scene.objects):
        if obj["joint"] is None:
            continue
        on = contact["reach"][:, :, number] < hh.TOUCH_M
        runs = [r for h in range(on.shape[1]) for r in hh._runs(on[:, h], hh.BRUSH)]
        if runs and min(runs)[0] > 10:
            starts.append((obj, min(runs)[0]))
    assert starts, "no object of the task is first touched after frame 10"
    for obj, first in starts:
        # Turned by up to 40 degrees about the vertical before the first touch.
        address = int(scene.model.jnt_qposadr[obj["joint"]])
        turn = Rotation.from_euler(
            "z", np.linspace(0.0, 40.0, first)[:, None], degrees=True
        )
        quat = scene.qpos[:first, address + 3 : address + 7]
        scene.qpos[:first, address + 3 : address + 7] = (
            turn * Rotation.from_quat(quat, scalar_first=True)
        ).as_quat(scalar_first=True)
    before = list(targets)
    report = hh.hold_targets(TASK, scene, config, targets, contact, None, 2)
    for obj, _ in starts:
        assert report["objects"][obj["name"]]["start"]["falls"] == 0.0
    assert not report["changed"]
    assert all(a is b for a, b in zip(before, targets, strict=True))


@needs_task
def test_what_stands_is_not_lost_alone():
    """An object that rests at its reference stays there with no hand near."""
    scene = hr.Scene(TASK)
    lost, pose, then = hh.alone_test(TASK, scene, 0, 0.5, draws=3)
    free = sum(obj["joint"] is not None for obj in scene.objects)
    assert lost.shape == (free, 4) and pose.shape == (free, 4, 7)
    assert np.isinf(lost).all()


@needs_hold_task
def test_what_cannot_stand_is_lost_alone_the_same_way():
    """A falling object is lost in every draw, and the test repeats itself."""
    scene = hr.Scene(HOLD_TASK)
    last = len(scene.time_s) - 1
    lost, pose, _ = hh.alone_test(HOLD_TASK, scene, last, 1.0, draws=4)
    assert np.isfinite(lost[0, 1:]).all()
    # The same draws again: the same answer.
    again = hh.alone_test(HOLD_TASK, scene, last, 1.0, draws=4)
    assert np.array_equal(lost, again[0]) and np.array_equal(
        pose, again[1], equal_nan=True
    )


@needs_hold_task
def test_fingertips_stay_on_what_cannot_stand():
    """Staying fingertips are on the object and count as touching."""
    scene, before, (targets, contact), report = _edit(HOLD_TASK)
    assert report["changed"]
    side = scene.active[0].side
    entry = next(iter(report["objects"].values()))
    probe = hr.Probe(scene, reach=0.05)
    held = 0
    for frame, (old, new) in enumerate(zip(before[0], targets, strict=True)):
        if new is old:
            continue
        target = new[side]
        staying = target.get("keep", np.ones(5)) > 0.9 * hh.KEEP_WEIGHT
        if not staying.any():
            continue
        held += 1
        # A staying fingertip's target is on the object's surface and counts
        # as touching; the human wrist is still the wrist's target unless the
        # whole hand stays.
        distance = probe.distances(frame, target["tips"][staying])[0].min(axis=1)
        assert np.abs(distance).max() < 2e-3
        assert (contact["distance"][frame, 0][staying] <= 0).all()
    assert held > 0
    assert any(phase.get("action") for phase in entry.values())
    # The human hand the bench scores is not edited.
    assert np.array_equal(
        scene.human[side]["tips"], hr.Scene(HOLD_TASK).human[side]["tips"]
    )


@needs_hold_task
def test_a_hand_that_stays_keeps_inside_the_limits():
    """No phase holds on outside the hand limits."""
    _, _, _, report = _edit(HOLD_TASK)
    limits = hh.HoldConfig().stay * hh.BENCH_HAND_LIMITS
    for entry in report["objects"].values():
        for phase in entry.values():
            action = phase.get("action") or ""
            if "up to the hand limits" in action:
                # The hand that stays as it is keeps inside the bench's limits.
                fit = phase["fit_stay"]
                assert fit["fingertip_cm"] <= 100 * limits[0]
                assert fit["wrist_cm"] <= 100 * limits[1]
                assert fit["wrist_deg"] <= limits[2]


@needs_hold_task
def test_a_hand_that_stays_may_use_the_margin_only():
    """The whole hand stays as it is where that keeps it inside the limits."""
    # No room for it: the hand never stays as it is.
    _, _, _, report = _edit(HOLD_TASK, stay=0.0)
    for entry in report["objects"].values():
        for phase in entry.values():
            assert "up to" not in (phase.get("action") or "")


@needs_hold_task
def test_the_reference_is_built_with_the_hold(tmp_path):
    """The reference builder takes the edit and reports it."""
    plain = hr.build_reference(HOLD_TASK, None, details=False)
    held = hr.build_reference(HOLD_TASK, tmp_path, details=False, edit=hh.hold_targets)
    report = held["report"]["edit"]
    assert report["changed"]
    assert held["report"]["initial"]["admissible"]
    # More frames with a fingertip on the object than the human has, and the
    # human hand the controller is scored against unchanged.
    assert held["contact_ref"].sum() > plain["contact_ref"].sum()
    assert np.array_equal(held["fingertip_ref"], plain["fingertip_ref"])
    assert np.array_equal(held["wrist_ref"], plain["wrist_ref"])
    assert (tmp_path / "reference.npz").is_file()
