# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of ``run_h2r.py``.

Run with ``pytest examples/run_h2r_test.py`` (needs ``h2r_io``, as the runner).
Most tests need no benchmark task. Those that do read a task package from
``H2R_TASK`` (with its ``reference.npz`` in ``H2R_REFERENCE``), or a task
whose object needs the hold from ``H2R_HOLD_TASK``, and are skipped without.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import h2r_io
import mujoco
import numpy as np
import pytest
import torch
from h2r_io import client
from run_h2r import (
    SIMULATORS,
    TERMS,
    Contacts,
    Episode,
    Fingertips,
    Layout,
    Tracking,
    check_loop,
    check_reference,
    check_worlds,
    controller_entry,
    fallback_settings,
    knot_matrix,
    load_settings,
    loop_motion,
    make_reference,
    plan_clean,
    plan_settings,
    plan_verified,
    quat_conj,
    quat_mul,
    quat_rotate_inverse,
    quat_to_rotvec,
    release_server,
    resample,
    rotvec_to_quat,
    sample_weights,
)

from spider.interp import interp
from spider.optimizers.sampling import _compute_weights_impl
from spider.simulators.h2r import PlannerWorlds

FREE_BODY = """
<mujoco>
  <worldbody>
    <body name="box" pos="0.1 0.2 0.3">
      <freejoint/>
      <geom type="box" size="0.1 0.2 0.3" pos="0.05 0 0.02"/>
    </body>
  </worldbody>
  <sensor>
    <framelinvel objtype="xbody" objname="box"/>
    <frameangvel objtype="xbody" objname="box"/>
  </sensor>
</mujoco>
"""

HAND_AND_OBJECT = """
<mujoco>
  <worldbody>
    <body name="wrist" pos="0 0 0.2">
      <freejoint/>
      <geom type="box" size="0.03 0.03 0.01"/>
      <body name="finger_a" pos="0.05 0.02 0">
        <joint type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.005" fromto="0 0 0 0.04 0 0"/>
        <body name="tip_a" pos="0.04 0 0"/>
      </body>
      <body name="finger_b" pos="0.05 -0.02 0">
        <joint type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.005" fromto="0 0 0 0.04 0 0"/>
        <body name="tip_b" pos="0.04 0 0"/>
      </body>
    </body>
    <body name="object" pos="0.1 0 0.2">
      <freejoint/>
      <geom type="box" size="0.02 0.02 0.02"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_sample_weights_are_spiders() -> None:
    """The NumPy weights equal those of ``spider.optimizers.sampling``."""
    rng = np.random.default_rng(0)
    for count in (16, 128):
        rewards = rng.normal(size=count)
        rewards[3] = -np.inf
        expected, _ = _compute_weights_impl(torch.from_numpy(rewards), count, 0.3)
        np.testing.assert_allclose(
            sample_weights(rewards, 0.3), expected.numpy(), atol=1e-12
        )


def test_knot_matrix_is_spiders_interpolation() -> None:
    """Knots spread over the horizon as ``spider.interp.interp`` spreads them."""
    rng = np.random.default_rng(1)
    for knots, steps_per_knot in ((2, 6), (4, 3), (1, 5)):
        values = rng.normal(size=(3, knots, 2))
        expected = interp(torch.from_numpy(values), steps_per_knot).numpy()
        matrix = knot_matrix(knots * steps_per_knot, knots)
        np.testing.assert_allclose(
            np.einsum("hk,nkd->nhd", matrix, values), expected, atol=1e-12
        )


def test_rotation_vectors_round_trip() -> None:
    """Rotation vectors and quaternions convert back and forth."""
    rng = np.random.default_rng(2)
    rotvec = rng.normal(size=(50, 3))
    rotvec *= rng.uniform(0.0, 3.0, size=(50, 1)) / np.linalg.norm(
        rotvec, axis=1, keepdims=True
    )
    rotvec[0] = 0.0
    quat = rotvec_to_quat(rotvec)
    np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(quat_to_rotvec(quat), rotvec, atol=1e-9)
    identity = quat_mul(quat, quat_conj(quat))
    np.testing.assert_allclose(identity, [[1.0, 0.0, 0.0, 0.0]] * 50, atol=1e-12)


def test_free_joint_velocity_from_body_velocity() -> None:
    """A free joint's ``qvel`` from the body's world velocities, as frames give them."""
    model = mujoco.MjModel.from_xml_string(FREE_BODY)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(3)
    data.qpos[3:] = rng.normal(size=4)
    data.qpos[3:] /= np.linalg.norm(data.qpos[3:])
    data.qvel[:] = rng.normal(size=6)
    mujoco.mj_forward(model, data)
    linear, angular = data.sensordata[:3], data.sensordata[3:]
    np.testing.assert_allclose(linear, data.qvel[:3], atol=1e-12)
    np.testing.assert_allclose(
        quat_rotate_inverse(data.qpos[3:], angular), data.qvel[3:], atol=1e-12
    )


def test_resample_holds_and_blends() -> None:
    """Rows on the frames come back exactly; between them they are blended."""
    time_s = np.arange(4) / 30.0
    rows = np.zeros((4, 5))
    rows[:, 0] = [0.0, 1.0, 2.0, 3.0]
    rows[:, 1:] = rotvec_to_quat(
        np.array([[0.0, 0.0, a] for a in (0.0, 0.2, 0.4, 0.6)])
    )
    quats = np.array([1])
    np.testing.assert_array_equal(resample(time_s, rows, quats, time_s), rows)
    middle = resample(time_s, rows, quats, np.array([0.5 / 30.0, 1.0]))
    np.testing.assert_allclose(middle[0, 0], 0.5)
    np.testing.assert_allclose(quat_to_rotvec(middle[0, 1:]), [0, 0, 0.1], atol=1e-4)
    np.testing.assert_array_equal(middle[1], rows[-1])


def test_fingertips_are_carried_by_the_object_they_touch() -> None:
    """A touching fingertip's place moves with the object; a free one's does not."""
    model = mujoco.MjModel.from_xml_string(HAND_AND_OBJECT)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    task = SimpleNamespace(
        robot=SimpleNamespace(semantics={"hands": {"left": {"wrist_body": "wrist"}}}),
        object_binding={"parts": {"object": "object"}},
    )
    reference = SimpleNamespace(
        hand_sides=["left"],
        qpos=np.repeat(data.qpos[None], 2, axis=0),
        contact=np.array([[[True, False]], [[True, False]]]),  # (J, H, fingers)
    )
    tips = Fingertips(task, model, reference)
    assert [model.body(b).name for b in tips.bodies] == ["tip_a", "tip_b"]
    # On the reference itself every fingertip is in its place.
    here = (data.xpos[None], data.xquat[None])
    np.testing.assert_allclose(tips.errors(*here, 0), 0.0, atol=1e-12)
    # The object 3 cm further and turned a quarter about z through its centre:
    # the touching fingertip's place goes with it, the other one's stays.
    object_q = model.joint(model.body("object").jntadr[0]).qposadr[0]
    data.qpos[object_q] += 0.03
    data.qpos[object_q + 3 : object_q + 7] = rotvec_to_quat(
        np.array([0.0, 0.0, np.pi / 2])
    )
    mujoco.mj_kinematics(model, data)
    moved = (data.xpos[None], data.xquat[None])
    # tip_a is at (0.09, 0.02) and the object's centre at (0.10, 0) -> (0.13, 0):
    # the offset (-0.01, 0.02) turns into (-0.02, -0.01).
    expected = np.linalg.norm(np.array([0.13 - 0.02, -0.01]) - np.array([0.09, 0.02]))
    np.testing.assert_allclose(tips.errors(*moved, 1), [[expected, 0.0]], atol=1e-12)


def _hand_and_object() -> tuple[mujoco.MjModel, mujoco.MjData, SimpleNamespace]:
    """The small scene and the parts of a ``Layout`` the cost terms read."""
    model = mujoco.MjModel.from_xml_string(HAND_AND_OBJECT)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    wrist_q = int(model.joint(model.body("wrist").jntadr[0]).qposadr[0])
    object_q = int(model.joint(model.body("object").jntadr[0]).qposadr[0])
    fingers = [
        int(model.joint(model.body(name).jntadr[0]).qposadr[0])
        for name in ("finger_a", "finger_b")
    ]
    layout = SimpleNamespace(
        roots=[("object", object_q, 0)],
        pose_q=np.array([wrist_q]),
        pose_used=np.array([True]),
        object_q=np.zeros(0, dtype=np.int64),
        scalar_q=np.array(fingers),
        scalar_used=np.array([True, True]),
    )
    return model, data, layout


def test_contacts_stay_with_hand_and_object() -> None:
    """Where the reference's hand touches, the object's move is the distance."""
    model, data, layout = _hand_and_object()
    reference = SimpleNamespace(qpos=np.repeat(data.qpos[None], 2, axis=0))
    contacts = Contacts(model, layout, reference, margin=0.002)
    # Both fingers lie against the box: one point per finger link.
    assert contacts.weight[0].sum() == 2
    names = {model.body(b).name for b in contacts.bodies[0, 0]}
    assert names == {"finger_a", "finger_b"}
    here = (data.xpos[None], data.xquat[None])
    np.testing.assert_allclose(contacts.distance(*here, 0), 0.0, atol=1e-12)
    # The object 3 cm away: each of the two points is 3 cm from its copy.
    data.qpos[layout.roots[0][1]] += 0.03
    mujoco.mj_kinematics(model, data)
    moved = (data.xpos[None], data.xquat[None])
    np.testing.assert_allclose(contacts.distance(*moved, 1), 0.06, atol=1e-12)
    # A row of the reference without contact costs nothing.
    apart = data.qpos.copy()
    apart[layout.roots[0][1]] += 0.5
    none = Contacts(model, layout, SimpleNamespace(qpos=apart[None]), margin=0.002)
    np.testing.assert_allclose(none.distance(*moved, 0), 0.0, atol=1e-12)


def test_a_lost_object_is_not_planned_again() -> None:
    """The retries' limits: off at 0, position or angle (object or its joints)."""

    def lost(far: float, turned: float, pos: float, rot: float, hinge: float) -> bool:
        episode = SimpleNamespace(
            settings={"retry_lost_tolerance": far, "retry_lost_rot_tolerance": turned}
        )
        terms = {
            "object_pos": np.array([pos]),
            "object_rot": np.array([rot]),
            "hinge": np.array([hinge]),
        }
        return Episode.lost(episode, terms)

    assert not lost(0.0, 0.0, 1.0, 3.0, 3.0)
    assert lost(0.1, 0.0, 0.11, 0.0, 0.0)
    assert not lost(0.1, 0.0, 0.09, 3.0, 3.0)
    assert lost(0.1, 1.0, 0.0, 1.1, 0.0)
    assert lost(0.1, 1.0, 0.0, 0.0, 1.1)
    assert not lost(0.1, 1.0, 0.09, 0.9, 0.9)


def test_the_plan_moves_a_share_of_the_way_to_the_samples_mean() -> None:
    """``update_rate``: the whole step to the mean (SPIDER's), or a share of it."""
    noise = np.zeros((4, 1, 3))
    noise[3, 0] = (0.2, 0.4, 0.6)  # the one sample that is not the plan

    def moved(rate: float) -> np.ndarray:
        episode = SimpleNamespace(
            settings={
                "max_num_iterations": 1,
                "first_iterations": 0,
                "temperature": 0.3,
            },
            records=[],
            rng=SimpleNamespace(standard_normal=lambda shape: np.ones(shape)),
            noise=noise,
            knots=np.ones((1, 1)),
            limit=np.ones(3),
            rates=np.full(3, rate),
            # The last sample is the best: with four samples the mean is that one.
            rollout=lambda qpos, qvel, tick, samples: (
                np.array([0.0, 0.0, 0.0, 1.0]),
                {name: np.zeros(4) for name in (*TERMS, "fingertip")},
                np.zeros(4, dtype=bool),
            ),
        )
        plan, _ = Episode.iterate(episode, None, None, 0, np.zeros((1, 3)), 1.0)
        return plan[0]

    np.testing.assert_allclose(moved(1.0), (0.2, 0.4, 0.6), atol=1e-15)
    np.testing.assert_allclose(moved(0.5), (0.1, 0.2, 0.3), atol=1e-15)
    np.testing.assert_allclose(moved(0.25), (0.05, 0.1, 0.15), atol=1e-15)


def test_reward_form_sum_adds_the_norms() -> None:
    """One norm over all differences (SPIDER's), or the norms added."""
    model, data, layout = _hand_and_object()
    settings = {
        "pos_rew_scale": 1.0,
        "rot_rew_scale": 0.3,
        "base_pos_rew_scale": 1.0,
        "base_rot_rew_scale": 0.3,
        "joint_rew_scale": 0.01,
        "tip_rew_scale": 0.0,
        "vel_rew_scale": 0.0,
    }
    reference = data.qpos.copy()
    qpos = reference.copy()
    qpos[layout.roots[0][1]] += 0.04  # the object 4 cm off
    qpos[layout.pose_q[0] + 1] += 0.03  # the wrist 3 cm off
    zero = np.zeros(model.nv)
    rewards = {}
    for form in ("norm", "sum"):
        tracking = Tracking(layout, {**settings, "reward_form": form})
        reward, terms = tracking(qpos[None], zero[None], reference, zero)
        rewards[form] = reward[0]
        np.testing.assert_allclose(terms["object_pos"], 0.04, atol=1e-12)
        np.testing.assert_allclose(terms["wrist_pos"], 0.03, atol=1e-12)
    np.testing.assert_allclose(rewards["norm"], -0.05, atol=1e-12)
    np.testing.assert_allclose(rewards["sum"], -0.07, atol=1e-12)
    # With one difference only, the two forms are the same number.
    qpos = reference.copy()
    qpos[layout.roots[0][1]] += 0.04
    for form in ("norm", "sum"):
        tracking = Tracking(layout, {**settings, "reward_form": form})
        reward, _ = tracking(qpos[None], zero[None], reference, zero)
        np.testing.assert_allclose(reward, -0.04, atol=1e-12)


def test_plan_is_replayed_only_when_every_rehearsal_passed(tmp_path: Path) -> None:
    """Whether a plan is replayed is read from the rehearsals recorded beside it."""
    plan = tmp_path / "plan.npz"
    assert not plan_verified(plan)  # no record: track
    summary = {"chosen": {"verified": ["YYYY", "YYYY"]}}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert plan_verified(plan)
    summary["chosen"]["verified"][1] = "YnYn"
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert not plan_verified(plan)
    summary["chosen"]["verified"] = []  # not rehearsed
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert not plan_verified(plan)
    # A rehearsal made afterwards (rehearse_h2r.py) takes precedence.
    (tmp_path / "rehearsal.json").write_text(json.dumps({"verified": ["YYYY"]}))
    assert plan_verified(plan)


def test_a_failing_plan_is_not_used(tmp_path: Path) -> None:
    """Whether a plan passed the bench's rules in its own run, by its record."""
    plan = tmp_path / "plan.npz"
    assert plan_clean(plan)  # no record: taken as given
    (tmp_path / "summary.json").write_text(json.dumps({"chosen": {"flags": "YnYn"}}))
    assert not plan_clean(plan)
    (tmp_path / "summary.json").write_text(json.dumps({"chosen": {"flags": "YYYY"}}))
    assert plan_clean(plan)


def test_contact_square_counts_with_the_tracking_norm() -> None:
    """``extra`` is under the one norm, or its own norm with ``reward_form: sum``."""
    model, data, layout = _hand_and_object()
    settings = {
        "pos_rew_scale": 1.0,
        "rot_rew_scale": 0.3,
        "base_pos_rew_scale": 1.0,
        "base_rot_rew_scale": 0.3,
        "joint_rew_scale": 0.01,
        "tip_rew_scale": 0.0,
        "vel_rew_scale": 0.0,
    }
    reference = data.qpos.copy()
    qpos = reference.copy()
    qpos[layout.roots[0][1]] += 0.04  # the object 4 cm off
    zero = np.zeros(model.nv)
    extra = np.array([0.03**2])  # and pads 3 cm from their places
    for form, expected in (("norm", -0.05), ("sum", -0.07)):
        tracking = Tracking(layout, {**settings, "reward_form": form})
        reward, _ = tracking(qpos[None], zero[None], reference, zero, None, 1.0, extra)
        np.testing.assert_allclose(reward, expected, atol=1e-12)


@pytest.mark.skipif(not os.environ.get("H2R_TASK"), reason="H2R_TASK is not set")
def test_pads_are_kept_on_the_object_part() -> None:
    """``pads``: zero at the grip pose; the object's move for every touching pad."""
    from spider.preprocess.h2r_reference import Scene
    from spider.simulators.h2r import bench_model

    task_dir = os.environ["H2R_TASK"]
    task = h2r_io.load_task(task_dir)
    model = bench_model(task.scene_xml, task.timestep_s)
    layout = Layout.from_task(task, model)
    scene = Scene(task_dir)
    hands = len(scene.active)
    touch = np.ones((2, hands, 5))
    touch[:, :, 4] = 0.0  # the last finger does not touch
    reference = SimpleNamespace(
        grip=np.asarray(scene.qpos[:2], dtype=np.float64),
        touch=touch,
        hand_sides=[hand.side for hand in scene.active],
        num_ticks=1,
    )
    contacts = Contacts(model, layout, reference, form="pads", task_dir=task_dir)
    data = mujoco.MjData(model)
    data.qpos[:] = reference.grip[0]
    mujoco.mj_kinematics(model, data)
    here = (data.xpos[None], data.xquat[None])
    np.testing.assert_allclose(contacts.square(*here, 0), 0.0, atol=1e-18)
    # Every free object 3 cm along x: each touching pad is 3 cm from its place.
    for _, address, _ in layout.roots:
        data.qpos[address] += 0.03
    mujoco.mj_kinematics(model, data)
    moved = (data.xpos[None], data.xquat[None])
    if layout.roots and len(layout.roots) == len(scene.object_bodies):
        np.testing.assert_allclose(
            contacts.square(*moved, 0), hands * 4 * 0.03**2, rtol=1e-9
        )
        np.testing.assert_allclose(
            contacts.error(data.xpos, data.xquat, 0), 0.03, rtol=1e-9
        )


def test_a_failed_controller_releases_the_server(tmp_path: Path) -> None:
    """Connecting and leaving ends the server's wait (it sees the end at once)."""
    path = str(tmp_path / "s.sock")
    if len(path) > 100:  # Unix socket paths are limited to about 108 bytes
        pytest.skip("the temporary directory's path is too long for a socket")
    listener = socket.socket(socket.AF_UNIX)
    seen = []

    def serve() -> None:
        connection, _ = listener.accept()
        with connection:
            client.send(connection, {"type": "hello"})
            try:
                client.receive(connection)
                seen.append("message")
            except (EOFError, OSError):
                seen.append("end")

    try:
        listener.bind(path)
        listener.listen(1)
        thread = threading.Thread(target=serve)
        thread.start()
        release_server(path)
        thread.join(10.0)
    finally:
        listener.close()
    assert seen == ["end"]
    os.unlink(path)
    release_server(path)  # no server there: logged, not raised


def test_a_plan_is_replayed_tracked_or_dropped(tmp_path: Path) -> None:
    """How a plan is used is decided by the records beside it."""
    plan = tmp_path / "plan.npz"
    record = tmp_path / "summary.json"

    def use() -> tuple[str, Path | None]:
        paths = {"plan": plan}
        settings = plan_settings({"simulator": "mjbatch"}, paths)
        return settings["simulator"], paths["plan"]

    chosen = {"flags": "YYYY", "verified": ["YYYY", "YYYY"]}
    record.write_text(json.dumps({"chosen": chosen}))
    assert use() == ("none", plan)  # every rehearsal passed: replayed
    chosen["verified"][0] = "YnYn"
    record.write_text(json.dumps({"chosen": chosen}))
    assert use() == ("mjbatch", plan)  # tracked closed loop
    chosen["flags"] = "YnYn"
    record.write_text(json.dumps({"chosen": chosen}))
    assert use() == ("mjbatch", None)  # its own run failed: not used
    # ... unless its build rehearsed tracking it against planning online.
    record.write_text(json.dumps({"chosen": chosen, "decision": {"use": "track"}}))
    assert use() == ("mjbatch", plan)
    record.write_text(json.dumps({"chosen": chosen, "decision": {"use": "online"}}))
    assert use() == ("mjbatch", None)


def test_start_names_the_plan_it_deploys(tmp_path: Path) -> None:
    """The ``start`` message carries the plan file's hash, as the bench checks it."""
    plan = tmp_path / "plan.npz"
    plan.write_bytes(b"the plan")
    reference = SimpleNamespace(sha256=lambda: "of the reference")
    settings = {"simulator": "mjbatch"}
    entry = controller_entry(settings, reference, None)
    assert "sha256" not in entry and "plan_mode" not in entry
    assert entry["reference_sha256"] == "of the reference"
    entry = controller_entry(settings, reference, plan)
    assert entry["sha256"] == hashlib.sha256(b"the plan").hexdigest()
    assert (entry["checkpoint"], entry["plan_mode"]) == ("plan.npz", "track")
    entry = controller_entry({"simulator": "none"}, reference, plan)
    assert entry["plan_mode"] == "replay"


def test_overlays_are_the_three_recipes() -> None:
    """``+override=NAME`` lays a recipe over the defaults; arguments come last."""
    plain = load_settings([])

    def changed(*arguments: str) -> dict:
        settings = load_settings(list(arguments))
        assert settings.keys() == plain.keys()  # every key set is a setting
        for block in ("build", "rehearse"):
            assert settings[block].keys() == plain[block].keys()
        return {key: value for key, value in settings.items() if value != plain[key]}

    step = 0.006666666666666667
    retries = {
        "max_retries": 4,
        "retry_tolerance": 0.02,
        "retry_rot_tolerance": 0.2,
    }
    lost = {"retry_lost_tolerance": 0.15, "retry_lost_rot_tolerance": 1.5}
    grip = {"tip_rew_scale": 2.0, "tip_grip": True, "tip_free": 0.0}
    # Set 1: plan ahead, then replay or track; online with the fingertip form
    # of the Set 3 recipe when the plan is not used.
    assert (plain["build"]["attempts"], plain["build"]["margin"]) == (2, 0.0)
    assert (plain["build"]["max_work"], plain["rehearse"]["decide"]) == (0.0, 0)
    assert changed("+override=h2r_set1") == {
        "physics_dt": step,
        "tip_rew_scale": 0.0,
        "reward_form": "sum",
        "contact_rew_scale": 2.0,
        "first_iterations": 30,
        **retries,
        "reference": {"initial_search": 32},
        "build": {**plain["build"], "attempts": 3, "margin": 0.5, "max_work": 4.0},
        "rehearse": {**plain["rehearse"], "decide": 4},
        "fallback": {
            **grip,
            **retries,
            **lost,
            "reward_form": "norm",
            "contact_rew_scale": 0.0,
            "first_iterations": 30,
        },
    }
    online = fallback_settings(load_settings(["+override=h2r_set1"]))
    assert {key: online[key] for key in (*grip, *retries, *lost)} == {
        **grip,
        **retries,
        **lost,
    }
    assert (online["reward_form"], online["contact_rew_scale"]) == ("norm", 0.0)
    assert online["first_iterations"] == 30
    # Set 3: online, the pads on the object, the stiff proposal on retries,
    # the hold.
    pads = {
        "physics_dt": step,
        "tip_rew_scale": 0.0,
        "contact_form": "pads",
        "contact_rew_scale": 2.0,
        **retries,
        **lost,
        "reference": {"pinch_thickness": 0.03, "palm_reach": 0.03, "palm_joints": 2},
        "planner_idle_hand": False,
        "hold_unsupported": True,
    }
    assert changed("+override=h2r_set3") == {**pads, "gain_wrist": 8}
    # ... and the same with a loop on the targets.
    assert changed("+override=h2r_set3_loop") == {
        **pads,
        "reference": {
            **pads["reference"],
            "servo_wrist_rotation_hz": 2,
            "servo_wrist_position_hz": 2,
        },
        "inner_hz": 30,
        "wrist_gain_scale": 4,
        "wrist_damping_scale": 2,
        "wrist_action_ema": 0.35,
        "update_rate": 0.5,
        "gain_wrist": 2,
    }
    # An argument wins over the overlay, wherever it stands.
    late = changed("max_retries=1", "+override=h2r_set3", "simulator=unisim")
    assert late["max_retries"] == 1 and late["simulator"] == "unisim"
    assert "hold_unsupported" not in changed(
        "+override=h2r_set3", "hold_unsupported=false"
    )
    with pytest.raises(FileNotFoundError):
        load_settings(["+override=h2r_set9"])
    with pytest.raises(Exception, match="no_such_setting"):
        load_settings(["no_such_setting=1"])


def test_a_given_reference_must_be_the_one_this_run_would_build(tmp_path) -> None:
    """``reference_check``: a reference built otherwise is refused, by name."""
    from spider.preprocess.h2r_reference import ReferenceConfig, built_with

    (tmp_path / "task.json").write_text(json.dumps({"task_id": "a"}))
    path = tmp_path / "reference.npz"

    def write(config: dict, hold: bool = False, **more) -> None:
        record = built_with(tmp_path, ReferenceConfig(**config), hold) | more
        np.savez(path, built_with=np.asarray(json.dumps(record)))

    settings = load_settings([])
    assert settings["reference_check"]
    write({})
    check_reference(path, tmp_path, settings)  # as this run would build it
    # A setting of the reference, or the hold, that the file does not have.
    rules = load_settings(["reference.pinch_thickness=0.03"])
    with pytest.raises(ValueError, match=r"reference.pinch_thickness: 0.0 in the"):
        check_reference(path, tmp_path, rules)
    held = load_settings(["hold_unsupported=true"])
    with pytest.raises(ValueError, match="hold: False in the file, True here"):
        check_reference(path, tmp_path, held)
    write({"pinch_thickness": 0.03})
    check_reference(path, tmp_path, rules)
    with pytest.raises(ValueError, match="reference.pinch_thickness: 0.03 in the"):
        check_reference(path, tmp_path, settings)
    write({}, True)
    check_reference(path, tmp_path, held)
    # A record that says more than this tree's: built by another one.
    write({}, True, made_otherwise=True)
    with pytest.raises(ValueError, match="made_otherwise: only in the file"):
        check_reference(path, tmp_path, held)
    write({}, True)
    # Another task under the same name, and a file from before the record.
    (tmp_path / "task.json").write_text(json.dumps({"task_id": "b"}))
    with pytest.raises(ValueError, match="task: 'a' in the file, 'b' here"):
        check_reference(path, tmp_path, held)
    np.savez(path, robot_ref=np.zeros(3))
    with pytest.raises(ValueError, match="does not say what it was built with"):
        check_reference(path, tmp_path, settings)


def test_fallback_settings_apply_when_a_plan_is_dropped(tmp_path: Path) -> None:
    """``fallback`` changes the online planner only where a plan is not used."""
    settings = load_settings(
        ["tip_rew_scale=0.0", "fallback.tip_rew_scale=1.0", "fallback.max_retries=2"]
    )
    assert settings["fallback"] == {"tip_rew_scale": 1.0, "max_retries": 2}
    assert (settings["tip_rew_scale"], settings["max_retries"]) == (0.0, 0)
    online = fallback_settings(settings)
    assert (online["tip_rew_scale"], online["max_retries"]) == (1.0, 2)
    assert settings["tip_rew_scale"] == 0.0  # the given settings are left alone
    plain = load_settings([])
    assert plain["fallback"] == {} and fallback_settings(plain) is plain
    # A plan that passed is used with the settings as they are; one that
    # failed in its own run is dropped and leaves the fallback's.
    plan = tmp_path / "plan.npz"
    record = tmp_path / "summary.json"
    record.write_text(json.dumps({"chosen": {"flags": "YYYY", "verified": ["nnnn"]}}))
    paths = {"plan": plan}
    assert plan_settings(settings, paths)["tip_rew_scale"] == 0.0
    assert paths["plan"] == plan
    record.write_text(json.dumps({"chosen": {"flags": "YnYn", "verified": ["nnnn"]}}))
    assert plan_settings(settings, paths)["tip_rew_scale"] == 1.0
    assert paths["plan"] is None
    # Only settings of the online planner can be in it.
    for wrong in ("fallback.ctrl_dt=0.05", "fallback.simulator=unisim", "fallback.x=1"):
        with pytest.raises(ValueError, match="not a setting of the online planner"):
            load_settings([wrong])


@pytest.mark.skipif(
    not os.environ.get("H2R_HOLD_TASK"), reason="H2R_HOLD_TASK is not set"
)
def test_a_reference_built_beforehand_with_the_hold_is_the_controllers(
    tmp_path: Path,
) -> None:
    """The module's command and the controller build the same held reference."""
    from spider.preprocess import h2r_reference

    task = Path(os.environ["H2R_HOLD_TASK"])
    h2r_reference.main(
        str(task), str(tmp_path / "command"), h2r_reference.ReferenceConfig(), hold=True
    )
    make_reference(task, tmp_path / "controller", 4, None, True)
    with (
        np.load(tmp_path / "command" / "reference.npz") as command,
        np.load(tmp_path / "controller" / "reference.npz") as controller,
    ):
        assert set(command.files) == set(controller.files)
        for name in command.files:
            assert np.array_equal(command[name], controller[name]), name
        record = json.loads(str(controller["built_with"]))
    assert record["hold"] is True
    # A run that asks for the hold takes it; one that does not refuses it.
    given = tmp_path / "command" / "reference.npz"
    check_reference(given, task, load_settings(["hold_unsupported=true"]))
    with pytest.raises(ValueError, match="was not built as this run would"):
        check_reference(given, task, load_settings([]))


def test_a_loop_is_refused_where_it_cannot_run(tmp_path: Path) -> None:
    """A loop on the targets needs the reference's followed motion."""
    old = tmp_path / "old.npz"  # a reference without the followed motion
    np.savez(old, robot_grip=np.zeros(3), robot_ref=np.zeros(3))
    new = tmp_path / "new.npz"
    np.savez(new, robot_grip=np.zeros(3), robot_followed=np.ones(3))
    loop = ["inner_hz=30", "wrist_gain_scale=4"]
    looped = load_settings(loop)
    check_loop(looped, new)
    check_loop(looped)  # no reference given: this run builds its own
    with pytest.raises(ValueError, match="has no robot_followed, which a loop"):
        check_loop(looped, old)
    check_loop(load_settings([]), old)  # no loop: not asked
    check_loop(load_settings([*loop, "simulator=unisim"]))  # both worlds have it
    check_loop(load_settings([*loop, "simulator=none"]), new)
    # With a loop the stiff proposal's wrists are at most twice as stiff again.
    check_loop(load_settings([*loop, "gain_wrist=2"]))
    with pytest.raises(ValueError, match="takes gain_wrist up to 2"):
        check_loop(load_settings([*loop, "gain_wrist=4"]))
    check_loop(load_settings(["gain_wrist=8"]))  # without a loop: any
    # What only the mjbatch worlds have is refused with the others, by name.
    check_worlds(load_settings(["simulator=unisim"]))
    check_worlds(load_settings(["gain_wrist=8", "planner_idle_hand=false"]))
    check_worlds(load_settings(["simulator=none", "planner_idle_hand=false"]))
    check_worlds(load_settings(["simulator=unisim", "gain_wrist=8"]))  # both have it
    for option in ("planner_idle_hand=false", "+override=h2r_set3"):
        with pytest.raises(
            ValueError, match="planner_idle_hand=false.*only with simulator=mjbatch"
        ):
            check_worlds(load_settings(["simulator=unisim", option]))
    with pytest.raises(ValueError, match="simulator is mjbatch, unisim or none"):
        check_worlds(load_settings(["simulator=mine"]))
    # The motion is the followed one, never another in its place.
    assert loop_motion({"robot_followed", "robot_grip"}, new) == "robot_followed"
    with pytest.raises(ValueError, match="has no robot_followed"):
        loop_motion({"robot_grip", "robot_ref"}, old)


def _wrist_path(
    episode: Episode,
    qpos: np.ndarray,
    qvel: np.ndarray,
    residuals: np.ndarray,
    scale: np.ndarray | None,
) -> np.ndarray:
    """Where one world takes the task's wrists over a horizon of residuals."""
    layout, world = episode.layout, episode.mapper
    world.set_state(qpos, qvel)
    world.set_gain_scale(scale)
    out, applied = [], episode.applied
    for step in range(episode.horizon_steps):
        applied = episode.filter(applied, residuals[step])
        nominal = episode.reference.targets[step]
        world.step(layout.compose(nominal, applied[None])[0], episode.substeps)
        state = world.get_state()[0][0]
        out.append([state[q : q + 3] for q in layout.pose_q[layout.pose_used]])
    world.set_gain_scale(None)
    return np.array(out)


@pytest.mark.skipif(
    not (os.environ.get("H2R_TASK") and os.environ.get("H2R_REFERENCE")),
    reason="H2R_TASK and H2R_REFERENCE (its reference.npz) are not set",
)
def test_a_stiff_plan_is_brought_back_to_the_servos_as_they_are() -> None:
    """The stiff proposal: off by default; its plan keeps its motion when softened."""
    task_dir = os.environ["H2R_TASK"]
    task = h2r_io.load_task(task_dir)
    episode = {"episode_id": "test", "seed": 0, "controller_seed": 0}
    common = ["simulator=mjbatch", "physics_dt=0.006666666666666667", "num_samples=32"]
    looped = ["inner_hz=30", "wrist_gain_scale=4", "wrist_damping_scale=2"]
    looped += ["wrist_action_ema=0.35", "gain_wrist=2"]

    def build(*overrides: str) -> Episode:
        settings = load_settings([*common, *overrides])
        reference = os.environ["H2R_REFERENCE"]
        return Episode(settings, task_dir, reference, episode, task.timestep_s, 3000, 2)

    plain = build()
    assert plain.stiff is None and plain.mapper is None
    plain.close()
    root = 2.0**0.5
    cases = (
        (["gain_wrist=8"], [8, 8**0.5, 8, 8**0.5, 1, 1], 0.5),
        # A loop of 4 x stiffness, 2 x damping: twice its stiffness, root 2 its damping.
        (looped, [2, 2 * root - 2, 2, 2 * root - 2, 1, 1], 1.0),
    )
    for overrides, multipliers, share in cases:
        stiff = build(*overrides)
        np.testing.assert_allclose(stiff.stiff, multipliers)
        qpos, qvel = stiff.worlds.initial_state(stiff.reference.initial_robot)
        # A plan for the stiff servos: the wrists of the task's hands 1 cm along x.
        plan = np.zeros_like(stiff.plan)
        plan[:, stiff.layout.pose_res[stiff.layout.pose_used]] = 0.01
        soft = stiff.soften(qpos, qvel, 0, plan)
        there = _wrist_path(stiff, qpos, qvel, plan, stiff.stiff)
        off = np.abs(_wrist_path(stiff, qpos, qvel, soft, None) - there).max()
        plain_off = np.abs(_wrist_path(stiff, qpos, qvel, plan, None) - there).max()
        # Without the stiff gains the image follows the stiff motion to within a
        # centimetre over the horizon, closer than the stiff servos' own targets
        # do (less than half as far for the bench's bare servos).
        assert off < 0.012 and off < share * plain_off, (overrides, off, plain_off)
        # The search with the proposal: a plan within its limits, and a stiff
        # plan of its own.
        proposal = stiff.propose(qpos, qvel, 0, 1.0)
        assert (np.abs(proposal) <= stiff.limit).all()
        found, stats = stiff.iterate(qpos, qvel, 0, stiff.plan, 1.0, proposal)
        assert found.shape == stiff.plan.shape and np.isfinite(found).all()
        assert (np.abs(found) <= stiff.limit + 1e-12).all()
        assert np.abs(stiff.stiff_plan).max() > 0.0 and "reward_best" in stats
        kept = stiff.snapshot()
        stiff.stiff_plan = stiff.stiff_plan + 1.0
        stiff.restore(kept)
        assert np.abs(stiff.stiff_plan).max() < 1.0
        stiff.close()


@pytest.mark.parametrize("name", sorted(SIMULATORS))
def test_every_backend_provides_the_planner_worlds_interface(name: str) -> None:
    """Every ``simulator`` backend has the members of ``PlannerWorlds``."""
    try:  # a backend whose own packages are not installed is not tested
        module = importlib.import_module(SIMULATORS[name])
    except ImportError as error:
        pytest.skip(f"simulator={name}: {error}")
    worlds = module.Worlds
    members = {
        key: member
        for key, member in vars(PlannerWorlds).items()
        if not key.startswith("_")
    }
    assert set(members) == {
        "initial_state",
        "set_state",
        "get_state",
        "step",
        "body_poses",
        "set_gain_scale",
        "gain_scale",
        "servo_gains",
        "close",
    }
    for key, member in members.items():
        found = inspect.getattr_static(worlds, key)
        if isinstance(member, property):
            assert isinstance(found, property), key
            continue
        wanted = list(inspect.signature(member).parameters)
        assert list(inspect.signature(found).parameters)[: len(wanted)] == wanted, key
    made = list(inspect.signature(worlds.__init__).parameters)
    assert made[:5] == ["self", "task_dir", "num_worlds", "num_threads", "physics_dt"]
    assert {"loop", "gain_scale"} <= set(made)
