# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Keep hold of objects that cannot stand where the demonstration leaves them.

In some DexRetargetBench tasks an object does not rest at its reference pose:
its collision shape has no stable stance there (a cylinder on end whose convex
hull stands on an edge), so in the bench's physics it falls over within half a
second whenever no hand holds it, before the human hand arrives and after it
lets go. A reference that follows the human hand lets it fall.

:func:`hold_targets` finds such phases before the reference is built, in the
planner's worlds (which step as the server does) with no robot near and under
the bench's seed disturbance (:func:`alone_test`), and edits the human targets
that the reference is fitted to
(:func:`spider.preprocess.h2r_reference.human_targets`):

- before the human's first grip and after the last one, the fingertips that
  grip stay at their places on the object (carried with the object's
  reference), while the wrist and the other fingers follow the human hand;
- as many fingers stay as the bench's per-frame hand limits allow (the mean
  fingertip distance, the wrist distance and the wrist rotation from the human
  hand): all that grip, then only the two that pinch the object between them,
  then only one (a prop: it touches, it does not press). Before the first
  grip that is the fingertip the object falls against by itself; after the
  last grip the object's reference is leaned by a few degrees, while the grip
  still holds it, towards where the human hand goes, and the nearest fingertip
  props it on that side;
- where not even that fits the limits, the hand lets go (waits) if the object
  alone then outlasts the clip (lasts until the hand may hold it); otherwise
  the whole hand stays as it is where the limits are reached (in the grip,
  when they allow no hold at all) when that keeps it inside the bench's own
  limits to the end of the phase; else it lets go.

The human hand the bench scores and every frame outside those phases are
unchanged, the object's reference too unless it is leaned, and a task whose
objects stand is not touched: before the first grip an object cannot stand
when, alone, it leaves where it stood, whatever its reference does meanwhile.
"""

from __future__ import annotations

import functools
from dataclasses import asdict, dataclass
from itertools import combinations, product
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from spider.preprocess import h2r_reference
from spider.simulators import h2r

# The bench's per-frame hand limits (SR-Max; ``max_success`` of h2r-bench's
# ``conf/evaluation/metrics/default.yaml`` at commit 95f0c91, restated): mean
# fingertip distance [m], wrist distance [m] and wrist rotation [deg] from the
# human hand.
BENCH_HAND_LIMITS = np.array([0.10, 0.20, 90.0])
# Raised whenever what a hold does to a reference can change: a reference held
# by another revision is not the one this module builds
# (:func:`spider.preprocess.h2r_reference.built_with`).
REVISION = 3

# The test of an object alone (:func:`alone_test`): draws of the seed
# disturbance, its longest time [s], and how far from where it is meant to be
# the object counts as lost (two thirds of the bench's object limits).
DRAWS = 8
WATCH_S = 2.0
LOST_DEG = 20.0
LOST_M = 0.033
# An object cannot stand when this share of the draws is lost. A hand leaves
# it alone when at least ODDS of the draws last long enough: until the hand
# may hold it, or SLACK_S longer than the rest of the clip.
FALL_SHARE = 0.34
ODDS = 0.5
SLACK_S = 0.15
# The human hand is on an object when a fingertip or finger joint is nearer
# than TOUCH_M (a contact shorter than BRUSH frames aside); a fingertip nearer
# than that grips.
TOUCH_M = 0.015
BRUSH = 3
# A staying fingertip: its weight in the fit against a following one's, how
# far from its place it still holds [m], and the frames over which it eases.
KEEP_WEIGHT = 30.0
OFF_M = 0.005
EASE = 3
# Two fingertips pinch when the object's surface normals at their places are
# opposed by at least this (1: straight across; 0: at right angles), and a
# fingertip props the object when the falling object's surface comes at it as
# straight.
OPPOSED = 0.5
# How far an object's reference is leaned against a prop [deg], and over how
# long before the grip's frame [s].
LEAN_DEG = 12.0
LEAN_S = 0.2
# Before a hand lets go the object is steadied for this long [s] (its velocity
# damped), as by a hand that sets it down.
SETTLE_S = 0.3
# The bench's seed disturbance (the defaults of h2r-bench's evaluation
# configuration, ``conf/evaluation/evaluate.yaml`` at commit 95f0c91, restated):
# accelerations per axis [m/s^2, rad/s^2], drawn anew every DISTURBANCE_S.
LINEAR_STD = 0.1
ANGULAR_STD = 0.3
DISTURBANCE_S = 1.0 / 30.0


@dataclass
class HoldConfig:
    """Settings of :func:`hold_targets`.

    Attributes:
        limit: Share of the bench's per-frame hand limits that a holding pose
            may use while fingertips stay and the rest of the hand follows the
            human hand.
        stay: Where no finger may stay within ``limit`` and the object is lost
            without a hold, the whole hand stays as it is when that keeps it
            within this share of the bench's limits to the end of the phase (a
            hand that stays has no fingers to move, so it may use the margin).
            0: never.
    """

    limit: float = 0.85
    stay: float = 0.95


@dataclass
class _Phase:
    """Frames in which one hand may have to hold one object."""

    kind: str  # "start": before the first grip; "end": after the last
    name: str  # the object
    number: int  # the object's number in the scene
    index: int  # and among the free objects
    hand: int
    address: int  # of the object's pose in the task model's qpos
    grip: int  # the frame whose grip is kept
    frames: np.ndarray
    touching: np.ndarray  # (5,) the fingertips that grip at that frame
    keeps: dict  # the fingertips that may stay, (5,): "grip", "pinch", "prop"
    # (3,) the prop's place at the grip's frame, if not its own
    place: np.ndarray | None
    points: np.ndarray  # (5, 3) their places on the object at that frame
    joints: np.ndarray  # (5, 2, 3) the human finger joints at that frame
    force: np.ndarray  # (5,) the grip force of each
    lost: np.ndarray  # (DRAWS,) when the object alone is lost in this phase


def _rotation(quat: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.asarray(quat, dtype=float), scalar_first=True)


def _as_one_body(model, data, ids: list[int]) -> tuple[float, np.ndarray]:
    """Mass of some bodies and their inertia as one rigid body.

    The inertia (3, 3) is about the bodies' common centre of mass, in the world
    frame at the pose ``data`` holds: every body's principal inertia turned
    into the world, plus its mass at its arm from the common centre (parallel
    axes).
    """
    mass, centres = model.body_mass[ids], data.xipos[ids]
    axes = data.ximat[ids].reshape(-1, 3, 3)
    inertia = np.einsum("bij,bj,bkj->ik", axes, model.body_inertia[ids], axes)
    arms = centres - np.average(centres, 0, mass)
    for m, arm in zip(mass, arms, strict=True):
        inertia += m * (np.dot(arm, arm) * np.eye(3) - np.outer(arm, arm))
    return mass.sum(), inertia


def alone_test(
    task_dir: str | Path,
    scene: h2r_reference.Scene,
    frame: int,
    window: float,
    seed: int = 0,
    num_threads: int = 4,
    until: int | None = None,
    settle: float = 0.0,
    draws: int = DRAWS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """When the task's free objects are lost if no hand is near from a frame on.

    The planner's worlds of the task, the robot parked far above the scene,
    the objects at rest at their reference poses of ``frame``; world 0 without
    the seed disturbance, the others each with a draw of it.

    The disturbance is applied as the benchmark's server applies it
    (``_disturbance_wrenches`` and ``_object_inertias`` of
    ``h2r_bench/evaluation/backends/unisim.py``, commit ``95f0c91``) in
    SPIDER's own statements; the draws are this function's own.

    Args:
        task_dir: The task directory.
        scene: The task.
        frame: The demo frame the objects start from.
        window: How long to watch [s].
        seed: Of the disturbance draws.
        num_threads: Threads of the worlds.
        until: The last demo frame whose reference the objects are compared
            with (the clip's last by default); later they should still be
            there.
        settle: Before the watch, the objects' velocities are damped for this
            long [s] (a hand that sets them down, then lets go).
        draws: Worlds with a draw of the disturbance.

    Returns:
        Per free object, in the scene's order, and per world (O, 1 + draws):
        the time [s] after ``frame`` at which the object is further than the
        ``lost`` thresholds from its reference of that time (``inf``: not
        within the window); its pose (O, 1 + draws, 7) then; and the demo
        frame (O, 1 + draws) of that time.
    """
    worlds = h2r.Worlds(str(task_dir), draws + 1, num_threads=num_threads)
    model, count = worlds.model, worlds.num_worlds
    objects = [obj for obj in scene.objects if obj["joint"] is not None]
    names = [scene.model.joint(obj["joint"]).name for obj in objects]
    address = [int(model.joint(name).qposadr[0]) for name in names]
    reference = [int(scene.model.jnt_qposadr[obj["joint"]]) for obj in objects]
    roots = [model.body(scene.model.body(obj["root"]).name).id for obj in objects]
    parts = [
        [model.body(scene.model.body(body).name).id for body in obj["bodies"]]
        for obj in objects
    ]
    lost = np.full((len(objects), count), np.inf)
    pose = np.full((len(objects), count, 7), np.nan)
    then = np.zeros((len(objects), count), dtype=np.int64)

    # The robot far above the objects, hands apart; its targets hold it there.
    qpos = scene.qpos[frame]
    centre = np.mean([qpos[a : a + 3] for a in reference], axis=0)
    row, column, hand = np.zeros(worlds.width), 0, 0
    for name in worlds.joint_names:
        if model.joint(name).type[0] == mujoco.mjtJoint.mjJNT_FREE:
            row[column : column + 3] = centre + [0.6 * hand, 0.0, 1.5]
            row[column + 3] = 1.0
            column, hand = column + 7, hand + 1
        else:
            column += 1
    state = np.asarray(qpos, dtype=np.float64).copy()
    state[worlds.q_indices] = row
    worlds.set_state(state, np.zeros(model.nv))

    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    wrench = np.zeros((count, model.nbody, 6))

    def inertias(state):
        """Per object: its mass and its inertia about its centre, world frame."""
        data.qpos[:] = state
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        return [_as_one_body(model, data, ids) for ids in parts]

    # Steadied: a wrench against each object's velocity, new at every step.
    dofs = [int(model.joint(name).dofadr[0]) for name in names]
    for _ in range(int(round(settle / worlds.dt))):
        states, velocities = worlds.get_state()
        for world in range(count):
            turn = [_rotation(states[world, a + 3 : a + 7]) for a in address]
            for (mass, inertia), root, dof, to_world in zip(
                inertias(states[world]), roots, dofs, turn, strict=True
            ):
                linear = velocities[world, dof : dof + 3]
                angular = to_world.apply(velocities[world, dof + 3 : dof + 6])
                wrench[world, root, :3] = -mass * linear / (6 * worlds.dt)
                wrench[world, root, 3:] = -inertia @ angular / (6 * worlds.dt)
        worlds.step(row, nstep=1, xfrc_applied=wrench)
    wrench[:] = 0.0

    ticks = max(int(round(DISTURBANCE_S / worlds.dt)), 1)
    last = len(scene.time_s) - 1 if until is None else until
    for segment in range(int(np.ceil(window / (ticks * worlds.dt) - 1e-9))):
        states, _ = worlds.get_state()
        for world in range(1, count):
            # As the bench: accelerations of the whole object, as a wrench at
            # its root's centre of mass, with the inertia at the segment's start.
            for (mass, inertia), root in zip(
                inertias(states[world]), roots, strict=True
            ):
                wrench[world, root, :3] = mass * LINEAR_STD * rng.standard_normal(3)
                wrench[world, root, 3:] = inertia @ (
                    ANGULAR_STD * rng.standard_normal(3)
                )
        worlds.step(row, nstep=ticks, xfrc_applied=wrench)
        states, _ = worlds.get_state()
        elapsed = (segment + 1) * ticks * worlds.dt
        at = min(int(round(frame + elapsed * scene.rate_hz)), last)
        now = scene.qpos[at]
        for index, (a, r) in enumerate(zip(address, reference, strict=True)):
            turned = np.degrees(
                (
                    _rotation(states[:, a + 3 : a + 7])
                    * _rotation(now[r + 3 : r + 7]).inv()
                ).magnitude()
            )
            moved = np.linalg.norm(states[:, a : a + 3] - now[r : r + 3], axis=1)
            out = np.isinf(lost[index]) & ((turned > LOST_DEG) | (moved > LOST_M))
            lost[index, out] = elapsed
            pose[index, out] = states[out, a : a + 7]
            then[index, out] = at
    worlds.close()
    return lost, pose, then


def _finite(value: float) -> float | None:
    """A time for the report (None: never)."""
    return float(value) if np.isfinite(value) else None


def _runs(on: np.ndarray, brush: int) -> list[tuple[int, int]]:
    """The runs ``[start, stop)`` of a boolean series, brushes aside."""
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    runs = list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))
    return [run for run in runs if run[1] - run[0] >= brush] or runs


def _rest(pose: np.ndarray, start: int, metres: float, degrees: float):
    """The first frame from ``start`` on at which a reference pose series rests.

    From that frame to the end the pose stays within ``metres`` and ``degrees``
    of the last frame's; None when that leaves no frame before the last.
    """
    moved = np.linalg.norm(pose[:, :3] - pose[-1, :3], axis=1)
    turned = np.degrees(
        (_rotation(pose[:, 3:]) * _rotation(pose[-1, 3:]).inv()).magnitude()
    )
    moving = np.flatnonzero((moved > metres) | (turned > degrees))
    frame = max(start, int(moving[-1]) + 1) if len(moving) else start
    return frame if frame < len(pose) - 1 else None


def _normals(probe, frame: int, points: np.ndarray, parts) -> np.ndarray:
    """The object's outward surface normals (N, 3) at points on it.

    The gradient of the distance to the object's parts at a demo frame.
    """
    step = 0.002
    offsets = step * np.concatenate([np.eye(3), -np.eye(3)])
    samples = (points[:, None] + offsets).reshape(-1, 3)
    distance = probe.distances(frame, samples)[0][:, parts].min(axis=1).reshape(-1, 6)
    normal = distance[:, :3] - distance[:, 3:]
    return normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)


def _pinch(normals: np.ndarray, touching: np.ndarray, opposed: float):
    """The two gripping fingertips with the object most between them.

    The pair whose places on the object have the most opposed surface normals,
    (5,) bool; None when no pair is ``opposed`` (or it is all that grip).
    """
    fingers = np.flatnonzero(touching)
    pairs = list(combinations(fingers.tolist(), 2))
    if len(fingers) <= 2:
        return None
    against = np.array([-normals[i] @ normals[j] for i, j in pairs])
    if against.max() < opposed:
        return None
    pinch = np.zeros(len(touching), dtype=bool)
    pinch[list(pairs[int(against.argmax())])] = True
    return pinch


def _prop(phase_pose, grip, points, normals, touching, test):
    """The gripping fingertip that the object falls against when it is alone.

    Args:
        phase_pose: The object's reference poses (T, 7).
        grip: The frame of the grip.
        points: The fingertips' places on the object at that frame (5, 3).
        normals: The object's surface normals there (5, 3).
        touching: Which fingertips grip (5,).
        test: :func:`alone_test`'s result for the object, the disturbed worlds
            only: when it is lost (W,), its pose then (W, 7), the frame (W,).

    Returns:
        (5,) bool with the fingertip that the object's surface comes at most
        straight, and how straight (the cosine, in three draws of four; 0 when
        the object falls in too few draws to tell). None without a grip.
    """
    lost, pose, then = test
    falls = np.flatnonzero(np.isfinite(lost))
    fingers = np.flatnonzero(touching)
    if not len(fingers):
        return None, 0.0
    score = np.zeros(len(fingers))
    if len(falls) >= max(3, 0.75 * len(lost)):
        back = _rotation(phase_pose[grip, 3:]).inv()
        local = back.apply(points[fingers] - phase_pose[grip, :3])
        normal = back.apply(normals[fingers])
        cosines = []
        for world in falls:
            reference = phase_pose[then[world]]
            turn = _rotation(reference[3:])
            moved = (
                _rotation(pose[world, 3:]).apply(local)
                + pose[world, :3]
                - turn.apply(local)
                - reference[:3]
            )
            length = np.maximum(np.linalg.norm(moved, axis=1), 1e-9)
            cosines.append((moved * turn.apply(normal)).sum(axis=1) / length)
        score = np.percentile(np.array(cosines), 25, axis=0)
    prop = np.zeros(len(touching), dtype=bool)
    prop[fingers[int(score.argmax())]] = True
    return prop, float(score.max())


def _cloud(scene, number: int, frame: int) -> np.ndarray:
    """World points (N, 3) that span an object's collision shape at a demo frame."""
    model = scene.model
    data = mujoco.MjData(model)
    data.qpos[:] = scene.qpos[frame]
    mujoco.mj_kinematics(model, data)
    corners = np.array(list(product((-1.0, 1.0), repeat=3)))
    points = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in scene.objects[number]["bodies"]:
            continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh]
            local = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
        else:
            local = model.geom_aabb[geom, :3] + model.geom_aabb[geom, 3:] * corners
        mat = data.geom_xmat[geom].reshape(3, 3)
        points.append(data.geom_xpos[geom] + local @ mat.T)
    return np.concatenate(points)


def _lean(scene, targets: list[dict], phase: _Phase) -> bool:
    """Lean an object's reference towards where the human hand goes, and prop it.

    The object's poses in ``scene.qpos`` turn about the lowest point below
    the object's middle, towards the human fingertips' place at the clip's
    end, by ``LEAN_DEG``: eased in over ``LEAN_S`` before the
    grip's frame (the gripping human hand's targets lean with it) and kept to
    the end. The prop is the fingertip that ends nearest to the side of the
    leaning object that faces the hand, at its place there
    (``phase.keeps["prop"]``, ``phase.place``).

    Returns:
        False (and nothing is changed) when the hand ends above the object.
    """
    pose = scene.qpos[:, phase.address : phase.address + 7]
    grip, hand = phase.grip, scene.active[phase.hand]
    last = len(pose) - 1
    human = scene.human[hand.side]["tips"][last]
    back = _rotation(pose[grip, 3:]).inv()
    cloud = back.apply(_cloud(scene, phase.number, grip) - pose[grip, :3])
    final = _rotation(pose[last, 3:]).apply(cloud) + pose[last, :3]
    away = human.mean(axis=0) - final.mean(axis=0)
    away[2] = 0.0
    if np.linalg.norm(away) < 0.03:
        return False
    away /= np.linalg.norm(away)
    axis = np.cross([0.0, 0.0, 1.0], away)
    start = max(grip - int(round(LEAN_S * scene.rate_hz)), 0)
    for frame in range(start, len(pose)):
        turn = _rotation(pose[frame, 3:])
        world = turn.apply(cloud) + pose[frame, :3]
        pivot = np.r_[world[:, :2].mean(axis=0), world[:, 2].min()]
        share = min((frame - start) / max(grip - start, 1), 1.0)
        tilt = Rotation.from_rotvec(np.radians(LEAN_DEG) * share * axis)
        move = functools.partial(_carried, tilt, pivot, pivot)
        quat = (tilt * turn).as_quat(scalar_first=True)
        pose[frame, 3:] = quat if quat @ pose[frame, 3:] >= 0 else -quat
        pose[frame, :3] = move(pose[frame, :3])
        if frame == grip:
            phase.points = move(phase.points)
            phase.joints = move(phase.joints.reshape(-1, 3)).reshape(5, 2, 3)
        if frame <= grip:
            target = dict(targets[frame][hand.side])
            target.update(
                wrist_pos=move(target["wrist_pos"]),
                wrist_mat=tilt.as_matrix() @ target["wrist_mat"],
                wrist_quat=(tilt * _rotation(target["wrist_quat"])).as_quat(
                    scalar_first=True
                ),
                tips=move(target["tips"]),
                joints=move(target["joints"].reshape(-1, 3)).reshape(5, 2, 3),
            )
            targets[frame] = {**targets[frame], hand.side: target}
    # The prop: along the leaning object, on the side that faces the hand,
    # the place that a human fingertip ends nearest to.
    probe = h2r_reference.Probe(scene, reach=1.0)
    parts = probe.parts_of_object[phase.number]
    there = _rotation(pose[last, 3:])
    leaning = there.apply(cloud) + pose[last, :3]
    order = np.argsort(leaning[:, 2])
    fifth = max(len(order) // 5, 1)
    foot, top = (
        leaning[order[:fifth]].mean(axis=0),
        leaning[order[-fifth:]].mean(axis=0),
    )
    nearest = None
    for share in (0.4, 0.55, 0.7, 0.85):
        query = foot + share * (top - foot) + 0.3 * away
        distance, point = probe.distances(last, query[None])
        point = point[0, parts[distance[0, parts].argmin()]]
        gaps = np.linalg.norm(human - point, axis=1)
        if nearest is None or gaps.min() < nearest[0]:
            nearest = (gaps.min(), int(gaps.argmin()), point)
    prop = np.zeros(5, dtype=bool)
    prop[nearest[1]] = True
    phase.keeps["prop"] = prop
    turn = _rotation(pose[grip, 3:]) * there.inv()
    phase.place = turn.apply(nearest[2] - pose[last, :3]) + pose[grip, :3]
    return True


def _carried(change: Rotation, origin: np.ndarray, to: np.ndarray, points):
    """Points turned by ``change`` about ``origin``, which goes to ``to``."""
    return change.apply(points - origin) + to


def _apply(
    scene, targets: list[dict], phases: list[_Phase], weights, frozen=None
) -> list:
    """The targets with fingertips kept at their grip places by ``weights``.

    ``weights[p]`` (frames of phase p, 5) says how much each fingertip stays
    (0: with the human hand; 1: on the object). A fingertip that stays alone
    is the prop: at the prop's place, touching without pressing.
    ``frozen[p]`` is an index into phase p's frames: further from the grip
    than that frame the whole hand stays as it is there, carried with the
    object (-1 or the number of frames: as it is in the grip). The input is
    not changed.
    """
    frozen = frozen or {}
    out = list(targets)
    for number, (phase, weight) in enumerate(zip(phases, weights, strict=True)):
        side = scene.active[phase.hand].side
        pose = scene.qpos[:, phase.address : phase.address + 7]
        grip = targets[phase.grip][side]
        count, anchor = len(phase.frames), frozen.get(number)
        order = range(count) if phase.kind == "end" else reversed(range(count))
        for index in order:
            frame, w = int(phase.frames[index]), weight[index]
            stays = anchor is not None and (
                index > anchor if phase.kind == "end" else index < anchor
            )
            if not stays and not w.any():
                continue
            # Points move with the object's reference from the frame they are of.
            source = phase.grip
            if stays and anchor not in (-1, count):
                source = int(phase.frames[anchor])
            change = _rotation(pose[frame, 3:]) * _rotation(pose[source, 3:]).inv()
            carried = functools.partial(
                _carried, change, pose[source, :3], pose[frame, :3]
            )
            target = dict(out[frame][side])
            if stays:
                held = out[source][side]
                if source == phase.grip:
                    on = phase.touching
                    held = {
                        **grip,
                        "tips": np.where(on[:, None], phase.points, grip["tips"]),
                        "pull": np.where(on, 1.0, grip["pull"]),
                    }
                target.pop("keep", None)
                target.update(
                    {
                        key: held[key]
                        for key in ("pull", "force", "keep")
                        if key in held
                    },
                    wrist_pos=carried(held["wrist_pos"]),
                    wrist_mat=change.as_matrix() @ held["wrist_mat"],
                    wrist_quat=(change * _rotation(held["wrist_quat"])).as_quat(
                        scalar_first=True
                    ),
                    tips=carried(held["tips"]),
                    joints=carried(held["joints"].reshape(-1, 3)).reshape(5, 2, 3),
                )
            else:
                points, shape = phase.points, w
                force = np.maximum(target["force"], phase.force)
                if (w > 0).sum() == 1:
                    # It would push over what leans on it; and at a place of
                    # its own the finger's shape is not the grip's.
                    force = np.zeros(5)
                    if phase.place is not None:
                        points = np.where(w[:, None] > 0, phase.place, points)
                        shape = np.zeros(5)
                joints = carried(phase.joints.reshape(-1, 3)).reshape(5, 2, 3)
                target["tips"] = target["tips"] + w[:, None] * (
                    carried(points) - target["tips"]
                )
                target["joints"] = target["joints"] + shape[:, None, None] * (
                    joints - target["joints"]
                )
                target["pull"] = np.maximum(target["pull"], w)
                target["force"] = np.where(w > 0, force, target["force"])
                target["keep"] = 1.0 + (KEEP_WEIGHT - 1.0) * w
            out[frame] = {**out[frame], side: target}
    return out


def _measure(scene, config, targets: list[dict], phases: list[_Phase]) -> list:
    """The hand measures of the fit to targets, per phase.

    Returns:
        Per phase, over its frames: the bench's hand measures (F, 3) of the
        fit against the human hand, and how far the fit's staying fingertips
        are from their places (F,).
    """
    rows = np.stack(list(h2r_reference.fit_pass(scene, config, targets)))
    errors = scene.hand_errors(rows)
    data = mujoco.MjData(scene.model)
    out = []
    for phase in phases:
        hand = scene.active[phase.hand]
        off = np.zeros(len(phase.frames))
        for index, frame in enumerate(phase.frames):
            target = targets[frame][hand.side]
            keep = target.get("keep", np.ones(5)) > 1.0
            if keep.any():
                data.qpos[:] = scene.qpos[frame]
                scene.set_robot(data, rows[frame])
                mujoco.mj_kinematics(scene.model, data)
                gap = scene.fingertips(data, hand) - target["tips"]
                off[index] = np.linalg.norm(gap, axis=1)[keep].max()
        out.append((errors[hand.side][:, phase.frames].T, off))
    return out


def hold_targets(
    task_dir: str | Path,
    scene: h2r_reference.Scene,
    config: h2r_reference.ReferenceConfig,
    targets: list[dict],
    contact: dict,
    hold: HoldConfig | None = None,
    num_threads: int = 4,
) -> dict:
    """Edit the human targets so that the hand keeps hold of what cannot stand.

    Args:
        task_dir: The task directory.
        scene: The task.
        config: The reference's settings.
        targets: The human targets of every frame (h2r_reference.human_targets);
            edited in place where a hand holds on.
        contact: The human fingertips' object distances; edited likewise.
        hold: Settings.
        num_threads: Threads of the test worlds.

    Returns:
        A report: per object and phase the test's result and what was done.
    """
    hold = hold or HoldConfig()
    report: dict = {"config": asdict(hold), "objects": {}, "changed": False}
    hands = scene.active
    frames, dt = len(scene.time_s), 1.0 / scene.rate_hz
    free = [n for n, obj in enumerate(scene.objects) if obj["joint"] is not None]
    if not free or not hands:
        return report

    # Every human fingertip's distance to every object and its nearest point.
    probe = h2r_reference.Probe(scene, reach=max(0.05, 2 * TOUCH_M))
    tips = np.stack([scene.human[hand.side]["tips"] for hand in hands], axis=1)
    distance = np.full((len(scene.objects), frames, len(hands), 5), probe.reach)
    surface = np.zeros((len(scene.objects), frames, len(hands), 5, 3))
    for frame in range(frames):
        near, point = probe.distances(frame, tips[frame].reshape(-1, 3))
        for number, parts in enumerate(probe.parts_of_object):
            if len(parts):
                part = near[:, parts].argmin(axis=1)
                rows = np.arange(len(near))
                distance[number, frame] = near[rows, parts[part]].reshape(-1, 5)
                surface[number, frame] = point[rows, parts[part]].reshape(-1, 5, 3)
    touch = distance < TOUCH_M
    # How firmly a hand grips: its fingertips' nearness to the object, summed.
    firm = np.clip((TOUCH_M - distance) / (TOUCH_M - config.contact_on), 0.0, 1.0).sum(
        axis=-1
    )

    def phase(kind, number, hand, grip, span, test):
        side = hands[hand].side
        address = int(scene.model.jnt_qposadr[scene.objects[number]["joint"]])
        touching = touch[number, grip, hand]
        points = surface[number, grip, hand]
        normals = _normals(probe, grip, points, probe.parts_of_object[number])
        prop, straight = _prop(
            scene.qpos[:, address : address + 7], grip, points, normals, touching, test
        )
        # Before the first grip one fingertip props what falls against it by
        # itself; after the last grip the object is leaned against one.
        falls_on = kind == "start" and straight >= OPPOSED and touching.sum() > 1
        keeps = {
            "grip": touching,
            "pinch": _pinch(normals, touching, OPPOSED),
            "prop": prop if falls_on else None,
        }
        return _Phase(
            kind=kind,
            name=scene.objects[number]["name"],
            number=number,
            index=free.index(number),
            hand=hand,
            address=address,
            grip=grip,
            frames=span,
            touching=touching,
            keeps={name: keep for name, keep in keeps.items() if keep is not None},
            place=None,
            points=points,
            joints=targets[grip][side]["joints"],
            force=targets[grip][side]["force"],
            lost=test[0],
        )

    phases: list[_Phase] = []
    for index, number in enumerate(free):
        obj = scene.objects[number]
        entry = report["objects"][obj["name"]] = {}
        on = contact["reach"][:, :, number] < TOUCH_M
        runs = [(run, h) for h in range(len(hands)) for run in _runs(on[:, h], BRUSH)]
        if not runs:
            continue
        # The grip that is kept: the first (last) frame of the first (last)
        # contact at which the hand grips nearly as firmly as it does in that
        # contact's first (last) half second.
        near = max(int(round(0.5 * scene.rate_hz)), 1)
        first, hand = min(runs, key=lambda item: item[0][0])
        grips = firm[number, first[0] : first[1], hand]
        if first[0] > 0 and grips.max() > 0:
            grip = first[0] + int(np.argmax(grips >= 0.9 * grips[:near].max()))
            # Until the human hand is on it, the object should stay where it
            # stands: measured against its first pose. A reference that is
            # moved before the hand is found on the object (a hand the data
            # sees late, a round bowl turned by its tracker) leaves an object
            # that stands, and no hold brings the two together.
            window = min(first[0] * dt + SLACK_S, WATCH_S)
            test = alone_test(task_dir, scene, 0, window, 0, num_threads, until=0)
            test = [values[index, 1:] for values in test]
            falls = float((test[0] <= window).mean())
            entry["start"] = {"grip_frame": grip, "falls": falls, "action": None}
            if falls >= FALL_SHARE:
                span = np.arange(grip)
                phases.append(phase("start", number, hand, grip, span, test))
        # After the human hand is off it, from where its reference rests.
        last, hand = max(runs, key=lambda item: item[0][1])
        grips = firm[number, last[0] : last[1], hand]
        address = int(scene.model.jnt_qposadr[obj["joint"]])
        rest = _rest(
            scene.qpos[:, address : address + 7],
            last[1],
            LOST_M / 2,
            LOST_DEG / 2,
        )
        if rest is not None and grips.max() > 0:
            firmly = np.flatnonzero(grips >= 0.9 * grips[-near:].max())
            grip = last[0] + int(firmly[-1])
            window = min((frames - rest) * dt, WATCH_S)
            test = alone_test(
                task_dir, scene, rest, window, 1, num_threads, settle=SETTLE_S
            )
            test = [values[index, 1:] for values in test]
            falls = float((test[0] <= window).mean())
            entry["end"] = {
                "grip_frame": grip,
                "human_off_frame": int(last[1]),
                "rest_frame": rest,
                "falls": falls,
                "action": None,
            }
            if falls >= FALL_SHARE:
                span = np.arange(grip + 1, frames)
                phases.append(phase("end", number, hand, grip, span, test))
    if not phases:
        return report

    limits = hold.limit * BENCH_HAND_LIMITS
    kinds = ("grip", "pinch", "prop")
    none, prop = len(kinds), kinds.index("prop")

    def allowed() -> tuple[list, list]:
        """What the hand limits allow to stay, per phase.

        Returns:
            Per phase: over its frames the first of grip, pinch and prop whose
            fit is within the limits with its fingertips at their places
            (their number: none), never more fingers further from the grip;
            and the largest measures of every fit, for the report.
        """
        level = [np.full(len(item.frames), none) for item in phases]
        fits = [{} for _ in phases]
        for row in reversed(range(none)):
            keep = [item.keeps.get(kinds[row]) for item in phases]
            if all(k is None for k in keep):
                continue
            weights = [
                np.tile(
                    np.zeros(5) if k is None else k.astype(float), (len(p.frames), 1)
                )
                for p, k in zip(phases, keep, strict=True)
            ]
            trial = _apply(scene, targets, phases, weights)
            measured = _measure(scene, config, trial, phases)
            for number, (errors, off) in enumerate(measured):
                if keep[number] is None:
                    continue
                inside = (errors <= limits).all(axis=1) & (off <= OFF_M)
                level[number][inside] = row
                fits[number][f"fit_{kinds[row]}"] = {
                    "fingers": [
                        h2r_reference.FINGERS[k] for k in np.flatnonzero(keep[number])
                    ],
                    "fingertip_cm": float(100 * errors[:, 0].max()),
                    "wrist_cm": float(100 * errors[:, 1].max()),
                    "wrist_deg": float(errors[:, 2].max()),
                    "off_mm": float(1000 * off.max()),
                }
        level = [
            np.maximum.accumulate(lv)
            if item.kind == "end"
            else np.maximum.accumulate(lv[::-1])[::-1]
            for item, lv in zip(phases, level, strict=True)
        ]
        return level, fits

    def state(item: _Phase) -> tuple:
        """What leaning an object changes, to put it back."""
        side = hands[item.hand].side
        return (
            scene.qpos[:, item.address : item.address + 7].copy(),
            [target[side] for target in targets],
            (item.points, item.joints, item.place),
            dict(item.keeps),
        )

    def restore(item: _Phase, saved: tuple) -> None:
        side = hands[item.hand].side
        scene.qpos[:, item.address : item.address + 7] = saved[0]
        for frame, target in enumerate(saved[1]):
            targets[frame] = {**targets[frame], side: target}
        item.points, item.joints, item.place = saved[2]
        item.keeps = dict(saved[3])

    def staying(item: _Phase, level: np.ndarray, anchor: int | None) -> np.ndarray:
        """How much each fingertip stays over a phase's frames (see _apply)."""
        count, level = len(item.frames), level.copy()
        if anchor is not None and 0 <= anchor < count:
            # Nothing is let go of where the hand stays as it is.
            further = np.arange(count) > anchor
            if item.kind == "start":
                further = np.arange(count) < anchor
            level[further] = level[anchor]
        weight = np.zeros((count, 5))
        for row, kind in enumerate(kinds):
            if kind in item.keeps:
                weight[level == row] = item.keeps[kind]
        # A fingertip eases off before it has to follow the human hand again
        # and on after it may stay (not at the grip's end of the phase).
        ease = EASE
        near = np.ones((ease, 5))
        if item.kind == "start":
            padded = np.concatenate([np.repeat(weight[:1], ease, 0), weight, near])
        else:
            padded = np.concatenate([near, weight, np.repeat(weight[-1:], ease, 0)])
        eased = weight.copy()
        for shift in range(-ease, ease + 1):
            moved = padded[ease + shift : ease + shift + count]
            eased = np.minimum(eased, moved + abs(shift) / ease)
        return np.ones_like(eased) if anchor in (-1, count) else eased

    def stays(item: _Phase, level: np.ndarray, anchor: int, entry: dict) -> bool:
        """Whether the hand that stays as it is keeps within ``stay`` of the limits.

        The hand as it is at frame ``anchor`` of the phase (see _apply), fitted
        over the frames further from the grip; its largest measures go into
        the report.
        """
        count = len(item.frames)
        further = np.arange(count) > anchor
        if item.kind == "start":
            further = np.arange(count) < anchor
        if hold.stay <= 0 or not further.any():
            return False
        trial = _apply(
            scene, targets, [item], [staying(item, level, anchor)], {0: anchor}
        )
        errors = _measure(scene, config, trial, [item])[0][0][further]
        entry["fit_stay"] = {
            "fingertip_cm": float(100 * errors[:, 0].max()),
            "wrist_cm": float(100 * errors[:, 1].max()),
            "wrist_deg": float(errors[:, 2].max()),
        }
        return bool((errors <= hold.stay * BENCH_HAND_LIMITS).all())

    levels, fits = allowed()
    actions: list = [None] * len(phases)
    # Phases in which the whole hand stays as it is: as it is at this
    # frame of the phase (see _apply).
    frozen: dict[int, int] = {}
    for number, item in enumerate(phases):
        entry = report["objects"][item.name][item.kind]
        entry.update(fits[number])
        level = levels[number]
        if item.kind == "start":
            # The hand may hold from frame ``begin`` on; until then the object
            # is alone.
            begin = int(np.argmax(level < none)) if (level < none).any() else len(level)
            actions[number] = "held from the first frame"
            if begin > 0:
                lasts = float((item.lost >= begin * dt).mean())
                entry.update(hand_limits_allow_s=begin * dt, alone_lasts=lasts)
                actions[number] = "held from when the hand limits allow"
                if lasts < ODDS and stays(item, level, begin, entry):
                    frozen[number] = begin
                    actions[number] = "held from the first frame, up to the hand limits"
            continue
        actions[number] = "held to the end"
        if not (level == none).any():
            continue
        # The hand would have to let go: the object's reference leaned against
        # a prop instead, when the prop may stay to the end.
        upright, leaning = state(item), None
        if _lean(scene, targets, item):
            leaned, leaned_fits = allowed()
            leaning = (state(item), leaned[number], leaned_fits[number])
            restore(item, upright)
        if leaning is None or (leaning[1] == none).any():
            frame = int(item.frames[int(np.argmax(level == none))])
            window = min((frames - 1 - frame) * dt + SLACK_S, WATCH_S)
            lost = alone_test(
                task_dir, scene, frame, window, 2, num_threads, None, SETTLE_S
            )
            lasts = float((lost[0][item.index, 1:] > window).mean())
            entry.update(hand_limits_reached_s=frame * dt, alone_lasts=lasts)
            actions[number] = "held to the hand limits, then let go"
            if lasts >= ODDS:
                continue
            # The hand stays as it is when the limits are reached: on the
            # leaning object when the prop holds it by then.
            reached = int(np.argmax(leaning[1] == none)) if leaning else 0
            leans = reached > 0 and leaning[1][reached - 1] == prop
            anchor = reached - 1 if leans else int(np.argmax(level == none)) - 1
            if leans:
                restore(item, leaning[0])
            if not stays(item, leaning[1] if leans else level, anchor, entry):
                restore(item, upright)
                continue
            frozen[number] = anchor
            actions[number] = "held to the end, up to the hand limits"
            if not leans:
                continue
        restore(item, leaning[0])
        levels[number] = leaning[1]
        entry.update(leaning[2], leans_deg=LEAN_DEG)

    weights = []
    for number, item in enumerate(phases):
        entry = report["objects"][item.name][item.kind]
        weights.append(staying(item, levels[number], frozen.get(number)))
        entry.update(
            action=actions[number],
            held_s={
                kind: float(dt * (levels[number] == row).sum())
                for row, kind in enumerate(kinds)
            },
            alone_lost_after_s=_finite(np.median(item.lost)),
        )

    edited = _apply(scene, targets, phases, weights, frozen)
    targets[:] = edited
    # The human contact the reference goes by: a staying fingertip touches.
    reach = contact["reach"]
    for number, (item, weight) in enumerate(zip(phases, weights, strict=True)):
        for frame, w in zip(item.frames, weight, strict=True):
            kept = w > 0.5
            if not kept.any():
                continue
            report["changed"] = True
            for name in ("distance", "scored"):
                values = contact[name][frame, item.hand]
                held = contact[name][item.grip, item.hand]
                contact[name][frame, item.hand] = (
                    held
                    if frozen.get(number) in (-1, len(item.frames))
                    else np.where(kept, np.minimum(values, 0.0), values)
                )
            reach[frame, item.hand, item.number] = min(
                reach[frame, item.hand, item.number],
                reach[item.grip, item.hand, item.number],
            )
    return report
