# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SPIDER's sampling MPC as a closed-loop controller of DexRetargetBench.

The bench's ``h2r-bench evaluate-server`` owns the physics. This controller
connects to its socket, proposes the initial robot pose, and at every control
tick reads the true state of every episode (one per evaluation seed, in
lockstep), plans from that state in a batch of planner worlds, and sends the
joint targets of the first step of the plan. Physics waits for the controller,
so planning is not bound to real time.

The plan is a residual on the reference's servo-compensated targets
(``robot_targets`` of ``reference.npz``, written by
``spider.preprocess.h2r_reference``): per pose joint (a free wrist) 3 position
[m] and 3 rotation-vector [rad] residuals, per scalar joint one [rad]. A zero
residual is the kinematic replay. SPIDER samples the residual at knots, rolls
the samples out in the planner worlds (``simulator=mjbatch``: ``mujoco.batch``,
``simulator=unisim``: UniSim), weighs them by SPIDER's tracking reward, and
warm-starts the next tick with the shifted plan. One idea is added to SPIDER's
reward: the hand is held to its places on the object it touches, wherever the
object now is, so that it stays on an object that has left its path
(``tip_rew_scale``: the fingertips; ``contact_rew_scale``: the points where
the reference's hand touches, see :class:`Contacts`). ``simulator=none`` sends
the reference's targets unchanged.

With an offline plan of the task (``plan_h2r.py``; ``plan_dir=`` or
``plan_root=``) the plan's targets take the place of the reference's: a plan
whose rehearsals all passed is sent as it is, one that passes the bench's
rules in its own run is tracked closed loop (the residual added to the plan's
targets, the reward tracking the plan's own states), and for one that fails
them the build's record says whether to track it or to plan online with the
``fallback`` settings.

Every episode plans in its own process with its own planner worlds and CPUs.
A task whose reference is not given (or not found) gets it built before the
controller connects (``spider.preprocess.h2r_reference``), so a case can be
evaluated from its task directory alone. The settings are in
``config/h2r.yaml``; ``+override=NAME`` lays a recipe of ``config/override``
over them (``h2r_set1``: plan ahead, then replay or track; ``h2r_set3``:
online only; ``h2r_set3_loop``: online with a loop on the targets), and
``key=value`` arguments override both.

Examples:
    # the bench's server waits on SOCKET for a controller of this task; the
    # reference is built at start, in OUT/reference
    python examples/run_h2r.py --socket SOCKET --task TASK_DIR \
        +override=h2r_set3 output_dir=OUT
    # as the command of ``h2r-bench evaluate-suite --controller-command``
    python examples/run_h2r.py --socket {socket} --case {case_id} \
        --method {method} --task {task} +override=h2r_set3 output_root=OUT
    # with a reference built beforehand and the offline plan PLAN_DIR/plan.npz:
    # replayed, or tracked closed loop
    python examples/run_h2r.py --socket SOCKET --task TASK_DIR +override=h2r_set1 \
        reference_dir=REFERENCE_DIR plan_dir=PLAN_DIR output_dir=OUT
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import multiprocessing
import os
import socket
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import h2r_io
import loguru
import mujoco
import numpy as np
from h2r_io import client
from h2r_io.robot import POSE_UNIT
from omegaconf import OmegaConf

from spider.simulators.h2r_loop import InnerLoop, loop_settings

if TYPE_CHECKING:
    from spider.simulators.h2r import PlannerWorlds

# The simulator backends by the value of ``simulator``: the module whose
# ``Worlds`` class the planner's worlds are made of. This is the one place a
# backend is added; its class provides ``spider.simulators.h2r.PlannerWorlds``.
# ("none" is no backend: no planner, the targets are replayed.)
SIMULATORS = {
    "mjbatch": "spider.simulators.h2r",  # SPIDER's own worlds on mujoco.batch
    "unisim": "spider.simulators.h2r_unisim",  # UniSim, the benchmark's engine
}
# The motion of a reference that a loop's set-points are made along.
LOOP_MOTION = "robot_followed"
# The stiff proposal: its damping is the stiffness multiplier to this power
# (0.5 keeps the damping ratio), and its own search takes this many
# iterations per proposal.
GAIN_DAMPING = 0.5
GAIN_STIFF_ITERATIONS = 2


def loop_motion(arrays, path: Path) -> str:
    """The name of the motion in a reference that a loop's set-points follow.

    A reference without it is refused: another motion in its place would be
    another controller without a word.
    """
    if LOOP_MOTION not in arrays:
        raise ValueError(
            f"{path} has no {LOOP_MOTION}, which a loop on the targets needs: "
            f"build the reference again with this tree"
        )
    return LOOP_MOTION


def check_worlds(settings: dict) -> None:
    """Refuse, before a run starts, planner worlds that this run cannot have.

    ``simulator`` is mjbatch, unisim or none, and only the mjbatch worlds can
    leave out a hand that takes no part in the task (the others would fail
    when they are made).
    """
    simulator = settings["simulator"]
    if simulator not in (*SIMULATORS, "none"):
        raise ValueError(f"simulator is mjbatch, unisim or none, got {simulator!r}")
    if simulator in ("mjbatch", "none"):
        return
    if not settings["planner_idle_hand"]:
        raise ValueError(
            "planner_idle_hand=false: only with simulator=mjbatch (the worlds of "
            f"simulator={simulator} do not have it)"
        )


def check_loop(settings: dict, reference: Path | None = None) -> None:
    """Refuse a loop on the targets that this run cannot have, before it starts.

    A given reference must hold the motion the loop's set-points follow
    (``robot_followed``), and with a loop the stiff proposal's wrists are at
    most twice as stiff as the loop makes them (``gain_wrist`` up to 2).
    """
    if loop_settings(settings, 1.0) is None:  # no loop is asked for
        return
    wrist = float(settings["gain_wrist"])
    if wrist > 2.0:
        # With a loop the multiplier is of the loop's gains; much stiffer on
        # top of a loop, the planner worlds become unstable.
        raise ValueError(
            "the stiff proposal with a loop on the targets (inner_hz) takes "
            f"gain_wrist up to 2 (asked: gain_wrist={wrist:g})"
        )
    if reference is not None:
        with np.load(reference) as data:
            loop_motion(data.files, reference)


# Settings a fallback cannot change: where things are, what a plan is, and what
# is fixed before it is known whether the plan is used.
FALLBACK_REFUSED = (
    "simulator",
    "task_dir",
    "suite_dir",
    "reference_dir",
    "reference_root",
    "reference_workers",
    "reference",
    "plan_dir",
    "plan_root",
    "output_dir",
    "output_root",
    "ctrl_dt",
    "target_phase",
    "fallback",
    "rehearse",
    "build",
)


def worlds_class(simulator: str) -> type[PlannerWorlds]:
    """The ``Worlds`` class of a ``simulator`` setting (``none``: mjbatch's)."""
    name = "mjbatch" if simulator == "none" else simulator
    if name not in SIMULATORS:
        raise ValueError(f"simulator is mjbatch, unisim or none, got {simulator!r}")
    return importlib.import_module(SIMULATORS[name]).Worlds


# Terms of the tracking error, as logged for executed states and predictions.
TERMS = ("object_pos", "object_rot", "hinge", "wrist_pos", "wrist_rot", "finger")


# --
# Quaternions (wxyz, as MuJoCo and the bench)
# --


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternions, broadcasting.

    The formula of :func:`spider.math.mul_quat`, term by term, in NumPy.
    """
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_conj(quat: np.ndarray) -> np.ndarray:
    """Conjugate of wxyz quaternions."""
    return quat * np.array([1.0, -1.0, -1.0, -1.0])


def quat_to_rotvec(quat: np.ndarray) -> np.ndarray:
    """Rotation vectors of wxyz quaternions, by the shorter arc."""
    # q and -q are one rotation; the one with a positive scalar part turns by
    # at most pi.
    short = np.where(quat[..., :1] < 0.0, -quat, quat)
    scalar, vector = short[..., :1], short[..., 1:]
    sine = np.linalg.norm(vector, axis=-1, keepdims=True)  # sin(angle / 2)
    return vector * (2.0 * np.arctan2(sine, scalar) / np.maximum(sine, 1e-12))


def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    """Unit wxyz quaternions of rotation vectors."""
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    scale = np.where(angle > 1e-9, np.sin(0.5 * angle) / np.maximum(angle, 1e-12), 0.5)
    return np.concatenate([np.cos(0.5 * angle), rotvec * scale], axis=-1)


def quat_rotate(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Vectors of the frames of unit wxyz quaternions, in the world frame."""
    axis = quat[..., 1:]
    twice = 2.0 * np.cross(axis, vec)
    return vec + quat[..., :1] * twice + np.cross(axis, twice)


def quat_rotate_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """World-frame vectors in the frames of unit wxyz quaternions."""
    axis = -quat[..., 1:]
    twice = 2.0 * np.cross(axis, vec)
    return vec + quat[..., :1] * twice + np.cross(axis, twice)


# --
# The task's coordinates
# --


@dataclass
class Layout:
    """Where the bench's rows live in the task model, and the residual's layout.

    The bench's q layout (``robot_q``, targets) has one column per scalar joint
    and seven per pose joint; the residual has one and six. ``active`` marks the
    residual columns of the hands the task uses: the others get no noise.
    """

    nq: int
    nv: int
    width: int  # columns of a target row
    nu: int  # columns of a residual row
    joint_names: list[str]
    q_indices: np.ndarray  # (width,) qpos address of each q-layout column
    dq_indices: np.ndarray  # qvel address of each v-layout column
    scalar_cols: np.ndarray  # target columns of the scalar joints
    scalar_res: np.ndarray  # ... and their residual columns
    scalar_q: np.ndarray  # ... and their qpos addresses
    scalar_used: np.ndarray  # ... and whether they belong to a hand of the task
    scalar_low: np.ndarray  # ... and the range the bench clips their targets to
    scalar_high: np.ndarray
    pose_cols: np.ndarray  # first target column of each pose joint
    pose_res: np.ndarray  # ... and its first residual column
    pose_q: np.ndarray  # ... and its first qpos address
    pose_used: np.ndarray  # ... and whether it belongs to a hand of the task
    active: np.ndarray  # (nu,) residual columns of the task's hands
    object_q: np.ndarray  # qpos addresses of the object joints, in the bench's order
    object_dq: np.ndarray
    roots: list[tuple[str, int, int]]  # free object roots: body, qpos and qvel address
    quat_q: np.ndarray  # first qpos address of every quaternion of the model

    @classmethod
    def from_task(cls, task: h2r_io.Task, model: mujoco.MjModel) -> Layout:
        """Resolve the layout of ``task`` in its compiled scene ``model``."""
        semantics, objects = task.robot.semantics, task.object_binding
        roles = h2r_io.joint_roles(semantics)
        columns = h2r_io.joint_layout(semantics)  # in the order of joint_names
        q_indices, dq_indices, active = [], [], []
        scalar, pose = [], []
        for name, unit in zip(
            semantics["joint_names"], semantics["joint_units"], strict=True
        ):
            first = columns[name][0].start  # the joint's first target column
            joint = model.joint(name)
            q_adr = int(model.jnt_qposadr[joint.id])
            dof_adr = int(model.jnt_dofadr[joint.id])
            side = roles[name]["side"]
            used = side is None or side in task.hand_sides
            if unit == POSE_UNIT:
                if joint.type[0] != mujoco.mjtJoint.mjJNT_FREE:
                    raise ValueError(f"pose joint {name} is not a free joint")
                pose.append((first, len(active), q_adr, used))
                q_indices += range(q_adr, q_adr + 7)
                dq_indices += range(dof_adr, dof_adr + 6)
                active += [used] * 6
            else:
                low, high = -np.inf, np.inf
                for actuator in np.flatnonzero(model.actuator_trnid[:, 0] == joint.id):
                    if model.actuator_ctrllimited[actuator]:
                        low, high = model.actuator_ctrlrange[actuator]
                scalar.append((first, len(active), q_adr, used, low, high))
                q_indices.append(q_adr)
                dq_indices.append(dof_adr)
                active.append(used)
        object_joints = [model.joint(name) for name in objects["joints"].values()]
        roots = []
        for root in objects["roots"].values():
            joint = model.joint(root["joint"])
            if joint.type[0] != mujoco.mjtJoint.mjJNT_FREE or (
                model.body_parentid[joint.bodyid[0]] != 0
            ):
                raise ValueError(f"object root {root['joint']} is not a free body")
            if model.body(root["body"]).id != joint.bodyid[0]:
                raise ValueError(f"{root['joint']} does not carry {root['body']}")
            roots.append((root["body"], int(joint.qposadr[0]), int(joint.dofadr[0])))
        layout = cls(
            nq=model.nq,
            nv=model.nv,
            width=len(q_indices),
            nu=len(active),
            joint_names=list(semantics["joint_names"]),
            q_indices=np.array(q_indices),
            dq_indices=np.array(dq_indices),
            scalar_cols=np.array([s[0] for s in scalar], dtype=np.int64),
            scalar_res=np.array([s[1] for s in scalar], dtype=np.int64),
            scalar_q=np.array([s[2] for s in scalar], dtype=np.int64),
            scalar_used=np.array([s[3] for s in scalar], dtype=bool),
            scalar_low=np.array([s[4] for s in scalar], dtype=np.float64),
            scalar_high=np.array([s[5] for s in scalar], dtype=np.float64),
            pose_cols=np.array([p[0] for p in pose], dtype=np.int64),
            pose_res=np.array([p[1] for p in pose], dtype=np.int64),
            pose_q=np.array([p[2] for p in pose], dtype=np.int64),
            pose_used=np.array([p[3] for p in pose], dtype=bool),
            active=np.array(active),
            object_q=np.array([int(j.qposadr[0]) for j in object_joints], dtype=int),
            object_dq=np.array([int(j.dofadr[0]) for j in object_joints], dtype=int),
            roots=roots,
            quat_q=np.array(
                [
                    int(model.jnt_qposadr[j]) + (3 if model.jnt_type[j] == 0 else 0)
                    for j in range(model.njnt)
                    if model.jnt_type[j] in (0, 1)
                ],
                dtype=np.int64,
            ),
        )
        layout.check_complete(model)
        return layout

    def check_complete(self, model: mujoco.MjModel) -> None:
        """Every coordinate must be observed: the state is rebuilt whole."""
        seen = np.zeros(model.nq, dtype=bool)
        seen[self.q_indices] = True
        seen[self.object_q] = True
        for _, q_adr, _ in self.roots:
            seen[q_adr : q_adr + 7] = True
        missing = sorted(
            {model.joint(j).name for j in range(model.njnt)}
            - {
                model.joint(j).name
                for j in range(model.njnt)
                if seen[model.jnt_qposadr[j]]
            }
        )
        if missing:
            raise ValueError(
                f"joints of the task model that no observation covers: {missing}"
            )

    @property
    def bodies(self) -> list[str]:
        """Bodies whose states the frames must carry: the free object roots."""
        return [body for body, _, _ in self.roots]

    def state(self, frame: dict) -> tuple[np.ndarray, np.ndarray]:
        """``qpos`` and ``qvel`` of the task model from one episode's frame.

        A free object root is observed as its body's world pose and velocity
        (linear at the body origin, angular in the world frame); MuJoCo's free
        joint keeps the angular velocity in the body frame.
        """
        qpos, qvel = np.zeros(self.nq), np.zeros(self.nv)
        qpos[self.q_indices] = frame["robot_q"]
        qvel[self.dq_indices] = frame["robot_dq"]
        qpos[self.object_q] = frame["object_q"]
        qvel[self.object_dq] = frame["object_dq"]
        for body, q_adr, dof_adr in self.roots:
            state = np.asarray(frame["bodies"][body], dtype=np.float64)
            qpos[q_adr : q_adr + 7] = state[:7]
            qvel[dof_adr : dof_adr + 3] = state[7:10]
            qvel[dof_adr + 3 : dof_adr + 6] = quat_rotate_inverse(
                state[3:7], state[10:13]
            )
        return qpos, qvel

    def compose(self, targets: np.ndarray, residual: np.ndarray) -> np.ndarray:
        """Target rows (N, width) of reference targets (width,) and residuals (N, nu).

        Scalar targets stay within the range the bench clips them to.
        """
        out = np.repeat(targets[None], len(residual), axis=0)
        out[:, self.scalar_cols] = np.clip(
            out[:, self.scalar_cols] + residual[:, self.scalar_res],
            self.scalar_low,
            self.scalar_high,
        )
        for col, res in zip(self.pose_cols, self.pose_res, strict=True):
            out[:, col : col + 3] += residual[:, res : res + 3]
            out[:, col + 3 : col + 7] = quat_mul(
                targets[col + 3 : col + 7],
                rotvec_to_quat(residual[:, res + 3 : res + 6]),
            )
        return out

    def named(self, targets: np.ndarray) -> dict[str, float | list[float]]:
        """A target row as the protocol's named joint targets."""
        row, named = targets.tolist(), {}
        column = 0
        pose = set(self.pose_cols.tolist())
        for name in self.joint_names:
            if column in pose:
                named[name] = row[column : column + 7]
                column += 7
            else:
                named[name] = row[column]
                column += 1
        return named

    def per_column(self, position: float, rotation: float, joint: float) -> np.ndarray:
        """A residual row (nu,) with one value per kind of column."""
        row = np.zeros(self.nu)
        row[self.scalar_res] = joint
        for res in self.pose_res:
            row[res : res + 3] = position
            row[res + 3 : res + 6] = rotation
        return row


# --
# The reference on the control clock
# --


def resample(
    time_s: np.ndarray, rows: np.ndarray, quat_cols: np.ndarray, times: np.ndarray
) -> np.ndarray:
    """Rows (T, D) of a uniform clock at ``times`` (J,), held beyond its ends.

    Linear between frames; the quaternions starting at ``quat_cols`` are blended
    on the shorter arc and normalised.
    """
    position = np.clip((times - time_s[0]) / (time_s[1] - time_s[0]), 0, len(rows) - 1)
    position = np.round(position, 9)  # a time on a frame gives that frame exactly
    low = np.minimum(position.astype(np.int64), len(rows) - 2)
    alpha = (position - low)[:, None]
    first, second = rows[low], rows[low + 1]
    out = (1.0 - alpha) * first + alpha * second
    for col in quat_cols:
        a, b = first[:, col : col + 4], second[:, col : col + 4]
        b = np.where((a * b).sum(axis=-1, keepdims=True) < 0.0, -b, b)
        quat = (1.0 - alpha) * a + alpha * b
        out[:, col : col + 4] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    return out


class Reference:
    """``reference.npz`` of a task, resampled to the control clock.

    Row ``j`` belongs to control tick ``j`` (time ``j * ctrl_dt``): ``qpos[j]``
    and ``qvel[j]`` are where the scene should be at that time, and
    ``targets[j]`` is the target held over the period that starts there. The
    reference's targets are meant to be sent continuously, so a held target is
    the reference's at the fraction ``target_phase`` of its period (0.5: the
    middle). ``grip[j]`` is ``qpos[j]`` with the robot in the reference's grip
    pose (the touching pads pressed into the objects), ``contact[j]`` (H, 5)
    says which of the demonstration's fingertips touch an object (``touch[j]``:
    the same as weights, blended between demo frames), and
    ``fingertips[j]`` (H, 5, 3) and ``wrists[j]`` (H, 7) are the human hand
    the bench scores the robot's against. The rows go one horizon beyond the
    task's end, holding the last frame, so a clip may be shorter than the
    horizon.

    With a ``loop`` on the targets the rows of ``targets`` are its set-points.
    With an offline plan (``plan_path``) the plan's targets replace the
    reference's, and the states the plan went through replace ``qpos`` as what
    is tracked; ``demo_qpos`` stays the demonstration's.
    """

    def __init__(
        self,
        path: Path,
        layout: Layout,
        model: mujoco.MjModel,
        ctrl_dt: float,
        duration: float,
        horizon_steps: int,
        target_phase: float = 0.5,
        plan_path: Path | None = None,
        loop: InnerLoop | None = None,
    ):
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files}
        if [str(n) for n in data["joint_names"]] != layout.joint_names:
            raise ValueError(f"{path}: joint order differs from the task's")
        if data["qpos_ref"].shape[1] != layout.nq:
            raise ValueError(f"{path}: qpos_ref is not of the task's model")
        self.path = Path(path)
        self.hand_sides = [str(side) for side in data["hand_sides"]]
        self.initial_robot = np.asarray(data["initial_robot"], dtype=np.float64)
        self.num_ticks = int(np.ceil(duration / ctrl_dt - 1e-9))
        times = np.arange(self.num_ticks + horizon_steps + 1) * ctrl_dt
        time_s = np.asarray(data["time_s"], dtype=np.float64)
        self.targets = resample(
            time_s,
            data["robot_targets"],
            layout.pose_cols + 3,
            times + target_phase * ctrl_dt,
        )
        if loop is not None:
            # With a loop on the targets the rows sent are set-points of stiff
            # servos. The reference's targets are made for the server's soft
            # ones along a motion (robot_followed: its grip pose, low-passed):
            # the set-points that push as they do along that motion replace
            # them.
            motion = data[loop_motion(data, path)]
            quats = layout.pose_cols + 3
            at = times + target_phase * ctrl_dt
            self.targets = loop.setpoints(
                self.targets,
                resample(time_s, motion, quats, at),
                loop.velocity(
                    resample(time_s, motion, quats, at - 0.5 * ctrl_dt),
                    resample(time_s, motion, quats, at + 0.5 * ctrl_dt),
                    ctrl_dt,
                ),
            )
        if plan_path is not None:
            # The targets an offline plan (plan_h2r.py) sent at every control
            # tick replace the reference's: a zero residual replays that plan.
            with np.load(plan_path, allow_pickle=False) as archive:
                planned = archive["targets"]
                if not np.isclose(float(archive["ctrl_dt"]), ctrl_dt):
                    raise ValueError(f"{plan_path}: planned at another control period")
                # A plan made with a loop on the targets holds set-points of
                # that loop; one made without holds targets for the servos.
                made_with = {}
                if "loop" in archive.files:
                    made_with = json.loads(str(archive["loop"]))
            if made_with != ({} if loop is None else loop.settings):
                raise ValueError(
                    f"{plan_path}: planned with another loop on the targets "
                    f"({made_with or 'none'})"
                )
            rows = min(len(planned), len(self.targets))
            self.targets[:rows] = planned[:rows]
            self.targets[rows:] = planned[rows - 1]
        self.qpos = resample(time_s, data["qpos_ref"], layout.quat_q, times)
        self.demo_qpos = self.qpos  # what the bench scores against
        if plan_path is not None:
            # ... and the states that plan went through replace the reference
            # motion as what is tracked: a motion the physics has made, with
            # the objects where the hands could really hold them.
            with np.load(plan_path, allow_pickle=False) as archive:
                states = archive["qpos"]
            rows = min(len(states), len(self.qpos))
            self.qpos = self.qpos.copy()
            self.qpos[:rows] = states[:rows]
            self.qpos[rows:] = states[rows - 1]
        # The human hand as the bench scores it, and the robot's fingertip
        # points (None in a reference without them).
        count = len(self.hand_sides)
        self.fingertips = resample(
            time_s, data["fingertip_ref"].reshape(len(time_s), -1), [], times
        ).reshape(len(times), count, 5, 3)
        self.wrists = resample(
            time_s,
            data["wrist_ref"].reshape(len(time_s), -1),
            7 * np.arange(count) + 3,
            times,
        ).reshape(len(times), count, 7)
        self.tip_bodies = self.tip_points = None
        if "fingertip_bodies" in data:
            self.tip_bodies = [
                [str(b) for b in hand] for hand in data["fingertip_bodies"]
            ]
            self.tip_points = np.asarray(data["fingertip_points"], dtype=np.float64)
        self.qvel = np.zeros((len(times), layout.nv))
        for j in range(len(times) - 1):
            mujoco.mj_differentiatePos(
                model, self.qvel[j], ctrl_dt, self.qpos[j], self.qpos[j + 1]
            )
        # The grip pose: the reference with the touching pads pressed into the
        # objects, which is what the targets follow (None in a reference
        # without it).
        self.grip = None
        if "robot_grip" in data:
            self.grip = self.qpos.copy()
            self.grip[:, layout.q_indices] = resample(
                time_s, data["robot_grip"], layout.pose_cols + 3, times
            )
        # Where the demonstration's fingertips touch an object, (J, H, 5).
        frames = np.clip(
            np.round((times - time_s[0]) / (time_s[1] - time_s[0])).astype(np.int64),
            0,
            len(time_s) - 1,
        )
        self.contact = (
            np.asarray(data["contact_ref"], dtype=bool)[frames]
            if "contact_ref" in data
            else np.zeros((len(times), count, 5), dtype=bool)
        )
        self.touch = None
        if "contact_ref" in data:
            self.touch = resample(
                time_s, data["contact_ref"].reshape(len(time_s), -1), [], times
            ).reshape(len(times), count, 5)

    def sha256(self) -> str:
        """Hash of the reference file, the artifact this controller deploys."""
        return hashlib.sha256(self.path.read_bytes()).hexdigest()


# --
# SPIDER's tracking reward
# --


class Fingertips:
    """The fingertips of the task's hands, and where the reference has them.

    A fingertip is the last body of a finger: a body without children below a
    hand's wrist body. Its place is where the reference motion (``qpos_ref``)
    has it, or with ``grip`` the reference's grip pose (``robot_grip``: the
    touching pads pressed into the objects). Where the demonstration's
    fingertip touches an object (``contact_ref`` of the reference) that place
    is carried by the object: the reference fingertip in the frame of the
    nearest object body, at wherever that body is now. A hand tracked like
    this stays on an object that has left its path, instead of letting go of
    it to return to where the object should have been. ``free`` weighs the
    fingertips that do not touch against those that do (0: only touching
    fingertips count).
    """

    FINGERS = ("thumb", "index", "middle", "ring", "pinky")

    def __init__(
        self,
        task: h2r_io.Task,
        model: mujoco.MjModel,
        reference: Reference,
        grip: bool = False,
        free: float = 1.0,
    ):
        children = {int(parent) for parent in model.body_parentid[1:]}
        hands = task.robot.semantics["hands"]
        bodies = []
        for side in reference.hand_sides:
            wrist = model.body(hands[side]["wrist_body"]).id
            leaves = []
            for body in range(1, model.nbody):
                root = body
                while root not in (0, wrist):
                    root = int(model.body_parentid[root])
                if root == wrist and body != wrist and body not in children:
                    leaves.append(body)
            # In the order of the reference's contact flags, by name if named.
            named = [
                next((b for b in leaves if finger in model.body(b).name), None)
                for finger in self.FINGERS
            ]
            bodies += named if None not in named else leaves
        self.bodies = np.array(bodies, dtype=np.int64)
        self.parts = np.array(
            [model.body(name).id for name in task.object_binding["parts"].values()],
            dtype=np.int64,
        )
        rows, count = len(reference.qpos), len(self.bodies)
        self.world = np.zeros((rows, count, 3))  # the reference fingertips
        self.local = np.zeros((rows, count, 3))  # ... in their object body's frame
        self.part = np.zeros((rows, count), dtype=np.int64)  # ... and that body
        self.contact = np.zeros((rows, count), dtype=bool)
        if len(self.parts) and reference.contact[0].size == count:
            self.contact = reference.contact.reshape(rows, count)
        self.weight = np.where(self.contact, 1.0, free)  # of each fingertip's error
        scene = (
            reference.grip if grip and reference.grip is not None else reference.qpos
        )
        data = mujoco.MjData(model)
        for row in range(rows):
            data.qpos[:] = scene[row]
            mujoco.mj_kinematics(model, data)
            tips = data.xpos[self.bodies]
            self.world[row] = tips
            if len(self.parts):
                centres = data.xpos[self.parts]
                nearest = np.linalg.norm(tips[:, None] - centres[None], axis=-1).argmin(
                    1
                )
                self.part[row] = nearest
                self.local[row] = quat_rotate_inverse(
                    data.xquat[self.parts[nearest]], tips - centres[nearest]
                )

    def errors(self, xpos: np.ndarray, xquat: np.ndarray, row: int) -> np.ndarray:
        """Distances (N, P) of the fingertips from where row ``row`` has them.

        Args:
            xpos: Body positions of the states, (N, nbody, 3).
            xquat: Body quaternions, (N, nbody, 4).
            row: Row of the reference (a control tick).
        """
        target = np.repeat(self.world[row][None], len(xpos), axis=0)
        touching = np.flatnonzero(self.contact[row])
        if len(touching):
            parts = self.parts[self.part[row, touching]]
            target[:, touching] = xpos[:, parts] + quat_rotate(
                xquat[:, parts], self.local[row, touching][None]
            )
        return np.linalg.norm(xpos[:, self.bodies] - target, axis=-1)


class Tracking:
    """SPIDER's tracking cost on the task model's coordinates.

    The distance of a state from the reference is the norm of the weighted
    differences of all tracked coordinates: object positions and rotations
    (rotation vectors), object joints, and of the hands the task uses the wrist
    positions and rotations and the finger joints. The reward is its negative,
    minus ``vel_rew_scale`` times the norm of the velocity difference.

    ``tip_rew_scale`` adds the distances of the robot's fingertips from their
    places (:class:`Fingertips`) to those differences. This is not part of
    SPIDER's cost: its finger joint weight alone lets the fingers of this hand
    wander centimetres from an object they hold.

    ``reward_form: sum`` adds the norms of every object, object joint, wrist,
    fingertip and of the finger joints instead of taking one norm over all:
    with one norm, an object that is far off takes the weight from everything
    else (a hand that has lost one object then lets the other one go).

    ``extra`` is the weighted squared distance of one more group of
    differences (the ``pads`` form of :class:`Contacts`): under the one norm
    with the rest, or with ``reward_form: sum`` its own norm added.
    """

    def __init__(self, layout: Layout, settings: dict):
        objects = np.array([q_adr for _, q_adr, _ in layout.roots], dtype=np.int64)
        wrists = layout.pose_q[layout.pose_used]
        self.pose_q = np.concatenate([objects, wrists])
        self.is_object = np.arange(len(self.pose_q)) < len(objects)
        self.pos_w = np.where(
            self.is_object, settings["pos_rew_scale"], settings["base_pos_rew_scale"]
        )
        self.rot_w = np.where(
            self.is_object, settings["rot_rew_scale"], settings["base_rot_rew_scale"]
        )
        self.pos_ids = self.pose_q[:, None] + np.arange(3)
        self.quat_ids = self.pose_q[:, None] + 3 + np.arange(4)
        self.hinge_q = layout.object_q
        self.finger_q = layout.scalar_q[layout.scalar_used]
        self.hinge_w = settings["rot_rew_scale"]
        self.finger_w = settings["joint_rew_scale"]
        self.tip_w = settings["tip_rew_scale"]
        self.vel_w = settings["vel_rew_scale"]
        if settings["reward_form"] not in ("norm", "sum"):
            raise ValueError("reward_form is norm or sum")
        self.separate = settings["reward_form"] == "sum"

    def __call__(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        qpos_ref: np.ndarray,
        qvel_ref: np.ndarray,
        tips: np.ndarray | None = None,
        tip_weights: np.ndarray | float = 1.0,
        extra: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Reward (N,) of states (N, nq), (N, nv), and the error terms behind it.

        ``tips`` (N, P) are the states' fingertip distances from their places
        (:meth:`Fingertips.errors`) and ``tip_weights`` (P,) their weights;
        without ``tips`` the fingertips are left out. ``extra`` (N,) is a
        weighted squared distance [m^2] to count with them.

        The terms, each (N,): the largest object position [m] and rotation [rad]
        error, the largest object joint error [rad], the largest wrist position
        and rotation error, and the RMS finger joint error [rad].
        """
        pos = np.linalg.norm(qpos[:, self.pos_ids] - qpos_ref[self.pos_ids], axis=-1)
        rot = np.linalg.norm(
            quat_to_rotvec(
                quat_mul(qpos[:, self.quat_ids], quat_conj(qpos_ref[self.quat_ids]))
            ),
            axis=-1,
        )
        hinge = qpos[:, self.hinge_q] - qpos_ref[self.hinge_q]
        finger = qpos[:, self.finger_q] - qpos_ref[self.finger_q]
        square = (
            ((pos * self.pos_w) ** 2).sum(axis=1)
            + ((rot * self.rot_w) ** 2).sum(axis=1)
            + self.hinge_w**2 * (hinge**2).sum(axis=1)
            + self.finger_w**2 * (finger**2).sum(axis=1)
        )
        if tips is not None:
            square += self.tip_w**2 * (tip_weights * tips**2).sum(axis=1)
        if extra is not None:
            square += extra
        if self.separate:
            distance = (
                np.sqrt((pos * self.pos_w) ** 2 + (rot * self.rot_w) ** 2).sum(axis=1)
                + self.hinge_w * np.abs(hinge).sum(axis=1)
                + self.finger_w * np.linalg.norm(finger, axis=1)
            )
            if tips is not None:
                distance += self.tip_w * (np.sqrt(tip_weights) * tips).sum(axis=1)
            if extra is not None:
                distance += np.sqrt(extra)
        else:
            distance = np.sqrt(square)
        velocity = np.linalg.norm(qvel - qvel_ref, axis=1)
        reward = -distance - self.vel_w * velocity
        zeros = np.zeros(len(qpos))

        def largest(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
            return values[:, mask].max(axis=1) if mask.any() else zeros

        terms = {
            "object_pos": largest(pos, self.is_object),
            "object_rot": largest(rot, self.is_object),
            "hinge": np.abs(hinge).max(axis=1) if hinge.shape[1] else zeros,
            "wrist_pos": largest(pos, ~self.is_object),
            "wrist_rot": largest(rot, ~self.is_object),
            "finger": np.sqrt((finger**2).mean(axis=1)) if finger.shape[1] else zeros,
        }
        return reward, terms


class Contacts:
    """Where the reference's hands hold the objects, as points to keep there.

    The wrist and finger terms of the tracking cost pull the hand to where the
    reference is; they say nothing about the object the hand should hold. This
    term gives points of the hand a place on an object part and measures how far
    they are from it on the part as it really is, whether or not the object is
    where the reference has it. It is the idea of :class:`Fingertips` (whose
    carried fingertips are a third form of it, with a scale of its own,
    ``tip_rew_scale``), in two forms:

    - ``links`` (the plan-ahead recipe, ``override/h2r_set1.yaml``): at every
      reference row the robot at the reference's pose and the demo's objects
      are checked for contact; every pair of a hand link and an object part
      nearer than ``margin`` gives one point, kept in the link's frame and in
      the part's. The cost is ``contact_rew_scale`` times the summed distance
      [m] between the two copies of every point (:meth:`distance`), beside
      the tracking distance.
    - ``pads`` (the online recipes, ``override/h2r_set3.yaml``): every
      fingertip of the task's hands has a place on the object part nearest to
      it, where the reference's grip pose (``robot_grip``: the pads pressed
      into the surface) puts its pad point, in the part's frame. The cost is
      ``contact_rew_scale`` squared times the squared distances of the pads
      from their places, weighted by whether the human fingertip touches
      (``contact_ref``), summed (:meth:`square`), under the tracking
      distance's norm.
    """

    FORMS = ("links", "pads")

    def __init__(
        self,
        model: mujoco.MjModel,
        layout: Layout,
        reference: Reference,
        margin: float = 0.002,
        form: str = "links",
        task_dir: str | Path | None = None,
    ):
        """Find the points of every reference row.

        Args:
            model: The model the states are of (the planner worlds').
            layout: The task's layout in ``model``.
            reference: The reference on the control clock.
            margin: ``links``: the distance [m] under which a link touches.
            form: ``links`` or ``pads``.
            task_dir: ``pads``: the task directory (its fingertip points).
        """
        if form not in self.FORMS:
            raise ValueError(f"contact_form is one of {self.FORMS}, got {form!r}")
        self.form = form
        if form == "links":
            self._links(model, layout, reference, margin)
        else:
            self._pads(task_dir, model, reference)

    def _links(
        self, model: mujoco.MjModel, layout: Layout, reference: Reference, margin: float
    ) -> None:
        """The touching points of hand links and object parts, per row."""
        probe = copy.copy(model)
        probe.geom_margin[:] = margin
        data = mujoco.MjData(probe)
        roots = {model.body(body).id for body, _, _ in layout.roots}
        used = set(layout.pose_q[layout.pose_used].tolist())
        carriages = {
            int(model.jnt_bodyid[j])
            for j in range(model.njnt)
            if int(model.jnt_qposadr[j]) in used
        }
        hand = np.isin(model.body_rootid, list(carriages))
        part = np.isin(model.body_rootid, list(roots))
        rows = []
        for qpos in reference.qpos:
            data.qpos[:] = qpos
            mujoco.mj_kinematics(probe, data)
            mujoco.mj_collision(probe, data)
            nearest: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
            for contact in data.contact[: data.ncon]:
                bodies = probe.geom_bodyid[contact.geom]
                for mine, other in ((bodies[0], bodies[1]), (bodies[1], bodies[0])):
                    if hand[mine] and part[other]:
                        key = (int(mine), int(other))
                        if key not in nearest or contact.dist < nearest[key][0]:
                            nearest[key] = (float(contact.dist), contact.pos.copy())
            rows.append(
                [
                    (
                        mine,
                        other,
                        *(
                            data.xmat[body].reshape(3, 3).T @ (point - data.xpos[body])
                            for body in (mine, other)
                        ),
                    )
                    for (mine, other), (_, point) in nearest.items()
                ]
            )
        count = max(max((len(entry) for entry in rows), default=0), 1)
        self.bodies = np.zeros((len(rows), 2, count), dtype=np.int64)
        self.points = np.zeros((len(rows), 2, count, 3))
        self.weight = np.zeros((len(rows), count))
        for index, entry in enumerate(rows):
            for column, (mine, other, on_hand, on_part) in enumerate(entry):
                self.bodies[index, :, column] = mine, other
                self.points[index, 0, column] = on_hand
                self.points[index, 1, column] = on_part
                self.weight[index, column] = 1.0

    def _pads(
        self, task_dir: str | Path | None, model: mujoco.MjModel, reference: Reference
    ) -> None:
        """The place of every fingertip pad on its object part, per row."""
        from spider.preprocess import h2r_reference

        if task_dir is None or reference.grip is None or reference.touch is None:
            raise ValueError(
                "contact_form=pads needs the task and a reference with "
                "robot_grip and contact_ref"
            )
        scene = h2r_reference.Scene(task_dir)
        if [hand.side for hand in scene.active] != reference.hand_sides:
            raise ValueError("the reference's hands are not the task's")
        names = [
            [scene.model.body(int(body)).name for body in hand.tip_bodies]
            for hand in scene.active
        ]
        self.tip_bodies = np.array([[model.body(n).id for n in hand] for hand in names])
        self.tip_points = np.array([hand.tip_points for hand in scene.active])
        parts = [scene.model.body(int(body)).name for body in scene.object_bodies]
        part_ids = np.array([model.body(name).id for name in parts], dtype=np.int64)
        # With several parts, the nearest by the distance to their surfaces.
        probe = h2r_reference.Probe(scene) if len(parts) > 1 else None
        ticks, hands = len(reference.grip), len(scene.active)
        self.part = np.zeros((ticks, hands, 5), dtype=np.int64)
        self.local = np.zeros((ticks, hands, 5, 3))
        self.weight = reference.touch.copy() if parts else 0.0 * reference.touch
        frames = len(scene.time_s)
        step = (frames - 1) / max(reference.num_ticks, 1)
        data = mujoco.MjData(model)
        for tick in range(ticks if parts else 0):
            data.qpos[:] = reference.grip[tick]
            mujoco.mj_kinematics(model, data)
            pos, quat = data.xpos.copy(), data.xquat.copy()
            tips = pos[self.tip_bodies] + quat_rotate(
                quat[self.tip_bodies], self.tip_points
            )
            nearest = np.zeros((hands, 5), dtype=np.int64)
            if probe is not None:
                frame = min(int(round(tick * step)), frames - 1)
                distance, _ = probe.distances(frame, tips.reshape(-1, 3))
                nearest = distance.argmin(axis=1).reshape(hands, 5)
            self.part[tick] = part_ids[nearest]
            self.local[tick] = quat_rotate_inverse(
                quat[self.part[tick]], tips - pos[self.part[tick]]
            )

    def distance(self, xpos: np.ndarray, xquat: np.ndarray, row: int) -> np.ndarray:
        """``links``: summed distance [m] (N,) between the copies of the row's points.

        Args:
            xpos: Body positions of the states, (N, nbody, 3).
            xquat: Body quaternions (wxyz), (N, nbody, 4).
            row: The reference row whose contacts are meant.
        """
        weight = self.weight[row]
        if not weight.any():
            return np.zeros(len(xpos))
        world = [
            xpos[:, self.bodies[row, side]]
            + quat_rotate(xquat[:, self.bodies[row, side]], self.points[row, side])
            for side in (0, 1)
        ]
        return (np.linalg.norm(world[0] - world[1], axis=-1) * weight).sum(axis=1)

    def square(self, xpos: np.ndarray, xquat: np.ndarray, row: int) -> np.ndarray:
        """``pads``: weighted squared distances [m^2] of the pads, summed, (N,).

        Args:
            xpos: Body positions of the states, (N, nbody, 3).
            xquat: Body quaternions (wxyz), (N, nbody, 4).
            row: The reference row (a control tick) the states belong to.
        """
        weight = self.weight[row]
        if not weight.any():
            return np.zeros(len(xpos))
        tips = xpos[:, self.tip_bodies] + quat_rotate(
            xquat[:, self.tip_bodies], self.tip_points
        )
        part = self.part[row]
        local = quat_rotate_inverse(xquat[:, part], tips - xpos[:, part])
        square = ((local - self.local[row]) ** 2).sum(axis=-1)
        return (weight * square).sum(axis=(1, 2))

    def error(self, xpos: np.ndarray, xquat: np.ndarray, row: int) -> float:
        """One state's distance [m] from the row's contacts, for the records.

        ``links``: the summed distance; ``pads``: the RMS distance of the
        touching pads from their places.
        """
        if self.form == "links":
            return float(self.distance(xpos[None], xquat[None], row)[0])
        weight = self.weight[row].sum()
        if weight <= 0.0:
            return 0.0
        return float(np.sqrt(self.square(xpos[None], xquat[None], row)[0] / weight))


class HandFidelity:
    """The robot hand's distance from the human hand, as the bench measures it.

    Per hand of the task: the distance of the wrist measurement frame from the
    human wrist [m], the angle between the two [rad] and the mean distance of
    the five fingertips from the human fingertips [m]. The bench's success
    rates bound these (SR-Mean: 10 cm, 45 degrees and 5 cm on average; SR-Max:
    20 cm, 90 degrees and 10 cm at every frame), so the records keep them per
    control step. The bench's fingertip points come from the reference
    (``fingertip_bodies``, ``fingertip_points``); a reference without them
    gets the origins of the fingertip bodies, which lie within 4 mm of the
    bench's points on this robot. The three measures are those of h2r-bench's
    ``human_hand_errors`` (``evaluation/metrics.py``, commit ``95f0c91``),
    restated here as a monitor; the benchmark's scorer gives the reported ones.
    """

    def __init__(self, task: h2r_io.Task, reference: Reference, tip_names: list[str]):
        """Resolve the frames in the task's scene.

        Args:
            task: The task.
            reference: Its reference on the control clock.
            tip_names: The fingertip bodies, five per hand in the reference's
                order of hands (fewer or more: the fingertips are left out).
        """
        # The bench measures on the task's scene as it is written.
        self.model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        self.data = mujoco.MjData(self.model)
        hands = [task.robot.semantics["hands"][side] for side in reference.hand_sides]
        self.wrist_bodies = [self.model.body(hand["wrist_body"]).id for hand in hands]
        self.frames = np.array(
            [hand["wrist_frame_in_body"] for hand in hands], dtype=np.float64
        ).reshape(len(hands), 7)
        names, points = reference.tip_bodies, reference.tip_points
        if names is None and len(tip_names) == 5 * len(hands):
            names = [tip_names[5 * h : 5 * h + 5] for h in range(len(hands))]
            points = np.zeros((len(hands), 5, 3))
        self.tip_bodies, self.tip_points = None, points
        if names is not None:
            self.tip_bodies = np.array(
                [[self.model.body(b).id for b in hand] for hand in names]
            )

    def __call__(
        self, qpos: np.ndarray, fingertips: np.ndarray, wrists: np.ndarray
    ) -> dict[str, np.ndarray]:
        """The errors of one state, each (H,), against one reference row."""
        data = self.data
        data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, data)
        mats = data.xmat[self.wrist_bodies].reshape(-1, 3, 3)
        position = data.xpos[self.wrist_bodies] + np.einsum(
            "hij,hj->hi", mats, self.frames[:, :3]
        )
        quat = quat_mul(data.xquat[self.wrist_bodies], self.frames[:, 3:])
        errors = {
            "human_wrist_pos": np.linalg.norm(position - wrists[:, :3], axis=-1),
            "human_wrist_rot": np.linalg.norm(
                quat_to_rotvec(quat_mul(quat, quat_conj(wrists[:, 3:]))), axis=-1
            ),
        }
        if self.tip_bodies is not None:
            mats = data.xmat[self.tip_bodies].reshape(*self.tip_bodies.shape, 3, 3)
            tips = data.xpos[self.tip_bodies] + np.einsum(
                "hfij,hfj->hfi", mats, self.tip_points
            )
            errors["human_fingertip"] = np.linalg.norm(tips - fingertips, axis=-1).mean(
                axis=-1
            )
        return errors


def sample_weights(rewards: np.ndarray, temperature: float) -> np.ndarray:
    """SPIDER's sample weights (``spider.optimizers.sampling``), in NumPy.

    A softmax over the best tenth of the samples, their rewards normalised by
    their spread; failed samples (NaN, infinite) count as the worst one.
    """
    bad = ~np.isfinite(rewards)
    rewards = np.where(bad, rewards[~bad].min() if (~bad).any() else -1000.0, rewards)
    top = np.argsort(-rewards)[: max(1, int(0.1 * len(rewards)))]
    spread = rewards[top].std(ddof=1) if len(top) > 1 else 0.0
    logits = (rewards[top] - rewards[top].mean()) / (spread + 1e-2) / temperature
    weights = np.zeros(len(rewards))
    weights[top] = np.exp(logits - logits.max())
    return weights / weights.sum()


def knot_matrix(horizon_steps: int, num_knots: int) -> np.ndarray:
    """Linear interpolation of knots over the horizon, (H, K), ends on knots."""
    if num_knots == 1 or horizon_steps == 1:
        return np.full((horizon_steps, num_knots), 1.0 / num_knots)
    position = np.linspace(0.0, num_knots - 1.0, horizon_steps)
    low = np.minimum(position.astype(np.int64), num_knots - 2)
    matrix = np.zeros((horizon_steps, num_knots))
    matrix[np.arange(horizon_steps), low] = 1.0 - (position - low)
    matrix[np.arange(horizon_steps), low + 1] += position - low
    return matrix


# --
# One episode: reconstruct, plan, record
# --


class Episode:
    """The controller of one episode: its planner worlds, its plan and its record."""

    def __init__(
        self,
        settings: dict,
        task_dir: str,
        reference_path: str,
        episode: dict,
        dt: float,
        end_tick: int,
        num_threads: int,
        plan_path: str | None = None,
    ):
        """Build the planner worlds of ``episode`` (a ``hello`` episode entry).

        Args:
            settings: The run's settings (``config/h2r.yaml``).
            task_dir: The task directory.
            reference_path: The task's ``reference.npz``.
            episode: ``episode_id``, ``seed`` and ``controller_seed``.
            dt: The server's physics step [s].
            end_tick: The last physics tick of the task.
            num_threads: Threads of this episode's planner worlds.
            plan_path: An offline plan (``plan.npz`` of ``plan_h2r.py``) whose
                targets replace the reference's as what the residual is added to.
        """
        self.settings, self.episode = settings, episode
        self.identity = episode["episode_id"]
        task = h2r_io.load_task(task_dir)
        self.ctrl_ticks = int(round(settings["ctrl_dt"] / dt))
        ctrl_dt = self.ctrl_ticks * dt
        self.horizon_steps = max(int(round(settings["horizon"] / ctrl_dt)), 1)
        self.worlds = None
        # A loop on the targets (stiff servos): the planner worlds run it too.
        loop = loop_settings(settings, dt)
        simulator = settings["simulator"]
        if simulator != "none":
            worlds = worlds_class(simulator)
            # Options of the planner model go only to worlds that are asked
            # for one, so that worlds without them refuse instead of ignoring.
            options = {}
            if not settings["planner_idle_hand"]:
                options["idle_hand"] = False
            if loop is not None:
                options["loop"] = loop
            self.worlds = worlds(
                str(task_dir),
                int(settings["num_samples"]),
                num_threads,
                settings["physics_dt"],
                **options,
            )
            model = self.worlds.model
            self.substeps = int(round(ctrl_dt / self.worlds.dt))
            if not np.isclose(self.substeps * self.worlds.dt, ctrl_dt, atol=1e-9):
                raise ValueError(
                    f"the control period {ctrl_dt:g} s is not a whole number of "
                    f"planner steps of {self.worlds.dt:g} s"
                )
            # The model-mismatch monitor steps one world of its own with the
            # targets sent; the next state of the bench is compared with it.
            self.monitor = worlds(
                str(task_dir), 1, 1, settings["physics_dt"], **options
            )
        else:
            model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        self.layout = Layout.from_task(task, model)
        self.loop = None
        if loop is not None:
            self.loop = InnerLoop(model, task.robot.semantics, task.hand_sides, **loop)
        if self.worlds is not None and (
            list(self.worlds.q_indices) != self.layout.q_indices.tolist()
            or self.worlds.width != self.layout.width
        ):
            raise ValueError("the planner worlds lay the robot joints out differently")
        self.reference = Reference(
            Path(reference_path),
            self.layout,
            model,
            ctrl_dt,
            end_tick * dt,
            self.horizon_steps,
            settings["target_phase"],
            Path(plan_path) if plan_path else None,
            self.loop,
        )
        self.tracking = Tracking(self.layout, settings)
        self.contacts = None
        if settings["contact_rew_scale"] > 0.0:
            self.contacts = Contacts(
                model,
                self.layout,
                self.reference,
                settings["contact_margin"],
                settings["contact_form"],
                task_dir,
            )
        self.fingertips = Fingertips(
            task,
            model,
            self.reference,
            settings["tip_grip"],
            settings["tip_free"],
        )
        self.fidelity = HandFidelity(
            task, self.reference, [model.body(b).name for b in self.fingertips.bodies]
        )
        self.model, self.data = model, mujoco.MjData(model)
        self.ctrl_dt = ctrl_dt
        num_knots = max(int(round(settings["horizon"] / settings["knot_dt"])), 1)
        self.knots = knot_matrix(self.horizon_steps, num_knots)
        along = np.logspace(
            np.log10(settings["first_ctrl_noise_scale"]),
            np.log10(settings["last_ctrl_noise_scale"]),
            num_knots,
        )
        num_samples = int(settings["num_samples"])
        scale = self.layout.active * self.layout.per_column(
            settings["pos_noise_scale"],
            settings["rot_noise_scale"],
            settings["joint_noise_scale"],
        )
        # (N, K, nu): sample 0 is the plan itself, the last few stay close to it.
        self.noise = np.tile(along[:, None] * scale, (num_samples, 1, 1))
        self.noise[0] = 0.0
        exploit = int(num_samples * settings["exploit_ratio"])
        if exploit > 0:
            self.noise[-exploit:] *= settings["exploit_noise_scale"]
        self.limit = self.layout.per_column(
            settings["pos_residual_limit"],
            settings["rot_residual_limit"],
            settings["joint_residual_limit"],
        )
        # The share of the way to the samples' mean, per residual column.
        rate = settings["update_rate"]
        self.rates = self.layout.per_column(rate, rate, rate)
        # The weight of the last applied residual in the next, per column:
        # the wrists are filtered (wrist_action_ema), the fingers are not.
        wrist_ema = settings["wrist_action_ema"]
        if wrist_ema is None:
            wrist_ema = 0.0
        self.ema = self.layout.per_column(wrist_ema, wrist_ema, 0.0)
        # Residual columns by kind, for the records.
        self.groups = {
            "residual_pos": self.layout.per_column(1.0, 0.0, 0.0) > 0.0,
            "residual_rot": self.layout.per_column(0.0, 1.0, 0.0) > 0.0,
            "residual_finger": self.layout.per_column(0.0, 0.0, 1.0) > 0.0,
        }
        self.rng = np.random.default_rng(
            [int(settings["seed"]), int(episode["controller_seed"])]
        )
        self.plan = np.zeros((self.horizon_steps, self.layout.nu))
        self.applied = np.zeros(self.layout.nu)  # the filtered residual last sent
        # The stiff proposal (gain_wrist): the multipliers of its worlds' servo
        # gains (a row of Worlds.set_gain_scale) and its own plan.
        self.stiff = self.mapper = None
        wrist = float(settings["gain_wrist"])
        if self.worlds is not None and wrist != 1.0:
            if wrist <= 0.0:
                raise ValueError("gain_wrist must be positive")
            # The gains the servos act with before the proposal scales them,
            # as multiples of the bench's (wrist stiffness and damping, finger
            # stiffness and damping): 1, or with a loop on the targets its
            # scales of the wrist's.
            self.held = (1.0, 1.0, 1.0, 1.0)
            if loop is not None:
                self.held = (
                    loop["wrist_gain_scale"],
                    loop["wrist_damping_scale"],
                    1.0,
                    1.0,
                )

            def damping(gain: float, held: float) -> float:
                # The multiplier of the worlds' own damping that makes the damping
                # the servos act with gain ** GAIN_DAMPING times what it was: the
                # loop's law adds held - 1 of the bench's damping per unit of
                # stiffness.
                return max(gain**GAIN_DAMPING * held - gain * (held - 1.0), 0.0)

            # Translation and rotation of the wrists; the fingers' servos stay
            # as they are.
            wrist = (wrist, damping(wrist, self.held[1]))
            self.stiff = np.array([*wrist, *wrist, 1.0, 1.0])
            self.stiff_plan = np.zeros_like(self.plan)
            self.servo_gains = self.worlds.servo_gains()
            # The monitor's world also predicts where the stiff plan takes
            # the robot.
            self.mapper = self.monitor
        self.predicted: tuple[np.ndarray, np.ndarray] | None = None
        self.sent: np.ndarray | None = None
        self.records: list[dict[str, np.ndarray]] = []

    def describe(self) -> dict:
        """What the run log says about this episode's planner."""
        worlds = self.worlds
        return {
            "episode_id": self.identity,
            "worlds": 0 if worlds is None else int(worlds.num_worlds),
            "planner_dt": None if worlds is None else float(worlds.dt),
            "horizon_steps": self.horizon_steps,
            "knots": int(self.knots.shape[1]),
            "ctrl_ticks": self.ctrl_ticks,
            "nu": self.layout.nu,
            "active": int(self.layout.active.sum()),
            **({} if self.stiff is None else {"stiff_gains": self.stiff.tolist()}),
        }

    def rollout(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        tick: int,
        residuals: np.ndarray,
        stiff: bool = False,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        """Roll residual samples (N, H, nu) out from one state.

        With ``stiff``, in worlds whose servo gains are the stiff proposal's
        (``Worlds.set_gain_scale``).

        Returns:
            The mean reward over the horizon (N,; ``-inf`` for failed worlds),
            the mean over the horizon of every error term of the tracking cost
            (each (N,)), and the failed worlds (N,).
        """
        reference, worlds = self.reference, self.worlds
        worlds.set_state(qpos, qvel)
        if stiff:
            worlds.set_gain_scale(self.stiff)
        total = np.zeros(len(residuals))
        expected = {name: np.zeros(len(residuals)) for name in TERMS}
        tip_error = np.zeros(len(residuals))  # stays 0 when not in the cost
        failed = np.zeros(len(residuals), dtype=bool)
        applied = np.repeat(self.applied[None], len(residuals), axis=0)
        # Body poses cost a kinematics pass: only for the terms that need them.
        with_poses = self.tracking.tip_w > 0.0 or self.contacts is not None
        # Worlds that can roll a sequence of targets out in one call do so.
        states = None
        if hasattr(worlds, "rollout"):
            targets = np.empty((len(residuals), self.horizon_steps, self.layout.width))
            for step in range(self.horizon_steps):
                applied = self.filter(applied, residuals[:, step])
                targets[:, step] = self.layout.compose(
                    reference.targets[tick + step], applied
                )
            states = worlds.rollout(targets, self.substeps, poses=with_poses)
            failed = np.asarray(states[2], dtype=bool)
        for step in range(self.horizon_steps):
            if states is None:
                applied = self.filter(applied, residuals[:, step])
                targets = self.layout.compose(reference.targets[tick + step], applied)
                failed |= np.asarray(worlds.step(targets, self.substeps), dtype=bool)
                state = worlds.get_state()
                poses = worlds.body_poses() if with_poses else None
            else:
                state = (states[0][:, step], states[1][:, step])
                poses = (states[3][:, step], states[4][:, step]) if with_poses else None
            tips = None
            if self.tracking.tip_w > 0.0:
                tips = self.fingertips.errors(*poses, tick + step + 1)
            extra = None
            scale = self.settings["contact_rew_scale"]
            if self.contacts is not None and self.contacts.form == "pads":
                extra = scale**2 * self.contacts.square(*poses, tick + step + 1)
            reward, terms = self.tracking(
                *state,
                reference.qpos[tick + step + 1],
                reference.qvel[tick + step + 1],
                tips,
                self.fingertips.weight[tick + step + 1],
                extra,
            )
            if self.contacts is not None and self.contacts.form == "links":
                reward -= scale * self.contacts.distance(*poses, tick + step + 1)
            last = step == self.horizon_steps - 1
            total += reward * (self.settings["terminal_rew_scale"] if last else 1.0)
            for name in TERMS:
                expected[name] += terms[name] / self.horizon_steps
            if tips is not None:
                tip_error += tips.mean(axis=1) / self.horizon_steps
        if stiff:
            worlds.set_gain_scale(None)
        expected["fingertip"] = tip_error
        total /= self.horizon_steps
        total[failed | ~np.isfinite(total)] = -np.inf
        return total, expected, failed

    def filter(self, applied: np.ndarray, residual: np.ndarray) -> np.ndarray:
        """The residual applied next: the last one moved towards the planned one.

        An exponential moving average of the wrist columns
        (``wrist_action_ema``: the weight of the last applied residual; the
        finger columns pass unchanged). The rollouts apply it too, so the plan
        knows about it.
        """
        return self.ema * applied + (1.0 - self.ema) * residual

    def soften(
        self, qpos: np.ndarray, qvel: np.ndarray, tick: int, plan: np.ndarray
    ) -> np.ndarray:
        """A plan for stiff servos as the plan of the same forces without them.

        A target ``t`` of a servo with stiffness ``K`` and damping ``D`` at
        the state ``q, v`` gives the force ``K (t - q) - D v``; a servo with
        ``k, d`` gives that force for the target
        ``q + (K / k) (t - q) - ((D - d) / k) v``. Here ``k, d`` are the gains
        the servos act with (the bench's, or a loop's scales of them) and
        ``K, D`` those of the stiff proposal's worlds. The state is where one
        such world expects the plan to take the robot: the middle of each
        control period and the mean velocity over it, so that the mean force
        over the period is the same. The residuals applied are the plan's
        filtered ones (:meth:`filter`), and the plan returned is the one whose
        filtered residuals give those targets. Nothing is limited here.

        Args:
            qpos: The state the plan starts from, (nq,).
            qvel: Its velocity, (nv,).
            tick: The control tick of that state.
            plan: Residuals (H, nu) for the stiff servos.

        Returns:
            The residuals for the servos as they are, (H, nu).
        """
        layout, reference, mapper = self.layout, self.reference, self.mapper
        stiffness, damping = self.servo_gains
        scale, held = self.stiff, self.held
        mapper.set_state(qpos, qvel)
        mapper.set_gain_scale(scale)
        image = np.empty_like(plan)
        applied, after = self.applied, (qpos, qvel)
        for step in range(self.horizon_steps):
            nominal = reference.targets[tick + step]
            applied = self.filter(applied, plan[step])
            target = layout.compose(nominal, applied[None])[0]
            mapper.step(target, self.substeps)
            state = mapper.get_state()
            before, after = after, (state[0][0], state[1][0])
            (q0, _), (q1, _) = before, after
            image[step] = applied
            # Fingers: stiffness and damping are columns 4 and 5 of the scale.
            used = layout.scalar_used
            cols, adr = layout.scalar_cols[used], layout.scalar_q[used]
            q, v = 0.5 * (q0[adr] + q1[adr]), (q1[adr] - q0[adr]) / self.ctrl_dt
            lost = (scale[4] * (held[3] - 1.0) + scale[5]) - held[3]
            lost = lost * damping[cols]
            moved = q + scale[4] * (target[cols] - q)
            moved -= lost / (held[2] * stiffness[cols]) * v
            image[step, layout.scalar_res[used]] = moved - nominal[cols]
            # Wrists: translation in the world frame, rotation in the body's.
            for hand in np.flatnonzero(layout.pose_used):
                col, res = layout.pose_cols[hand], layout.pose_res[hand]
                adr = layout.pose_q[hand]
                quat = q0[adr + 3 : adr + 7]
                turn = quat_to_rotvec(quat_mul(quat_conj(quat), q1[adr + 3 : adr + 7]))
                position = 0.5 * (q0[adr : adr + 3] + q1[adr : adr + 3])
                linear = (q1[adr : adr + 3] - q0[adr : adr + 3]) / self.ctrl_dt
                quat = quat_mul(quat, rotvec_to_quat(0.5 * turn))
                angular = turn / self.ctrl_dt
                lost = (scale[0] * (held[1] - 1.0) + scale[1]) - held[1]
                lost *= damping[col]
                moved = position + scale[0] * (target[col : col + 3] - position)
                moved -= lost / (held[0] * stiffness[col]) * linear
                image[step, res : res + 3] = moved - nominal[col : col + 3]
                lost = (scale[2] * (held[1] - 1.0) + scale[3]) - held[1]
                lost *= damping[col + 3]
                offset = scale[2] * quat_to_rotvec(
                    quat_mul(quat_conj(quat), target[col + 3 : col + 7])
                )
                offset -= lost / (held[0] * stiffness[col + 3]) * angular
                # The servo turns the short way round: no offset beyond half a turn.
                offset *= min(1.0, 3.0 / max(np.linalg.norm(offset), 1e-12))
                moved = quat_mul(quat, rotvec_to_quat(offset))
                image[step, res + 3 : res + 6] = quat_to_rotvec(
                    quat_mul(quat_conj(nominal[col + 3 : col + 7]), moved)
                )
        mapper.set_gain_scale(None)
        # The plan whose filtered residuals are these.
        last = self.applied
        for step in range(self.horizon_steps):
            image[step], last = (
                (image[step] - self.ema * last) / (1.0 - self.ema),
                image[step].copy(),
            )
        return image

    def propose(
        self, qpos: np.ndarray, qvel: np.ndarray, tick: int, noise_gain: float
    ) -> np.ndarray:
        """A plan found with stiff servos, as a plan for the servos as they are.

        The bench's servos are soft, so the reference's targets give way under
        a load. The planner's worlds are its own: with stiffer wrist servos
        (``gain_wrist``) the same targets hold the reference's motion, and a
        search there finds what a robot that holds its pose would do. That
        search has a plan of its own, kept from tick to tick; it is improved
        for ``GAIN_STIFF_ITERATIONS`` iterations and then brought back once
        (:meth:`soften`). What the servos cannot give (the residual's limits,
        the fingers' control range) is lost there, so the result is a
        proposal: the iterations without the stiff gains decide what it is
        worth.
        """
        settings = self.settings
        stiff = self.stiff_plan
        for _ in range(GAIN_STIFF_ITERATIONS):
            noise = self.rng.standard_normal(self.noise.shape) * self.noise
            samples = stiff + np.einsum("hk,nkd->nhd", self.knots, noise * noise_gain)
            samples = np.clip(samples, -self.limit, self.limit)
            rewards, _, _ = self.rollout(qpos, qvel, tick, samples, stiff=True)
            weights = sample_weights(rewards, settings["temperature"])
            stiff = np.einsum("n,nhd->hd", weights, samples)
        self.stiff_plan = stiff
        return np.clip(self.soften(qpos, qvel, tick, stiff), -self.limit, self.limit)

    def iterate(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        tick: int,
        plan: np.ndarray,
        noise_gain: float,
        proposal: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        """SPIDER's sampling iterations on ``plan`` (H, nu) from one state.

        Each iteration moves the plan ``update_rate`` of the way to the
        samples' weighted mean. With a ``proposal`` (another plan, (H, nu):
        :meth:`propose`), the first iteration draws every other sample around
        it.

        Returns:
            The improved plan and the statistics of the search: the reward of
            ``plan`` itself, and of the best sample of the last iteration its
            reward and the errors it expects over the horizon (``expected_*``,
            one per term of the tracking cost).
        """
        settings, rates = self.settings, self.rates
        whole = bool(np.all(rates == 1.0))
        iterations = int(settings["max_num_iterations"])
        if not self.records and settings["first_iterations"] > 0:
            # The first plan starts cold and nothing has been sent yet (the
            # physics waits): it may take more iterations than the later ones.
            iterations = int(settings["first_iterations"])
        stats = {"failed_worlds": 0}
        for iteration in range(iterations):
            noise = self.rng.standard_normal(self.noise.shape) * self.noise
            samples = plan + np.einsum("hk,nkd->nhd", self.knots, noise * noise_gain)
            if proposal is not None and iteration == 0:
                samples[1::2] += proposal - plan
                samples[1] = proposal  # the proposal itself, as sample 0 is the plan
            samples = np.clip(samples, -self.limit, self.limit)
            rewards, expected, failed = self.rollout(qpos, qvel, tick, samples)
            weights = sample_weights(rewards, settings["temperature"])
            mean = np.einsum("n,nhd->hd", weights, samples)
            plan = mean if whole else plan + rates * (mean - plan)
            if iteration == 0:
                stats["reward_plan"] = rewards[0]
            best = int(np.argmax(rewards))
            stats["reward_best"] = rewards[best]
            stats["reward_mean"] = rewards[np.isfinite(rewards)].mean()
            for name in (*TERMS, "fingertip"):
                stats[f"expected_{name}"] = expected[name][best]
            stats["failed_worlds"] += int(failed.sum())
        return plan, stats

    def optimize(
        self, qpos: np.ndarray, qvel: np.ndarray, tick: int, lost: bool = False
    ) -> dict:
        """Improve the plan from the state at control tick ``tick``.

        The tick is planned again when no sample keeps the object: when even
        the best sample of the last iteration
        expects it further than ``retry_tolerance`` [m] from its reference
        over the horizon, or turned (its joints included) more than
        ``retry_rot_tolerance`` [rad]. Each retry starts from the best plan so
        far with the noise scaled by ``retry_noise_gain``, up to
        ``max_retries`` times; the plan that expects the least is kept. A
        ``lost`` object (:meth:`lost`) is planned once: it is past saving, and
        every tick to the end of the clip would otherwise be planned again.
        With a stiff proposal (``gain_wrist``), every retry starts with one
        (:meth:`propose`).
        """
        settings = self.settings
        tolerances = (settings["retry_tolerance"], settings["retry_rot_tolerance"])
        retries = int(settings["max_retries"]) if tolerances[0] > 0.0 else 0
        if lost:
            retries = 0
        best = None
        for attempt in range(1 + retries):
            noise_gain = settings["retry_noise_gain"] ** attempt
            # The stiff search's proposal: only when the tick is planned again.
            proposal = None
            if self.stiff is not None and attempt > 0:
                proposal = self.propose(qpos, qvel, tick, noise_gain)
            plan, stats = self.iterate(
                qpos,
                qvel,
                tick,
                self.plan if best is None else best[0],
                noise_gain,
                proposal,
            )
            excess = stats["expected_object_pos"] / max(tolerances[0], 1e-9)
            if tolerances[1] > 0.0:
                turned = max(stats["expected_object_rot"], stats["expected_hinge"])
                excess = max(excess, turned / tolerances[1])
            if best is None:
                first = stats["reward_plan"]  # of the plan before this tick
            if best is None or excess < best[2]:
                best = (plan, stats, excess)
            if not excess > 1.0:
                break
        self.plan = best[0]
        # Stiff proposals made at this tick: one per retry.
        made = 0 if self.stiff is None else attempt
        stats = {**best[1], "reward_plan": first, "attempts": attempt + 1}
        return {**stats, "proposals": made}

    def lost(self, terms: dict) -> bool:
        """Whether the object is now too far from its reference to plan again for.

        ``terms`` are the tracking terms of the bench's state at this tick. The
        object is lost when it is further than ``retry_lost_tolerance`` [m] from
        its reference, or turned (its joints included) more than
        ``retry_lost_rot_tolerance`` [rad]; 0 switches a limit off.
        """
        far = self.settings["retry_lost_tolerance"]
        turned = self.settings["retry_lost_rot_tolerance"]
        angle = max(terms["object_rot"][0], terms["hinge"][0])
        return bool(
            (far > 0.0 and terms["object_pos"][0] > far)
            or (turned > 0.0 and angle > turned)
        )

    def control(self, frame: dict) -> np.ndarray:
        """The targets of the next control period from one frame of the episode."""
        qpos, qvel = self.layout.state(frame)
        return self.control_state(
            qpos,
            qvel,
            int(frame["tick"]),
            float(frame["physics_time_s"]),
            np.asarray(frame["effective_target"], dtype=np.float64),
        )

    def snapshot(self) -> tuple:
        """The controller's state between two control ticks (not its noise stream)."""
        return (
            self.plan.copy(),
            self.applied.copy(),
            self.predicted,
            self.sent,
            len(self.records),
            None if self.stiff is None else self.stiff_plan.copy(),
        )

    def restore(self, snapshot: tuple) -> None:
        """Return to a :meth:`snapshot`; the records taken since are dropped."""
        plan, applied, self.predicted, self.sent, count, stiff = snapshot
        self.plan, self.applied = plan.copy(), applied.copy()
        if stiff is not None:
            self.stiff_plan = stiff.copy()
        del self.records[count:]

    def control_state(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        physics_tick: int,
        physics_time: float,
        effective_target: np.ndarray | None = None,
    ) -> np.ndarray:
        """The targets of the next control period from the scene's state.

        Args:
            qpos: The task model's ``qpos`` at the tick, (nq,).
            qvel: Its ``qvel``, (nv,).
            physics_tick: The physics tick of the state.
            physics_time: Its time [s].
            effective_target: The targets the physics applied last, (width,).
        """
        started = time.perf_counter()
        layout, reference = self.layout, self.reference
        tick = min(int(round(physics_tick / self.ctrl_ticks)), reference.num_ticks)
        record = {
            "tick": np.asarray(physics_tick),
            "qpos": qpos,
            "qvel": qvel,
            "physics_time_s": np.asarray(physics_time),
        }
        # How far the bench's state is from the reference now, and the robot
        # hand from the human hand the bench scores it against.
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        tips = self.fingertips.errors(self.data.xpos[None], self.data.xquat[None], tick)
        reward, terms = self.tracking(
            qpos[None],
            qvel[None],
            reference.qpos[tick],
            reference.qvel[tick],
            tips,
            self.fingertips.weight[tick],
        )
        record["track_reward"] = reward[0]
        record["track_fingertips"] = tips[0]  # per fingertip, hands in order
        record["track_contact"] = np.asarray(
            0.0
            if self.contacts is None
            else self.contacts.error(self.data.xpos, self.data.xquat, tick)
        )
        record.update({f"track_{name}": terms[name][0] for name in TERMS})
        lost = self.lost(terms)
        record.update(
            self.fidelity(qpos, reference.fingertips[tick], reference.wrists[tick])
        )
        # ... and from where the planner worlds expected the last targets to take it.
        if self.predicted is not None:
            _, terms = self.tracking(qpos[None], qvel[None], *self.predicted)
            record.update({f"predict_{name}": terms[name][0] for name in TERMS})
            record["predict_qvel"] = np.abs(qvel - self.predicted[1]).max()
        else:
            record.update({f"predict_{name}": np.asarray(np.nan) for name in TERMS})
            record["predict_qvel"] = np.asarray(np.nan)
        # What the bench applied is what was sent, in float32 and clipped.
        record["target_change"] = np.asarray(
            0.0
            if self.sent is None or effective_target is None or self.loop is not None
            else np.abs(effective_target - self.sent).max()
        )
        stats = {}
        if self.worlds is not None and self.settings["max_num_iterations"] > 0:
            stats = self.optimize(qpos, qvel, tick, lost)
        self.applied = self.filter(self.applied, self.plan[0])
        targets = layout.compose(reference.targets[tick], self.applied[None])[0]
        if self.worlds is not None:
            self.monitor.set_state(qpos, qvel)
            self.monitor.step(targets, self.substeps)
            state = self.monitor.get_state()
            self.predicted = (state[0][0], state[1][0])
        record["targets"] = targets
        record["residual"] = self.applied
        for name, columns in self.groups.items():
            record[name] = np.abs(self.applied[columns]).max(initial=0.0)
        names = ("reward_plan", "reward_best", "reward_mean", "expected_fingertip")
        for name in (*names, *(f"expected_{term}" for term in TERMS)):
            record[name] = np.asarray(stats.get(name, np.nan))
        record["failed_worlds"] = np.asarray(stats.get("failed_worlds", 0))
        record["attempts"] = np.asarray(stats.get("attempts", 0))
        if self.stiff is not None:
            record["proposals"] = np.asarray(stats.get("proposals", 0))
        # The next tick starts from this plan, one period on; its new last
        # step is a zero residual (the reference's targets), written as the
        # old last step times zero.
        tail = 0.0 * self.plan[-1:]
        self.plan = np.concatenate([self.plan[1:], tail])
        if self.stiff is not None:
            tail = 0.0 * self.stiff_plan[-1:]
            self.stiff_plan = np.concatenate([self.stiff_plan[1:], tail])
        self.sent = targets.astype(np.float32).astype(np.float64)
        record["plan_time_s"] = np.asarray(time.perf_counter() - started)
        self.records.append(record)
        return targets

    def close(self) -> None:
        """Free the planner worlds (the monitor's too)."""
        if self.worlds is not None:
            self.worlds.close()
            self.monitor.close()

    def finish(self, result: dict, output_dir: str) -> dict:
        """Save the episode's record and return its summary."""
        records = self.records
        summary = {
            "episode_id": self.identity,
            "seed": self.episode["seed"],
            "reason": result.get("reason"),
            "detail": result.get("detail"),
            "ended_tick": result.get("ended_tick"),
            "control_steps": len(records),
        }
        self.close()
        if not records:  # ended before the first control, e.g. initial_collision
            return summary
        arrays = {key: np.stack([r[key] for r in records]) for key in records[0]}
        arrays.update(
            qpos_ref=self.reference.qpos[: len(records)],
            qpos_demo=self.reference.demo_qpos[: len(records)],
            targets_ref=self.reference.targets[: len(records)],
            joint_names=np.array(self.layout.joint_names),
            hand_sides=np.array(self.reference.hand_sides),
            ctrl_dt=np.asarray(self.ctrl_dt),
        )
        np.savez_compressed(Path(output_dir) / f"episode_{self.identity}.npz", **arrays)
        summary["plan_time_s"] = float(arrays["plan_time_s"].sum())
        if "proposals" in arrays:  # ticks at which a stiff proposal was made
            summary["proposal_ticks"] = int((arrays["proposals"] > 0).sum())
        tips = arrays["track_fingertips"]
        summary["track_fingertip_mean"] = float(tips.mean())
        summary["track_fingertip_max"] = float(tips.max())
        for name in ("human_fingertip", "human_wrist_pos", "human_wrist_rot"):
            if name in arrays:  # the worst hand: its mean over the task, its worst step
                summary[f"{name}_mean"] = float(arrays[name].mean(axis=0).max())
                summary[f"{name}_max"] = float(arrays[name].max())
        for name in TERMS:
            summary[f"track_{name}_mean"] = float(arrays[f"track_{name}"].mean())
            summary[f"track_{name}_max"] = float(arrays[f"track_{name}"].max())
            if len(records) > 1:
                errors = arrays[f"predict_{name}"][1:]
                summary[f"predict_{name}_median"] = float(np.median(errors))
                summary[f"predict_{name}_max"] = float(errors.max())
        return summary


def _serve_episode(
    connection, kwargs: dict, output_dir: str, cpus: list[int] | None
) -> None:
    """A worker process: one episode's controller behind a pipe, on its own CPUs."""
    try:
        if cpus:
            os.sched_setaffinity(0, cpus)
        episode = Episode(**kwargs)
        connection.send(("ready", episode.describe()))
        while True:
            kind, payload = connection.recv()
            if kind == "frame":
                connection.send(("targets", episode.control(payload)))
            else:
                connection.send(("summary", episode.finish(payload, output_dir)))
                return
    except Exception:
        connection.send(("error", traceback.format_exc()))


class Worker:
    """An :class:`Episode` in its own process, or in this one (``inline``)."""

    def __init__(
        self,
        kwargs: dict,
        output_dir: str,
        inline: bool,
        cpus: list[int] | None = None,
    ):
        """Start the episode's planner; ``cpus`` confines a worker process to them."""
        self.output_dir, self.episode, self.process = output_dir, None, None
        self.identity = kwargs["episode"]["episode_id"]
        self.failure: str | None = None
        self.frame: dict | None = None
        if inline:
            self.episode = Episode(**kwargs)
            return
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(
            target=_serve_episode, args=(child, kwargs, output_dir, cpus)
        )
        self.process.start()

    def _receive(self, kind: str):
        """The worker's answer; a worker that failed raises its traceback."""
        try:
            answer, payload = self.connection.recv()
        except EOFError:
            answer, payload = "error", "the worker process died"
        if answer != kind:
            self.failure = payload
            raise RuntimeError(f"episode {self.identity}: {payload}")
        return payload

    def stop(self) -> None:
        """End the worker's process if it still runs."""
        if self.process is not None and self.process.is_alive():
            self.process.terminate()

    def ready(self) -> dict:
        """Wait for the planner worlds; returns the episode's description."""
        return self.episode.describe() if self.episode else self._receive("ready")

    def submit(self, frame: dict) -> None:
        """Start planning from ``frame``."""
        self.frame = frame
        if self.episode is None and self.failure is None:
            self.connection.send(("frame", frame))

    def targets(self) -> np.ndarray | None:
        """The targets planned from the frame; None once the planner failed."""
        if self.failure is not None:
            return None
        try:
            if self.episode is not None:
                return self.episode.control(self.frame)
            return self._receive("targets")
        except Exception as error:
            # A planner that failed must not take the other episodes down.
            self.failure = self.failure or traceback.format_exc()
            loguru.logger.error(
                f"episode {self.identity}: planner failed, the reference's targets "
                f"are sent from here on: {error}"
            )
            return None

    def finish(self, result: dict) -> dict:
        """Save the episode's record; returns its summary."""
        if self.failure is not None:
            return {
                "episode_id": self.identity,
                "reason": result.get("reason"),
                "planner_failure": self.failure.strip().splitlines()[-1],
            }
        if self.episode is not None:
            return self.episode.finish(result, self.output_dir)
        self.connection.send(("finish", result))
        summary = self._receive("summary")
        self.process.join(timeout=30)
        return summary


# --
# The controller
# --


def load_settings(overrides: list[str]) -> dict:
    """``config/h2r.yaml`` with an overlay and ``key=value`` overrides.

    ``+override=NAME``, as in SPIDER's other workflows, lays
    ``config/override/NAME.yaml`` over the defaults: the settings of a recipe
    (``h2r_set1``, ``h2r_set3``, ``h2r_set3_loop``). The ``key=value``
    arguments come last. Unknown keys are refused, in an overlay as on the
    command line.
    """
    config = Path(__file__).parent / "config"
    base = OmegaConf.load(config / "h2r.yaml")
    OmegaConf.set_struct(base, True)
    OmegaConf.set_struct(base.reference, False)  # any field of ReferenceConfig
    overlays, values = [], []
    for item in overrides:
        key, _, name = item.partition("=")
        if key.lstrip("+") != "override":
            values.append(item)
            continue
        path = config / "override" / f"{name}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"no overlay {path}")
        overlays.append(OmegaConf.load(path))
    OmegaConf.set_struct(base.fallback, False)  # checked below
    merged = OmegaConf.merge(base, *overlays, OmegaConf.from_dotlist(values))
    settings = OmegaConf.to_container(merged, resolve=True)
    for key in settings["fallback"]:
        if key not in settings or key in FALLBACK_REFUSED:
            raise ValueError(f"fallback.{key} is not a setting of the online planner")
    return settings


def case_name(case_id: str) -> str:
    """A case's directory name, as the bench derives it."""
    return case_id.replace("/", "-").replace("+", "_")


def resolve_paths(settings: dict, task: str | None, case: str | None) -> dict:
    """The task directory, the reference file and the output directory of the run.

    The task is ``--task``, ``task_dir``, or the task of case ``--case`` in the
    suite ``suite_dir``. The reference is ``reference_dir/reference.npz``, or
    ``reference_root/<name>/reference.npz``; the name is the case's (as the
    bench names its runs: ``/`` becomes ``-``, ``+`` becomes ``_``) or the task
    directory's. Where neither is set, or the file is not there, ``reference``
    is None: the controller builds it (:func:`make_reference`). The records go
    to ``output_dir``, by default a new directory under ``output_root``, beside
    a given reference, or under ``outputs/h2r``.
    """
    task_dir = task or settings["task_dir"]
    if not task_dir:
        if not (case and settings["suite_dir"]):
            raise ValueError("give --task, task_dir=, or --case with suite_dir=")
        cases = {c.case_id: c for c in h2r_io.load_suite(settings["suite_dir"]).cases}
        if case not in cases:
            raise ValueError(f"case {case} is not in suite {settings['suite_dir']}")
        task_dir = cases[case].task
    task_dir = Path(task_dir).expanduser().resolve()
    name = case_name(case) if case else task_dir.name
    reference = None
    if settings["reference_dir"]:
        reference = Path(settings["reference_dir"]).expanduser() / "reference.npz"
    elif settings["reference_root"]:
        root = Path(settings["reference_root"]).expanduser()
        reference = root / name / "reference.npz"
    if reference is not None and not reference.is_file():
        loguru.logger.warning(f"no reference at {reference}: building one")
        reference = None
    if reference is not None and settings["reference_check"]:
        check_reference(reference, task_dir, settings)
    check_worlds(settings)
    check_loop(settings, reference)
    stamp = f"{settings['simulator']}-{time.strftime('%Y%m%d-%H%M%S')}"
    if settings["output_dir"]:
        output_dir = Path(settings["output_dir"]).expanduser()
    elif settings["output_root"]:
        output_dir = Path(settings["output_root"]).expanduser() / f"{name}-{stamp}"
    elif reference is not None:
        output_dir = reference.parent / f"run-{stamp}"
    else:
        output_dir = Path("outputs/h2r") / f"{name}-{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = None
    if settings["plan_dir"]:
        plan = Path(settings["plan_dir"]).expanduser() / "plan.npz"
    elif settings["plan_root"]:
        plan = Path(settings["plan_root"]).expanduser() / name / "plan.npz"
    if plan is not None and not plan.is_file():
        raise FileNotFoundError(f"no offline plan at {plan}: see plan_h2r.py")
    return {
        "task": task_dir,
        "reference": reference,
        "plan": plan,
        "output": output_dir.resolve(),
    }


def plan_verified(plan: Path) -> bool:
    """Whether every rehearsal of an offline plan passed.

    The record is beside the plan: ``rehearsal.json`` of ``rehearse_h2r.py``,
    or the ``summary.json`` of ``plan_h2r.py`` (its chosen attempt).
    """
    for name in ("rehearsal.json", "summary.json"):
        record = plan.parent / name
        if record.is_file():
            record = json.loads(record.read_text())
            replays = record.get("chosen", record).get("verified", [])
            return bool(replays) and all(flags == "YYYY" for flags in replays)
    return False


def plan_clean(plan: Path) -> bool:
    """Whether a plan passed the bench's success rules in its own world.

    By the ``summary.json`` of ``plan_h2r.py`` beside it (its chosen attempt);
    a plan without that record is taken as given.
    """
    record = plan.parent / "summary.json"
    if not record.is_file():
        return True
    chosen = json.loads(record.read_text()).get("chosen", {})
    return chosen.get("flags", "YYYY") == "YYYY"


def plan_decision(plan: Path) -> str | None:
    """What the build decided for a plan that fails the rules in its own world.

    "track" or "online" (``decision`` in the ``summary.json`` of ``plan_h2r.py``,
    from closed-loop rehearsals of both, ``rehearse.decide``); None: not decided.
    """
    record = plan.parent / "summary.json"
    if not record.is_file():
        return None
    return (json.loads(record.read_text()).get("decision") or {}).get("use")


def plan_settings(settings: dict, paths: dict) -> dict:
    """The settings with which the plan ``paths["plan"]`` is used.

    A plan whose rehearsals all passed (every replay under another seed
    disturbance passed all four success rates) is sent as it is
    (``simulator`` becomes "none"); any other is tracked closed loop, as the
    nominal of the planner. A plan that fails the bench's rules in its own
    world is no certain guide: it is tracked only if its build rehearsed that
    against planning online and tracking passed at least as often
    (:func:`plan_decision`); otherwise it is dropped (``paths["plan"]`` becomes
    None) and the episodes are planned online only, with the ``fallback``
    settings (:func:`fallback_settings`).
    """
    plan = paths["plan"]
    if not plan_clean(plan):
        if plan_decision(plan) == "track":
            loguru.logger.info(
                f"the plan {plan} fails the bench's rules, and tracking it "
                "rehearsed no worse than planning online: tracked"
            )
            return settings
        loguru.logger.warning(f"the plan {plan} fails the bench's rules: not used")
        paths["plan"] = None
        return fallback_settings(settings)
    if plan_verified(plan):
        loguru.logger.info(f"the plan {plan} is replayed open loop")
        return {**settings, "simulator": "none"}
    return settings


def controller_entry(settings: dict, reference: Reference, plan: Path | None) -> dict:
    """What the ``start`` message says about this controller.

    With an offline plan, ``sha256`` is the plan file's hash: the deployed
    artifact as the bench reads it, checked against the build record of the
    plan (``time-stage --artifact``).
    """
    controller = {
        "name": "spider/examples/run_h2r.py",
        "simulator": settings["simulator"],
        "reference_sha256": reference.sha256(),
        "settings_sha256": hashlib.sha256(
            json.dumps(settings, sort_keys=True).encode()
        ).hexdigest(),
    }
    if plan is not None:
        controller["checkpoint"] = plan.name
        controller["sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
        controller["plan_mode"] = (
            "replay" if settings["simulator"] == "none" else "track"
        )
    return controller


def fallback_settings(settings: dict) -> dict:
    """The settings of the online planner when a plan was to be used and is not.

    A plan is not used when its own run fails the bench's rules and its build
    did not decide for tracking it; the episodes are then planned online. The
    settings chosen for tracking a plan need not be the best for that (the
    plan-ahead recipe's reward loses a clip that starts in motion, which the
    fingertip reward holds), so ``fallback`` holds the settings that differ
    then; empty, the settings stay as they are.
    """
    overrides = settings.get("fallback") or {}
    if not overrides:
        return settings
    loguru.logger.info(f"planning online with the fallback settings {overrides}")
    return {**settings, **overrides}


def make_reference(
    task_dir: Path,
    output: Path,
    workers: int,
    config: dict | None = None,
    hold: bool = False,
) -> float:
    """Build the task's ``reference.npz`` in ``output``; returns the seconds taken.

    ``config`` holds fields of ``ReferenceConfig`` that differ from its defaults.
    With ``hold`` the hand keeps hold of objects that cannot stand where the
    demonstration leaves them (``spider.preprocess.h2r_hold``).

    This runs before the controller connects: the server waits for a controller
    for its ``timeout_s`` (120 s by default) once its worlds are built, and a
    reference takes one to two times its clip's length on one core, less with
    ``workers`` processes.
    """
    from spider.preprocess.h2r_reference import ReferenceConfig, build

    started = time.perf_counter()
    build(task_dir, output, ReferenceConfig(**(config or {})), workers, False, hold)
    return time.perf_counter() - started


def check_reference(path: Path, task_dir: Path, settings: dict) -> None:
    """Refuse a given reference that is not the one this run would build.

    Its record (``built_with``) must equal the one of this run's task and
    settings (``reference``, ``hold_unsupported``), the module's revision and
    MuJoCo's version: a hold or a reference setting
    that a reference built beforehand does not have would otherwise be lost
    without a word. ``reference_check: false`` uses the file as it is.
    """
    from spider.preprocess.h2r_reference import ReferenceConfig, built_with

    expected = built_with(
        task_dir,
        ReferenceConfig(**settings["reference"]),
        bool(settings["hold_unsupported"]),
    )
    with np.load(path) as data:
        recorded = "built_with" in data.files
        found = json.loads(str(data["built_with"])) if recorded else None
    if found == expected:
        return
    waiver = "pass reference_check=false to use it as it is"
    if found is None:
        raise ValueError(
            f"{path} does not say what it was built with: build it again, or {waiver}"
        )
    differ = sorted(
        f"{key}: {found.get(key)!r} in the file, {value!r} here"
        for key, value in expected.items()
        if key != "config" and found.get(key) != value
    )
    recorded = found.get("config") or {}
    differ += sorted(
        f"reference.{key}: {recorded.get(key)!r} in the file, {value!r} here"
        for key, value in expected["config"].items()
        if recorded.get(key) != value
    )
    differ += sorted(
        f"reference.{key}: only in the file"
        for key in recorded.keys() - expected["config"].keys()
    )
    differ += sorted(
        f"{key}: only in the file" for key in found.keys() - expected.keys()
    )
    raise ValueError(
        f"{path} was not built as this run would build it ({'; '.join(differ)}): "
        f"give this run the same settings, build it again, or {waiver}"
    )


def release_server(socket_path: str) -> None:
    """Tell a waiting server that no controller is coming: connect and leave.

    The bench's server waits its ``timeout_s`` for a controller and holds the
    case's CPUs meanwhile. A connection that ends after the server's hello
    ends the case at once, every episode with the reason
    ``controller_disconnected``.
    """
    try:
        with socket.socket(socket.AF_UNIX) as stream:
            stream.settimeout(30.0)
            stream.connect(socket_path)
            client.receive(stream)
    except (OSError, EOFError, ValueError) as error:
        loguru.logger.warning(f"the server could not be released: {error}")


def receive(stream: socket.socket) -> dict:
    """One message of the server; a rejected request raises."""
    message = client.receive(stream)
    if message.get("type") == "error":
        raise RuntimeError(f"the server rejected the request: {message['message']}")
    return message


def run(
    stream: socket.socket,
    settings: dict,
    paths: dict,
    method: str,
    workers: dict[str, Worker],
) -> dict[str, dict]:
    """Serve every episode of the connection until all have ended.

    ``workers`` is filled with the episodes' workers, for the caller to stop.
    """
    hello = receive(stream)
    if hello.get("protocol") != client.PROTOCOL:
        raise RuntimeError(f"unsupported protocol: {hello.get('protocol')}")
    task = h2r_io.load_task(paths["task"])
    if task.task_id != hello["task_id"]:
        raise ValueError(f"{paths['task']} is not the task the server evaluates")
    dt, end_tick = float(hello["dt_s"]), int(hello["end_tick"])
    ctrl_ticks = client.control_ticks(hello, settings["ctrl_dt"])
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    layout = Layout.from_task(task, model)
    if layout.joint_names != hello["joint_names"]:
        raise ValueError("the server orders the robot joints differently")
    # A loop on the targets: the plan's rows are set-points, planned every
    # ctrl_ticks as before; the targets are computed from every frame, and the
    # period of the exchanges with the server is the loop's.
    loop, inner, inner_ticks = loop_settings(settings, dt), None, ctrl_ticks
    if loop is not None:
        inner = InnerLoop(model, task.robot.semantics, task.hand_sides, **loop)
        inner_ticks = int(round(loop["period_s"] / dt))
        if ctrl_ticks % inner_ticks:
            raise ValueError(
                f"the control period ({ctrl_ticks} physics steps) is not a whole "
                f"number of the loop's ({inner_ticks})"
            )
        loguru.logger.info(
            f"loop on the targets: every {inner_ticks} physics steps "
            f"({1.0 / (inner_ticks * dt):.0f} Hz), wrist stiffness x"
            f"{inner.scales['wrist_gain_scale']:g} damping x"
            f"{inner.scales['wrist_damping_scale']:g}"
        )
    episodes = hello["episodes"]
    cpus = sorted(os.sched_getaffinity(0))
    cores = len(cpus)
    threads = int(settings["num_threads"]) or max(cores // len(episodes), 1)

    def prepare() -> tuple[Reference, float]:
        """The reference (with the plan, if any) and the episodes' workers."""
        reference = Reference(
            paths["reference"],
            layout,
            model,
            ctrl_ticks * dt,
            end_tick * dt,
            1,
            settings["target_phase"],
            paths["plan"],
            loop=inner,
        )
        inline = settings["simulator"] == "none" or not settings["parallel"]
        # Each worker gets CPUs of its own when there are enough: planner worlds
        # that pin their threads (UniSim's) would otherwise all take the same.
        pinned = settings["pin_cpus"] and threads * len(episodes) <= cores
        loguru.logger.info(
            f"task {task.task_id[:12]} ({task.dataset}, hands "
            f"{list(task.hand_sides)}): {len(episodes)} episodes, {end_tick} ticks "
            f"of {dt:g} s, control every {ctrl_ticks} ticks, targets every "
            f"{inner_ticks}; simulator "
            f"{settings['simulator']}, {settings['num_samples']} samples x "
            f"{settings['max_num_iterations']} iterations, {threads} threads per "
            f"episode on {cores} cores"
        )
        started = time.perf_counter()
        for index, episode in enumerate(episodes):
            workers[episode["episode_id"]] = Worker(
                {
                    "settings": settings,
                    "task_dir": str(paths["task"]),
                    "reference_path": str(paths["reference"]),
                    "episode": episode,
                    "dt": dt,
                    "end_tick": end_tick,
                    "num_threads": threads,
                    "plan_path": str(paths["plan"]) if paths["plan"] else None,
                },
                str(paths["output"]),
                inline,
                cpus[index * threads : (index + 1) * threads] if pinned else None,
            )
        descriptions = [worker.ready() for worker in workers.values()]
        setup_s = time.perf_counter() - started
        loguru.logger.info(
            f"planner worlds ready in {setup_s:.1f} s: {descriptions[:1]}"
        )
        return reference, setup_s

    reference, setup_s = prepare()
    controller = controller_entry(settings, reference, paths["plan"])
    initial = layout.named(reference.initial_robot)
    client.send(
        stream,
        client.start_request(
            hello,
            method=method,
            controller=controller,
            initial_robot={episode["episode_id"]: initial for episode in episodes},
            control_dt_s=inner_ticks * dt,
            bodies=layout.bodies,
        ),
    )
    summaries: dict[str, dict] = {}
    plan_s, steps = 0.0, 0
    loop_s, server_s, exchanges = 0.0, 0.0, 0
    desired: dict[str, np.ndarray] = {}  # per episode, the set-points in force
    frames = receive(stream)
    while True:
        for frame in frames["episodes"]:
            if frame["done"] and frame["episode_id"] not in summaries:
                summaries[frame["episode_id"]] = workers[frame["episode_id"]].finish(
                    frame
                )
        if frames["done"]:
            break
        tick_started = time.perf_counter()
        active = [frame for frame in frames["episodes"] if not frame["done"]]
        # The plan is made on the control clock; between its ticks (a loop on
        # the targets has a shorter period) the set-points stay.
        planned = [
            frame
            for frame in active
            if frame["tick"] % ctrl_ticks == 0 or frame["episode_id"] not in desired
        ]
        for frame in planned:
            workers[frame["episode_id"]].submit(frame)
        for frame in planned:
            identity = frame["episode_id"]
            targets = workers[identity].targets()
            if targets is None:  # its planner failed: the episode goes on
                row = min(frame["tick"] // ctrl_ticks, len(reference.targets) - 1)
                targets = reference.targets[row]
            desired[identity] = targets
        commands = {}
        for frame in active:
            identity = frame["episode_id"]
            targets = desired[identity]
            if inner is not None:
                targets = inner.targets(targets, frame["robot_q"], frame["robot_dq"])[0]
            commands[identity] = {
                "tick": frame["tick"],
                "joint_targets": layout.named(targets),
            }
        exchanges += 1
        if planned:
            plan_s += time.perf_counter() - tick_started
            steps += 1
            if steps % int(settings["log_every"]) == 0:
                loguru.logger.info(
                    f"tick {active[0]['tick']}/{end_tick}: {len(active)} episodes, "
                    f"{plan_s / steps:.2f} s per control step"
                )
        else:
            loop_s += time.perf_counter() - tick_started
        asked = time.perf_counter()
        client.send(stream, {"type": "step", "commands": commands})
        frames = receive(stream)
        server_s += time.perf_counter() - asked
    motion_s = end_tick * dt
    totals = {
        "episodes": len(episodes),
        "control_steps": steps,
        "setup_s": setup_s,
        "planning_s": plan_s,
        # exchanges with the server, the time waited for it (its physics and
        # the messages), and the controller's time in exchanges without a plan
        "exchanges": exchanges,
        "server_s": server_s,
        "loop_s": loop_s,
        "motion_s": motion_s,
        "planning_s_per_motion_s": plan_s / motion_s,
        "threads_per_episode": threads,
    }
    return {"episodes": summaries, "totals": totals, "controller": controller}


def report(summary: dict) -> None:
    """One line per episode, and the planning time of the run."""
    for episode in summary["episodes"].values():
        if "planner_failure" in episode:
            loguru.logger.info(
                f"episode {episode['episode_id']}: {episode['reason']}; planner "
                f"failed: {episode['planner_failure']}"
            )
            continue
        if not episode["control_steps"]:
            loguru.logger.info(
                f"episode {episode['episode_id']} (seed {episode['seed']}): "
                f"{episode['reason']} before the first control: {episode['detail']}"
            )
            continue
        predict = (
            f"one-step prediction (median, max) object "
            f"{episode['predict_object_pos_median'] * 1e3:.3f} / "
            f"{episode['predict_object_pos_max'] * 1e3:.3f} mm, wrist "
            f"{episode['predict_wrist_pos_median'] * 1e3:.3f} / "
            f"{episode['predict_wrist_pos_max'] * 1e3:.3f} mm"
            if "predict_object_pos_median" in episode
            else "no prediction"
        )
        human = (
            f"from the human hand (worst hand, mean / max) wrist "
            f"{episode['human_wrist_pos_mean'] * 100:.1f} / "
            f"{episode['human_wrist_pos_max'] * 100:.1f} cm, "
            f"{np.degrees(episode['human_wrist_rot_mean']):.0f} / "
            f"{np.degrees(episode['human_wrist_rot_max']):.0f} deg"
            + (
                f", fingertips {episode['human_fingertip_mean'] * 100:.1f} / "
                f"{episode['human_fingertip_max'] * 100:.1f} cm; "
                if "human_fingertip_mean" in episode
                else "; "
            )
        )
        loguru.logger.info(
            f"episode {episode['episode_id']} (seed {episode['seed']}): "
            f"{episode['reason']} at tick {episode['ended_tick']}; object off "
            f"{episode['track_object_pos_mean'] * 100:.1f} cm mean, "
            f"{episode['track_object_pos_max'] * 100:.1f} cm max, "
            f"{np.degrees(episode['track_object_rot_mean']):.0f} deg mean; wrists "
            f"{episode['track_wrist_pos_mean'] * 100:.1f} cm mean; {human}{predict}"
            + (
                f"; stiff proposal at {episode['proposal_ticks']} of "
                f"{episode['control_steps']} control ticks"
                if "proposal_ticks" in episode
                else ""
            )
        )
    totals = summary["totals"]
    loguru.logger.info(
        f"planning {totals['planning_s']:.1f} s for {totals['motion_s']:.2f} s of "
        f"motion x {totals['episodes']} episodes: "
        f"{totals['planning_s_per_motion_s']:.1f} s per second of motion "
        f"(setup {totals['setup_s']:.1f} s)"
    )


def main() -> None:
    """Connect to the evaluation server and control its episodes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True, help="evaluate-server's socket")
    parser.add_argument("--method", default="spider", help="method identity")
    parser.add_argument("--case", help="suite case; finds the task and reference")
    parser.add_argument("--task", help="task directory (overrides task_dir)")
    parser.add_argument("overrides", nargs="*", help="settings, key=value")
    args = parser.parse_args()
    began = time.perf_counter()
    # Workers size their own thread pools; NumPy's must not multiply them.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    try:
        # Whatever fails before the connection (a setting that does not exist,
        # no task, a reference that cannot be built, a plan that is not there)
        # must not leave the server waiting for its timeout: it is told, and
        # the error is this run's.
        settings = load_settings(args.overrides)
        paths = resolve_paths(settings, args.task, args.case)
        (paths["output"] / "settings.json").write_text(json.dumps(settings, indent=1))
        build_s = 0.0
        if paths["reference"] is None:
            output = paths["output"] / "reference"
            build_s = make_reference(
                paths["task"],
                output,
                int(settings["reference_workers"]),
                settings["reference"],
                bool(settings["hold_unsupported"]),
            )
            paths["reference"] = output / "reference.npz"
            loguru.logger.info(f"reference built in {build_s:.1f} s: {output}")
        # A plan is given: replayed, tracked, or dropped for the fallback.
        planned = settings["simulator"] != "none" and paths["plan"] is not None
        if planned:
            settings = plan_settings(settings, paths)
    except Exception:
        loguru.logger.exception("the controller failed before it connected")
        release_server(args.socket)
        raise
    connect_s = time.perf_counter() - began
    workers: dict[str, Worker] = {}
    try:
        with socket.socket(socket.AF_UNIX) as stream:
            stream.connect(args.socket)
            summary = run(stream, settings, paths, args.method, workers)
    finally:
        for worker in workers.values():
            worker.stop()
    summary["paths"] = {key: str(value) for key, value in paths.items()}
    summary["totals"]["reference_build_s"] = build_s
    summary["totals"]["connect_s"] = connect_s  # with the reference's build
    # Whether a plan was to be used and was not (online with the fallback).
    summary["totals"]["fallback"] = bool(planned and paths["plan"] is None)
    (paths["output"] / "summary.json").write_text(json.dumps(summary, indent=1))
    report(summary)
    loguru.logger.info(f"records in {paths['output']}")


if __name__ == "__main__":
    sys.exit(main())
