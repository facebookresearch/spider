# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Kinematic reference of a DexRetargetBench (h2r-bench) task.

The bench gives a human demonstration (MANO hands and object poses at 30 Hz) and
a robot (two hands on free wrists) in one MuJoCo model. This module writes what
SPIDER's controller tracks on that task::

    python -m spider.preprocess.h2r_reference --task TASK_DIR --output OUT_DIR

``OUT_DIR/reference.npz`` holds (quaternions wxyz, rows on the demo's clock):

- ``time_s`` (T,), ``joint_names`` (J,), ``hand_sides`` (H,), ``object_names``
  (O,): the demo's clock, the bench's robot joint order, the hands that take
  part and the demo's objects.
- ``fingertip_ref`` (T, H, 5, 3) and ``wrist_ref`` (T, H, 7): the human hand as
  the bench scores it (its MANO correspondence): the five fingertip vertices and
  the MANO wrist expressed as the pose of the robot's wrist measurement frame.
- ``robot_ref`` (T, width): the retargeted robot motion in the bench's target
  layout (a world pose per wrist, an angle per finger joint).
- ``robot_grip`` (T, width): ``robot_ref`` with the last link of every finger
  whose human fingertip touches an object pressed into it (see ``grip_depth``).
- ``robot_followed`` (T, width): ``robot_grip`` eased in from rest and
  low-passed (``servo_filter_hz`` and the wrist's own filters): the motion the
  targets are computed for.
- ``robot_targets`` (T, width): targets that make the robot follow ``robot_grip``
  through the bench's soft servos (so where the reference touches an object,
  the servos squeeze it); rows are meant to be interpolated
  (:func:`sample_targets`), and sending them is the kinematic replay.
- ``qpos_ref`` (T, nq): ``robot_ref`` and the demo's objects as the model's qpos.
- ``initial_robot`` (width,): the initial pose, admissible by the bench's rule
  and holding what the human holds at the start; it is the first row of
  ``robot_grip``.
- ``contact_ref`` (T, H, 5) and ``contact_distance_m`` (T, H, 5): where a human
  fingertip is within 1.5 cm of a scored object, and its signed distance to the
  nearest object.
- ``built_with`` (a JSON string): what the file was built with
  (:func:`built_with`: the task, the settings, this module's ``REVISION``), so
  that whoever is given it can tell whether it is the one it would build.

``OUT_DIR/reference_report.json`` reports the reference's distance from the human
hand by the bench's measure, its penetration, the servo tracking error of the
robot alone, the initial-pose check and the time taken.

The retargeting works in the task's own model, in two passes over the frames.
The first fits each wrist pose and the finger joints to the human hand alone
(damped least squares): the bench's fingertip points on the human fingertips
(moved onto the object's surface where the human touches it), the wrist frame
on the MANO wrist, the finger joints near the human's. The second carries a
pose that penetrates nothing through the frames, as near to the fit as the
objects, the table and the other hand allow. The targets then invert the
servos along that motion, and the initial pose is checked by the bench's rule
and, where an object starts in the hand, by holding it in simulation.
:func:`build` is the entry point for a controller that builds its reference
itself, and what the command calls.
"""

from __future__ import annotations

import copy
import functools
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import h2r_io
import loguru
import mujoco
import numpy as np
import tyro
from scipy import ndimage, signal
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

# Raised whenever an array of a reference can change, for any settings, or a
# build gains an array that a controller's setting needs: a reference of
# another revision is not the one this module builds (:func:`built_with`).
REVISION = 26
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# The bench rejects an initial pose with a deeper contact (max_penetration_m).
BENCH_INITIAL_PENETRATION = 0.02
# Contacts within a hand are looked at only below this distance [m].
SELF_MARGIN = 0.002
# The grasp rules act on an object the demo lifts from this long before it
# leaves what it rests on to as long after it is back [s].
GRASP_LEAD = 0.3
# Object accelerations of the demo above this [m/s^2, and ten times that in
# rad/s^2] are not followed when the load on the fingers is computed: demos
# jump.
OBJECT_ACCELERATION = 10.0

# The benchmark's correspondence between the MANO hand and a robot hand. The
# wrist axes, the MANO vertices and the fingertip bodies with their points are
# the values of conf/evaluation/hands/sharpa_wave/correspondence.yaml of
# h2r-bench at commit 95f0c91 (h2r-bench, Copyright 2026 Mingrui Yu, Apache
# License 2.0): they are what the benchmark scores a hand against, so they are
# kept as they stand there. ``finger_joints`` and ``pads`` are this module's
# own: per finger the two robot bodies (of those the benchmark's keypoints.yaml
# lists) whose origins stand for its last two joints, with the MANO joints they
# are fitted to, and the name of its pad geom.
HAND_MODELS = {
    "sharpa_wave": {
        "mano_axes_in_wrist_frame": {
            "right": [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
            "left": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
        },
        "mano_vertices": (766, 327, 442, 578, 694),
        "fingertips": {
            "thumb": ("{side}_thumb_fingertip", (0.001396, 0.0, 0.000319)),
            "index": ("{side}_index_fingertip", (0.003567, 0.0, -0.001245)),
            "middle": ("{side}_middle_fingertip", (0.003567, 0.0, -0.001245)),
            "ring": ("{side}_ring_fingertip", (0.003567, 0.0, -0.001245)),
            "pinky": ("{side}_pinky_fingertip", (0.003567, 0.0, -0.001245)),
        },
        "finger_joints": {
            "thumb": (("{side}_thumb_PP", 14), ("{side}_thumb_DP", 15)),
            "index": (("{side}_index_MP", 2), ("{side}_index_DP", 3)),
            "middle": (("{side}_middle_MP", 5), ("{side}_middle_DP", 6)),
            "ring": (("{side}_ring_MP", 11), ("{side}_ring_DP", 12)),
            "pinky": (("{side}_pinky_MP", 8), ("{side}_pinky_DP", 9)),
        },
        "pads": "{side}_{finger}_elastomer",
    }
}


@dataclass
class ReferenceConfig:
    """Settings of the kinematic reference.

    Lengths are metres, angles radians, times seconds. The weights multiply
    residuals in those units.
    """

    # Retargeting: what the fit pulls on.
    tip_weight: float = 1.0
    distal_joint_weight: float = 0.3
    middle_joint_weight: float = 0.2
    wrist_position_weight: float = 0.5
    wrist_rotation_weight: float = 0.06
    rest_weight: float = 0.002
    # Frame to frame: the wrist's place relative to the human wrist, the fingers.
    offset_position_weight: float = 1.0
    offset_rotation_weight: float = 0.1
    smooth_weight: float = 0.01
    # Second pass: how the pose that penetrates nothing stays near the fit, in
    # wrist position, wrist rotation and finger joints.
    stay_position_weight: float = 1.0
    stay_rotation_weight: float = 0.15
    stay_joint_weight: float = 0.1
    stay_tip_weight: float = 1.0
    penetration_weight: float = 20.0
    # A human fingertip nearer than ``contact_on`` to an object is moved onto its
    # surface, and the robot's pad is drawn onto the object; both fade out at
    # ``contact_off``.
    contact_on: float = 0.005
    contact_off: float = 0.015
    contact_weight: float = 1.0
    # The targets follow the motion with the last link of every touching finger
    # pressed into the object, so that the servos squeeze it: as deep as the
    # finger's joint servos give way under its share of ``grip_safety`` times
    # the force that holds the object by friction against its weight and its
    # inertia in the demo (at least ``grip_force`` [N]), and at most
    # ``grip_depth``. 0 switches the grip off.
    grip_depth: float = 0.015
    grip_safety: float = 3.0
    grip_force: float = 1.0
    grip_weight: float = 3.0
    grip_iterations: int = 12
    grip_filter_hz: float = 3.0
    grip_wrist_weight: float = 5.0
    # Grasps the recorded hand does not show (off by default), on an object
    # the demo lifts with this hand. A thumb and one finger that alone touch it
    # without facing each other, where the part is thinner than
    # ``pinch_thickness`` under the thumb, go onto the two faces of the part,
    # opposite each other (0.03 is meant). Where the human palm is within
    # ``palm_reach`` of it (0.03 is meant) the robot's palm is drawn onto it:
    # a hand wrapped around a handle holds it against the palm.
    pinch_thickness: float = 0.0
    palm_reach: float = 0.0
    palm_weight: float = 3.0
    # The palm rule only where the human hand is wrapped around the object:
    # its weight rises from this many finger joints (not fingertips) on the
    # object to 1.5 more (0: wherever the palm is within reach; 2 is meant).
    palm_joints: float = 0.0
    # Half the thickness of a robot finger: the human finger joints are moved
    # this far out of the objects and above the table before the fit.
    finger_radius: float = 0.009
    # Smallest distance kept between the robot and the objects (fingertip pads
    # may touch), the table, the floor and the other hand.
    clearance: float = 0.001
    margin: float = 0.015
    damping: float = 1e-4
    # Largest move per step of a wrist [m, rad] and of a finger joint [rad]:
    # small against ``margin``, so that a step cannot pass through a surface.
    max_translation_step: float = 0.005
    max_rotation_step: float = 0.03
    max_joint_step: float = 0.06
    stall_iterations: int = 8
    # Second pass: largest move of a wrist or an object between two settled
    # poses [m]; a frame in which they move more is split.
    carry_step: float = 0.01
    first_frame_iterations: int = 300
    iterations: int = 40
    # Zero-phase low-pass of the human targets [Hz].
    filter_hz: float = 6.0
    # Servo compensation: the targets follow the motion eased in from rest over
    # ``start_blend`` (short: a clip that begins in motion is caught up with at
    # once; one that begins at rest is the same either way) and low-passed at
    # ``servo_filter_hz``.
    start_blend: float = 0.04
    servo_filter_hz: float = 5.0
    # The same low-pass for the wrist rotation alone when it should be lower
    # (0: ``servo_filter_hz``): the targets then turn the wrist more smoothly
    # than ``robot_grip`` does.
    servo_wrist_rotation_hz: float = 0.0
    # ... and for the wrist position alone (0: ``servo_filter_hz``): with both,
    # the wrist is asked to move more smoothly while the finger targets keep
    # ``servo_filter_hz`` (in-hand turning needs the fingers' faster motion).
    servo_wrist_position_hz: float = 0.0
    friction_speed: float = 0.2
    servo_iterations: int = 2
    physics_dt: float | None = None
    # Initial pose: deepest penetration of the robot accepted (the bench rejects
    # 0.02 between any two bodies), and how long each candidate is held in
    # simulation to see whether the objects stay.
    initial_penetration: float = 0.012
    hold_time: float = 0.3
    # Where an object that is off its support at the first frame still moves
    # more than ``hold_tolerance`` in that test, a first pose and grip targets
    # that hold it are searched by sampling in physics: ``initial_search``
    # samples (0: no search) in each of ``initial_search_iterations`` rounds.
    initial_search: int = 0
    initial_search_iterations: int = 6
    hold_tolerance: float = 0.003


def _rotation(quat: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.asarray(quat, dtype=float), scalar_first=True)


def _quat(rotation: Rotation) -> np.ndarray:
    return rotation.as_quat(scalar_first=True)


def _continuous(quat: np.ndarray) -> np.ndarray:
    """Unit quaternions (T, 4) with every row in the hemisphere of the previous one."""
    quat = np.array(quat, dtype=float)
    for i in range(1, len(quat)):
        if quat[i] @ quat[i - 1] < 0:
            quat[i] = -quat[i]
    return quat / np.linalg.norm(quat, axis=-1, keepdims=True)


def _lowpass(values: np.ndarray, rate_hz: float, cutoff_hz: float) -> np.ndarray:
    """Zero-phase second-order Butterworth low-pass along the first axis."""
    values = np.asarray(values, dtype=float)
    if cutoff_hz <= 0 or cutoff_hz >= 0.45 * rate_hz or len(values) < 16:
        return values.copy()
    b, a = signal.butter(2, cutoff_hz / (0.5 * rate_hz))
    return signal.filtfilt(b, a, values, axis=0)


def _lowpass_quat(quat: np.ndarray, rate_hz: float, cutoff_hz: float) -> np.ndarray:
    filtered = _lowpass(_continuous(quat), rate_hz, cutoff_hz)
    return filtered / np.linalg.norm(filtered, axis=-1, keepdims=True)


@dataclass
class Hand:
    """One robot hand in the task model."""

    side: str
    active: bool
    columns: np.ndarray  # target-layout columns: 7 wrist pose, then the fingers
    qpos: np.ndarray  # model qpos addresses of those columns
    dofs: np.ndarray  # model dof addresses: 6 wrist, then the fingers
    carriage: int  # body of the pose joint, which the wrist servo drives
    wrist_body: int
    frame_pos: np.ndarray  # wrist measurement frame in the wrist body
    frame_mat: np.ndarray
    mano_axes: np.ndarray
    tip_bodies: np.ndarray
    tip_points: np.ndarray
    joint_bodies: np.ndarray  # (5, 2): middle and distal joint bodies per finger
    mano_joints: np.ndarray  # (5, 2): the MANO joints they correspond to
    lower: np.ndarray  # finger joint range
    upper: np.ndarray
    servo: dict
    bodies: np.ndarray  # every body of the hand
    pads: np.ndarray  # fingertip pad geoms
    palm: np.ndarray  # collision geoms of the wrist body
    actuators: np.ndarray  # position actuator of every finger joint
    kp: np.ndarray  # their gains [Nm/rad]


class Scene:
    """A bench task: its model, robot layout, demo and the human hand it scores."""

    def __init__(self, task_dir: str | Path, hand_model: dict | None = None):
        self.task = task = h2r_io.load_task(task_dir)
        self.model = model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        semantics = task.robot.semantics
        self.joint_names = list(semantics["joint_names"])
        self.layout = h2r_io.joint_layout(semantics)
        self.time_s = np.asarray(task.demo.time_s, dtype=float)
        self.rate_hz = float(task.demo.reference_hz)
        self.hand_sides = tuple(task.hand_sides)
        self.cache = {}  # solvers that stages keep between calls
        hand_model = hand_model or HAND_MODELS[semantics["hand"]]
        self.mano_vertices = list(hand_model["mano_vertices"])

        # Where each column of a target row lives in the model's qpos: a wrist
        # pose is the seven numbers of its free joint, a finger joint its one.
        address = {}
        for name, (columns, _) in self.layout.items():
            joint = model.joint(name)
            free = joint.type[0] == mujoco.mjtJoint.mjJNT_FREE
            count = columns.stop - columns.start
            if count != (7 if free else 1):
                raise ValueError(
                    f"{name} has {count} target columns, which a "
                    f"{'free' if free else 'one-dof'} joint of the model cannot take"
                )
            first = int(joint.qposadr[0])
            for offset in range(count):
                address[columns.start + offset] = first + offset
        self.width = len(address)
        self.q_indices = np.array([address[column] for column in range(self.width)])

        self.hands = {}
        for side, entry in semantics["hands"].items():
            arm, fingers = entry["arm"], entry["fingers"]
            if arm["control"] != "pose" or len(arm["joints"]) != 1:
                raise NotImplementedError(
                    f"The {side} arm must be one pose joint; got {arm['joints']}"
                )
            wrist = model.joint(arm["joints"][0])
            joints = [model.joint(name) for name in fingers["joints"]]
            columns = list(range(*self.layout[wrist.name][0].indices(self.width)))
            columns += [self.layout[joint.name][0].start for joint in joints]
            frame = np.asarray(entry["wrist_frame_in_body"], dtype=float)
            carriage = int(wrist.bodyid[0])
            bodies = [
                body
                for body in range(model.nbody)
                if body == carriage or self._below(body, carriage)
            ]
            tips = [hand_model["fingertips"][finger] for finger in FINGERS]
            mids = [hand_model["finger_joints"][finger] for finger in FINGERS]
            actuators = []
            for joint in joints:
                match = np.flatnonzero(model.actuator_trnid[:, 0] == joint.id)
                if len(match) != 1:
                    raise ValueError(f"Joint {joint.name} needs one actuator")
                actuators.append(match[0])
            self.hands[side] = Hand(
                side=side,
                active=side in self.hand_sides,
                columns=np.array(columns),
                qpos=np.r_[
                    wrist.qposadr[0] + np.arange(7), [j.qposadr[0] for j in joints]
                ],
                dofs=np.r_[
                    wrist.dofadr[0] + np.arange(6), [j.dofadr[0] for j in joints]
                ],
                carriage=carriage,
                wrist_body=model.body(entry["wrist_body"]).id,
                frame_pos=frame[:3],
                frame_mat=_rotation(frame[3:]).as_matrix(),
                mano_axes=np.asarray(
                    hand_model["mano_axes_in_wrist_frame"][side], dtype=float
                ),
                tip_bodies=np.array(
                    [model.body(body.format(side=side)).id for body, _ in tips]
                ),
                tip_points=np.array([point for _, point in tips], dtype=float),
                joint_bodies=np.array(
                    [
                        [model.body(body.format(side=side)).id for body, _ in pair]
                        for pair in mids
                    ]
                ),
                mano_joints=np.array([[index for _, index in pair] for pair in mids]),
                lower=np.array([j.range[0] for j in joints]),
                upper=np.array([j.range[1] for j in joints]),
                servo=semantics["pose_servos"][wrist.name],
                bodies=np.array(bodies),
                pads=np.array(
                    [
                        model.geom(
                            hand_model["pads"].format(side=side, finger=finger)
                        ).id
                        for finger in FINGERS
                    ]
                ),
                palm=np.flatnonzero(
                    (model.geom_bodyid == model.body(entry["wrist_body"]).id)
                    & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
                ),
                actuators=np.array(actuators),
                kp=model.actuator_gainprm[actuators, 0].copy(),
            )
        self.active = [self.hands[side] for side in self.hand_sides]
        self.robot_bodies = np.concatenate([h.bodies for h in self.hands.values()])

        # The demo's objects as model qpos at every frame; everything else as in
        # the keyframe the bench starts from.
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "reference_initial")
        base = model.key_qpos[key] if key >= 0 else model.qpos0
        self.qpos = np.tile(base, (len(self.time_s), 1))
        self.object_bodies = []
        for obj in task.demo.objects.values():
            self.object_bodies += [model.body(body).id for body in obj.parts.values()]
            if obj.root_joint:
                address = model.joint(obj.root_joint).qposadr[0]
                position, rotation = task.demo.part_pose(obj.root_part)
                self.qpos[:, address : address + 3] = position
                self.qpos[:, address + 3 : address + 7] = rotation
            for joint in obj.joints:
                address = model.joint(joint.mjcf_name).qposadr[0]
                self.qpos[:, address] = joint.position_rad
        # The objects: name, root body, bodies, and free joint (None when fixed).
        self.objects = [
            {
                "name": obj.name,
                "root": model.body(obj.root_body).id,
                "bodies": [model.body(body).id for body in obj.parts.values()],
                "joint": model.joint(obj.root_joint).id if obj.root_joint else None,
            }
            for obj in task.demo.objects.values()
        ]
        self.scoring_bodies = [
            model.body(body).id
            for obj in task.demo.objects.values()
            for part, body in obj.parts.items()
            if part in task.demo.scoring_parts
        ]

        # The human hand as the bench scores it.
        self.human = {}
        for hand in self.active:
            demo = task.demo.hands[hand.side]
            mano = _rotation(demo.mano_quat[:, 0]).as_matrix()
            self.human[hand.side] = {
                "tips": np.asarray(demo.vertices_m[:, self.mano_vertices], float),
                "wrist_pos": np.asarray(demo.mano_trans, dtype=float),
                # Wrist measurement frame whose MANO axes are the human's.
                "wrist_mat": mano @ hand.mano_axes.T,
                "joints": np.asarray(demo.joints_m, dtype=float)[:, hand.mano_joints],
                # Points on the palm side of the hand: the knuckles and halfway
                # from them to the wrist, 12 mm out of the palm.
                "palm": np.zeros((len(self.time_s), 8, 3)),
            }
            knuckles = np.asarray(demo.joints_m, dtype=float)[:, [1, 4, 10, 7]]
            wrist = np.asarray(demo.joints_m, dtype=float)[:, [0]]
            inner = np.concatenate([knuckles, 0.5 * (knuckles + wrist)], axis=1)
            self.human[hand.side]["palm"] = (
                inner + 0.012 * self.human[hand.side]["wrist_mat"][:, None, :, 0]
            )

    def _below(self, body: int, ancestor: int) -> bool:
        while body:
            body = int(self.model.body_parentid[body])
            if body == ancestor:
                return True
        return False

    def set_robot(self, data: mujoco.MjData, row: np.ndarray) -> None:
        """Write one target-layout row into ``data.qpos`` (objects untouched)."""
        data.qpos[self.q_indices] = row

    def wrist_frame(self, data: mujoco.MjData, hand: Hand):
        """World position and rotation matrix of a hand's wrist measurement frame."""
        mat = data.xmat[hand.wrist_body].reshape(3, 3)
        return data.xpos[hand.wrist_body] + mat @ hand.frame_pos, mat @ hand.frame_mat

    def fingertips(self, data: mujoco.MjData, hand: Hand) -> np.ndarray:
        """World positions (5, 3) of the bench's fingertip points of a hand."""
        mats = data.xmat[hand.tip_bodies].reshape(-1, 3, 3)
        return data.xpos[hand.tip_bodies] + np.einsum(
            "kij,kj->ki", mats, hand.tip_points
        )

    def hand_errors(self, rows: np.ndarray, frames: np.ndarray | None = None) -> dict:
        """Distance of robot poses from the human hand, by the bench's measure.

        The three measures are those of h2r-bench's ``human_hand_errors``
        (``evaluation/metrics.py``, commit ``95f0c91``), in this module's own
        statements; the benchmark's scorer gives the reported ones.

        Args:
            rows: Robot poses (N, width) in the target layout.
            frames: The demo frame of every row; all frames in order by default.

        Returns:
            Per participating hand, the mean fingertip distance [m], the wrist
            distance [m] and the wrist rotation angle [deg], each (N,).
        """
        frames = np.arange(len(rows)) if frames is None else np.asarray(frames)
        errors = {h.side: np.empty((3, len(rows))) for h in self.active}
        data = mujoco.MjData(self.model)
        for i, (row, frame) in enumerate(zip(rows, frames, strict=True)):
            data.qpos[:] = self.qpos[frame]
            self.set_robot(data, row)
            mujoco.mj_kinematics(self.model, data)
            for hand in self.active:
                human, out = self.human[hand.side], errors[hand.side]
                wrist_pos, wrist_mat = self.wrist_frame(data, hand)
                gaps = self.fingertips(data, hand) - human["tips"][frame]
                out[0, i] = np.linalg.norm(gaps, axis=1).mean()
                out[1, i] = np.linalg.norm(wrist_pos - human["wrist_pos"][frame])
                # The angle of the turn from the human wrist to the robot's frame.
                turn = Rotation.from_matrix(human["wrist_mat"][frame].T @ wrist_mat)
                out[2, i] = np.degrees(turn.magnitude())
        return errors

    def penetration(self, rows: np.ndarray, frames: np.ndarray | None = None) -> dict:
        """Deepest penetration [m] of the robot at every row, by what it touches.

        Contacts of the task's own model (no margin), with the demo's objects at
        their reference poses: ``object``, ``environment`` (table, floor) and
        ``robot`` (hand against hand or itself), each (N,).
        """
        frames = np.arange(len(rows)) if frames is None else np.asarray(frames)
        depth = {key: np.zeros(len(rows)) for key in ("object", "environment", "robot")}
        data = mujoco.MjData(self.model)
        robot = np.zeros(self.model.nbody, dtype=bool)
        robot[self.robot_bodies] = True
        for i, (row, frame) in enumerate(zip(rows, frames, strict=True)):
            data.qpos[:] = self.qpos[frame]
            self.set_robot(data, row)
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_collision(self.model, data)
            for contact in data.contact[: data.ncon]:
                body = self.model.geom_bodyid[contact.geom]
                if not robot[body].any() or contact.dist >= 0:
                    continue
                other = body[~robot[body]]
                key = (
                    "robot"
                    if not len(other)
                    else "object"
                    if other[0] in self.object_bodies
                    else "environment"
                )
                depth[key][i] = max(depth[key][i], -contact.dist)
        return depth

    def initial_check(self, row: np.ndarray) -> dict:
        """The bench's admission rule for an initial pose (PhysicsBatch.initialization).

        This reproduces the check of the benchmark's server (``PhysicsBatch`` of
        h2r-bench at commit ``95f0c91``: joint ranges within 1e-6, the deepest
        contact after a forward pass) in this module's own statements, so that a
        pose can be judged before it is sent.

        Returns:
            Whether every finger joint is in its range, the deepest penetration [m]
            of any contact of the scene at the first frame (the bench's measure;
            it includes the demo's own objects) with its geoms, and the deepest
            penetration of the robot.
        """
        model = self.model
        row = np.asarray(row, dtype=np.float32).astype(float)
        data = mujoco.MjData(model)
        data.qpos[:] = self.qpos[0]
        self.set_robot(data, row)
        in_range = True
        for hand in self.hands.values():
            fingers = row[hand.columns[7:]]
            in_range &= bool(
                (fingers >= hand.lower - 1e-6).all()
                and (fingers <= hand.upper + 1e-6).all()
            )
        mujoco.mj_forward(model, data)
        robot = np.zeros(model.nbody, dtype=bool)
        robot[self.robot_bodies] = True
        deepest, pair, robot_deepest = 0.0, None, 0.0
        for contact in data.contact[: data.ncon]:
            if -contact.dist > deepest:
                deepest = float(-contact.dist)
                pair = [model.geom(int(g)).name for g in contact.geom]
            if robot[model.geom_bodyid[contact.geom]].any():
                robot_deepest = max(robot_deepest, float(-contact.dist))
        return {
            "joints_in_range": in_range,
            "penetration_m": deepest,
            "geoms": pair,
            "robot_penetration_m": robot_deepest,
        }


class Probe:
    """Signed distance from world points to the objects' collision geometry."""

    def __init__(self, scene: Scene, reach: float = 0.05):
        spec = mujoco.MjSpec.from_file(str(scene.task.scene_xml))
        body = spec.worldbody.add_body(name="h2r_reference_probe", mocap=True)
        body.add_geom(
            name="h2r_reference_probe",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[1e-6, 0, 0],
            contype=0,
            conaffinity=0,
        )
        self.model = model = spec.compile()
        self.data = mujoco.MjData(model)
        self.scene, self.reach = scene, reach
        self.probe = model.geom("h2r_reference_probe").id
        names = [scene.model.body(body).name for body in scene.object_bodies]
        self.bodies = [model.body(name).id for name in names]
        collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.geoms = [
            np.flatnonzero((model.geom_bodyid == body) & collides)
            for body in self.bodies
        ]
        self.scored = np.array(
            [body in scene.scoring_bodies for body in scene.object_bodies]
        )
        # Per part (and -1 for none): its object's root body and number, and
        # the friction between it and a fingertip pad.
        roots = {}
        for obj in scene.task.demo.objects.values():
            root = scene.model.body(obj.root_body).id
            roots.update({scene.model.body(b).id: root for b in obj.parts.values()})
        self.object_of_part = np.array([roots[b] for b in scene.object_bodies] + [-1])
        self.parts_of_object = [
            np.flatnonzero(self.object_of_part[:-1] == obj["root"])
            for obj in scene.objects
        ]
        roots = [obj["root"] for obj in scene.objects]
        self.object_number = np.array(
            [roots.index(root) for root in self.object_of_part[:-1]] + [-1]
        )
        pads = np.concatenate([hand.pads for hand in scene.hands.values()])
        friction = []
        for geoms in self.geoms:
            friction.append(scene.model.geom_friction[pads, 0].max())
            if len(geoms):
                friction[-1] = max(friction[-1], model.geom_friction[geoms, 0].max())
        self.friction = np.maximum(np.array(friction + [1.0]), 1e-3)

    def distance(self, point: np.ndarray, part: int) -> float:
        """Signed distance of a point to a part, at the frame of ``distances``."""
        model, data = self.model, self.data
        data.geom_xpos[self.probe] = point
        return min(
            (
                mujoco.mj_geomDistance(model, data, self.probe, geom, self.reach, None)
                for geom in self.geoms[part]
            ),
            default=self.reach,
        )

    def outward(self, point, part: int, distance: float, nearest) -> np.ndarray:
        """Unit vector out of a part's surface near a point.

        From the nearest surface point to the point (or back, inside the part);
        on the surface itself, the direction in which the distance grows.
        """
        if abs(distance) > 5e-4:
            normal = np.sign(distance) * (point - nearest)
        else:
            step = 0.002 * np.eye(3)
            normal = np.array(
                [
                    self.distance(point + e, part) - self.distance(point - e, part)
                    for e in step
                ]
            )
        return normal / max(np.linalg.norm(normal), 1e-12)

    def chord(self, point: np.ndarray, direction: np.ndarray, part: int):
        """The stretch of a line through a point inside a part that stays in it.

        By the part's collision pieces (convex, so a line is inside each over
        one interval), at the frame of ``distances``; pieces less than a
        millimetre apart count as joined.

        Returns:
            The two ends (2, 3), behind the point and ahead of it along
            ``direction``, and the outward surface normals there (2, 3); None
            when the point is not inside the part.
        """
        model, data = self.model, self.data
        spans = []
        for geom in self.geoms[part]:
            length = (
                np.linalg.norm(data.geom_xpos[geom] - point)
                + model.geom_rbound[geom]
                + 0.01
            )
            hits = []
            for sign in (1.0, -1.0):
                normal = np.zeros(3)
                start, way = point - sign * length * direction, sign * direction
                if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                    hit = mujoco.mj_rayMesh(model, data, geom, start, way, normal)
                else:
                    hit = mujoco.mju_rayGeom(
                        data.geom_xpos[geom],
                        data.geom_xmat[geom],
                        model.geom_size[geom],
                        start,
                        way,
                        model.geom_type[geom],
                        normal,
                    )
                if hit < 0:
                    break
                hits.append((sign * (hit - length), -normal * np.sign(normal @ way)))
            if len(hits) == 2 and hits[0][0] < hits[1][0]:
                spans.append(hits)
        low = high = None
        gap, grown = 0.001, True
        while grown:
            grown = False
            for enter, leave in spans:
                if low is None:
                    inside = enter[0] <= gap and leave[0] >= -gap
                else:
                    inside = enter[0] <= high[0] + gap and leave[0] >= low[0] - gap
                if not inside:
                    continue
                if low is None or enter[0] < low[0]:
                    low, grown = enter, True
                if high is None or leave[0] > high[0]:
                    high, grown = leave, True
        if low is None:
            return None
        ends = np.array([point + low[0] * direction, point + high[0] * direction])
        return ends, np.array([low[1], high[1]])

    def distances(self, frame: int, points: np.ndarray):
        """Signed distance of points (N, 3) to every object part at a demo frame.

        Returns:
            The distance (N, P) to each part (``reach`` where farther) and the
            nearest surface point (N, P, 3).
        """
        model, data = self.model, self.data
        data.qpos[: self.scene.model.nq] = self.scene.qpos[frame]
        mujoco.mj_kinematics(model, data)
        distance = np.full((len(points), len(self.geoms)), self.reach)
        nearest = np.zeros((len(points), len(self.geoms), 3))
        fromto = np.zeros(6)
        for i, point in enumerate(points):
            data.geom_xpos[self.probe] = point
            for part, geoms in enumerate(self.geoms):
                gap = np.linalg.norm(data.geom_xpos[geoms] - point, axis=-1)
                for geom in geoms[gap - model.geom_rbound[geoms] < self.reach]:
                    value = mujoco.mj_geomDistance(
                        model, data, self.probe, geom, self.reach, fromto
                    )
                    if value < distance[i, part]:
                        distance[i, part] = value
                        nearest[i, part] = fromto[3:]
        return distance, nearest


class Retargeter:
    """Per-frame fit of the robot hands to the human hands in the task model.

    Each step is a damped least-squares step on the fidelity terms inside the
    joint ranges, with every nearby surface as a linearised one-sided constraint
    (a stiff penalty on the constraints the step would violate).
    """

    def __init__(self, scene: Scene, config: ReferenceConfig):
        self.scene, self.config = scene, config
        # The task model with a contact margin, so that the fit sees a surface
        # before the robot is inside it: 15 mm around everything that is not the
        # robot, 2 mm within a hand (only what nearly penetrates matters there).
        # A participating hand collides with itself, the objects and the
        # environment; nothing else collides here. Two participating hands meet
        # in a second model, with the wide margin between them.
        self.model = model = copy.copy(scene.model)
        self.data = mujoco.MjData(model)
        self.hand_of_body = np.full(model.nbody, -1)
        for index, hand in enumerate(scene.hands.values()):
            self.hand_of_body[hand.bodies] = index
        hand_of_geom = self.hand_of_body[model.geom_bodyid]
        collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        active = [list(scene.hands).index(hand.side) for hand in scene.active]
        model.geom_margin[:] = np.where(hand_of_geom >= 0, SELF_MARGIN, config.margin)
        model.geom_contype[:] = 0
        model.geom_conaffinity[:] = np.where(
            collides & (hand_of_geom < 0), (1 << len(active)) - 1, 0
        )
        for bit, index in enumerate(active):
            mine = collides & (hand_of_geom == index)
            model.geom_contype[mine] = model.geom_conaffinity[mine] = 1 << bit
        self.pair_model = None
        if len(active) == 2:
            self.pair_model = pair = copy.copy(scene.model)
            pair.geom_margin[:] = config.margin
            pair.geom_contype[:] = collides & (hand_of_geom == active[0])
            pair.geom_conaffinity[:] = collides & (hand_of_geom == active[1])
        elif len(active) > 2:
            raise NotImplementedError("More than two participating hands")
        self.object_body = np.zeros(model.nbody, dtype=bool)
        self.object_body[scene.object_bodies] = True
        # Fingertip pad geoms: their hand (among the active ones) and finger.
        self.pad = np.full((model.ngeom, 2), -1)
        # Every geom of a finger's last link (the pad and its shell).
        self.distal = np.full((model.ngeom, 2), -1)
        # Palm geoms: their hand (among the active ones). They see the objects
        # from farther away when the palm is drawn onto them.
        self.palm = np.full(model.ngeom, -1)
        for index, hand in enumerate(scene.active):
            self.palm[hand.palm] = index
            if config.palm_reach > 0:
                model.geom_margin[hand.palm] = max(
                    config.margin, config.palm_reach + 0.01
                )
        # Whether touching pads are pressed ``grip_depth`` into the object.
        self.grip = False
        self.dofs = np.concatenate([hand.dofs for hand in scene.active])
        self.columns = {}
        start = 0
        for index, hand in enumerate(scene.active):
            for finger, pad in enumerate(hand.pads):
                self.pad[pad] = index, finger
                on_tip = model.geom_bodyid == model.geom_bodyid[pad]
                self.distal[on_tip] = index, finger
            self.columns[hand.side] = np.arange(start, start + len(hand.dofs))
            start += len(hand.dofs)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        # Per body, the Jacobians of its origin's velocity and of its angular
        # velocity over the fitted dofs, filled on demand at every pose.
        self._jac = np.zeros((model.nbody, 2, 3, len(self.dofs)))
        self._jac_valid = np.zeros(model.nbody, dtype=bool)

    def _body_jac(self, body: int):
        """Jacobians of a body origin's velocity and of its angular velocity."""
        if not self._jac_valid[body]:
            mujoco.mj_jacBody(self.model, self.data, self._jacp, self._jacr, body)
            self._jac[body, 0] = self._jacp[:, self.dofs]
            self._jac[body, 1] = self._jacr[:, self.dofs]
            self._jac_valid[body] = True
        return self._jac[body, 0], self._jac[body, 1]

    def _point_jac(self, point: np.ndarray, body: int) -> np.ndarray:
        jacp, jacr = self._body_jac(body)
        x, y, z = point - self.data.xpos[body]
        out = jacp.copy()
        out[0] += jacr[1] * z - jacr[2] * y
        out[1] += jacr[2] * x - jacr[0] * z
        out[2] += jacr[0] * y - jacr[1] * x
        return out

    def _dof_rows(self, hand: Hand, error: np.ndarray, weights: np.ndarray):
        """Residual rows on a hand's own coordinates (6 wrist dofs, then fingers)."""
        columns = self.columns[hand.side]
        keep = weights > 0
        block = np.zeros((int(keep.sum()), len(self.dofs)))
        block[np.arange(len(block)), columns[keep]] = weights[keep]
        return weights[keep] * error[keep], block

    def _pose_error(self, hand: Hand, row: np.ndarray) -> np.ndarray:
        """A hand's coordinates minus a target-layout row, in dof coordinates."""
        qpos = self.data.qpos[hand.qpos]
        return np.r_[
            qpos[:3] - row[:3], _rotvec(qpos[3:7], row[3:7]), qpos[7:] - row[7:]
        ]

    def _tip_terms(self, hand: Hand, target: dict):
        """Residuals of a hand's fingertip points on their targets."""
        tips = self.scene.fingertips(self.data, hand)
        jacobian = [
            self._point_jac(tips[k], hand.tip_bodies[k]) for k in range(len(FINGERS))
        ]
        # ``keep`` (5,): fingertips that weigh more than the others (h2r_hold).
        weight = self.config.tip_weight * target.get("keep", np.ones(len(FINGERS)))
        return (
            (weight[:, None] * (tips - target["tips"])).ravel(),
            np.repeat(weight, 3)[:, None] * np.vstack(jacobian),
        )

    def _fit_terms(self, targets: dict, prior: dict | None, hands=None):
        """Residuals of the fit to the human hand and their Jacobian."""
        scene, config, data = self.scene, self.config, self.data
        res, jac = [], []
        quat = np.zeros(4)
        for hand in hands or scene.active:
            target = targets[hand.side]
            position, mat = scene.wrist_frame(data, hand)
            jacp, jacr = self._body_jac(hand.wrist_body)
            res.append(config.wrist_position_weight * (position - target["wrist_pos"]))
            jac.append(
                config.wrist_position_weight
                * self._point_jac(position, hand.wrist_body)
            )
            mujoco.mju_mat2Quat(quat, mat.ravel())
            res.append(
                config.wrist_rotation_weight * _rotvec(quat, target["wrist_quat"])
            )
            jac.append(config.wrist_rotation_weight * (target["wrist_mat"].T @ jacr))
            rows = self._tip_terms(hand, target)
            res.append(rows[0])
            jac.append(rows[1])
            for k in range(len(FINGERS)):
                for j, weight in enumerate(
                    (config.middle_joint_weight, config.distal_joint_weight)
                ):
                    body = hand.joint_bodies[k, j]
                    res.append(weight * (data.xpos[body] - target["joints"][k, j]))
                    jac.append(weight * self._body_jac(body)[0])
            # Finger posture near the open hand; and, from the second frame on,
            # the wrist near where it sat relative to the human wrist and the
            # fingers near their last angles.
            count = len(hand.dofs)
            identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            anchors = [
                (
                    np.r_[identity, np.clip(0.0, hand.lower, hand.upper)],
                    np.r_[np.zeros(6), np.full(count - 6, config.rest_weight)],
                )
            ]
            if prior is not None:
                anchors.append(
                    (
                        prior[hand.side],
                        np.r_[
                            np.full(3, config.offset_position_weight),
                            np.full(3, config.offset_rotation_weight),
                            np.full(count - 6, config.smooth_weight),
                        ],
                    )
                )
            for anchor, weights in anchors:
                rows = self._dof_rows(hand, self._pose_error(hand, anchor), weights)
                res.append(rows[0])
                jac.append(rows[1])
        return np.concatenate([np.ravel(r) for r in res]), np.vstack(jac)

    def _anchor_terms(self, anchor: np.ndarray, targets: dict | None, hands=None):
        """Residuals that keep hands at a row and their fingertips on the targets."""
        config = self.config
        res, jac = [], []
        for hand in hands or self.scene.active:
            if targets is not None and config.stay_tip_weight > 0 and not self.grip:
                rows = self._tip_terms(hand, targets[hand.side])
                res.append(config.stay_tip_weight * rows[0])
                jac.append(config.stay_tip_weight * rows[1])
            # A grip comes from the fingers: the wrist stays.
            wrist = config.grip_wrist_weight if self.grip else 1.0
            weights = np.r_[
                np.full(3, wrist * config.stay_position_weight),
                np.full(3, wrist * config.stay_rotation_weight),
                np.full(len(hand.dofs) - 6, config.stay_joint_weight),
            ]
            error = self._pose_error(hand, anchor[hand.columns])
            rows = self._dof_rows(hand, error, weights)
            res.append(rows[0])
            jac.append(rows[1])
        return np.concatenate(res), np.vstack(jac)

    def _contacts(self, targets: dict | None, only: Hand | None = None):
        """Nearby surfaces: one-sided constraints and the pull on touching pads.

        Returns:
            The clearance (K,) of every robot contact (negative where violated)
            and its derivative (K, dofs); and the residuals and Jacobian rows
            that draw the pads of touching fingers onto the object.
        """
        config, model, data = self.config, self.model, self.data
        found = []
        for collision in (model, self.pair_model):
            if collision is not None:
                mujoco.mj_collision(collision, data)
                if data.ncon:
                    contact = data.contact
                    found.append(
                        (
                            contact.geom.copy(),
                            contact.dist.copy(),
                            contact.frame[:, :3].copy(),
                            contact.pos.copy(),
                        )
                    )
        empty = np.zeros((0, len(self.dofs)))
        if not found:
            return np.zeros(0), empty, np.zeros(0), empty
        geoms, distance, normal, point = (
            np.concatenate(x) for x in zip(*found, strict=True)
        )
        bodies = model.geom_bodyid[geoms]
        hands = self.hand_of_body[bodies]
        same = (hands[:, 0] >= 0) & (hands[:, 0] == hands[:, 1])
        # Within a hand only what (nearly) penetrates matters.
        keep = ~(same & (distance > SELF_MARGIN))
        if only is not None:
            keep &= np.isin(bodies, only.bodies).any(axis=1)
        if not keep.any():
            return np.zeros(0), empty, np.zeros(0), empty
        geoms, bodies, distance = geoms[keep], bodies[keep], distance[keep]
        normal, point, same = normal[keep], point[keep], same[keep]
        count = len(distance)
        jacobian = np.zeros((count, len(self.dofs)))
        for column, sign in ((0, -1.0), (1, 1.0)):
            body = bodies[:, column]
            rows = np.flatnonzero(self.hand_of_body[body] >= 0)
            if not len(rows):
                continue
            body = body[rows]
            for index in np.unique(body[~self._jac_valid[body]]):
                self._body_jac(index)
            jac = self._jac[body]
            arm = _cross(point[rows] - data.xpos[body], normal[rows])
            jacobian[rows] += sign * (
                np.einsum("ki,kin->kn", normal[rows], jac[:, 0])
                + np.einsum("ki,kin->kn", arm, jac[:, 1])
            )
        # Per contact, the hand and finger of the pad (or last link) involved.
        rows = np.arange(count)
        pads = self.pad[geoms]
        hand_index, finger = pads[rows, (pads[:, 1, 0] >= 0).astype(int)].T
        tips = self.distal[geoms]
        tip_hand, tip_finger = tips[rows, (tips[:, 1, 0] >= 0).astype(int)].T
        on_object = self.object_body[bodies].any(axis=1)
        touching = (hand_index >= 0) & on_object
        # Fingertip pads may touch an object, and a hand itself; everything else
        # keeps a gap.
        gap = np.where(touching | same, 0.0, config.clearance)
        pull = np.zeros(count)
        if targets is not None:
            for k in np.flatnonzero((tip_hand >= 0) & on_object):
                hand = self.scene.active[tip_hand[k]]
                target = targets[hand.side]
                pull[k] = target["pull"][tip_finger[k]]
                if self.grip and pull[k] > 0:
                    # The last link of a touching finger goes as far into the
                    # object as its joint servos give way under the grip force.
                    fingers = jacobian[k, self.columns[hand.side][6:]]
                    give = float(fingers**2 @ (1.0 / hand.kp))
                    depth = pull[k] * target["force"][tip_finger[k]] * give
                    gap[k] = -min(depth, config.grip_depth)
            pull[~touching] = 0.0
        clearance = distance - gap
        # The nearest object contact of every pad that should touch.
        attract = np.zeros(count, dtype=bool)
        for h in range(len(self.scene.active)):
            for f in range(len(FINGERS)):
                mine = np.flatnonzero((hand_index == h) & (finger == f) & (pull > 0))
                if len(mine):
                    attract[mine[clearance[mine].argmin()]] = True
        weight = (config.grip_weight if self.grip else config.contact_weight) * pull[
            attract
        ]
        # The palm of a hand that carries an object on it, likewise.
        if targets is not None and config.palm_reach > 0:
            palms = np.where(on_object, self.palm[geoms].max(axis=1), -1)
            for h, hand in enumerate(self.scene.active):
                mine = np.flatnonzero(palms == h)
                rest = targets[hand.side]["palm"]
                if len(mine) and rest > 0:
                    nearest = mine[clearance[mine].argmin()]
                    attract[nearest] = True
                    pull[nearest] = (
                        config.palm_weight
                        * rest
                        / max(
                            config.grip_weight if self.grip else config.contact_weight,
                            1e-9,
                        )
                    )
            weight = (
                config.grip_weight if self.grip else config.contact_weight
            ) * pull[attract]
        return (
            clearance,
            jacobian,
            weight * clearance[attract],
            weight[:, None] * jacobian[attract],
        )

    def _step(self, residual, jacobian, clearance, constraint, free) -> np.ndarray:
        """Damped least-squares step within the joint ranges, of limited length.

        Among surfaces a step is short enough not to pass through one; in free
        space (``free``) it may be ten times as long.
        """
        scene, config = self.scene, self.config
        count = len(self.dofs)
        lower, upper = np.full(count, -np.inf), np.full(count, np.inf)
        limit = np.zeros(count)
        longer = 10.0 if free else 1.0
        for hand in scene.active:
            columns = self.columns[hand.side]
            limit[columns[:3]] = longer * config.max_translation_step
            limit[columns[3:6]] = longer * config.max_rotation_step
            limit[columns[6:]] = longer * config.max_joint_step
            fingers = self.data.qpos[hand.qpos[7:]]
            lower[columns[6:]] = np.minimum(hand.lower + 1e-4 - fingers, 0.0)
            upper[columns[6:]] = np.maximum(hand.upper - 1e-4 - fingers, 0.0)
        hessian = jacobian.T @ jacobian + config.damping * np.eye(count)
        gradient = jacobian.T @ residual
        weight = config.penetration_weight**2
        active = clearance < 0
        step = np.zeros(count)
        for attempt in range(8):
            rows = constraint[active]
            step = _box_solve(
                hessian + weight * rows.T @ rows,
                gradient + weight * rows.T @ clearance[active],
                lower,
                upper,
            )
            ahead = clearance + constraint @ step
            violated = ahead < 0
            if (violated == active).all():
                break
            # When the set does not settle, hold everything it touched.
            active = violated | active if attempt == 6 else violated
        # A whole step in one direction, shortened to the largest move allowed.
        return step / max(1.0, np.max(np.abs(step) / limit))

    def hand_cost(self, hand: Hand, anchor: np.ndarray) -> float:
        """Squared distance of one hand from a row and of its violated constraints."""
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        self._jac_valid[:] = False
        residual, _ = self._anchor_terms(anchor, None, [hand])
        clearance, _, _, _ = self._contacts(None, hand)
        violated = np.minimum(clearance, 0.0)
        penalty = self.config.penetration_weight**2 * float(violated @ violated)
        return float(residual @ residual) + penalty

    def solve(
        self,
        qpos: np.ndarray,
        targets: dict | None,
        prior: dict | None = None,
        anchor: np.ndarray | None = None,
        iterations: int = 10,
        collide: bool = True,
    ) -> np.ndarray:
        """Move the active hands from ``qpos`` (objects already placed).

        With ``anchor`` (a target-layout row) the hands stay as near to it as the
        surfaces allow; otherwise they are fitted to ``targets``.
        """
        model, data = self.model, self.data
        data.qpos[:] = qpos
        full = np.zeros(model.nv)
        none = np.zeros(0), np.zeros((0, len(self.dofs)))
        weight = self.config.penetration_weight**2
        best, stalled = np.inf, 0
        for _ in range(iterations):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            self._jac_valid[:] = False
            if anchor is None:
                residual, jacobian = self._fit_terms(targets, prior)
            else:
                residual, jacobian = self._anchor_terms(anchor, targets)
            clearance, constraint = none
            if collide:
                clearance, constraint, pull, pull_rows = self._contacts(targets)
                residual = np.r_[residual, pull]
                jacobian = np.vstack([jacobian, pull_rows])
            # Stop when the steps are small or no longer improve the pose.
            violated = np.minimum(clearance, 0.0)
            cost = float(residual @ residual + weight * violated @ violated)
            stalled = 0 if cost < best - 1e-9 - 1e-4 * best else stalled + 1
            best = min(best, cost)
            if stalled >= self.config.stall_iterations:
                break
            step = self._step(residual, jacobian, clearance, constraint, not collide)
            full[self.dofs] = step
            mujoco.mj_integratePos(model, data.qpos, full, 1.0)
            if np.abs(step).max() < 2e-4:
                break
        return data.qpos.copy()


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product of vectors (..., 3) (``np.cross`` is slow on small arrays)."""
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def _rotvec(quat: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotation vector of ``reference^-1 * quat`` (wxyz quaternions)."""
    out = np.zeros(3)
    mujoco.mju_subQuat(
        out, np.ascontiguousarray(quat, float), np.ascontiguousarray(reference, float)
    )
    return out


def _box_solve(hessian, gradient, lower, upper) -> np.ndarray:
    """Minimiser of ``x'Hx/2 + g'x`` in a box (``H`` positive definite).

    An active-set iteration: solve for the coordinates inside the box, fix the
    ones that leave it, release the ones the cost pulls back in.
    """
    step = np.linalg.solve(hessian, -gradient)
    if ((step >= lower) & (step <= upper)).all():
        return step
    step = np.clip(step, lower, upper)
    free = (step > lower) & (step < upper)
    for _ in range(50):
        if free.any():
            rhs = -(gradient[free] + hessian[np.ix_(free, ~free)] @ step[~free])
            trial = np.linalg.solve(hessian[np.ix_(free, free)], rhs)
            outside = (trial < lower[free]) | (trial > upper[free])
            step[free] = np.clip(trial, lower[free], upper[free])
            if outside.any():
                free[np.flatnonzero(free)[outside]] = False
                continue
        slope = hessian @ step + gradient
        release = ~free & np.where(step <= lower, slope < -1e-12, slope > 1e-12)
        if not release.any():
            break
        free |= release
    return step


def _touch(distance: np.ndarray, config: ReferenceConfig) -> np.ndarray:
    """How firmly a point at a distance from a surface touches it, 0 to 1."""
    span = config.contact_off - config.contact_on
    return np.clip((config.contact_off - distance) / span, 0.0, 1.0)


def _cone(axis: np.ndarray) -> np.ndarray:
    """Unit directions within 60 degrees of an axis (29, 3), the axis first."""
    other = np.eye(3)[np.abs(axis).argmin()]
    side = np.cross(axis, other)
    side /= np.linalg.norm(side)
    up = np.cross(axis, side)
    found = [axis]
    for tilt, count in ((20.0, 6), (40.0, 10), (60.0, 12)):
        turn = 2 * np.pi * (np.arange(count) + 0.5) / count
        ring = np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * up
        found.extend(np.cos(np.radians(tilt)) * axis + np.sin(np.radians(tilt)) * ring)
    return np.array(found)


def _across(probe: Probe, point, direction, part: int, limit: float):
    """The ends of the line through a point in a part, if two pads can clamp there.

    That is: the part is thinner than ``limit`` along the line and its two ends
    lie on faces across it (within 37 degrees, so that two pads pressed together
    there hold by friction). Returns the ends (2, 3) and the outward normals
    (2, 3), or None.
    """
    found = probe.chord(point, direction, part)
    if found is None:
        return None
    ends, normals = found
    if min(-normals[0] @ direction, normals[1] @ direction) < 0.8:
        return None
    return found if np.linalg.norm(ends[1] - ends[0]) < limit else None


def thin_chord(
    probe: Probe, point, inward: np.ndarray, part: int, limit: float, toward=None
):
    """The shortest way through a part under a point of its surface.

    Among the lines within 60 degrees of ``inward`` through a point a few
    millimetres under the surface, the one on which the part is thinnest and
    two pads can clamp it; None when the part is thicker than ``limit`` on all
    of them. With ``toward``, the line is then moved sideways as far towards
    that point as the part stays that thin (all the way, half, or not).

    Returns:
        The two ends (2, 3), the nearer to ``point`` first.
    """
    found = probe.chord(point + 0.0005 * inward, inward, part)
    if found is None:
        return None
    depth = np.linalg.norm(found[0][1] - point)
    inside = point + min(0.004, 0.5 * depth) * inward
    best, normals, thickness = None, None, limit
    for direction in _cone(inward):
        found = _across(probe, inside, direction, part, thickness)
        if found is not None:
            thickness = np.linalg.norm(found[0][1] - found[0][0])
            best, normals = found
    if best is None:
        return None
    # Straight across the two faces found.
    direction = normals[1] - normals[0]
    direction /= max(np.linalg.norm(direction), 1e-12)
    found = _across(probe, inside, direction, part, thickness + 1e-9)
    if found is not None:
        best = found[0]
    else:
        direction = best[1] - best[0]
        direction /= max(np.linalg.norm(direction), 1e-12)
    if toward is not None:
        middle = 0.5 * (best[0] + best[1])
        sideways = toward - middle
        sideways -= (sideways @ direction) * direction
        for share in (1.0, 0.5):
            found = _across(probe, middle + share * sideways, direction, part, limit)
            if found is not None:
                return found[0]
    return best


def pinch(
    probe: Probe, config: ReferenceConfig, tips, distance, surface, parts, last=None
):
    """A thumb and a finger put on the two faces of a thin part, and how firmly.

    For one hand at one frame (the probe is at that frame): the human
    fingertips (5, 3), their distances to the nearest object part, the nearest
    surface points and the parts. A hand clamps a thin part between the thumb
    and a finger on its two faces. Where the recorded thumb and one finger
    alone touch the same object, without facing each other (a thumb on the edge
    of a tab with the fingertip beside it presses the object away instead of
    clamping it), and the part is thinner than ``pinch_thickness`` under the
    thumb, the two go to the two ends of the shortest way through the part,
    taken halfway between where they touch it (away from the part's edge when
    one of them is on an edge). The thumb stays on the face it had at the frame
    before (``last``, its point then, moved with the part).

    Returns:
        The finger, the thumb's point (3,), the finger's point (3,) and a
        weight from 0 to 1; or None.
    """
    touch = _touch(distance, config)
    same = probe.object_number[parts] == probe.object_number[parts[0]]
    partners = [f for f in range(1, 5) if touch[f] > 0 and same[f]]
    if touch[0] <= 0 or not partners:
        return None
    normal = {
        f: probe.outward(tips[f], parts[f], distance[f], surface[f])
        for f in [0, *partners]
    }
    if any(normal[f] @ normal[0] < -0.5 for f in partners):
        return None
    finger = min(partners, key=lambda f: np.linalg.norm(tips[f] - tips[0]))
    ends = thin_chord(
        probe,
        surface[0],
        -normal[0],
        parts[0],
        config.pinch_thickness,
        0.5 * (surface[0] + surface[finger]),
    )
    if ends is None or np.linalg.norm(tips[finger] - ends[1]) > 0.04:
        return None
    if last is not None and np.linalg.norm(ends[1] - last) < np.linalg.norm(
        ends[0] - last
    ):
        ends = ends[::-1]
    thickness = np.linalg.norm(ends[1] - ends[0])
    thin = np.clip(
        (config.pinch_thickness - thickness) / (0.3 * config.pinch_thickness), 0.0, 1.0
    )
    alone = 1.0 - max((touch[f] for f in partners if f != finger), default=0.0)
    return finger, ends[0], ends[1], touch[0] * touch[finger] * thin * alone


def human_targets(scene: Scene, config: ReferenceConfig):
    """Per-frame targets of the fit, and the human fingertips' object distances.

    The human wrist, fingertips and finger joints, low-passed, after moving them
    to where a robot finger can be: a fingertip that touches an object (nearer
    than ``contact_on``) goes onto its surface, a finger joint keeps the
    finger's half thickness from the objects, and both stay above the top of
    the table and of the supports.

    Returns:
        ``targets[frame][side]`` with ``wrist_pos``, ``wrist_mat``,
        ``wrist_quat``, ``tips``, ``joints``, ``pull`` (how firmly each
        fingertip touches, 0 to 1), ``force`` (the normal force [N] it then
        needs to hold the object) and ``palm`` (how firmly the palm rests on a
        lifted object); and ``contact``: ``distance``, the signed
        distance (T, H, 5) of every human fingertip to the nearest object,
        ``scored``, the same to the nearest scored object, ``joints``, the
        distance (T, H, 10) of the human finger joints to the nearest object,
        ``reach``, how near each hand's fingertips and finger joints come to
        each object (T, H, O), and how firmly the grasp rules act: ``pinch``
        per fingertip (T, H, 5) and ``palm`` (T, H), 0 to 1.
    """
    count, hands = len(scene.time_s), scene.active
    source = scene.human
    probe = Probe(scene, 0.05)
    distance = np.full((count, len(hands), 15), probe.reach)
    scored = np.full((count, len(hands), 5), probe.reach)
    surface = np.zeros((count, len(hands), 15, 3))
    touched = np.full((count, len(hands), 5), -1)  # nearest part of every fingertip
    # How near each hand's fingertips and finger joints come to each object.
    reach = np.full((count, len(hands), len(scene.objects)), probe.reach)
    # Grasps the recorded hand does not show: the thumb's place opposite a
    # finger through a thin part, and the palm drawn onto a lifted object;
    # each with a weight.
    pinched = np.zeros((count, len(hands), 5, 4))
    thumb_face = {}  # per hand: the part, frame and place (in the part) of its thumb
    palm = np.zeros((count, len(hands)))
    # The grasp rules act on what a hand carries: an object off what it rests
    # on (from ``GRASP_LEAD`` before to as long after) with the hand at it.
    lifted = None
    if config.pinch_thickness > 0 or config.palm_reach > 0:
        window = 2 * int(round(GRASP_LEAD * scene.rate_hz)) + 1
        lifted = ndimage.maximum_filter1d(
            lifted_objects(scene), window, axis=0, mode="nearest"
        )
    for frame in range(count):
        if not probe.geoms:
            break
        points = np.concatenate(
            [
                np.r_[human["tips"][frame], human["joints"][frame].reshape(-1, 3)]
                for human in (source[h.side] for h in hands)
            ]
        )
        part_distance, nearest = probe.distances(frame, points)
        part = part_distance.argmin(axis=1)
        rows = np.arange(len(points))
        distance[frame] = part_distance[rows, part].reshape(len(hands), 15)
        touched[frame] = part.reshape(len(hands), 15)[:, :5]
        surface[frame] = nearest[rows, part].reshape(len(hands), 15, 3)
        for number, parts in enumerate(probe.parts_of_object):
            near = part_distance[:, parts].min(axis=1)
            reach[frame, :, number] = near.reshape(len(hands), 15).min(axis=1)
        if probe.scored.any():
            tips = part_distance[:, probe.scored].min(axis=1).reshape(len(hands), 15)
            scored[frame] = tips[:, :5]
        for index, hand in enumerate(hands):
            if lifted is None:
                continue
            # The object this hand carries: lifted, and the hand at it.
            carried = lifted[frame] * (reach[frame, index] < 0.025)
            number = int(carried.argmax())
            if carried[number] <= 0:
                continue
            five = slice(15 * index, 15 * index + 5)
            thumb_part = touched[frame, index, 0]
            if config.pinch_thickness > 0 and probe.object_number[thumb_part] == number:
                body = probe.bodies[thumb_part]
                origin = probe.data.xpos[body]
                mat = probe.data.xmat[body].reshape(3, 3)
                last = thumb_face.get(index)
                if last is not None and last[0] == body and last[1] == frame - 1:
                    last = origin + mat @ last[2]
                else:
                    last = None
                found = pinch(
                    probe,
                    config,
                    points[five],
                    distance[frame, index, :5],
                    surface[frame, index, :5],
                    touched[frame, index],
                    last,
                )
                if found is not None:
                    finger, near, far, weight = found
                    weight *= carried[number]
                    pinched[frame, index, 0] = np.r_[near, weight]
                    pinched[frame, index, finger] = np.r_[far, weight]
                    thumb_face[index] = (body, frame, (near - origin) @ mat)
            if config.palm_reach <= 0:
                continue
            parts = probe.parts_of_object[number]
            fifteen = slice(15 * index, 15 * index + 15)
            gap = part_distance[fifteen][:, parts].min(axis=1)
            inner = source[hand.side]["palm"][frame]
            wrapped = 1.0
            if config.palm_joints > 0:
                on_joints = _touch(gap[5:], config).sum()
                wrapped = np.clip((on_joints - config.palm_joints) / 1.5, 0.0, 1.0)
            gap = probe.distances(frame, inner)[0][:, parts].min()
            palm[frame, index] = (
                carried[number]
                * wrapped
                * np.clip(
                    (config.palm_reach - gap) / (0.5 * config.palm_reach), 0.0, 1.0
                )
            )
    # The normal force a touching fingertip needs: its share (among the
    # fingertips on the same object) of what moves the object along the demo
    # against gravity, over the friction.
    load = np.linalg.norm(object_wrenches(scene, config)[..., :3], axis=-1)
    force = np.full((count, len(hands), 5), config.grip_force)
    near = distance[:, :, :5] < config.contact_off
    objects = probe.object_of_part[touched]
    needed = np.take_along_axis(
        load, probe.object_number[touched].reshape(count, -1), axis=1
    ).reshape(touched.shape)
    needed = needed / probe.friction[touched]
    for obj in np.unique(objects[near]):
        on = near & (objects == obj)
        share = np.maximum(on.sum(axis=(1, 2), keepdims=True), 1)
        force = np.where(
            on, np.maximum(force, config.grip_safety * needed / share), force
        )
    targets = [{} for _ in range(count)]
    for index, hand in enumerate(hands):
        human = source[hand.side]
        # How much of the way to the surface each fingertip is moved.
        tip_distance = distance[:, index, :5]
        pull = np.clip(
            (config.contact_off - tip_distance)
            / (config.contact_off - config.contact_on),
            0.0,
            1.0,
        )
        tips = human["tips"] + pull[..., None] * (surface[:, index, :5] - human["tips"])
        # The pinch, eased in over 0.2 s.
        ease = max(int(round(0.2 * scene.rate_hz)), 1)
        moved = pinched[:, index]
        weight = ndimage.uniform_filter1d(moved[..., 3], ease, axis=0, mode="nearest")
        weight = weight * (moved[..., 3] > 0)
        tips += weight[..., None] * (moved[..., :3] - tips)
        pull = np.maximum(pull, weight)
        # Finger joints out of the objects, along the way to the nearest surface.
        joints = human["joints"].reshape(count, 10, 3).copy()
        gap = distance[:, index, 5:]
        outward = joints - surface[:, index, 5:]
        outward *= np.sign(gap)[..., None]
        norm = np.linalg.norm(outward, axis=-1, keepdims=True)
        push = np.clip(config.finger_radius - gap, 0.0, None)
        push[(gap >= probe.reach) | (norm[..., 0] < 1e-6)] = 0.0
        joints += push[..., None] * outward / np.maximum(norm, 1e-6)
        # Above the top of the table and of every support, within its outline
        # (human hands often sink a little into them).
        for center, mat, half, round_ in supports(scene):
            for points, radius in ((tips, 0.0), (joints, config.finger_radius)):
                local = (points - center) @ mat
                if round_:
                    over = np.hypot(local[..., 0], local[..., 1]) <= half[0]
                else:
                    over = (np.abs(local[..., :2]) <= half[:2]).all(axis=-1)
                lift = np.clip(half[2] + radius - local[..., 2], 0.0, None)
                lift[~over | (local[..., 2] < half[2] - min(2 * half[2], 0.03))] = 0.0
                points += lift[..., None] * mat[:, 2]
        tips = _lowpass(tips, scene.rate_hz, config.filter_hz)
        joints = _lowpass(
            joints.reshape(count, 5, 2, 3), scene.rate_hz, config.filter_hz
        )
        wrist_pos = _lowpass(human["wrist_pos"], scene.rate_hz, config.filter_hz)
        wrist_quat = _lowpass_quat(
            _quat(Rotation.from_matrix(human["wrist_mat"])),
            scene.rate_hz,
            config.filter_hz,
        )
        wrist_mat = _rotation(wrist_quat).as_matrix()
        for frame in range(count):
            targets[frame][hand.side] = {
                "wrist_pos": wrist_pos[frame],
                "wrist_mat": wrist_mat[frame],
                "wrist_quat": wrist_quat[frame],
                "tips": tips[frame],
                "joints": joints[frame],
                "pull": pull[frame],
                "force": force[frame, index],
                "palm": palm[frame, index],
            }
    contact = {
        "distance": np.minimum(distance[:, :, :5], 0.05),
        "scored": np.minimum(scored, 0.05),
        "reach": reach,
        "joints": np.minimum(distance[:, :, 5:], 0.05),
        "pinch": pinched[..., 3],
        "palm": palm,
    }
    return targets, contact


def supports(scene: Scene) -> list:
    """The table (first) and the other supports of a scene.

    Per support its centre, rotation matrix, half sizes (a cylinder's radius
    twice, then half its length) and whether it is a cylinder (along local z).
    """
    out = []
    for name, entity in scene.task.demo.environment.items():
        if entity.get("contact_role") != "table":
            continue
        if entity.get("shape") == "box":
            half, round_ = 0.5 * np.asarray(entity["size_m"], dtype=float), False
        elif entity.get("shape") == "cylinder":
            radius, length = entity["radius_m"], entity["length_m"]
            half, round_ = np.array([radius, radius, 0.5 * length]), True
        else:
            continue
        support = (
            np.asarray(entity["pos_m"], dtype=float),
            _rotation(entity["quat_wxyz"]).as_matrix(),
            half,
            round_,
        )
        out.insert(0, support) if name == "table" else out.append(support)
    return out


def parking_pose(scene: Scene, hand: Hand) -> np.ndarray:
    """A still pose for a hand that takes no part: beside the table, fingers up.

    Of the four places 0.35 m off the table's edges and 0.3 m above it, the one
    farthest from the working hands and the objects.
    """
    center, _, half, _ = supports(scene)[0]
    busy = [scene.human[h.side]["wrist_pos"] for h in scene.active]
    for name in _free_object_joints(scene):
        address = scene.model.joint(name).qposadr[0]
        busy.append(scene.qpos[:, address : address + 3])
    busy = np.concatenate(busy)
    best, best_distance = None, -1.0
    for axis, sign in ((1, 1.0), (1, -1.0), (0, 1.0), (0, -1.0)):
        place = center + [0.0, 0.0, half[2] + 0.3]
        place[axis] += sign * (half[axis] + 0.35)
        nearest = np.linalg.norm(busy - place, axis=-1).min()
        if nearest > best_distance:
            best, best_distance = place, nearest
    # The wrist body sits at the carriage for this robot; fingers at zero.
    row = np.zeros(len(hand.columns))
    row[:3], row[3] = best, 1.0
    row[7:] = np.clip(0.0, hand.lower, hand.upper)
    return row


def _free_object_joints(scene: Scene) -> list[str]:
    return [
        obj.root_joint for obj in scene.task.demo.objects.values() if obj.root_joint
    ]


def lowpass_rows(scene: Scene, rows: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """A robot motion (T, width) with the participating hands low-passed."""
    smooth = rows.copy()
    for hand in scene.active:
        position, quat, fingers = np.split(rows[:, hand.columns], [3, 7], axis=1)
        smooth[:, hand.columns[:3]] = _lowpass(position, scene.rate_hz, cutoff_hz)
        smooth[:, hand.columns[3:7]] = _lowpass_quat(quat, scene.rate_hz, cutoff_hz)
        smooth[:, hand.columns[7:]] = np.clip(
            _lowpass(fingers, scene.rate_hz, cutoff_hz),
            hand.lower + 1e-4,
            hand.upper - 1e-4,
        )
    return smooth


def _placed(scene: Scene, frame: int, row: np.ndarray) -> np.ndarray:
    """The model's qpos with the demo's objects of a frame and a robot row."""
    qpos = scene.qpos[frame].copy()
    qpos[scene.q_indices] = row
    return qpos


def _same_sign(row: np.ndarray, last: np.ndarray | None, scene: Scene) -> np.ndarray:
    """A row with unit wrist quaternions in the hemisphere of the last row's."""
    row = row.copy()
    for hand in scene.active:
        quat = hand.columns[3:7]
        if last is not None and row[quat] @ last[quat] < 0:
            row[quat] = -row[quat]
        row[quat] /= np.linalg.norm(row[quat])
    return row


def fit_pass(scene: Scene, config: ReferenceConfig, targets: list[dict]):
    """The first pass, frame by frame: the hands fitted to the human hand alone.

    Yields the robot row (width,) of every frame in order, each fitted from the
    one before. Nothing but the human hand is looked at, so the rows are smooth
    but may be inside the table or an object.
    """
    solver = Retargeter(scene, config)
    row = np.zeros(scene.width)
    for hand in scene.hands.values():
        row[hand.columns[3]] = 1.0
        if not hand.active:
            row[hand.columns] = parking_pose(scene, hand)
    # The carriage pose that puts each wrist measurement frame on its target.
    solver.data.qpos[:] = _placed(scene, 0, row)
    mujoco.mj_kinematics(solver.model, solver.data)
    for hand in scene.active:
        target = targets[0][hand.side]
        carriage = solver.data.xmat[hand.carriage].reshape(3, 3)
        frame_pos, frame_mat = scene.wrist_frame(solver.data, hand)
        mat = target["wrist_mat"] @ (carriage.T @ frame_mat).T
        offset = carriage.T @ (frame_pos - solver.data.xpos[hand.carriage])
        row[hand.columns[:3]] = target["wrist_pos"] - mat @ offset
        row[hand.columns[3:7]] = _quat(Rotation.from_matrix(mat))
        row[hand.columns[7:]] = np.clip(0.2, hand.lower, hand.upper)
    qpos = solver.solve(
        _placed(scene, 0, row),
        targets[0],
        iterations=config.first_frame_iterations,
        collide=False,
    )
    row = qpos[scene.q_indices]
    sent = _same_sign(row, None, scene)
    yield sent
    for frame in range(1, len(scene.time_s)):
        # The wrist tends to stay where it sat relative to the human wrist.
        prior, start = {}, row.copy()
        for hand in scene.active:
            last, target = targets[frame - 1][hand.side], targets[frame][hand.side]
            turn = target["wrist_mat"] @ last["wrist_mat"].T
            carried = row[hand.columns].copy()
            carried[:3] = target["wrist_pos"] + turn @ (carried[:3] - last["wrist_pos"])
            carried[3:7] = _quat(Rotation.from_matrix(turn) * _rotation(carried[3:7]))
            prior[hand.side] = carried
            start[hand.columns] = carried
        qpos = solver.solve(
            _placed(scene, frame, start),
            targets[frame],
            prior,
            iterations=config.iterations,
            collide=False,
        )
        row = qpos[scene.q_indices]
        sent = _same_sign(row, sent, scene)
        yield sent


def _fit_ahead(connection, scene, config, targets) -> None:
    """The first pass in a process of its own, sent in chunks as it advances."""
    chunk = []
    for row in fit_pass(scene, config, targets):
        chunk.append(row)
        if len(chunk) == 8:
            connection.send(np.stack(chunk))
            chunk = []
    if chunk:
        connection.send(np.stack(chunk))
    connection.close()


class FitRows:
    """The rows of the first pass, as far as they are needed.

    Computed in this process on demand, or (``ahead``) by a forked process that
    runs ahead of the second pass; the rows are the same either way. If that
    process fails or is silent for ``timeout`` seconds, this process takes over.
    """

    def __init__(self, scene, config, targets, ahead: bool, timeout: float = 10.0):
        self.args, self.timeout = (scene, config, targets), timeout
        self.rows, self.local, self.process = [], None, None
        if ahead and "fork" in multiprocessing.get_all_start_methods():
            try:
                context = multiprocessing.get_context("fork")
                self.connection, sender = context.Pipe(duplex=False)
                self.process = context.Process(
                    target=_fit_ahead, args=(sender, *self.args), daemon=True
                )
                self.process.start()
                sender.close()
            except Exception as error:
                self._take_over(error)

    def _take_over(self, error: Exception) -> None:
        loguru.logger.warning(
            "first pass in its own process stopped ({}: {}); continuing here",
            type(error).__name__,
            error,
        )
        self.close()

    def __getitem__(self, frame: int) -> np.ndarray:
        """The row of a frame, waiting for it or computing up to it."""
        while frame >= len(self.rows):
            if self.process is not None:
                try:
                    if not self.connection.poll(self.timeout):
                        raise TimeoutError("no rows")
                    self.rows.extend(self.connection.recv())
                    continue
                except Exception as error:
                    self._take_over(error)
            if self.local is None:
                # From the start: the pass carries its own state.
                self.local = fit_pass(*self.args)
                self.rows = []
            self.rows.append(next(self.local))
        return self.rows[frame]

    def close(self) -> None:
        """Stop the process that runs ahead."""
        process, self.process = self.process, None
        if process is not None:
            process.kill()
            self.connection.close()


def retarget(
    scene: Scene,
    config: ReferenceConfig,
    targets: list[dict],
    ahead: bool = False,
    on_rows=None,
) -> np.ndarray:
    """The robot motion (T, width) fitted to the human targets.

    Two passes over the frames. The first fits the hands to the human hand alone,
    as if nothing else were there: smooth, but inside the table or an object
    wherever the human hand or the robot's different shape puts it there. The
    second walks a pose that touches nothing through the frames, each time from
    the last frame's pose towards the fit in small steps, stopping at every
    surface on the way: the nearest pose to the fit that penetrates nothing.

    Args:
        scene: The task.
        config: Settings.
        targets: The human targets of every frame.
        ahead: Whether the first pass runs in a process of its own, ahead of
            the second; the motion is the same.
        on_rows: Called with ``(start, rows)`` for every 16 finished frames.
    """
    solver = Retargeter(scene, config)
    count = len(scene.time_s)
    fit = FitRows(scene, config, targets, ahead)
    try:
        rows = np.zeros((count, scene.width))
        row = first_frame(
            scene, solver, config, targets[0], fit[0], _placed(scene, 0, fit[0])
        )
        rows[0] = _same_sign(row, None, scene)
        model = scene.model
        change = np.zeros(model.nv)
        free = [model.joint(a).dofadr[0] for a in _free_object_joints(scene)]
        moving = np.concatenate(
            [h.dofs[:3] for h in scene.active] + [np.arange(a, a + 3) for a in free]
        )
        turning = np.concatenate([h.dofs[3:6] for h in scene.active])
        reported = 0
        for frame in range(1, count):
            # From the last frame to this one in steps of at most ``carry_step``:
            # the objects and the fit move a step, the pose moves with the fit's
            # wrist (a held object moves with it too) and is then settled.
            start = _placed(scene, frame - 1, fit[frame - 1])
            end = _placed(scene, frame, fit[frame])
            mujoco.mj_differentiatePos(model, change, 1.0, start, end)
            steps = max(
                np.abs(change[moving]).max() / config.carry_step,
                np.abs(change[turning]).max() / (5 * config.carry_step),
            )
            steps = int(np.clip(np.ceil(steps), 1, 20))
            row, last = rows[frame - 1].copy(), fit[frame - 1]
            for step in range(1, steps + 1):
                qpos = start.copy()
                mujoco.mj_integratePos(model, qpos, change, step / steps)
                anchor = qpos[scene.q_indices].copy()
                for hand in scene.active:
                    wrist = hand.columns[:7]
                    turn = _rotation(anchor[wrist[3:]])
                    turn = turn * _rotation(last[wrist[3:]]).inv()
                    row[wrist[:3]] = anchor[wrist[:3]] + turn.apply(
                        row[wrist[:3]] - last[wrist[:3]]
                    )
                    row[wrist[3:]] = _quat(turn * _rotation(row[wrist[3:]]))
                qpos[scene.q_indices] = row
                qpos = solver.solve(
                    qpos, targets[frame], anchor=anchor, iterations=config.iterations
                )
                row, last = qpos[scene.q_indices], anchor
            rows[frame] = _same_sign(row, rows[frame - 1], scene)
            if on_rows is not None and frame + 1 - reported >= 16:
                on_rows(reported, rows[reported : frame + 1])
                reported = frame + 1
        if on_rows is not None and reported < count:
            on_rows(reported, rows[reported:])
    finally:
        fit.close()
    return rows


def first_frame(
    scene: Scene,
    solver: Retargeter,
    config: ReferenceConfig,
    targets: dict,
    fit: np.ndarray,
    qpos: np.ndarray,
) -> np.ndarray:
    """The first frame's robot pose (width,), reached from outside the scene.

    The fit to the human hand may be inside the table or wrapped through an
    object, and the nearest way out can be the wrong side of a surface. Each
    hand is started 10 cm away from its fit in several directions (up, behind
    the hand, away from the nearest object, and at the fit itself) and walked in
    with the surfaces in place; the start that ends nearest to the fit without
    penetration is kept.
    """
    solver.data.qpos[:] = qpos
    mujoco.mj_kinematics(solver.model, solver.data)
    starts = {}
    for hand in scene.active:
        target = targets[hand.side]
        directions = [
            np.zeros(3),
            np.array([0.0, 0.0, 1.0]),
            -target["wrist_mat"][:, 0],
        ]
        if scene.object_bodies:
            away = target["wrist_pos"] - solver.data.xpos[scene.object_bodies]
            away = away[np.linalg.norm(away, axis=-1).argmin()]
            directions.append(away / max(np.linalg.norm(away), 1e-9))
        starts[hand.side] = directions
    best = {hand.side: (np.inf, None) for hand in scene.active}
    for index in range(max(len(d) for d in starts.values())):
        start = fit.copy()
        for hand in scene.active:
            direction = starts[hand.side][min(index, len(starts[hand.side]) - 1)]
            start[hand.columns[:3]] += 0.1 * direction
        qpos[scene.q_indices] = start
        solved = solver.solve(
            qpos, targets, anchor=fit, iterations=config.first_frame_iterations
        )
        for hand in scene.active:
            cost = solver.hand_cost(hand, fit)
            if cost < best[hand.side][0]:
                best[hand.side] = (cost, solved[hand.qpos].copy())
    row = fit.copy()
    for hand in scene.active:
        row[hand.columns] = best[hand.side][1]
    qpos[scene.q_indices] = row
    solved = solver.solve(
        qpos, targets, anchor=fit, iterations=config.first_frame_iterations
    )
    return solved[scene.q_indices]


def start_at_rest(scene: Scene, rows: np.ndarray, blend: float) -> np.ndarray:
    """The motion with its first ``blend`` seconds eased in from rest at row 0."""
    eased = rows.copy()
    s = np.clip(scene.time_s / max(blend, 1e-9), 0.0, 1.0)
    weight = s**3 * (10 - 15 * s + 6 * s**2)
    for hand in scene.hands.values():
        wrist, fingers = hand.columns[:7], hand.columns[7:]
        for columns in (wrist[:3], fingers):
            eased[:, columns] = rows[0, columns] + weight[:, None] * (
                rows[:, columns] - rows[0, columns]
            )
        first = _rotation(rows[0, wrist[3:]])
        relative = (first.inv() * _rotation(rows[:, wrist[3:]])).as_rotvec()
        eased[:, wrist[3:]] = _quat(
            first * Rotation.from_rotvec(weight[:, None] * relative)
        )
    return eased


def sample_targets(
    time_s: np.ndarray, rows: np.ndarray, times, layout: dict
) -> np.ndarray:
    """Rows of a reference (T, width) at arbitrary times.

    Scalar columns and positions are interpolated linearly, wrist quaternions
    on the sphere; times outside the clock take the first or last row.

    Args:
        time_s: The reference's clock (T,).
        rows: ``robot_targets`` or ``robot_ref`` (T, width).
        times: Query times, a scalar or (N,).
        layout: ``h2r_io.joint_layout`` of the robot.

    Returns:
        The rows (N, width), or (width,) for a scalar time.
    """
    query = np.clip(
        np.atleast_1d(np.asarray(times, dtype=float)), time_s[0], time_s[-1]
    )
    out = np.column_stack([np.interp(query, time_s, column) for column in rows.T])
    for q_columns, _ in layout.values():
        if q_columns.stop - q_columns.start == 7:
            quat = slice(q_columns.start + 3, q_columns.stop)
            out[:, quat] = _quat(Slerp(time_s, _rotation(rows[:, quat]))(query))
    return out[0] if np.ndim(times) == 0 else out


class ServoRobot:
    """The robot under the bench's servos, in plain MuJoCo.

    The wrists follow UniSim's floating-root servo (a spring-damper wrench on
    the carriage, recomputed every physics step from the state before the
    step); the finger joints follow the model's own position actuators. By
    default contacts are off, so the hands move freely through the scene: the
    robot alone. With ``contacts`` it is the task's scene without the bench's
    seed disturbance.
    """

    def __init__(
        self,
        scene: Scene,
        physics_dt: float | None = None,
        contacts: bool = False,
    ):
        self.scene = scene
        self.model = model = copy.copy(scene.model)
        if not contacts:
            model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        if physics_dt:
            model.opt.timestep = physics_dt
        self.dt = float(model.opt.timestep)
        self.data = mujoco.MjData(model)
        self.actuators = {h.side: h.actuators for h in scene.hands.values()}
        hands = list(scene.hands.values())
        self._wrists = [
            (
                int(hand.qpos[0]),
                int(hand.dofs[0]),
                hand.carriage,
                hand.columns[:7],
                tuple(
                    hand.servo[key]
                    for key in (
                        "kp_translation",
                        "kd_translation",
                        "kp_rotation",
                        "kd_rotation",
                    )
                ),
                model.body_ipos[hand.carriage].copy(),
            )
            for hand in hands
        ]
        self._finger_columns = np.concatenate([h.columns[7:] for h in hands])
        self._finger_actuators = np.concatenate([h.actuators for h in hands])
        self._quats = np.concatenate([h.columns[3:7] for h in hands]).reshape(-1, 4)

    def reset(self, row: np.ndarray) -> None:
        """At rest in a target-layout pose, objects at the first demo frame."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.scene.qpos[0]
        self.scene.set_robot(self.data, row)
        mujoco.mj_forward(self.model, self.data)

    def applied(self, targets: np.ndarray):
        """Targets (N, width) as the bench applies them: wrist poses and controls.

        This reproduces what the benchmark's server does with a target row
        (``PhysicsBatch`` of h2r-bench at commit ``95f0c91``), in this module's
        own statements: in float32, wrist quaternions normalised, finger targets
        clipped to the ranges of limited actuators.
        """
        model = self.model
        targets = np.asarray(targets, dtype=np.float32).astype(float)
        for columns in self._quats:
            norm = np.linalg.norm(targets[..., columns], axis=-1, keepdims=True)
            targets[..., columns] = targets[..., columns] / norm
        actuators = self._finger_actuators
        ctrl = targets[..., self._finger_columns]
        limited = model.actuator_ctrllimited[actuators].astype(bool)
        clipped = np.clip(ctrl, *model.actuator_ctrlrange[actuators].T)
        return targets, np.where(limited, clipped, ctrl)

    def _step(self, wrists: np.ndarray, ctrl: np.ndarray) -> None:
        """One physics step under the servos.

        The wrist wrench reproduces the law of UniSim's floating-root servo
        (``FloatingRootServo.evaluate`` of ``unisim-core`` 2.9.2, which its MuJoCo
        backend runs natively through ``mjbatch-uni`` 0.3.4: the engine the
        benchmark's server runs on), written here with MuJoCo's own functions.
        """
        data = self.data
        qpos, qvel, xfrc = data.qpos, data.qvel, data.xfrc_applied
        rotvec, turned, arm = np.zeros(3), np.zeros(3), np.zeros(3)
        for q, v, body, columns, (kp_t, kd_t, kp_r, kd_r), ipos in self._wrists:
            quat = qpos[q + 3 : q + 7]
            force = (
                kp_t * (wrists[columns[:3]] - qpos[q : q + 3]) - kd_t * qvel[v : v + 3]
            )
            mujoco.mju_subQuat(rotvec, wrists[columns[3:]], quat)
            mujoco.mju_rotVecQuat(
                turned, kp_r * rotvec - kd_r * qvel[v + 3 : v + 6], quat
            )
            # A world force at the carriage origin and a body-frame torque, as
            # the wrench MuJoCo applies at the body's centre of mass.
            mujoco.mju_rotVecQuat(arm, ipos, quat)
            xfrc[body, :3] = force
            xfrc[body, 3] = turned[0] - (arm[1] * force[2] - arm[2] * force[1])
            xfrc[body, 4] = turned[1] - (arm[2] * force[0] - arm[0] * force[2])
            xfrc[body, 5] = turned[2] - (arm[0] * force[1] - arm[1] * force[0])
        data.ctrl[self._finger_actuators] = ctrl
        mujoco.mj_step(self.model, data)

    def step(self, targets: np.ndarray) -> None:
        """One physics step towards a target-layout row."""
        self._step(*self.applied(targets))

    def rollout(
        self, time_s: np.ndarray, targets: np.ndarray, initial: np.ndarray
    ) -> np.ndarray:
        """Robot poses (T, width) on the reference clock when ``targets`` are sent.

        The targets are interpolated to every physics step, as the replay does.
        """
        ticks = int(round(time_s[-1] / self.dt))
        stride = ticks / (len(time_s) - 1)
        sent = sample_targets(
            time_s, targets, np.arange(ticks) * self.dt, self.scene.layout
        )
        wrists, ctrl = self.applied(sent)
        rows = np.empty((len(time_s), self.scene.width))
        self.reset(initial)
        rows[0], frame = self.data.qpos[self.scene.q_indices], 1
        for tick in range(ticks):
            self._step(wrists[tick], ctrl[tick])
            if tick + 1 >= round(frame * stride) and frame < len(rows):
                rows[frame], frame = self.data.qpos[self.scene.q_indices], frame + 1
        return rows


def inverse_servo(
    scene: Scene, robot: ServoRobot, rows: np.ndarray, config: ReferenceConfig
):
    """Targets (T, width) whose servo response in free motion is ``rows``.

    Inverse dynamics of the robot alone along the motion (splined to the physics
    step), solved for the servo inputs: the wrist target that makes the
    spring-damper produce the needed wrench, and the finger targets that make
    the position actuators produce the needed joint torques (with the joints'
    dry friction, smoothed around zero speed).
    """
    model, dt, time_s = copy.copy(robot.model), robot.dt, scene.time_s
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS
    data = mujoco.MjData(model)
    ticks = int(round(time_s[-1] / dt))
    fine = np.arange(ticks + 1) * dt
    qpos = np.tile(scene.qpos[0], (ticks + 1, 1))
    for hand in scene.hands.values():
        wrist, fingers = hand.columns[:7], hand.columns[7:]
        scalar = np.r_[wrist[:3], fingers]
        zero = np.zeros(len(scalar))
        spline = CubicSpline(time_s, rows[:, scalar], bc_type=((1, zero), (2, zero)))
        qpos[:, np.r_[hand.qpos[:3], hand.qpos[7:]]] = spline(fine)
        rotation = RotationSpline(time_s, _rotation(_continuous(rows[:, wrist[3:]])))
        qpos[:, hand.qpos[3:7]] = _continuous(_quat(rotation(fine)))
    # Velocity over every step, as the integrator sees it: the state velocity at
    # a step is the one that led into it.
    velocity = np.zeros((ticks + 1, model.nv))
    for tick in range(ticks):
        mujoco.mj_differentiatePos(
            model, velocity[tick + 1], dt, qpos[tick], qpos[tick + 1]
        )
    acceleration = np.diff(velocity, axis=0) / dt
    force = np.empty((ticks, model.nv))
    for tick in range(ticks):
        data.qpos[:] = qpos[tick]
        data.qvel[:] = velocity[tick]
        data.qacc[:] = acceleration[tick]
        mujoco.mj_inverse(model, data)
        force[tick] = data.qfrc_inverse
    implicit = model.opt.integrator in (
        mujoco.mjtIntegrator.mjINT_IMPLICIT,
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    )
    targets = np.zeros((ticks + 1, scene.width))
    for hand in scene.hands.values():
        servo, dofs = hand.servo, hand.dofs
        speed, pose = velocity[:-1, dofs], qpos[:-1, hand.qpos[:7]]
        wrench = force[:, dofs[:6]]
        position = (
            pose[:, :3]
            + (wrench[:, :3] + servo["kd_translation"] * speed[:, :3])
            / servo["kp_translation"]
        )
        rotvec = (wrench[:, 3:] + servo["kd_rotation"] * speed[:, 3:6]) / servo[
            "kp_rotation"
        ]
        quat = _quat(_rotation(pose[:, 3:]) * Rotation.from_rotvec(rotvec))
        kv = -model.actuator_biasprm[hand.actuators, 2]
        torque = force[:, dofs[6:]] + kv * speed[:, 6:]
        # Dry friction opposes the motion over the step.
        torque += model.dof_frictionloss[dofs[6:]] * np.tanh(
            velocity[1:, dofs[6:]] / config.friction_speed
        )
        # The integrator treats velocity-dependent forces implicitly.
        implied = model.dof_damping[dofs[6:]] + (kv if implicit else 0.0)
        torque += dt * implied * acceleration[:, dofs[6:]]
        targets[:-1, hand.columns[:3]] = position
        targets[:-1, hand.columns[3:7]] = quat
        targets[:-1, hand.columns[7:]] = qpos[:-1, hand.qpos[7:]] + torque / hand.kp
    targets[-1] = targets[-2]
    stride = ticks / (len(time_s) - 1)
    return targets[np.round(np.arange(len(time_s)) * stride).astype(int)]


def tracking_error(scene: Scene, actual: np.ndarray, rows: np.ndarray) -> dict:
    """How far a robot motion is from another: wrist, finger joints, fingertips."""
    data = mujoco.MjData(scene.model)
    out = {}
    for hand in scene.hands.values():
        wrist, fingers = hand.columns[:7], hand.columns[7:]
        position = np.linalg.norm(actual[:, wrist[:3]] - rows[:, wrist[:3]], axis=-1)
        rotation = (
            _rotation(rows[:, wrist[3:]]).inv() * _rotation(actual[:, wrist[3:]])
        ).magnitude()
        joints = np.abs(actual[:, fingers] - rows[:, fingers])
        tips = np.empty((len(rows), 2, 5, 3))
        for i in range(len(rows)):
            for j, source in enumerate((actual, rows)):
                data.qpos[:] = scene.qpos[0]
                scene.set_robot(data, source[i])
                mujoco.mj_kinematics(scene.model, data)
                tips[i, j] = scene.fingertips(data, hand)
        tip = np.linalg.norm(tips[:, 0] - tips[:, 1], axis=-1).mean(axis=-1)
        out[hand.side] = {
            "wrist_position_mm": [1e3 * position.mean(), 1e3 * position.max()],
            "wrist_rotation_deg": [
                np.degrees(rotation.mean()),
                np.degrees(rotation.max()),
            ],
            "finger_joint_deg": [np.degrees(joints.mean()), np.degrees(joints.max())],
            "fingertip_mm": [1e3 * tip.mean(), 1e3 * tip.max()],
        }
    return out


def followed_motion(
    scene: Scene, config: ReferenceConfig, pressed: np.ndarray
) -> np.ndarray:
    """The motion (T, width) the targets are computed for.

    ``robot_grip`` eased in from rest at its first row and low-passed: the
    inverse of the soft servos amplifies whatever is fast in a motion.
    """
    eased = start_at_rest(scene, pressed, config.start_blend)
    followed = lowpass_rows(scene, eased, config.servo_filter_hz)
    if config.servo_wrist_rotation_hz > 0:
        for hand in scene.active:
            quat = hand.columns[3:7]
            followed[:, quat] = _lowpass_quat(
                eased[:, quat], scene.rate_hz, config.servo_wrist_rotation_hz
            )
    if config.servo_wrist_position_hz > 0:
        for hand in scene.active:
            position = hand.columns[:3]
            followed[:, position] = _lowpass(
                eased[:, position], scene.rate_hz, config.servo_wrist_position_hz
            )
    followed[0] = pressed[0]
    return followed


def servo_targets(scene: Scene, rows: np.ndarray, config: ReferenceConfig):
    """Servo-compensated targets for a motion of the robot alone.

    Args:
        scene: The task.
        rows: The motion (T, width) to follow; it starts at rest.
        config: Settings.

    Returns:
        The targets (T, width), clipped to the actuators' ranges, and the motion
        (T, width) of the robot alone when they are sent (plain MuJoCo, the
        server's servo law, no contacts).
    """
    robot = ServoRobot(scene, config.physics_dt)
    lower, upper = np.full(scene.width, -np.inf), np.full(scene.width, np.inf)
    for hand in scene.hands.values():
        lower[hand.columns[7:]], upper[hand.columns[7:]] = hand.lower, hand.upper

    def clipped(targets):
        targets = np.clip(targets, lower, upper)
        targets[0] = rows[0]
        return targets

    targets = clipped(inverse_servo(scene, robot, rows, config))
    actual = robot.rollout(scene.time_s, targets, rows[0])
    # Remove what the model of the servos left over: invert the motion shifted by
    # the error its targets produced.
    shifted = rows.copy()
    for _ in range(config.servo_iterations):
        for hand in scene.hands.values():
            wrist, fingers = hand.columns[:7], hand.columns[7:]
            scalar = np.r_[wrist[:3], fingers]
            shifted[:, scalar] += rows[:, scalar] - actual[:, scalar]
            error = _rotation(actual[:, wrist[3:]]).inv() * _rotation(
                rows[:, wrist[3:]]
            )
            shifted[:, wrist[3:]] = _quat(_rotation(shifted[:, wrist[3:]]) * error)
        targets = clipped(inverse_servo(scene, robot, shifted, config))
        actual = robot.rollout(scene.time_s, targets, rows[0])
    return targets, actual


def _admitted(scene: Scene, config: ReferenceConfig, row: np.ndarray) -> bool:
    """Whether the bench would admit an initial pose, with our margin."""
    check = scene.initial_check(row)
    return bool(
        check["joints_in_range"]
        and check["robot_penetration_m"] <= config.initial_penetration
        and check["penetration_m"] < BENCH_INITIAL_PENETRATION
    )


def _start_cost(scene, config, sent, sides, carried, frames, pose, offsets) -> float:
    """How far carried objects get from the demo's at the start of an episode [m].

    The targets ``sent`` (one row per physics step of the first ``frames``
    frames) with ``offsets`` added for the hands ``sides`` are sent from the
    pose in the task's scene (plain MuJoCo, the server's servo law); at every
    frame the objects (``carried``: where their poses start in qpos) are
    compared with the demo's: the largest distance plus 5 cm times the angle.
    Infinite for a pose that would not be admitted.
    """
    if not _admitted(scene, config, pose):
        return float("inf")
    robot = scene.cache.get("start_robot")
    if robot is None:
        robot = scene.cache["start_robot"] = ServoRobot(
            scene, config.physics_dt, contacts=True
        )
    hands = [scene.hands[side] for side in sides]
    wrists, ctrl = robot.applied(_offset_rows(sent, hands, offsets))
    robot.reset(pose)
    ticks, turn = len(sent), np.zeros(3)
    worst, frame = 0.0, 1
    for tick in range(ticks):
        robot._step(wrists[tick], ctrl[tick])
        if tick + 1 >= round(frame * ticks / frames):
            for a in carried:
                now, demo = robot.data.qpos[a : a + 7], scene.qpos[frame, a : a + 7]
                mujoco.mju_subQuat(turn, now[3:], demo[3:])
                worst = max(
                    worst,
                    np.linalg.norm(now[:3] - demo[:3]) + 0.05 * np.linalg.norm(turn),
                )
            frame += 1
    return float(worst)


def choose_initial(
    scene: Scene,
    config: ReferenceConfig,
    targets: list[dict],
    robot_ref: np.ndarray,
    pressed: np.ndarray,
    reach: np.ndarray | None = None,
    workers: Workers | None = None,
):
    """The initial pose (width,), and how well each candidate holds the objects.

    The episode starts at rest in this pose, with it as the first target. Where
    the human already holds an object, candidates are the first frame pressed
    into the object with 1, 2 and 4 times the grip force, and the reference's
    first frame; one that would not be admitted is pressed less deep (within
    ``initial_penetration``); each one the bench would admit is held for
    ``hold_time`` in the task's scene (plain MuJoCo, the server's servo law)
    and the one that moves the objects least is taken (the weakest grip among
    equals).

    With ``initial_search``, where an object that is in a hand at the first
    frame (off what it rests on, the hand within 2.5 cm of it by ``reach``:
    how near each hand is to each object, (H, O)) still moves more than
    ``hold_tolerance``, the start of that hand is searched
    (``search_initial``): the pose and the first targets then differ, the
    fingers start at the reference's and close onto the object.

    Returns:
        The pose in float32 precision, the motion ``pressed`` starting at the
        first target row (the pose itself unless searched; a searched grip is
        kept while the start is held), the name of the choice, and per
        candidate how far an object moved [m] (None where not admissible).
    """

    def rounded(row):
        return np.asarray(row, dtype=np.float32).astype(float)

    def admissible(row):
        return _admitted(scene, config, row)

    touching = any(target["pull"].max() > 0 for target in targets[0].values())
    pressed = pressed.copy()
    if config.grip_depth <= 0 or not touching:
        pressed[0] = rounded(robot_ref[0])
        return pressed[0], pressed, "reference", {}
    solvers = {}

    def gripped(scale, depth):
        """The first frame pressed with ``scale`` times the force, ``depth`` deep."""
        if depth not in solvers:
            solvers[depth] = Retargeter(scene, replace(config, grip_depth=depth))
            solvers[depth].grip = True
        stronger = {
            side: {**target, "force": scale * target["force"]}
            for side, target in targets[0].items()
        }
        qpos = scene.qpos[0].copy()
        qpos[scene.q_indices] = robot_ref[0]
        qpos = solvers[depth].solve(
            qpos, stronger, anchor=robot_ref[0], iterations=config.iterations
        )
        return rounded(qpos[scene.q_indices])

    candidates = {"grip": rounded(pressed[0])}
    for scale in (2.0, 4.0):
        candidates[f"grip x{scale:g}"] = gripped(scale, config.grip_depth)
    # Less deep where the bench (with our margin) would not admit the pose.
    shallow = min(config.grip_depth, config.initial_penetration - 0.002)
    for scale, name in ((1.0, "grip"), (2.0, "grip x2"), (4.0, "grip x4")):
        if not admissible(candidates[name]) and shallow > 0:
            candidates[name] = gripped(scale, shallow)
    candidates["reference"] = rounded(robot_ref[0])
    robot = ServoRobot(scene, config.physics_dt, contacts=True)
    joints = [scene.model.joint(name) for name in _free_object_joints(scene)]
    steps = int(round(config.hold_time / robot.dt))

    def held(pose, target, objects):
        """How far objects move when the targets are held from a pose [m]."""
        robot.reset(pose)
        start = robot.data.qpos.copy()
        wrists, ctrl = robot.applied(target[None])
        for _ in range(steps):
            robot._step(wrists[0], ctrl[0])
        change = np.zeros(scene.model.nv)
        mujoco.mj_differentiatePos(scene.model, change, 1.0, start, robot.data.qpos)
        # An object's travel, and its turning at 5 cm from its centre.
        return max(
            (
                float(
                    np.linalg.norm(change[j.dofadr[0] : j.dofadr[0] + 3])
                    + 0.05 * np.linalg.norm(change[j.dofadr[0] + 3 : j.dofadr[0] + 6])
                )
                for j in objects
            ),
            default=0.0,
        )

    moved = {}
    for name, row in candidates.items():
        moved[name] = held(row, row, joints) if admissible(row) else None
    valid = {name: value for name, value in moved.items() if value is not None}
    if not valid:
        pressed[0] = rounded(robot_ref[0])
        return pressed[0], pressed, "reference", moved
    best = min(valid.values())
    choice = next(name for name, value in valid.items() if value <= best + 5e-4)
    initial = pressed[0] = candidates[choice]
    if config.initial_search <= 0:
        return initial, pressed, choice, moved
    # What is in a hand at the first frame: off its support, a hand at it.
    lifted = lifted_objects(scene)[0] > 0.5
    numbers = [
        number
        for number, obj in enumerate(scene.objects)
        if lifted[number] and obj["joint"] is not None
    ]
    carried = [scene.model.jnt_qposadr[scene.objects[n]["joint"]] for n in numbers]
    hands = [
        hand
        for index, hand in enumerate(scene.active)
        if targets[0][hand.side]["pull"].max() > 0
        and (reach is None or (reach[index, numbers] < 0.025).any())
    ]
    if not carried or not hands:
        return initial, pressed, choice, moved
    # The start as the bench will see it: the targets of the first
    # ``hold_time``, sent from the pose, and how far the carried objects are
    # from the demo's at every frame of it.
    base, _ = servo_targets(scene, followed_motion(scene, config, pressed), config)
    frames = min(int(round(config.hold_time * scene.rate_hz)), len(scene.time_s) - 1)
    ticks = int(round(scene.time_s[frames] / robot.dt))
    sent = sample_targets(scene.time_s, base, np.arange(ticks) * robot.dt, scene.layout)
    sides = [hand.side for hand in hands]
    workers = Workers(scene, config) if workers is None else workers

    def started(starts):
        """The start cost of several (pose, offsets), side by side."""
        jobs = [
            workers.submit("start", sent, sides, carried, frames, pose, offsets)
            for pose, offsets in starts
        ]
        return [job.result() for job in jobs]

    none = [(np.zeros(3), np.zeros(3), np.zeros(len(h.columns) - 7)) for h in hands]
    loose = started([(initial, none)])[0]
    moved["start"] = loose
    if loose > config.hold_tolerance:
        pose, offsets, found = search_initial(
            config, hands, rounded(robot_ref[0]), started
        )
        moved["start_searched"] = found
        if found < 0.7 * loose:
            initial, choice = rounded(pose), "search"
            pressed = keep_grip(scene, config, pressed, hands, offsets)
    return initial, pressed, choice, moved


def _offset_rows(rows: np.ndarray, hands, offsets, weight=None) -> np.ndarray:
    """Rows (N, width) with a change of every hand's wrist and finger targets.

    Per hand a shift of the wrist [m], a turn of it (a rotation vector in the
    wrist's own frame) and a change of the finger targets [rad], each times
    ``weight`` (N,) when given; finger targets stay within their ranges.
    """
    out = rows.copy()
    weight = np.ones(len(rows)) if weight is None else weight
    for hand, (shift, turn, fingers) in zip(hands, offsets, strict=True):
        wrist, joints = hand.columns[:7], hand.columns[7:]
        out[:, wrist[:3]] += weight[:, None] * shift
        out[:, wrist[3:]] = _quat(
            _rotation(rows[:, wrist[3:]]) * Rotation.from_rotvec(weight[:, None] * turn)
        )
        out[:, joints] = np.clip(
            rows[:, joints] + weight[:, None] * fingers, hand.lower, hand.upper
        )
    return out


def search_initial(config: ReferenceConfig, hands, pose, started):
    """A first pose and a change of the grip that hold what the hands carry.

    The reference's fingers stop where the human fingertips are, which for a
    hand wrapped around a handle is the near side of it: no squeeze from there
    holds the object, least of all when the clip starts in motion. A sample
    is, per hand, a small shift and turn of the wrist and a change of the
    finger targets; the hand starts at ``pose`` (the reference's first frame)
    with the wrist moved, and ``started([(pose, offsets), ...])`` says for each
    how far the carried objects get from the demo's when the first targets with
    these changes are sent from there (infinite where the pose is not
    admitted). A cross-entropy search with a fixed seed: the same build gives
    the same result.

    Returns:
        The pose (width,), the changes (per hand: shift, turn, finger targets)
        and how far the objects get from the demo's with them [m].
    """
    rng = np.random.default_rng(0)
    sizes = [len(hand.columns) - 1 for hand in hands]

    def parts(sample):
        offsets, at = [], 0
        for size in sizes:
            block = sample[at : at + size]
            offsets.append((block[:3], block[3:6], block[6:]))
            at += size
        return offsets

    def rows(sample):
        offsets = parts(sample)
        wrists = [(shift, turn, np.zeros(len(f))) for shift, turn, f in offsets]
        start = _offset_rows(pose[None], hands, wrists)[0]
        return start, offsets

    def costs_of(samples):
        # Small changes first: a centimetre of wrist shift counts as 2 mm of
        # object travel, 0.1 rad of wrist turn as 1 mm, 0.5 rad over the
        # finger targets as 1 mm.
        extra = [
            sum(
                0.2 * np.linalg.norm(shift)
                + 0.01 * np.linalg.norm(turn)
                + 0.002 * np.linalg.norm(fingers)
                for shift, turn, fingers in parts(sample)
            )
            for sample in samples
        ]
        return np.array(started([rows(sample) for sample in samples])) + extra

    mean = np.zeros(sum(sizes))
    spread = np.concatenate(
        [
            np.r_[np.full(3, 0.01), np.full(3, 0.05), 0.1 * (h.upper - h.lower)]
            for h in hands
        ]
    )
    best, lowest = mean, costs_of([mean])[0]
    for _ in range(config.initial_search_iterations):
        samples = mean + spread * rng.standard_normal(
            (config.initial_search, len(mean))
        )
        samples[0] = best
        costs = costs_of(samples)
        order = np.argsort(costs)
        if costs[order[0]] < lowest:
            best, lowest = samples[order[0]].copy(), costs[order[0]]
        elite = samples[order[: max(config.initial_search // 6, 4)]]
        mean = elite.mean(axis=0)
        spread = np.maximum(elite.std(axis=0), 0.3 * spread)
    start, offsets = rows(best)
    return start, offsets, started([(start, offsets)])[0]


def keep_grip(scene: Scene, config: ReferenceConfig, pressed, hands, offsets):
    """The motion with a searched change of the grip while the start is held.

    The change (wrist shift and turn, finger targets) is added to the frames of
    the first ``hold_time`` and faded out over as long again: by then a planner
    has the object.
    """
    s = np.clip(scene.time_s / max(config.hold_time, 1e-9) - 1.0, 0.0, 1.0)
    weight = 1.0 - s**3 * (10 - 15 * s + 6 * s**2)
    return _offset_rows(pressed, hands, offsets, weight)


def lifted_objects(scene: Scene, reach: float = 0.02) -> np.ndarray:
    """How far every object is off what it rests on, (T, O) from 0 to 1.

    Over the demo's object poses, an object's distance from the table, the
    supports and the floor (everything static that is neither the robot nor an
    object), and from every other object. Demos float: the smallest distance of
    the clip counts as resting, when it is near at all (within ``reach`` of
    something static, within 4 mm of another object). An object rests when it
    is within 2 mm of that on something static, or on an object that rests; it
    is fully lifted 6 mm off. An object without a free root never leaves its
    place.
    """
    model = copy.copy(scene.model)
    data = mujoco.MjData(model)
    count, objects = len(scene.time_s), len(scene.objects)
    index = np.full(model.nbody, -1)
    for number, obj in enumerate(scene.objects):
        index[obj["bodies"]] = number
    robot = np.zeros(model.nbody, dtype=bool)
    robot[scene.robot_bodies] = True
    collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    body = model.geom_bodyid
    model.geom_margin[:] = reach
    model.geom_contype[:] = collides & (index[body] >= 0)
    model.geom_conaffinity[:] = collides & ~robot[body]
    # Distance of object o from object p, and (last column) from the statics.
    distance = np.full((count, objects, objects + 1), reach)
    for frame in range(count):
        data.qpos[:] = scene.qpos[frame]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        if data.ncon:
            pair = index[body[data.contact.geom]]
            for o, p in ((0, 1), (1, 0)):
                rows = pair[:, o] >= 0
                np.minimum.at(
                    distance[frame],
                    (pair[rows, o], pair[rows, p]),
                    data.contact.dist[rows],
                )
    distance = np.clip(distance, 0.0, None)
    # Resting on something static may float by nearly the whole reach, on
    # another object by 4 mm: two objects often just pass each other.
    nearest = distance.min(axis=0)
    floats = np.r_[np.full(objects, 0.004), 0.9 * reach]
    off = distance - np.where(nearest < floats, nearest, 0.0)
    lifted = np.ones((count, objects))
    for frame in range(count):
        resting = off[frame, :, -1] < 0.002
        for _ in range(objects):
            resting |= (off[frame, :, :-1] < 0.002)[:, resting].any(axis=1)
        gap = np.minimum(
            off[frame, :, -1], np.where(resting, off[frame, :, :-1], reach).min(axis=1)
        )
        lifted[frame] = np.clip((gap - 0.002) / 0.004, 0.0, 1.0)
    for number, obj in enumerate(scene.objects):
        if obj["joint"] is None:
            lifted[:, number] = 0.0
    return lifted


def object_wrenches(scene: Scene, config: ReferenceConfig) -> np.ndarray:
    """What moves every object along the demo against gravity, (T, O, 6).

    Per object a world force [N] and a world torque [Nm] about its root body's
    origin: inverse dynamics of the object alone, its motion low-passed and its
    acceleration limited (``OBJECT_ACCELERATION``), because demos jump. Zero
    for an object without a free root.
    """
    key = "object_wrenches"
    if key in scene.cache:
        return scene.cache[key]
    model = copy.copy(scene.model)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    data = mujoco.MjData(model)
    count, dt = len(scene.time_s), 1.0 / scene.rate_hz
    qpos = scene.qpos.copy()
    free = [obj for obj in scene.objects if obj["joint"] is not None]
    for obj in free:
        address = model.jnt_qposadr[obj["joint"]]
        position, quat = (
            qpos[:, address : address + 3],
            qpos[:, address + 3 : address + 7],
        )
        position[:] = _lowpass(position, scene.rate_hz, config.servo_filter_hz)
        quat[:] = _lowpass_quat(quat, scene.rate_hz, config.servo_filter_hz)
    # Velocity between frames; at a frame the mean of the two around it.
    between = np.zeros((count + 1, model.nv))
    for frame in range(count - 1):
        mujoco.mj_differentiatePos(
            model, between[frame + 1], dt, qpos[frame], qpos[frame + 1]
        )
    between[0], between[-1] = between[1], between[-2]
    velocity = 0.5 * (between[1:] + between[:-1])
    acceleration = np.diff(between, axis=0) / dt
    wrenches = np.zeros((count, len(scene.objects), 6))
    for frame in range(count):
        data.qpos[:] = qpos[frame]
        data.qvel[:] = 0.0
        data.qacc[:] = 0.0
        for obj in free:
            dofs = model.jnt_dofadr[obj["joint"]] + np.arange(6)
            data.qvel[dofs] = velocity[frame, dofs]
            for part, limit in ((dofs[:3], 1.0), (dofs[3:], 10.0)):
                rate = acceleration[frame, part]
                size = np.linalg.norm(rate)
                limit *= OBJECT_ACCELERATION
                data.qacc[part] = rate * min(1.0, limit / max(size, 1e-9))
        mujoco.mj_inverse(model, data)
        for number, obj in enumerate(scene.objects):
            if obj["joint"] is not None:
                dofs = model.jnt_dofadr[obj["joint"]] + np.arange(6)
                turn = data.xmat[obj["root"]].reshape(3, 3)
                wrenches[frame, number, :3] = data.qfrc_inverse[dofs[:3]]
                wrenches[frame, number, 3:] = turn @ data.qfrc_inverse[dofs[3:]]
    scene.cache[key] = wrenches
    return wrenches


def _summary(values: np.ndarray, scale: float = 1.0) -> list[float]:
    return [float(scale * np.mean(values)), float(scale * np.max(values))]


def _press_frames(scene, config, frames, targets, rows):
    """Frames of a motion pressed into the objects (see :func:`press`)."""
    solver = scene.cache.get("press")
    if solver is None:
        solver = scene.cache["press"] = Retargeter(scene, config)
        solver.grip = True
    pressed = rows.copy()
    for index, frame in enumerate(frames):
        qpos = scene.qpos[frame].copy()
        qpos[scene.q_indices] = rows[index]
        qpos = solver.solve(
            qpos, targets[index], anchor=rows[index], iterations=config.grip_iterations
        )
        pressed[index] = qpos[scene.q_indices]
    return pressed


def _fidelity(scene, config, rows):
    return {
        side: {
            "fingertip_cm": _summary(error[0], 100),
            "wrist_position_cm": _summary(error[1], 100),
            "wrist_rotation_deg": _summary(error[2]),
        }
        for side, error in scene.hand_errors(rows).items()
    }


def _penetration(scene, config, rows):
    return {key: _summary(v, 1e3) for key, v in scene.penetration(rows).items()}


def _plain_error(scene, config, rows):
    """Tracking error of the robot alone when a motion itself is sent as targets."""
    robot = ServoRobot(scene, config.physics_dt)
    return tracking_error(scene, robot.rollout(scene.time_s, rows, rows[0]), rows)


def _tracking(scene, config, actual, rows):
    return tracking_error(scene, actual, rows)


_JOBS = {
    "start": _start_cost,
    "press": _press_frames,
    "fidelity": _fidelity,
    "penetration": _penetration,
    "plain": _plain_error,
    "tracking": _tracking,
}
_WORKER = {}


def _worker_start(scene: Scene | str, config: ReferenceConfig) -> None:
    _WORKER.update(
        scene=Scene(scene) if isinstance(scene, str) else scene, config=config
    )


def _worker_job(name: str, *args):
    return _JOBS[name](_WORKER["scene"], _WORKER["config"], *args)


class _Job:
    """A job's result, computed in this process if its worker fails."""

    def __init__(self, workers: Workers, name: str, args: tuple):
        self.workers, self.name, self.args = workers, name, args
        self.future = None
        if workers.pool is not None:
            try:
                self.future = workers.pool.submit(_worker_job, name, *args)
            except Exception as error:
                workers.fail(error)

    def result(self):
        workers = self.workers
        if self.future is not None and workers.pool is not None:
            try:
                return self.future.result(timeout=workers.timeout)
            except Exception as error:
                workers.fail(error)
        return _JOBS[self.name](workers.scene, workers.config, *self.args)


class Workers:
    """Processes that take the parts of a build that do not wait for each other.

    They are forked from this process, so they have the task already. With
    ``count`` 0, or after a worker failed or did not answer within ``timeout``
    seconds, jobs run in this process; the results are the same either way.
    """

    def __init__(
        self,
        scene: Scene,
        config: ReferenceConfig,
        count: int = 0,
        timeout: float = 600.0,
    ):
        # A job of a search takes seconds, and a minute on a loaded machine: a
        # short wait drops the pool there and the build goes on in one process,
        # a hundred times slower. A worker that died is seen without the wait.
        self.scene, self.config, self.timeout = scene, config, timeout
        self.count, self.pool = 0, None
        if count > 0:
            fork = "fork" in multiprocessing.get_all_start_methods()
            try:
                self.pool = ProcessPoolExecutor(
                    count,
                    mp_context=multiprocessing.get_context("fork" if fork else "spawn"),
                    initializer=_worker_start,
                    initargs=(scene if fork else str(scene.task.path), config),
                )
                self.count = count
                # Start them now, before this process is busy.
                self.pool.submit(int)
            except Exception as error:
                self.fail(error)

    def fail(self, error: Exception) -> None:
        """Stop using the processes."""
        loguru.logger.warning(
            "reference workers stopped ({}: {}); continuing in this process",
            type(error).__name__,
            error,
        )
        self.close()

    def submit(self, name: str, *args) -> _Job:
        """Start a job; its ``result()`` waits for it."""
        return _Job(self, name, args)

    def close(self) -> None:
        """Stop the processes."""
        pool, self.pool, self.count = self.pool, None, 0
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


class Press:
    """A motion with the touching fingers pressed into the objects.

    Each frame of the motion is moved as little as possible (the wrist least) so
    that the last link of every finger whose human fingertip touches an object
    is inside it, as deep as its servos give way under the force that holds
    the object (at most ``grip_depth``). Sent through the position servos, this
    motion squeezes the object where the motion itself only touches it. The
    frames do not depend on each other: they are handed in as they are ready
    (``add``) and what they add to the motion is low-passed in time (``rows``).
    """

    def __init__(self, scene, config, targets, workers: Workers | None = None):
        self.scene, self.config, self.targets = scene, config, targets
        self.workers = workers or Workers(scene, config)
        self.jobs = []

    def add(self, start: int, rows: np.ndarray) -> None:
        """Hand in the frames ``start`` ... of the motion."""
        frames = np.arange(start, start + len(rows))
        chunk = self.targets[start : start + len(rows)]
        self.jobs.append(self.workers.submit("press", frames, chunk, rows.copy()))

    def rows(self, rows: np.ndarray) -> np.ndarray:
        """The pressed motion (T, width) of the motion handed in."""
        scene, config = self.scene, self.config
        pressed = np.concatenate([job.result() for job in self.jobs])
        for hand in scene.active:
            wrist, fingers = hand.columns[:7], hand.columns[7:]
            scalar = np.r_[wrist[:3], fingers]
            offset = pressed[:, scalar] - rows[:, scalar]
            offset = _lowpass(offset, scene.rate_hz, config.grip_filter_hz)
            pressed[:, scalar] = rows[:, scalar] + offset
            pressed[:, fingers] = np.clip(pressed[:, fingers], hand.lower, hand.upper)
            base = _rotation(rows[:, wrist[3:]])
            turn = (base.inv() * _rotation(pressed[:, wrist[3:]])).as_rotvec()
            turn = _lowpass(turn, scene.rate_hz, config.grip_filter_hz)
            pressed[:, wrist[3:]] = _continuous(
                _quat(base * Rotation.from_rotvec(turn))
            )
        return pressed


def build_reference(
    task_dir: str | Path,
    output: str | Path | None = None,
    config: ReferenceConfig | None = None,
    workers: int = 0,
    details: bool = True,
    edit=None,
) -> dict:
    """The kinematic reference of one task.

    Args:
        task_dir: Task directory (``task.json``, ``scene.xml``, demo and robot).
        output: Directory to write ``reference.npz`` and
            ``reference_report.json`` into; nothing is written without it.
        config: Settings of the reference.
        workers: Most processes used beside this one (0: none; one per 32
            frames is enough). The reference does not depend on their number.
        details: Whether the report also measures the reference (fidelity,
            penetration, servo tracking of the robot alone); a controller that
            only needs the arrays saves that time.
        edit: Called with ``(task_dir, scene, config, targets, contact)`` once
            the human targets are known and before any worker is started; it
            may change them and the scene's object poses in place, and what it
            returns is the report's ``edit``
            (:func:`spider.preprocess.h2r_hold.hold_targets`).

    Returns:
        The arrays of ``reference.npz`` by name, and under ``report`` the report
        (the distance from the human hand by the bench's measure, penetration,
        servo tracking error, initial-pose check, times).
    """
    started = time.monotonic()
    config = config or ReferenceConfig()
    times = {}

    def lap(name):
        times[name] = time.monotonic() - started - sum(times.values())

    scene = Scene(task_dir)
    lap("load_s")
    targets, contact = human_targets(scene, config)
    lap("human_targets_s")
    edited = None
    if edit is not None:
        edited = edit(task_dir, scene, config, targets, contact)
        lap("edit_s")
    # A short clip has little to share out, unless a search samples in physics.
    searches = config.initial_search > 0
    count = workers if searches else min(workers, len(scene.time_s) // 32)
    if edited is not None and "fork" not in multiprocessing.get_all_start_methods():
        count = 0  # spawned workers would load the task without the edit
    pool = Workers(scene, config, count)
    measured = {}
    try:
        # The fingers are pressed into the objects (below) frame by frame as
        # the motion is found.
        grip = Press(scene, config, targets, pool) if config.grip_depth > 0 else None
        robot_ref = retarget(
            scene,
            config,
            targets,
            ahead=pool.count > 0,
            on_rows=grip.add if grip else None,
        )
        lap("retarget_s")
        if details:
            measured["fidelity"] = pool.submit("fidelity", robot_ref)
            measured["penetration_mm"] = pool.submit("penetration", robot_ref)
        # What the targets follow: the motion with the touching fingers pressed
        # into the objects. It starts at the initial pose, which holds an object
        # that is in the hand from the start as firmly as it can.
        pressed = grip.rows(robot_ref) if grip else robot_ref.copy()
        lap("grip_s")
        initial, pressed, choice, moved = choose_initial(
            scene, config, targets, robot_ref, pressed, contact["reach"][0], pool
        )
        lap("initial_s")
        if details:
            measured["grip_offset"] = pool.submit("tracking", pressed, robot_ref)
            measured["grip_penetration"] = pool.submit("penetration", pressed)
            measured["plain"] = pool.submit("plain", pressed)
        followed = followed_motion(scene, config, pressed)
        robot_targets, actual = servo_targets(scene, followed, config)
        if details:
            measured["compensated"] = pool.submit("tracking", actual, pressed)
        lap("servo_s")
        qpos_ref = scene.qpos.copy()
        qpos_ref[:, scene.q_indices] = robot_ref
        hands = scene.active
        reference = {
            "time_s": scene.time_s,
            "joint_names": np.array(scene.joint_names),
            "hand_sides": np.array(scene.hand_sides),
            "object_names": np.array([obj["name"] for obj in scene.objects]),
            "robot_ref": robot_ref,
            "robot_grip": pressed,
            "robot_followed": followed,
            "robot_targets": robot_targets,
            "qpos_ref": qpos_ref,
            "initial_robot": initial,
            "fingertip_ref": np.stack(
                [scene.human[h.side]["tips"] for h in hands], axis=1
            ),
            "wrist_ref": np.stack(
                [
                    np.concatenate(
                        [
                            scene.human[h.side]["wrist_pos"],
                            _continuous(
                                _quat(
                                    Rotation.from_matrix(
                                        scene.human[h.side]["wrist_mat"]
                                    )
                                )
                            ),
                        ],
                        axis=1,
                    )
                    for h in hands
                ],
                axis=1,
            ),
            "fingertip_bodies": np.array(
                [[scene.model.body(b).name for b in h.tip_bodies] for h in hands]
            ),
            "fingertip_points": np.stack([h.tip_points for h in hands]),
            "contact_ref": (contact["scored"] < 0.015).astype(float),
            "contact_distance_m": contact["distance"],
        }
        report = {
            "task": str(Path(task_dir).resolve()),
            "dataset": scene.task.dataset,
            "hand_sides": list(scene.hand_sides),
            "frames": len(scene.time_s),
            "duration_s": float(scene.time_s[-1]),
            "initial": scene.initial_check(initial),
            "human_contact_fraction": float(
                (contact["scored"] < 0.015).any(axis=-1).mean()
            ),
            # Frames in which a grasp rule moves a hand's targets.
            "grasp_rules": {
                hand.side: {
                    "pinch": int((contact["pinch"][:, i].max(axis=-1) > 0.5).sum()),
                    "palm": int((contact["palm"][:, i] > 0.5).sum()),
                }
                for i, hand in enumerate(scene.active)
            },
            "workers": pool.count,
            "config": asdict(config),
        }
        if details:
            done = {name: job.result() for name, job in measured.items()}
            report.update(
                fidelity=done["fidelity"],
                penetration_mm=done["penetration_mm"],
                servo={
                    "reference_as_targets": done["plain"],
                    "compensated_targets": done["compensated"],
                },
                grip={
                    "depth_m": config.grip_depth,
                    "from_robot_ref": done["grip_offset"],
                    "penetration_mm": done["grip_penetration"],
                },
            )
        report["initial"].update(choice=choice, hold_m=moved)
        if edited is not None:
            report["edit"] = edited
        report["initial"]["admissible"] = bool(
            report["initial"]["joints_in_range"]
            and report["initial"]["penetration_m"] < BENCH_INITIAL_PENETRATION
        )
        lap("report_s")
        report["times"] = times
        report["build_s"] = time.monotonic() - started
    finally:
        pool.close()
    reference["report"] = report
    if output is not None:
        write_reference(reference, output)
    return reference


def built_with(
    task_dir: str | Path, config: ReferenceConfig, hold: bool = False
) -> dict:
    """What a reference of a task is built with: ``built_with`` of ``reference.npz``.

    Whoever is given a reference compares this, made from its own settings,
    with the file's (as JSON reads it back): a reference built otherwise is not
    the one it would build itself (``reference_check`` of examples/run_h2r.py).
    """
    task = json.loads((Path(task_dir) / "task.json").read_text())
    record = {
        "revision": REVISION,
        "mujoco": mujoco.__version__,
        "task": task.get("task_id"),
        "config": asdict(config),
        "hold": bool(hold),
    }
    if hold:
        from spider.preprocess import h2r_hold

        record["hold_revision"] = h2r_hold.REVISION
    return json.loads(json.dumps(record))


def build(
    task_dir: str | Path,
    output: str | Path | None = None,
    config: ReferenceConfig | None = None,
    workers: int = 0,
    details: bool = True,
    hold: bool = False,
) -> dict:
    """:func:`build_reference` as everything that builds a reference calls it.

    The command below, the controller and the plan builder: one way, so that a
    reference built beforehand is the one a controller would build. With
    ``hold`` the hand keeps hold of objects that cannot stand where the
    demonstration leaves them (``spider.preprocess.h2r_hold``). The reference
    gets its record (:func:`built_with`).
    """
    config = config or ReferenceConfig()
    edit = None
    if hold:
        from spider.preprocess.h2r_hold import HoldConfig, hold_targets

        edit = functools.partial(hold_targets, hold=HoldConfig())
    reference = build_reference(task_dir, None, config, workers, details, edit)
    record = built_with(task_dir, config, hold)
    reference["built_with"] = np.asarray(json.dumps(record))
    if output is not None:
        write_reference(reference, output)
    return reference


def write_reference(reference: dict, output: str | Path) -> None:
    """Write ``reference.npz`` and ``reference_report.json`` into a directory."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    arrays = {name: value for name, value in reference.items() if name != "report"}
    np.savez_compressed(output / "reference.npz", **arrays)
    (output / "reference_report.json").write_text(
        json.dumps(reference["report"], indent=1)
    )


def main(
    task: str,
    output: str,
    config: ReferenceConfig,
    workers: int = 0,
    hold: bool = False,
) -> None:
    """Build the kinematic reference of one DexRetargetBench task.

    Args:
        task: Task directory (``task.json``, ``scene.xml``, demo and robot).
        output: Directory for ``reference.npz`` and ``reference_report.json``.
        config: Settings of the reference.
        workers: Processes used beside this one; the reference does not depend
            on their number.
        hold: The controller's ``hold_unsupported``: fingertips stay on an
            object that cannot stand where the demonstration leaves it.
    """
    report = build(task, output, config, workers, True, hold)["report"]
    for name, phases in (report.get("edit") or {}).get("objects", {}).items():
        for kind, phase in phases.items():
            loguru.logger.info(
                "{} {}: lost alone in {:.0%} of the draws; {}",
                name,
                kind,
                phase["falls"],
                phase["action"] or "nothing to do",
            )
    for side, fidelity in report["fidelity"].items():
        loguru.logger.info(
            "{} hand, mean / max: fingertips {:.2f} / {:.2f} cm, wrist {:.2f} / {:.2f} cm,"
            " {:.1f} / {:.1f} deg",
            side,
            *fidelity["fingertip_cm"],
            *fidelity["wrist_position_cm"],
            *fidelity["wrist_rotation_deg"],
        )
    loguru.logger.info(
        "penetration mean / max [mm]: {}; initial pose: {}; {:.1f} s",
        report["penetration_mm"],
        report["initial"],
        report["build_s"],
    )


if __name__ == "__main__":
    # One copy of this module for the command and for what imports it (the hold).
    from spider.preprocess import h2r_reference

    tyro.cli(h2r_reference.main)
