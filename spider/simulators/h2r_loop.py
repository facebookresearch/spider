# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stiff wrist servos for DexRetargetBench's robot: a loop on the targets.

The benchmark's server owns the robot's servos, and they are soft: a position
actuator per finger joint and a spring-damper per free wrist, which gives the
force ``kp (p* - p) - kd v`` for a target ``p*`` (and the like in rotation). A
controller may send nothing but targets, but it reads the state every control
period and chooses that period, down to one physics step. With a set-point
``d`` and the wrist's state of the frame it has just received, sending::

    p* = d_p + (Kp/kp - 1) (d_p - p) - ((Kd - kd)/kp) v        world frame
    q* = q exp((Kp/kp) rotvec(conj(q) d_q) - ((Kd - kd)/kp) w)  body frame

makes the server's servo give the force ``Kp (d - p) - Kd v``: the wrist
behaves as if its gains were ``Kp, Kd`` about ``d``. That is exact when the
loop runs at every physics step (the frame is the state the next step starts
from); with a longer period the added part is held over the period. The finger
actuators keep the server's gains: their set-points are sent as they are.

:class:`InnerLoop` is that law. The controller (``examples/run_h2r.py``)
applies it to every frame, and the planner worlds
(:class:`spider.simulators.h2r.Worlds` with ``loop=``) apply the same law to
their own state, so that a plan is made for the robot as the loop makes it.
Needs ``h2r_io``, the task loader that comes with the benchmark.
"""

from __future__ import annotations

import mujoco
import numpy as np

POSE_UNIT = "pose_wxyz"
SERVO_GAINS = ("kp_translation", "kd_translation", "kp_rotation", "kd_rotation")
LOOP_SCALES = ("wrist_gain_scale", "wrist_damping_scale")
# A wrist target further than this from the wrist [rad] would be the long way
# round for the server's servo (it takes the shorter arc).
MAX_TURN = 3.0


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Products of wxyz quaternions (..., 4).

    The formula of :func:`spider.math.mul_quat`, term by term, in NumPy.
    """
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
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
    """Conjugates of wxyz quaternions (..., 4)."""
    return quat * np.array([1.0, -1.0, -1.0, -1.0])


def quat_to_rotvec(quat: np.ndarray) -> np.ndarray:
    """Rotation vectors (..., 3) of unit wxyz quaternions, the shorter way round."""
    quat = np.where(quat[..., :1] < 0.0, -quat, quat)
    sine = np.sqrt((quat[..., 1:] ** 2).sum(axis=-1, keepdims=True))
    angle = 2.0 * np.arctan2(sine, quat[..., :1])
    scale = np.where(sine > 1e-9, angle / np.maximum(sine, 1e-9), 2.0)
    return scale * quat[..., 1:]


def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    """Unit wxyz quaternions (..., 4) of rotation vectors."""
    angle = np.sqrt((rotvec**2).sum(axis=-1, keepdims=True))
    scale = 0.5 * np.sinc(angle / (2.0 * np.pi))  # sin(angle / 2) / angle
    return np.concatenate([np.cos(0.5 * angle), scale * rotvec], axis=-1)


def loop_settings(settings: dict, dt: float) -> dict | None:
    """The loop a run's settings ask for, as :class:`InnerLoop` takes it.

    Args:
        settings: ``inner_hz`` (0: no loop) and the two ``LOOP_SCALES``.
        dt: The server's physics step [s]; the loop's period is the whole
            number of steps nearest to ``1 / inner_hz``.

    Returns:
        ``period_s`` and the scales, or None without a loop (``inner_hz`` 0, or
        both scales 1: the loop would send the set-points unchanged).
    """
    scales = {name: float(settings[name]) for name in LOOP_SCALES}
    rate = float(settings["inner_hz"])
    if rate <= 0.0 or all(scale == 1.0 for scale in scales.values()):
        return None
    steps = max(int(round(1.0 / (rate * dt))), 1)
    return {"period_s": steps * dt, **scales}


class InnerLoop:
    """The feedback law that makes the server's wrist servos act with scaled gains.

    Rows are in the benchmark's layouts: targets and ``robot_q`` have one
    column per scalar joint and seven per pose joint (``[x, y, z, qw, qx, qy,
    qz]``), ``robot_dq`` one and six (linear velocity in the world frame,
    angular in the body frame, as MuJoCo's free joint).

    Attributes:
        period_s: How often the law is evaluated [s]; its result is held between.
        scales: The two ``LOOP_SCALES``.
        kp: The server's stiffness per target column, (width,).
        kd: The server's damping per target column, (width,).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        semantics: dict,
        hand_sides: tuple[str, ...] | list[str],
        period_s: float,
        wrist_gain_scale: float = 1.0,
        wrist_damping_scale: float = 1.0,
    ) -> None:
        """Resolve the servos of a task's robot.

        Args:
            model: The task's scene, compiled.
            semantics: ``task.robot.semantics``.
            hand_sides: The hands that take part in the task; the joints of
                another hand get no loop (their set-points are sent as they are).
            period_s: The loop's period [s].
            wrist_gain_scale: ``Kp / kp`` of the wrist servos, both halves.
            wrist_damping_scale: ``Kd / kd`` of the wrist servos, both halves.
        """
        import h2r_io

        self.period_s = float(period_s)
        self.scales = dict(
            zip(
                LOOP_SCALES,
                (float(wrist_gain_scale), float(wrist_damping_scale)),
                strict=True,
            )
        )
        layout = h2r_io.joint_layout(semantics)
        roles = h2r_io.joint_roles(semantics)
        names = list(semantics["joint_names"])
        units = dict(zip(names, semantics["joint_units"], strict=True))
        self.width = sum(q.stop - q.start for q, _ in layout.values())
        self.kp, self.kd = np.zeros(self.width), np.zeros(self.width)
        used = np.zeros(self.width, dtype=bool)
        scalar, poses = [], []
        for name, (q_columns, v_columns) in layout.items():
            side = roles[name]["side"]
            columns = slice(q_columns.start, q_columns.stop)
            used[columns] = side is None or side in hand_sides
            if units[name] == POSE_UNIT:
                servo = semantics["pose_servos"][name]
                # The server holds the gains in float32.
                gains = [float(np.float32(servo[key])) for key in SERVO_GAINS]
                self.kp[q_columns.start : q_columns.start + 3] = gains[0]
                self.kd[q_columns.start : q_columns.start + 3] = gains[1]
                self.kp[q_columns.start + 3 : q_columns.stop] = gains[2]
                self.kd[q_columns.start + 3 : q_columns.stop] = gains[3]
                poses.append((q_columns.start, v_columns.start))
                continue
            joint = model.joint(name).id
            driving = np.flatnonzero(
                (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                & (model.actuator_trnid[:, 0] == joint)
            )
            if len(driving) != 1:
                raise ValueError(f"joint {name} needs exactly one actuator")
            actuator = int(driving[0])
            stiffness = float(model.actuator_gainprm[actuator, 0])
            if not np.isclose(-model.actuator_biasprm[actuator, 1], stiffness):
                raise ValueError(f"the actuator of {name} is not a position servo")
            self.kp[q_columns.start] = stiffness
            self.kd[q_columns.start] = -float(model.actuator_biasprm[actuator, 2])
            scalar.append((q_columns.start, v_columns.start))
        self.scalar_columns = np.array([s[0] for s in scalar], dtype=np.int64)
        self.scalar_speeds = np.array([s[1] for s in scalar], dtype=np.int64)
        self.pose_columns = np.array([p[0] for p in poses], dtype=np.int64)
        self.pose_speeds = np.array([p[1] for p in poses], dtype=np.int64)

        # Per target column: Kp / kp - 1 and (Kd - kd) / kp. Both are 0 where
        # there is no loop: the finger columns, and a hand outside the task.
        gain_scale = np.ones(self.width)
        damping_scale = np.ones(self.width)
        for column in self.pose_columns:
            gain_scale[column : column + 7] = self.scales["wrist_gain_scale"]
            damping_scale[column : column + 7] = self.scales["wrist_damping_scale"]
        self.gain = np.where(used, gain_scale - 1.0, 0.0)
        self.damping = np.where(used, (damping_scale - 1.0) * self.kd / self.kp, 0.0)
        self.active = bool(np.any(self.gain != 0.0) or np.any(self.damping != 0.0))

    @property
    def settings(self) -> dict:
        """The loop as :func:`loop_settings` gives it: ``period_s`` and the scales."""
        return {"period_s": self.period_s, **self.scales}

    def targets(
        self, desired: np.ndarray, robot_q: np.ndarray, robot_dq: np.ndarray
    ) -> np.ndarray:
        """The targets to send so that the servos act stiffly about ``desired``.

        Args:
            desired: The set-points, (width,) or (N, width).
            robot_q: The robot's positions as a frame has them, (N, width).
            robot_dq: Its velocities, (N, speeds).

        Returns:
            The targets, (N, width). Finger targets are not clipped here: the
            server clips them to its control range.
        """
        robot_q = np.atleast_2d(np.asarray(robot_q, dtype=np.float64))
        robot_dq = np.atleast_2d(np.asarray(robot_dq, dtype=np.float64))
        out = np.empty_like(robot_q)
        out[:] = desired
        # The scalar joints go through the same law with their coefficients,
        # which are 0: a finger's target is its set-point.
        columns, speeds = self.scalar_columns, self.scalar_speeds
        out[:, columns] += (
            self.gain[columns] * (out[:, columns] - robot_q[:, columns])
            - self.damping[columns] * robot_dq[:, speeds]
        )
        for column, speed in zip(self.pose_columns, self.pose_speeds, strict=True):
            place, turn = slice(column, column + 3), slice(column + 3, column + 7)
            if self.gain[column] == 0.0 and self.damping[column] == 0.0:
                continue
            wanted = out[:, place].copy()
            out[:, place] = (
                wanted
                + self.gain[column] * (wanted - robot_q[:, place])
                - self.damping[column] * robot_dq[:, speed : speed + 3]
            )
            quat = robot_q[:, turn]
            quat = quat / np.sqrt((quat * quat).sum(axis=-1, keepdims=True))
            error = quat_to_rotvec(quat_mul(quat_conj(quat), out[:, turn]))
            vector = (1.0 + self.gain[column + 3]) * error - self.damping[
                column + 3
            ] * robot_dq[:, speed + 3 : speed + 6]
            angle = np.sqrt((vector * vector).sum(axis=-1, keepdims=True))
            vector = vector * np.minimum(1.0, MAX_TURN / np.maximum(angle, 1e-12))
            out[:, turn] = quat_mul(quat, rotvec_to_quat(vector))
        return out

    def velocity(self, before: np.ndarray, after: np.ndarray, dt: float) -> np.ndarray:
        """The velocity rows (T, speeds) of a motion between two rows ``dt`` apart."""
        speeds = int(self.scalar_speeds.max(initial=-1)) + 1
        speeds = max(speeds, int(self.pose_speeds.max(initial=-6)) + 6)
        out = np.zeros((len(before), speeds))
        columns = self.scalar_columns
        out[:, self.scalar_speeds] = (after[:, columns] - before[:, columns]) / dt
        for column, speed in zip(self.pose_columns, self.pose_speeds, strict=True):
            place, turn = slice(column, column + 3), slice(column + 3, column + 7)
            out[:, speed : speed + 3] = (after[:, place] - before[:, place]) / dt
            out[:, speed + 3 : speed + 6] = (
                quat_to_rotvec(quat_mul(quat_conj(before[:, turn]), after[:, turn]))
                / dt
            )
        return out

    def setpoints(
        self, soft: np.ndarray, followed: np.ndarray, velocity: np.ndarray
    ) -> np.ndarray:
        """Set-points of the stiff servos that push as soft targets do.

        ``soft`` are targets for the server's own servos along a motion
        ``followed`` (they lead it by what the servos need: its velocity, its
        inertia, a load). The set-points returned make the stiff servos give the
        same force along that motion: ``d = f + (kp/Kp) (u - f) + ((Kd -
        kd)/Kp) fdot``. For the finger columns, where the loop changes no gain,
        that is ``f + (u - f)``.

        Args:
            soft: Targets for the server's servos, (T, width).
            followed: The motion they are made for, (T, width).
            velocity: Its velocity (:meth:`velocity`), (T, speeds).

        Returns:
            The set-points, (T, width).
        """
        ratio = 1.0 / (1.0 + self.gain)
        lead = self.damping * ratio
        out = np.array(soft, dtype=np.float64)
        columns, speeds = self.scalar_columns, self.scalar_speeds
        out[:, columns] = (
            followed[:, columns]
            + ratio[columns] * (soft[:, columns] - followed[:, columns])
            + lead[columns] * velocity[:, speeds]
        )
        for column, speed in zip(self.pose_columns, self.pose_speeds, strict=True):
            place, turn = slice(column, column + 3), slice(column + 3, column + 7)
            out[:, place] = (
                followed[:, place]
                + ratio[column] * (soft[:, place] - followed[:, place])
                + lead[column] * velocity[:, speed : speed + 3]
            )
            error = quat_to_rotvec(
                quat_mul(quat_conj(followed[:, turn]), soft[:, turn])
            )
            vector = (
                ratio[column + 3] * error
                + lead[column + 3] * velocity[:, speed + 3 : speed + 6]
            )
            out[:, turn] = quat_mul(followed[:, turn], rotvec_to_quat(vector))
        return out
