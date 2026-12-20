# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The ``unisim`` backend: planner worlds on UniSim, the evaluation server's engine.

``Worlds`` provides :class:`spider.simulators.h2r.PlannerWorlds`, the interface
it shares with the ``mjbatch`` backend (:class:`spider.simulators.h2r.Worlds`,
SPIDER's ``mujoco.batch`` worlds), so ``simulator=unisim`` swaps it in by name.
Here the worlds are one UniSim MuJoCo backend (``unisim-core`` 2.9.2 at the
commit the bench locks, executor ``mjbatch-uni`` 0.3.4, MuJoCo 4.0.1) built the
way the bench's ``PhysicsBatch`` (``h2r_bench/evaluation/backends/unisim.py``;
h2r-bench, Apache License 2.0) builds its worlds, through the same UniSim calls:

- the model is the task's ``scene.xml`` after UniSim's own preparation
  (``discardvisual``, tracking sensors, an ``MjSpec.to_xml`` round trip) and
  the server's repair of that round trip, so it is the model the server steps,
  not ``scene.xml`` compiled directly (which keeps the visual geoms and differs
  in the last digit of some mesh geom positions);
- every pose joint (a free wrist) is driven by UniSim's floating-root servo
  with the gains of ``robot.semantics["pose_servos"]``, evaluated natively
  before every physics step;
- targets are rounded to float32, pose quaternions normalised and scalar
  targets clipped to limited control ranges, as the server treats a command;
- state is set through ``set_state_tensor`` (float32, ``mj_resetData``, then
  one ``mj_forward``; the next step starts its solver without a warm start)
  exactly as the server sets an episode's initial state, and read back through
  ``get_physics_state`` (UniSim's float32 view of the double precision state),
  as the server reads the frames it sends.

Those four points (the server's model, its servos, its treatment of a command,
its initialisation of a state) are what a backend must reproduce to be usable
for the benchmark; the replay below is the test of all four.

What differs from the server: none of its observation sensors are added
(actuator forces, contact pairs; they do not enter the dynamics), and a held
target is stepped ``nstep`` times in one call instead of ``nstep`` calls. With
the seed disturbance off, a replay of a rollout's commands from its initial
state gives the server's states bit for bit, also through contact.

Outside the shared interface, and here only: ``command`` (targets as executed)
and the ``backend`` attribute (the UniSim backend); and states go in and come
out in float32, which is UniSim's interface (the server's observations are
float32 values already, so nothing is lost on an observed state). The
``mjbatch`` backend's ``idle_hand=False`` and ``rollout`` are not here.

A planner may search with stiffer servos than the server's
(``set_gain_scale``, ``servo_gains``): the same multipliers give the same
worlds in both backends. Without a scale the worlds are the server's.

Four things reach past UniSim's public interface, at the commit the bench
pins: the model export is patched to put back what it loses, as the bench's
server does; the worker count is set on the backend before its pool is built
(UniSim itself only sizes the pool to the CPUs or pins workers to listed
ones); failed worlds are read from the executor's MuJoCo warning counters; and
scaled gains are written to the executor's per-world actuator parameters and
servo gains (UniSim's own calls set gains only together with a state, or in
float32).

Needs ``unisim-core`` with its MuJoCo CPU executor ``mjbatch-uni`` at the
versions the benchmark pins, and ``h2r_io``; ``docs/workflows/workflow-h2r.md``
has the steps.
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

import h2r_io
import mujoco
import numpy as np
import torch
from h2r_io.robot import POSE_UNIT

from spider.simulators.h2r import authored_scene, restore_export

SERVO_GAINS = ("kp_translation", "kd_translation", "kp_rotation", "kd_rotation")
_UNISIM_GAINS = ("kp_t", "kd_t", "kp_r", "kd_r")  # UniSim's names for the same four
INITIAL_KEYFRAME = "reference_initial"
# Multipliers of the servo gains in a planner's worlds (Worlds.set_gain_scale), as
# in spider.simulators.h2r: the wrist servos' four gains, then the finger
# actuators' stiffness and damping.
GAIN_SCALES = (*SERVO_GAINS, "kp_finger", "kd_finger")
_INVALID_STATE = [
    int(mujoco.mjtWarning.mjWARN_BADQPOS),
    int(mujoco.mjtWarning.mjWARN_BADQVEL),
    int(mujoco.mjtWarning.mjWARN_BADQACC),
]


@contextmanager
def _server_model_export() -> Iterator[None]:
    """Make UniSim's sensor-injected model the one the evaluation server steps.

    UniSim adds its tracking sensors by exporting the model with
    ``MjSpec.to_xml``, which leaves out the meshes' hull vertex limits and
    prints inertials and options with fewer digits. The evaluation server puts
    all three back from the authored file before the model is compiled; so
    does this, with :func:`spider.simulators.h2r.restore_export`, the one
    function both backends use, and the compiled model equals the server's in
    every dynamics field (checked against h2r-bench at commit ``95f0c91``,
    whose ``preserve_xml_physics`` does it for the server). Only this
    process's UniSim module is touched, and only inside the ``with``.
    """
    import unisim.backend.mujoco.xml as unisim_xml

    unisim_export = unisim_xml._materialize_spec_xml

    def repaired_export(spec: mujoco.MjSpec, model_file: str) -> str:
        exported_file = unisim_export(spec, model_file)
        exported = ET.parse(exported_file)
        authored = ET.parse(model_file).getroot()
        restore_export(exported.getroot(), authored, spec)
        exported.write(exported_file, encoding="unicode")
        return exported_file

    unisim_xml._materialize_spec_xml = repaired_export
    try:
        yield
    finally:
        unisim_xml._materialize_spec_xml = unisim_export


class Worlds:
    """``num_worlds`` copies of one task's physics on UniSim's MuJoCo backend.

    Provides :class:`spider.simulators.h2r.PlannerWorlds`; the controller
    selects it with ``simulator=unisim``.

    Args:
        task_dir: The task package (``h2r_io.load_task``).
        num_worlds: Number of worlds (UniSim's ``num_envs``).
        num_threads: Worker threads of UniSim's executor, placed by the system
            (the server's ``workers`` are pinned to the first CPUs instead,
            which planner processes on one machine would all share). They keep
            to the process's CPU affinity, so a caller may give each process
            its own CPUs but need not. 0 leaves the count to UniSim: one per
            usable CPU, at most one per world.
        physics_dt: Physics step [s]; None is the task's (1/300 s).
        loop: A feedback loop on the targets that makes the servos act with
            scaled gains, as in :mod:`spider.simulators.h2r`: the arguments of
            :class:`spider.simulators.h2r_loop.InnerLoop` after the hands
            (``period_s`` and its scales). With one, the rows given to ``step``
            are set-points: every ``period_s`` the worlds compute the targets
            from their own state as a frame of the server carries it (UniSim's
            float32 view) and treat them as the server treats a command.
        gain_scale: Multipliers of the servo gains, as ``set_gain_scale`` takes
            them; None for the server's gains. With a ``loop`` they multiply
            the gains the loop makes the servos act with.

    Attributes:
        model: The MuJoCo model the worlds step (the server's model).
        dt: Physics step [s].
        num_worlds: Number of worlds.
        joint_names: Robot joints in the bench's order.
        width: Width of a target row (1 per scalar joint, 7 per pose joint).
        q_indices: qpos addresses of the robot joints in the target layout.
        dq_indices: qvel addresses of the robot joints (6 per pose joint).
        backend: The UniSim backend.
    """

    def __init__(
        self,
        task_dir: str,
        num_worlds: int,
        num_threads: int = 0,
        physics_dt: float | None = None,
        loop: dict | None = None,
        gain_scale: np.ndarray | Mapping[str, float] | None = None,
    ) -> None:
        from unisim import create_backend
        from unisim.floating_root_servo import FloatingRootServoConfig
        from unisim.scene import SceneCfg

        task = h2r_io.load_task(task_dir)
        semantics = task.robot.semantics
        self.num_worlds = int(num_worlds)
        self.dt = float(task.timestep_s if physics_dt is None else physics_dt)
        self.joint_names = list(semantics["joint_names"])
        layout = h2r_io.joint_layout(semantics)
        self.width = sum(q.stop - q.start for q, _ in layout.values())
        units = dict(zip(self.joint_names, semantics["joint_units"], strict=True))
        pose_joints = [n for n in self.joint_names if units[n] == POSE_UNIT]
        scalar_joints = [n for n in self.joint_names if units[n] != POSE_UNIT]

        self.backend = None
        self._runtime_folder = tempfile.TemporaryDirectory(prefix="h2r-planner-")
        try:
            # UniSim loads a file: the scene both backends start from, written
            # to a folder of this object's own (the task is not touched).
            scene = authored_scene(task.scene_xml, self.dt)
            runtime = Path(self._runtime_folder.name) / "runtime.xml"
            ET.ElementTree(scene).write(runtime, encoding="unicode")
            bodies = [
                name for element in scene.iter("body") if (name := element.get("name"))
            ]
            with _server_model_export():
                self.backend = create_backend(
                    "mujoco",
                    scene=SceneCfg(model_file=str(runtime)),
                    num_envs=self.num_worlds,
                    sim_dt=self.dt,
                    body_state_required=True,
                    tracked_body_names=bodies,
                    base_name=next(iter(task.object_binding["roots"].values()))["body"],
                )
                if num_threads:
                    # UniSim offers its own count (one worker per usable CPU) or
                    # workers pinned to listed CPUs; the planner wants a number of
                    # workers and leaves their placement to the system.
                    self.backend._n_threads = min(int(num_threads), self.num_worlds)
                self.backend.materialize()
            self.model: mujoco.MjModel = self.backend.model
            untracked = [
                self.model.body(i).name
                for i in range(1, self.model.nbody)
                if self.model.body(i).name not in bodies
            ]
            if untracked:
                raise NotImplementedError(f"Bodies without a tracked pose: {untracked}")

            # Robot joints in the q and v layouts (robots.model.joint_addresses).
            q_indices, dq_indices = [], []
            for name, (q, v) in layout.items():
                joint = self.model.joint(name)
                q_indices += range(
                    int(joint.qposadr[0]), int(joint.qposadr[0]) + q.stop - q.start
                )
                dq_indices += range(
                    int(joint.dofadr[0]), int(joint.dofadr[0]) + v.stop - v.start
                )
            self.q_indices = np.asarray(q_indices, dtype=np.int64)
            self.dq_indices = np.asarray(dq_indices, dtype=np.int64)

            # Scalar joints: one position actuator each, addressed by joint name.
            actuator_joints = list(self.backend.get_actuator_joint_names())
            if sorted(actuator_joints) != sorted(scalar_joints):
                raise ValueError("The actuators must control exactly the scalar joints")
            self._ctrl_indices = [actuator_joints.index(n) for n in scalar_joints]
            self._scalar_columns = [layout[n][0].start for n in scalar_joints]
            ctrl_range = np.asarray(
                self.backend.get_actuator_ctrl_range(), dtype=np.float64
            )
            self._ctrl_low, self._ctrl_high = ctrl_range[self._ctrl_indices].T
            self._ctrl_limited = self.model.actuator_ctrllimited[
                self._ctrl_indices
            ].astype(bool)
            self._control = torch.zeros(
                (self.num_worlds, self.model.nu), dtype=torch.float32
            )

            # Pose joints: UniSim's floating-root servo on the joint's body.
            if (
                pose_joints
                and not self.backend.get_tensor_capabilities().floating_root_servo
            ):
                raise NotImplementedError(
                    "This UniSim backend has no floating-root servo"
                )
            self._pose_servos: list[tuple[str, slice]] = []
            for name in pose_joints:
                authored = semantics["pose_servos"][name]
                gains = {
                    unisim_name: float(authored[key])
                    for key, unisim_name in zip(SERVO_GAINS, _UNISIM_GAINS, strict=True)
                }
                self.backend.configure_floating_root_servo(
                    FloatingRootServoConfig(body_name=authored["body"], **gains)
                )
                self._pose_servos.append((authored["body"], layout[name][0]))

            # The server's gains: per servo as UniSim holds them (float32), per
            # actuator as the model has them, and per column of a target row.
            self._server_gains = {}
            self._row_gains = np.zeros((2, self.width))
            for body, columns in self._pose_servos:
                held = self.backend.get_floating_root_servo_gains(body)
                gains = [getattr(held, name)[0] for name in _UNISIM_GAINS]
                gains = np.asarray(gains, dtype=np.float64)
                self._server_gains[body] = gains
                self._row_gains[:, columns.start : columns.start + 3] = gains[:2, None]
                self._row_gains[:, columns.start + 3 : columns.stop] = gains[2:, None]
            bias = self.model.actuator_biasprm[self._ctrl_indices]
            self._row_gains[:, self._scalar_columns] = -bias[:, 1], -bias[:, 2]
            self._actuator_gains = (
                self.model.actuator_gainprm.copy(),
                self.model.actuator_biasprm.copy(),
            )
            self._scaled = None  # the worlds' own actuator parameters, once scaled
            self._gain_scale = np.ones((self.num_worlds, len(GAIN_SCALES)))

            # The state the server starts an episode from, but for the robot
            # (float32, as UniSim hands out the keyframe): the keyframe, with
            # every object joint at the task's initial value (a root's pose,
            # an articulation's angle).
            self._initial_qpos = np.array(
                self.backend.get_keyframe_qpos(INITIAL_KEYFRAME)
            )
            objects, start = task.object_binding, task.initial_object_state
            values = {
                root["joint"]: start["object_roots"][name]
                for name, root in objects["roots"].items()
            }
            values |= {
                joint: start["object_joints"][name]
                for name, joint in objects["joints"].items()
            }
            for joint, value in values.items():
                first = int(self.model.joint(joint).qposadr[0])
                self._initial_qpos[first : first + np.size(value)] = value

            # Body poses: UniSim's tracking sensors, refreshed to the final state
            # when they are read.
            self._body_ids = np.asarray(
                [self.model.body(n).id for n in bodies], dtype=np.int64
            )
            self._body_pos = self.backend.bind_sensor_data(
                [f"track_pos_w_{n}" for n in bodies]
            )
            self._body_quat = self.backend.bind_sensor_data(
                [f"track_quat_w_{n}" for n in bodies]
            )
            self._state_layout = self.backend.get_physics_state_layout()
            self._all = torch.arange(self.num_worlds, dtype=torch.int64)

            # Failed worlds: MuJoCo's counters of invalid positions, velocities and
            # accelerations (it resets such a world and goes on), read from UniSim's
            # executor, which UniSim does not publish; and each world's clock.
            executor = getattr(self.backend, "_pool", None)
            self._warnings = None if executor is None else executor.bind("warning")
            self._clock = np.zeros(self.num_worlds)  # time each world should show
            self._failed = np.zeros(self.num_worlds, dtype=bool)
            # The loop on the targets: its law, its period in physics steps, and
            # the steps made since the last set_state (the loop's clock).
            self._loop, self._loop_steps, self._loop_clock = None, 1, 0
            if loop is not None:
                from spider.simulators.h2r_loop import InnerLoop

                self._loop = InnerLoop(self.model, semantics, task.hand_sides, **loop)
                self._loop_steps = max(int(round(self._loop.period_s / self.dt)), 1)
            if gain_scale is not None:
                self.set_gain_scale(gain_scale)
            self.set_state(*self.initial_state(self._initial_qpos[self.q_indices]))
        except Exception:
            # A half-built backend still holds its worker threads and model files.
            self.close()
            raise

    def initial_state(self, initial_robot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The state the server starts an episode from.

        The robot is at ``initial_robot`` (a row of the target layout, rounded
        to float32 and its quaternions normalised, as the server reads a
        proposed pose), the objects at the first frame of the reference,
        everything at rest. ``set_state`` of it is the server's initialisation.

        Args:
            initial_robot: The initial robot pose, ``(width,)``.

        Returns:
            ``qpos`` ``(nq,)`` and ``qvel`` ``(nv,)``.
        """
        row = (
            np.asarray(initial_robot, dtype=np.float64)
            .astype(np.float32)
            .astype(np.float64)
        )
        for _, columns in self._pose_servos:
            row[columns.start + 3 : columns.stop] /= np.linalg.norm(
                row[columns.start + 3 : columns.stop]
            )
        qpos = self._initial_qpos.astype(np.float64)
        qpos[self.q_indices] = row
        return qpos, np.zeros(self.model.nv)

    def set_state(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        worlds: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Put worlds at a state, as the server puts an episode at its initial state.

        The state is rounded to float32; an entry whose float32 is the model
        default's keeps the default's double, because UniSim's float32 view of
        a reset world takes only the entries that changed. Each world is reset
        (time, warm start, controls, applied forces, failure flag) and ``mj_forward``
        runs at the new state; the warm start stays zero, so the next step's
        solver starts cold, where a run that reached this state by stepping
        would start from the previous step's acceleration. The servos hold no
        state of their own: their targets come with every ``step``. A state
        MuJoCo finds invalid (a value beyond 1e10) leaves the world failed.

        Args:
            qpos: ``(nq,)`` for all selected worlds, or ``(K, nq)`` per world.
            qvel: ``(nv,)`` or ``(K, nv)``.
            worlds: World ids, unique; None selects all worlds in order.
        """
        if worlds is None:
            rows = self._all
        else:
            rows = torch.as_tensor(np.asarray(worlds, dtype=np.int64).reshape(-1))
        shape = (len(rows), self.model.nq), (len(rows), self.model.nv)
        position, velocity = (
            torch.from_numpy(
                np.broadcast_to(np.asarray(value, dtype=np.float32), size).copy()
            )
            for value, size in zip((qpos, qvel), shape, strict=True)
        )
        self.backend.set_state_tensor(rows, position, velocity)
        selected = rows.numpy()
        if (self._gain_scale[:, :4] != 1.0).any():
            self._write_servo_gains(selected)  # UniSim put its own gains back
        self._clock[selected] = 0.0
        self._loop_clock = 0
        # The reset zeroed the counters; MuJoCo rejects an invalid state at once.
        self._failed[selected] = self._invalid_counts()[selected].any(axis=1)

    def set_gain_scale(
        self, scale: np.ndarray | Mapping[str, float] | None = None
    ) -> None:
        """Multiply the servo gains of the worlds, for a search with stiffer servos.

        As ``spider.simulators.h2r.Worlds.set_gain_scale``: the gains of the
        wrist servos and of the finger actuators are the server's times these
        multipliers from the next step on, until another call; state, warm
        start and targets are left as they are. With every multiplier 1 the
        worlds are the server's again. Limits are not scaled: finger targets
        are clipped to the control range and finger torques to the joints'
        actuator force range.

        Args:
            scale: The multipliers in the order of ``GAIN_SCALES``, ``(6,)`` for
                every world or ``(N, 6)`` per world; or a mapping from some of
                those names to a multiplier (the others are 1); None for the
                server's gains.
        """
        count = len(GAIN_SCALES)
        if scale is None:
            scale = np.ones(count)
        elif isinstance(scale, Mapping):
            unknown = sorted(set(scale) - set(GAIN_SCALES))
            if unknown:
                raise ValueError(f"no gain {unknown}: a scale is of {GAIN_SCALES}")
            scale = [float(scale.get(name, 1.0)) for name in GAIN_SCALES]
        scale = np.asarray(scale, dtype=np.float64)
        if scale.ndim > 2 or scale.shape[-1:] != (count,):
            raise ValueError(
                f"a gain scale is ({count},) or (N, {count}), got {scale.shape}"
            )
        if not (np.isfinite(scale).all() and (scale >= 0.0).all()):
            raise ValueError("gain multipliers must be finite and not negative")
        self._gain_scale = np.broadcast_to(scale, (self.num_worlds, count)).copy()
        self._write_servo_gains(np.arange(self.num_worlds))
        if self._scaled is None:
            if (self._gain_scale[:, 4:] == 1.0).all():
                return  # never scaled: the executor's model is the server's
            executor = self.backend._pool
            self._scaled = (
                executor.expand("actuator_gainprm"),
                executor.expand("actuator_biasprm"),
            )
        # An actuator's force is gainprm[0] ctrl + biasprm[1] q + biasprm[2] v.
        gain, bias = self._actuator_gains
        self._scaled[0][:, :, 0] = gain[:, 0] * self._gain_scale[:, 4:5]
        self._scaled[1][:, :, 1] = bias[:, 1] * self._gain_scale[:, 4:5]
        self._scaled[1][:, :, 2] = bias[:, 2] * self._gain_scale[:, 5:6]

    def _write_servo_gains(self, rows: np.ndarray) -> None:
        """Put the scaled wrist gains of some worlds into the executor's servos.

        In double, where UniSim's own gain call would round the products to
        float32 and its state call copies its float32 gains back.
        """
        for body, _ in self._pose_servos:
            servo = self.backend._native_floating_root_servos[body]
            servo.gains[rows] = self._server_gains[body] * self._gain_scale[rows, :4]

    @property
    def gain_scale(self) -> np.ndarray:
        """The multipliers of the servo gains in force, ``(N, 6)``."""
        return self._gain_scale.copy()

    def servo_gains(self) -> tuple[np.ndarray, np.ndarray]:
        """The server's servo gains per column of a target row.

        Returns:
            Stiffness and damping, each ``(width,)``. Of a scalar joint, those
            of its position actuator [Nm/rad, Nms/rad]. Of a pose joint, those
            of the servo's translation [N/m, Ns/m] in its three position columns
            and of its rotation [Nm/rad, Nms/rad] in its four quaternion columns.
        """
        return self._row_gains[0].copy(), self._row_gains[1].copy()

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        """The current state, as the server reads it (UniSim's float32 view).

        Returns:
            ``qpos`` ``(N, nq)`` and ``qvel`` ``(N, nv)``.
        """
        state = self._state_layout.split_state(self.backend.get_physics_state())
        return state.qpos.astype(np.float64), state.qvel.astype(np.float64)

    def command(self, targets: np.ndarray) -> np.ndarray:
        """Targets as the server executes them.

        Rounded to float32 (``target_input``), pose quaternions normalised
        (``normalized_targets``), scalar targets clipped to a limited control
        range (``effective_targets``).

        Args:
            targets: ``(width,)`` or ``(N, width)`` in the benchmark's target
                layout.

        Returns:
            The executed targets, ``(N, width)``.
        """
        values = np.asarray(targets, dtype=np.float64)
        values = np.broadcast_to(values, (self.num_worlds, self.width))
        values = values.astype(np.float32).astype(np.float64)
        for _, columns in self._pose_servos:
            quaternion = values[:, columns.start + 3 : columns.stop]
            quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
        scalars = values[:, self._scalar_columns]
        values[:, self._scalar_columns] = np.where(
            self._ctrl_limited,
            np.clip(scalars, self._ctrl_low, self._ctrl_high),
            scalars,
        )
        return values

    def step(
        self,
        targets: np.ndarray,
        nstep: int = 1,
        xfrc_applied: np.ndarray | None = None,
    ) -> np.ndarray:
        """Hold targets for ``nstep`` physics steps.

        Args:
            targets: ``(width,)`` or ``(N, width)`` in the bench's target layout.
                With a ``loop``, the set-points the loop's targets are computed
                from, once per period of the loop.
            nstep: Number of physics steps.
            xfrc_applied: World-frame wrenches at body centres of mass held for
                these steps, ``(nbody, 6)`` or ``(N, nbody, 6)``, staged in
                float32 through UniSim's interval body force and torque, as the
                server applies its seed disturbance; None for none.

        Returns:
            The bool mask ``(N,)`` of failed worlds: MuJoCo found an invalid
            position, velocity or acceleration and reset the world, or raised
            an error and left it unstepped (its clock is then behind), or the
            state is not finite. A failed world is stepped on, from wherever
            MuJoCo put it, and stays failed until ``set_state``.
        """
        invalid = self._invalid_counts()
        if self._loop is None:
            self._hold(self.command(targets))
            if xfrc_applied is not None:
                self._stage_wrenches(xfrc_applied)
            # A world MuJoCo raised an error in was not stepped: its clock gives it away.
            with suppress(RuntimeError):
                self.backend.step_tensor(self._control, int(nstep))
        else:
            targets = np.asarray(targets, dtype=np.float64)
            if targets.shape[-1] != self.width or targets.ndim > 2:
                raise ValueError(
                    f"targets must be (N, {self.width}), got {targets.shape}"
                )
            left = int(nstep)
            while left > 0:
                phase = self._loop_clock % self._loop_steps
                if phase == 0:
                    state = self._state_layout.split_state(
                        self.backend.get_physics_state()
                    )
                    robot_q = state.qpos[:, self.q_indices].astype(np.float64)
                    robot_dq = state.qvel[:, self.dq_indices].astype(np.float64)
                    self._hold(
                        self.command(self._loop.targets(targets, robot_q, robot_dq))
                    )
                steps = min(left, self._loop_steps - phase)
                if xfrc_applied is not None:
                    self._stage_wrenches(xfrc_applied)  # UniSim drops them after a call
                with suppress(RuntimeError):
                    self.backend.step_tensor(self._control, steps)
                self._loop_clock += steps
                left -= steps
        self._clock += int(nstep) * self.dt
        state = self._state_layout.split_state(self.backend.get_physics_state())
        finite = np.isfinite(state.qpos).all(axis=1) & np.isfinite(state.qvel).all(
            axis=1
        )
        on_time = np.abs(state.time - self._clock) < 0.5 * self.dt
        reset = (self._invalid_counts() != invalid).any(axis=1)
        self._failed |= ~finite | ~on_time | reset
        return self._failed.copy()

    def _hold(self, values: np.ndarray) -> None:
        """Make a command (as ``command`` returns it) the held controls and servo targets."""
        self._control.numpy()[:, self._ctrl_indices] = values[:, self._scalar_columns]
        for body, columns in self._pose_servos:
            self.backend.set_floating_root_servo_target(body, values[:, columns])

    def _invalid_counts(self) -> np.ndarray:
        """How often MuJoCo found each world's state or acceleration invalid."""
        if self._warnings is None:
            return np.zeros((self.num_worlds, 3), dtype=np.int32)
        return self._warnings[:, _INVALID_STATE, 1].copy()  # (last info, number)

    def _stage_wrenches(self, xfrc_applied: np.ndarray) -> None:
        """Stage body wrenches for the next step call, as the server stages its own."""
        from unisim.dr.types import IntervalRandomizationPlan, IntervalTermOp

        shape = (self.num_worlds, self.model.nbody, 6)
        wrench = np.broadcast_to(np.asarray(xfrc_applied, dtype=np.float32), shape)
        bodies = np.flatnonzero((wrench != 0).any(axis=(0, 2)))
        if not len(bodies):
            return
        ids = torch.as_tensor(bodies, dtype=torch.int64)
        force = torch.from_numpy(np.ascontiguousarray(wrench[:, bodies, :3]))
        torque = torch.from_numpy(np.ascontiguousarray(wrench[:, bodies, 3:]))
        self.backend.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(
                    IntervalTermOp("body_force", force, ids),
                    IntervalTermOp("body_torque", torque, ids),
                )
            )
        )

    def body_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """World poses of every body at the current state.

        Returns:
            ``(N, nbody, 3)`` positions and ``(N, nbody, 4)`` wxyz quaternions
            (float32 precision: UniSim's sensor mirror).
        """
        position = np.zeros((self.num_worlds, self.model.nbody, 3))
        quaternion = np.zeros((self.num_worlds, self.model.nbody, 4))
        quaternion[:, 0, 0] = 1.0
        position[:, self._body_ids] = self._body_pos.read().reshape(
            self.num_worlds, -1, 3
        )
        quaternion[:, self._body_ids] = self._body_quat.read().reshape(
            self.num_worlds, -1, 4
        )
        return position, quaternion

    def close(self) -> None:
        """Release the worker pool and the runtime model files."""
        # UniSim's arrays are views into its executor, whose threads live as long
        # as any of them does: let go of these and of the backend.
        self._body_pos = self._body_quat = self._warnings = self._scaled = None
        backend, self.backend = getattr(self, "backend", None), None
        if backend is not None:
            backend.close()
        folder, self._runtime_folder = getattr(self, "_runtime_folder", None), None
        if folder is not None:
            folder.cleanup()
