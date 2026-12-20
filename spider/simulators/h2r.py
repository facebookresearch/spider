# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""DexRetargetBench's physics in ``mujoco.batch``: a twin of its server.

DexRetargetBench (``h2r-bench``) evaluates a controller against a physics
server: UniSim's MuJoCo backend stepping the task's scene, with a position
actuator per finger joint and a pose servo per free-floating wrist.
:class:`Worlds` runs the same physics in ``mujoco.batch`` (MuJoCo >= 4.0), so
that a sampling planner can roll out the server's dynamics from a state:

- the model is the one the server compiles: the task's ``scene.xml`` with the
  physics step, passed through MuJoCo's XML export as the server does
  (:func:`bench_model`), so every compiled constant is the server's;
- targets are treated as the server treats them: rounded to float32, wrist
  quaternions normalised, finger targets clipped to the actuator range;
- the wrist servo is UniSim's floating-root servo (``mjbatch_uni`` 0.3.4),
  evaluated before every physics step from the state at that moment, operation
  for operation, and applied through ``xfrc_applied`` as there. With ``p, q``
  the position and unit quaternion (wxyz) of the servo's body, ``v`` its linear
  velocity in the world frame and ``w`` its angular velocity in the body frame
  (MuJoCo's ``qpos`` and ``qvel`` of the free joint), and ``p*, q*`` the target::

      force  = kp_t (p* - p) - kd_t v               world frame, at the origin
      torque = kp_r rotvec(conj(q) q*) - kd_r w     body frame, short way round

  The gains are those of ``robot.semantics["pose_servos"]`` in float32; there is
  no force or torque limit;
- :meth:`Worlds.set_state` does what the server does when it initialises an
  episode: reset, write the state, ``mj_forward`` with zero controls and no
  servo wrench, which leaves that forward's acceleration as the warm start of
  the first step.

At the task's physics step, a replay of the server's commands from its initial
state gives the server's states bit for bit, through contact as well.

The interface, :class:`PlannerWorlds`, is shared with
:mod:`spider.simulators.h2r_unisim`, the same worlds on UniSim itself. Needs
``h2r_io``, the task loader that comes with the benchmark (``packages/h2r-io``
of its checkout), and a MuJoCo that has ``mujoco.batch``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Protocol

import mujoco
import numpy as np

POSE_UNIT = "pose_wxyz"  # h2r_io: a free joint commanded by its world pose
SERVO_GAINS = ("kp_translation", "kd_translation", "kp_rotation", "kd_rotation")
INITIAL_KEYFRAME = "reference_initial"
# Multipliers of the servo gains in a planner's worlds (Worlds.set_gain_scale):
# the wrist servos' four gains, then the finger actuators' stiffness and damping.
GAIN_SCALES = (*SERVO_GAINS, "kp_finger", "kd_finger")

# conj(q) * t for wxyz quaternions is w * A + x * B + y * C + z * D, where A-D
# are these signed permutations of t.
_PRODUCT_ORDER = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])
_PRODUCT_SIGN = np.array(
    [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0, -1.0],
    ]
)


def bench_model(scene_xml: str | Path, dt: float) -> mujoco.MjModel:
    """Compile a task's scene as the benchmark's server does (see :func:`bench_xml`)."""
    return mujoco.MjModel.from_xml_string(bench_xml(scene_xml, dt))


def _child(root: ET.Element, tag: str, first: bool = False) -> ET.Element:
    """A root's child element of a tag; a new one, first or last, if it has none."""
    child = root.find(tag)
    if child is None:
        child = ET.Element(tag)
        root.insert(0 if first else len(root), child)
    return child


def authored_scene(scene_xml: str | Path, dt: float) -> ET.Element:
    """A task's scene as it is authored, with absolute asset paths and the step used.

    What both simulator backends load: the ``mjbatch`` backend in
    :func:`bench_xml`, the ``unisim`` backend as the file it hands to UniSim.
    The benchmark's server makes the asset paths absolute and sets the step
    of the scene it loads in the same way (``PhysicsBatch`` of
    ``h2r_bench/evaluation/backends/unisim.py``, h2r-bench commit ``95f0c91``);
    this is SPIDER's own statement of it.

    Args:
        scene_xml: The task's ``scene.xml``; the file is not touched.
        dt: Physics step [s].

    Returns:
        The scene's root element.
    """
    source = Path(scene_xml).resolve()
    authored = ET.parse(source).getroot()
    # The scene names its asset files relative to itself.
    folder = source.parent
    for element in authored.iter():
        if "file" in element.attrib:
            element.attrib["file"] = str((folder / element.attrib["file"]).resolve())
    step = _child(authored, "option")
    step.set("timestep", repr(float(dt)))
    return authored


def bench_xml(scene_xml: str | Path, dt: float) -> str:
    """The MJCF the benchmark's server compiles for a task's scene.

    The server does not compile ``scene.xml`` directly: UniSim loads it with
    ``discardvisual`` (visual geometry is dropped), exports it with
    ``MjSpec.to_xml`` and compiles the export, and the benchmark restores what
    that export loses (convex hull limits, explicit inertials, the ``option``
    element). The export rounds mesh geom frames in the last digits, so this
    repeats those steps: the result has the server's constants exactly. The
    sensors the server adds are left out; they do not act on the physics.

    This reproduces the model loading of UniSim 2.9.2 (its MuJoCo backend) and
    of h2r-bench at commit ``95f0c91`` (``PhysicsBatch`` and
    ``preserve_xml_physics`` of ``h2r_bench/evaluation/backends/unisim.py``)
    in SPIDER's own statements; no code of either is carried.

    Args:
        scene_xml: The task's ``scene.xml``.
        dt: Physics step [s].

    Returns:
        The MJCF, with absolute asset paths.
    """
    authored = authored_scene(scene_xml, dt)

    # UniSim's load: without visual geometry, through MjSpec and its export.
    loaded = deepcopy(authored)
    _child(loaded, "compiler", first=True).set("discardvisual", "true")
    spec = mujoco.MjSpec.from_string(ET.tostring(loaded, encoding="unicode"))
    exported = ET.fromstring(spec.to_xml())

    restore_export(exported, authored, spec)
    return ET.tostring(exported, encoding="unicode")


def restore_export(
    exported: ET.Element, authored: ET.Element, spec: mujoco.MjSpec
) -> None:
    """Put back, in place, what ``MjSpec.to_xml`` loses of an authored scene.

    The export drops the convex hull limit of meshes, replaces explicit
    inertials by computed ones and prints the ``option`` element with fewer
    digits. The benchmark's server restores all three before it compiles
    (``preserve_xml_physics`` of ``h2r_bench/evaluation/backends/unisim.py``,
    h2r-bench commit ``95f0c91``); this does the same in SPIDER's own
    statements, for both simulator backends, so that they compile the
    server's model.

    Args:
        exported: Root of the exported MJCF; changed in place.
        authored: Root of the scene the export was made from.
        spec: The ``MjSpec`` the export was made from.
    """
    meshes = {mesh.get("name"): mesh for mesh in exported.findall("asset/mesh")}
    for mesh in spec.meshes:
        if mesh.maxhullvert >= 4 and mesh.name in meshes:
            meshes[mesh.name].set("maxhullvert", str(mesh.maxhullvert))
    by_name = {body.get("name"): body for body in exported.iter("body")}
    for body in authored.iter("body"):
        explicit = body.find("inertial")
        if explicit is not None:
            twin = by_name[body.get("name")]
            for stale in twin.findall("inertial"):
                twin.remove(stale)
            twin.insert(0, deepcopy(explicit))
    option = authored.find("option")
    if option is not None:
        for stale in exported.findall("option"):
            exported.remove(stale)
        exported.insert(1, deepcopy(option))


def drop_body_xml(xml: str, name: str) -> str:
    """The MJCF without the body ``name``, its subtree and what refers to them.

    For planning without a hand that takes no part in the task: its bodies,
    joints, geoms, actuators and collision exclusions go; the remaining
    bodies and joints keep their order. The keyframes go too (they are sized
    for the whole model).

    Args:
        xml: The server's MJCF (:func:`bench_xml`).
        name: The root body of the subtree to drop.

    Returns:
        The MJCF without that subtree.
    """
    root = ET.fromstring(xml)
    parents = {child: parent for parent in root.iter() for child in parent}
    body = next(node for node in root.iter("body") if node.get("name") == name)
    gone = {node.get("name") for node in body.iter() if node.get("name")}
    parents[body].remove(body)
    references = ("joint", "site", "refsite", "body", "body1", "body2", "geom")
    references += ("geom1", "geom2", "joint1", "joint2", "site1", "site2", "objname")
    for section in root:
        if section.tag in ("worldbody", "asset", "default", "option", "compiler"):
            continue
        if section.tag == "keyframe":
            root.remove(section)
            continue
        for node in list(section):
            if any(node.get(key) in gone for key in references):
                section.remove(node)
            elif any(child.get(key) in gone for child in node for key in references):
                raise ValueError(f"<{node.tag}> spans the dropped body {name}")
    return ET.tostring(root, encoding="unicode")


def _is_libm(function: np.ufunc, reference, *samples: np.ndarray) -> bool:
    """Whether a NumPy function gives the C library's results on these samples."""
    expected = np.fromiter(map(reference, *(s.tolist() for s in samples)), np.float64)
    return bool(np.array_equal(function(*samples), expected))


def _elementwise(function, *arrays: np.ndarray) -> np.ndarray:
    """A function of Python floats applied to arrays of one shape."""
    values = map(function, *(a.ravel().tolist() for a in arrays))
    return np.fromiter(values, np.float64, arrays[0].size).reshape(arrays[0].shape)


def _cyclic(vector: np.ndarray) -> np.ndarray:
    """Components ``(x, y, z, x, y)`` of vectors ``(x, y, z)`` of shape (..., 3, H, N).

    Slices 1:4 and 2:5 of the result are the components shifted by one and by
    two, the operands of a cross product, as views.
    """
    out = np.empty((*vector.shape[:-3], 5, *vector.shape[-2:]))
    out[..., :3, :, :] = vector
    out[..., 3:, :, :] = vector[..., :2, :, :]
    return out


class PlannerWorlds(Protocol):
    """The interface of a simulator backend of the DexRetargetBench workflow.

    A backend is a batch of ``num_worlds`` copies of one benchmark task that
    step as the benchmark's server steps its episode. To be usable for the
    benchmark a backend must reproduce four things: the model the server
    compiles; a command treated as the server treats it (rounded to float32,
    quaternions normalised, finger targets clipped to their range); the
    server's servos with its gains, unless ``set_gain_scale`` multiplies them;
    and ``set_state`` as the server's initialisation of an episode. The test
    of all four is a rollout the benchmark recorded with its seed disturbance
    off: replayed, its commands give its robot joints in float32. The controller
    (``examples/run_h2r.py``), the plan build and the rehearsals plan in such
    worlds and ask nothing else of a simulator. Two backends exist:
    :class:`Worlds` of this module (``simulator=mjbatch``, on ``mujoco.batch``)
    and ``spider.simulators.h2r_unisim.Worlds`` (``simulator=unisim``, on
    UniSim, the engine the server runs on). Another one provides these members
    with the same shapes, is made as ``Worlds(task_dir, num_worlds,
    num_threads=0, physics_dt=None, loop=None, gain_scale=None)``, and is
    named in ``SIMULATORS`` of ``examples/run_h2r.py``.
    Outside the interface: only the mjbatch worlds take ``idle_hand=False``
    and have ``rollout``; only the UniSim worlds have ``command`` (targets as
    executed) and the ``backend`` attribute, and their states go in and come
    out in float32, which is UniSim's interface.

    With N worlds, a state is ``qpos`` (N, nq) and ``qvel`` (N, nv) of the
    task's model, and a row of targets has ``width`` columns in the
    benchmark's layout: a position per scalar joint, a world pose
    ``[x, y, z, qw, qx, qy, qz]`` per pose joint. A backend also has the
    attributes ``model``, ``dt``, ``num_worlds``, ``joint_names``, ``width``,
    ``q_indices`` and ``dq_indices`` documented on :class:`Worlds`.
    """

    def initial_state(self, initial_robot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The state an episode starts from, ``qpos`` (nq,) and ``qvel`` (nv,).

        The robot at ``initial_robot``, a row of targets (width,); the objects
        at the first frame of the reference; everything at rest.
        """

    def set_state(
        self, qpos: np.ndarray, qvel: np.ndarray, worlds: np.ndarray | None = None
    ) -> None:
        """Put worlds on a state, as the server initialises an episode.

        ``qpos`` (nq,) and ``qvel`` (nv,) for every world, or (K, nq) and
        (K, nv) for the world ids ``worlds`` (K,).
        """

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Copies of ``qpos`` (N, nq) and ``qvel`` (N, nv)."""

    def step(
        self,
        targets: np.ndarray,
        nstep: int = 1,
        xfrc_applied: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance every world ``nstep`` physics steps with targets held.

        ``targets`` is (width,) or (N, width); ``xfrc_applied`` holds
        world-frame wrenches at body centres of mass for these steps,
        (nbody, 6) or (N, nbody, 6). Returns the worlds whose simulation has
        failed, (N,) bool.
        """

    def body_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """Body positions (N, nbody, 3) and quaternions wxyz (N, nbody, 4)."""

    def set_gain_scale(
        self, scale: np.ndarray | Mapping[str, float] | None = None
    ) -> None:
        """Multiply the servo gains of the worlds from the next step on.

        ``scale`` is (6,) or (N, 6) in the order of ``GAIN_SCALES``, a mapping
        from some of those names to a multiplier, or None for the server's.
        """

    @property
    def gain_scale(self) -> np.ndarray:
        """The gain multipliers in force, (N, 6) in ``GAIN_SCALES`` order."""

    def servo_gains(self) -> tuple[np.ndarray, np.ndarray]:
        """The server's stiffness and damping per target column, each (width,)."""

    def close(self) -> None:
        """Release the worlds and their threads."""


class Worlds:
    """Planner worlds with the benchmark server's physics, on ``mujoco.batch``.

    A rollout from a state, one 30 Hz control period per call::

        worlds = Worlds(task_dir, 512, num_threads=32)
        worlds.set_state(qpos, qvel)  # e.g. worlds.initial_state(initial_row)
        failed = worlds.step(targets, nstep=10)  # (N, width) targets, held
        qpos, qvel = worlds.get_state()

    Attributes:
        model: The task's scene compiled as the server compiles it, with the
            physics step used.
        dt: Physics step [s].
        num_worlds: Number of worlds.
        joint_names: Robot joints in the benchmark's order.
        width: Width of a target row: 1 per scalar joint, 7 per pose joint
            (``h2r_io.joint_layout``).
        q_indices: ``qpos`` addresses of the robot joints in that layout, so
            that ``robot_q = qpos[:, q_indices]``.
        dq_indices: ``qvel`` addresses of the robot joints in the velocity
            layout (6 per pose joint).

    A planner may search with stiffer servos than the server's and bring its
    plan back to the server's: :meth:`set_gain_scale` multiplies the gains of
    the worlds (all of them or each its own), :meth:`servo_gains` gives the
    server's. Without a scale the worlds are the server's, bit for bit.
    """

    def __init__(
        self,
        task_dir: str,
        num_worlds: int,
        num_threads: int = 0,
        physics_dt: float | None = None,
        idle_hand: bool = True,
        loop: dict | None = None,
        gain_scale: np.ndarray | Mapping[str, float] | None = None,
    ) -> None:
        """Build the worlds of a task, at the task's initial keyframe.

        Args:
            task_dir: The task package (``task.json``, ``scene.xml``, ...).
            num_worlds: Number of worlds.
            num_threads: Threads of the batch (0: one per CPU).
            physics_dt: Physics step [s]; None for the task's own (1/300 s).
                The worlds are the server's exactly at the step the server
                runs; a coarser one is a faster approximation for planning.
            idle_hand: Whether a hand that takes no part in the task is
                simulated, as on the server. Without, the planner's model
                leaves it out: its coordinates stay where :meth:`set_state`
                put them, and nothing else changes while it touches nothing.
            loop: A feedback loop on the targets that makes the servos act
                with scaled gains (the arguments of
                :class:`spider.simulators.h2r_loop.InnerLoop` after the hands:
                ``period_s`` and its scales). With one, the rows given to
                :meth:`step` are set-points: every ``period_s`` the worlds
                compute the targets from their own state, rounded to float32 as
                a frame of the server carries it, and treat them as the server
                treats a command.
            gain_scale: Multipliers of the servo gains, as
                :meth:`set_gain_scale` takes them; None for the server's gains.
        """
        try:
            import h2r_io
            from mujoco import batch
        except ImportError as error:
            raise ImportError(
                "spider.simulators.h2r needs h2r_io (h2r-bench's packages/h2r-io) "
                f"and mujoco.batch (MuJoCo >= 4.0; found {mujoco.__version__})"
            ) from error
        task = h2r_io.load_task(task_dir)
        semantics = task.robot.semantics
        self.dt = float(task.timestep_s if physics_dt is None else physics_dt)
        xml = bench_xml(task.scene_xml, self.dt)
        self.model = model = mujoco.MjModel.from_xml_string(xml)
        self.num_worlds = int(num_worlds)
        self.joint_names = list(semantics["joint_names"])

        layout = h2r_io.joint_layout(semantics)
        units = dict(zip(self.joint_names, semantics["joint_units"], strict=True))
        pose_joints = [name for name, unit in units.items() if unit == POSE_UNIT]
        scalar_joints = [name for name in self.joint_names if name not in pose_joints]
        # Where the model keeps the columns of a row of the robot's positions and
        # of its speeds: a joint's first address and as many as it has columns.
        q_indices = [
            int(model.joint(name).qposadr[0]) + np.arange(q.stop - q.start)
            for name, (q, _) in layout.items()
        ]
        dq_indices = [
            int(model.joint(name).dofadr[0]) + np.arange(v.stop - v.start)
            for name, (_, v) in layout.items()
        ]
        self.q_indices = np.concatenate(q_indices).astype(np.int64)
        self.dq_indices = np.concatenate(dq_indices).astype(np.int64)
        self.width = len(self.q_indices)

        # The model the batch steps: the server's, or one for planning with
        # a hand that takes no part left out.
        roles = h2r_io.joint_roles(semantics)
        sides = (None, *task.hand_sides)
        kept = [n for n in self.joint_names if idle_hand or roles[n]["side"] in sides]
        pose_joints = [name for name in pose_joints if name in kept]
        scalar_joints = [name for name in scalar_joints if name in kept]
        servos = [semantics["pose_servos"][name] for name in pose_joints]
        stepped = model
        if len(kept) < len(self.joint_names):
            for name in set(self.joint_names) - set(kept):
                if units[name] == POSE_UNIT:
                    xml = drop_body_xml(xml, semantics["pose_servos"][name]["body"])
            stepped = mujoco.MjModel.from_xml_string(xml)
        if (
            stepped.nv != model.nv
            and model.opt.jacobian == mujoco.mjtJacobian.mjJAC_AUTO
        ):
            # "auto" is sparse above 60 degrees of freedom and dense up to 60:
            # with a hand left out the model keeps the form the task's has.
            stepped = deepcopy(stepped)
            sparse = mujoco.mj_isSparse(model)
            jacobian = mujoco.mjtJacobian
            stepped.opt.jacobian = int(
                jacobian.mjJAC_SPARSE if sparse else jacobian.mjJAC_DENSE
            )
        # Where the stepped model's coordinates and bodies are in the task's.
        self._q_map = self._v_map = self._body_map = None
        if len(kept) < len(self.joint_names):
            q_map, v_map = [], []
            for j in range(stepped.njnt):
                joint = model.joint(stepped.joint(j).name)
                kind = stepped.jnt_type[j]
                q_map += range(
                    int(joint.qposadr[0]), int(joint.qposadr[0]) + (7, 4, 1, 1)[kind]
                )
                v_map += range(
                    int(joint.dofadr[0]), int(joint.dofadr[0]) + (6, 3, 1, 1)[kind]
                )
            self._q_map, self._v_map = np.array(q_map), np.array(v_map)
            names = {model.body(b).name: b for b in range(model.nbody)}
            shared = [b for b in range(stepped.nbody) if stepped.body(b).name in names]
            # (ids in the stepped model, ids of the same bodies in the task's)
            self._body_map = (
                np.array(shared),
                np.array([names[stepped.body(b).name] for b in shared]),
            )
            if len(q_map) != stepped.nq or len(v_map) != stepped.nv:
                raise ValueError("the planner's model lost joints it should keep")
        elif (stepped.nq, stepped.nv) != (model.nq, model.nv) or not np.array_equal(
            stepped.body_parentid[: model.nbody], model.body_parentid
        ):
            raise ValueError("the planner's model lost the layout of the task's")

        # Finger joints: one position actuator each. The server clips a target
        # to the control range it reads in float32, where the actuator is limited.
        driven = np.flatnonzero(stepped.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        actuator_joint = [
            stepped.joint(int(j)).name for j in stepped.actuator_trnid[driven, 0]
        ]
        if sorted(actuator_joint) != sorted(scalar_joints):
            raise ValueError(
                "the actuators must drive exactly the robot's scalar joints"
            )
        self._scalar_columns = np.array(
            [layout[name][0].start for name in scalar_joints]
        )
        self._ctrl_indices = driven[[actuator_joint.index(n) for n in scalar_joints]]
        ctrl_range = stepped.actuator_ctrlrange.astype(np.float32)[self._ctrl_indices]
        limited = stepped.actuator_ctrllimited[self._ctrl_indices].astype(bool)
        self._ctrl_low = np.where(limited, ctrl_range[:, 0], -np.inf).astype(np.float32)
        self._ctrl_high = np.where(limited, ctrl_range[:, 1], np.inf).astype(np.float32)
        # Which multiplier of a gain scale row (GAIN_SCALES) each actuator's
        # stiffness and damping take; the last column of a padded row is 1.
        self._scale_columns = np.full((2, stepped.nu), len(GAIN_SCALES))
        self._scale_columns[:, self._ctrl_indices] = [[4], [5]]

        # Wrists: UniSim's floating-root servo on the body of every pose joint.
        hands = len(servos)
        self._pose_columns = np.array(
            [
                range(layout[name][0].start, layout[name][0].stop)
                for name in pose_joints
            ],
            dtype=np.int64,
        ).reshape(hands, 7)
        servo_body = np.array(
            [stepped.body(s["body"]).id for s in servos], dtype=np.int64
        )
        root_joint = stepped.body_jntadr[servo_body]
        if not all(stepped.jnt_type[root_joint] == mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError("a pose servo needs a body with a free joint")
        self._pose_q = stepped.jnt_qposadr[root_joint][:, None] + np.arange(7)  # (H, 7)
        pose_v = stepped.jnt_dofadr[root_joint][:, None] + np.arange(6)
        gains = np.array([[s[key] for key in SERVO_GAINS] for s in servos])
        gains = gains.reshape(hands, 4).astype(np.float32).astype(np.float64)
        self._kp_t, self._kd_t = gains[:, 0:1], gains[:, 1:2]  # (H, 1)
        self._kp_r, self._kd_r = gains[:, 2:3], gains[:, 3:4]
        self._server_gains = (self._kp_t, self._kd_t, self._kp_r, self._kd_r)
        # The server's gains per column of a target row, of every robot joint.
        self._row_gains = np.zeros((2, self.width))
        for name in self.joint_names:
            columns = layout[name][0]
            if units[name] == POSE_UNIT:
                values = [semantics["pose_servos"][name][key] for key in SERVO_GAINS]
                values = np.array(values, dtype=np.float32).astype(np.float64)
                self._row_gains[:, columns.start : columns.start + 3] = values[:2, None]
                self._row_gains[:, columns.start + 3 : columns.stop] = values[2:, None]
            else:
                drives = (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (
                    model.actuator_trnid[:, 0] == model.joint(name).id
                )
                bias = model.actuator_biasprm[np.flatnonzero(drives)[0]]
                self._row_gains[:, columns.start] = -bias[1], -bias[2]
        # Arrays of the servo are (components, H, N): contiguous per component.
        self._com = np.ascontiguousarray(stepped.body_ipos[servo_body].T)[:, :, None]
        self._target_pos = np.zeros((3, hands, self.num_worlds))
        self._target_quat = np.zeros((4, 4, hands, self.num_worlds))

        # The state the server starts an episode from, but for the robot.
        self._initial_qpos = model.key(INITIAL_KEYFRAME).qpos.astype(np.float32)
        initial, binding = task.initial_object_state, task.object_binding
        # Each object joint of the task with its first value: a root's pose
        # (seven numbers), an articulation's angle.
        starts = [
            (root["joint"], np.asarray(initial["object_roots"][name]).reshape(7))
            for name, root in binding["roots"].items()
        ]
        starts += [
            (joint, np.asarray(initial["object_joints"][name]).reshape(1))
            for name, joint in binding["joints"].items()
        ]
        for joint, value in starts:
            address = int(model.joint(joint).qposadr[0])
            self._initial_qpos[address : address + value.size] = value
        # Every pose joint's columns of a target row and of the task's qpos.
        self._all_poses = [
            (
                np.arange(layout[name][0].start, layout[name][0].stop),
                int(model.joint(name).qposadr[0]) + np.arange(7),
            )
            for name in self.joint_names
            if units[name] == POSE_UNIT
        ]

        # The server's servo calls the C library's atan2 and sin. NumPy's
        # vectorised versions differ from those in the last bit on some CPUs.
        samples = np.linspace(1e-3, 1.5, 2048)
        self._numpy_atan2 = _is_libm(
            np.arctan2, math.atan2, samples, samples[::-1].copy()
        )
        self._numpy_sin = _is_libm(np.sin, math.sin, samples)

        self._actuator_gains = (
            stepped.actuator_gainprm.copy(),
            stepped.actuator_biasprm.copy(),
        )
        self._scaled = None  # the worlds' own actuator parameters, once scaled
        self._gain_scale = np.ones((self.num_worlds, len(GAIN_SCALES)))
        self._simulation_error = batch.SimulationError
        self._batch = batch.Batch(stepped, self.num_worlds, nthread=int(num_threads))
        self._state = self._batch.state  # (N, nstate), live
        self._qpos = self._batch.bind("qpos")
        self._qvel = self._batch.bind("qvel")
        self._ctrl = self._batch.bind("ctrl")
        self._xfrc = self._batch.bind("xfrc_applied")
        self._xpos = self._batch.bind("xpos")
        self._xquat = self._batch.bind("xquat")
        # Body poses need the kinematics only: for that call the worlds skip
        # collision detection and the constraints (half of a physics step).
        disable = mujoco.mjtDisableBit
        self._flags = self._batch.expand("opt.disableflags")
        self._step_flags = int(stepped.opt.disableflags)
        self._pose_flags = self._step_flags | int(
            disable.mjDSBL_CONTACT | disable.mjDSBL_CONSTRAINT
        )
        self._warning = self._batch.warning
        # Columns of the state rows the servo reads (pose, then velocity) and
        # writes (wrench), component by component for all hands.
        qpos_column, qvel_column, xfrc_column = (
            (
                view.__array_interface__["data"][0]
                - self._state.__array_interface__["data"][0]
            )
            // self._state.itemsize
            for view in (self._qpos, self._qvel, self._xfrc)
        )
        self._servo_columns = np.concatenate(
            [(qpos_column + self._pose_q).T.ravel(), (qvel_column + pose_v).T.ravel()]
        )
        wrench = xfrc_column + 6 * servo_body[:, None] + np.arange(6)  # (H, 6)
        self._wrench_columns = wrench.T.ravel()
        # Without a hand, its coordinates are held where set_state put them.
        self._held = self._held_poses = None
        if self._q_map is not None:
            self._held = (
                np.zeros((self.num_worlds, model.nq)),
                np.zeros((self.num_worlds, model.nv)),
            )
        self._failed = np.zeros(self.num_worlds, dtype=bool)
        # The loop on the targets: its law, its period in physics steps, and
        # the steps made since the last set_state (the loop's clock).
        self._loop, self._loop_steps, self._loop_clock = None, 1, 0
        if loop is not None:
            from spider.simulators.h2r_loop import InnerLoop

            self._loop = InnerLoop(model, semantics, task.hand_sides, **loop)
            self._loop_steps = max(int(round(self._loop.period_s / self.dt)), 1)
        self._bad = self._bad_counts()  # as of each world's last set_state
        self._external = False  # whether xfrc_applied holds a caller's wrenches
        self._poses_current = False
        if gain_scale is not None:
            self.set_gain_scale(gain_scale)
        qpos, qvel = self.initial_state(self._initial_qpos[self.q_indices])
        self.set_state(qpos, qvel)

    def initial_state(self, initial_robot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The state the server starts an episode from.

        The robot is at ``initial_robot`` (a row of the target layout, treated
        as a target is), the objects at the first frame of the reference,
        everything at rest. Pass it to :meth:`set_state`.

        Args:
            initial_robot: The initial robot pose, (width,).

        Returns:
            ``qpos`` (nq,) and ``qvel`` (nv,).
        """
        row = np.asarray(initial_robot, dtype=np.float64).astype(np.float32)
        qpos = self._initial_qpos.copy()
        qpos[self.q_indices] = row
        for columns, address in self._all_poses:
            quat = row[columns[3:]].astype(np.float64)
            qpos[address[3:]] = quat / np.linalg.norm(quat)
        # The server writes the state through a float32 view of a freshly reset
        # world, which takes only the entries that differ from the view: where
        # the float32 value is the model default's, the default stays, in double.
        default = self.model.qpos0
        qpos = np.where(qpos == default.astype(np.float32), default, qpos)
        return qpos, np.zeros(self.model.nv)

    def set_state(
        self, qpos: np.ndarray, qvel: np.ndarray, worlds: np.ndarray | None = None
    ) -> None:
        """Put worlds on a state, as the server initialises an episode.

        The worlds are reset (warm start, controls, applied forces, time and
        failure flags are cleared), the state is written as given (in double)
        and ``mj_forward`` runs with zero controls, as on the server, which
        makes that forward's acceleration the warm start of the next step.
        (The initialisation of an episode by h2r-bench ``95f0c91`` on UniSim
        2.9.2, reproduced in SPIDER's own statements.)

        Nothing is rounded here. The server's own initial state is in float32
        but for entries at the model default: take it from :meth:`initial_state`.

        Args:
            qpos: (nq,) for every world, or (K, nq) for the worlds ``worlds``.
            qvel: (nv,) or (K, nv).
            worlds: World ids, (K,); None for all worlds.
        """
        ids = None
        if worlds is not None:
            ids = np.asarray(worlds, dtype=np.int64).reshape(-1)
            order = np.argsort(ids, kind="stable")  # the batch wants sorted ids
            ids = ids[order]
            qpos, qvel = np.asarray(qpos), np.asarray(qvel)
            qpos = qpos[order] if qpos.ndim == 2 else qpos
            qvel = qvel[order] if qvel.ndim == 2 else qvel
        rows = slice(None) if ids is None else ids
        self._batch.reset(ids, stage=int(mujoco.mjtStage.mjSTAGE_NONE))
        if self._q_map is None:
            self._qpos[rows] = qpos
            self._qvel[rows] = qvel
        else:
            qpos, qvel = np.asarray(qpos), np.asarray(qvel)
            self._held[0][rows], self._held[1][rows] = qpos, qvel
            self._held_poses = None
            self._qpos[rows] = qpos[..., self._q_map]
            self._qvel[rows] = qvel[..., self._v_map]
        self._failed[rows] = False
        self._bad[rows] = self._bad_counts()[rows]
        try:
            self._batch.forward(ids)
        except self._simulation_error as error:
            self._failed[np.asarray(error.ids, dtype=np.int64)] = True
        self._flag_invalid()
        self._poses_current = False
        self._loop_clock = 0

    def set_gain_scale(
        self, scale: np.ndarray | Mapping[str, float] | None = None
    ) -> None:
        """Multiply the servo gains of the worlds, for a search with stiffer servos.

        The server's gains are fixed. A planner's worlds may take others: the
        gains of the wrist servos and of the finger actuators (stiffness
        ``kp``, damping ``kd``) are the server's times these multipliers from
        the next step on, until another call. The state, the warm start and the
        targets are left as they are, so the scale may change between the steps
        of a rollout. With every multiplier 1 the worlds are the server's again,
        bit for bit. Limits are not scaled: finger targets are clipped to the
        control range and finger torques to the joints' actuator force range.

        Args:
            scale: The multipliers in the order of ``GAIN_SCALES``
                (``kp_translation``, ``kd_translation``, ``kp_rotation``,
                ``kd_rotation`` of the wrists, ``kp_finger``, ``kd_finger``),
                (6,) for every world or (N, 6) per world; or a mapping from
                some of those names to a multiplier (the others are 1); None
                for the server's gains.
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
        scale = np.broadcast_to(scale, (self.num_worlds, count)).copy()
        self._gain_scale = scale
        if (scale == 1.0).all():
            self._kp_t, self._kd_t, self._kp_r, self._kd_r = self._server_gains
            if self._scaled is None:  # never scaled: the batch's model is the server's
                return
        else:
            # (H, 1) gains times (N,) multipliers: (H, N), as the servo's arrays.
            self._kp_t, self._kd_t, self._kp_r, self._kd_r = (
                gain * scale[:, k] for k, gain in enumerate(self._server_gains)
            )
        if self._scaled is None:
            self._scaled = (
                self._batch.expand("actuator_gainprm"),
                self._batch.expand("actuator_biasprm"),
            )
        # An actuator's force is gainprm[0] ctrl + biasprm[1] q + biasprm[2] v.
        padded = np.concatenate([scale, np.ones((self.num_worlds, 1))], axis=1)
        stiffness = padded[:, self._scale_columns[0]]  # (N, nu)
        damping = padded[:, self._scale_columns[1]]
        gain, bias = self._actuator_gains
        self._scaled[0][:, :, 0] = gain[:, 0] * stiffness
        self._scaled[1][:, :, 1] = bias[:, 1] * stiffness
        self._scaled[1][:, :, 2] = bias[:, 2] * damping

    @property
    def gain_scale(self) -> np.ndarray:
        """The gain multipliers in force, (N, 6) in ``GAIN_SCALES`` order."""
        return self._gain_scale.copy()

    def servo_gains(self) -> tuple[np.ndarray, np.ndarray]:
        """The server's servo gains per column of a target row.

        Returns:
            Stiffness and damping, each (width,). Of a scalar joint, those of
            its position actuator [Nm/rad, Nms/rad]. Of a pose joint, those of
            the servo's translation [N/m, Ns/m] in its three position columns
            and of its rotation [Nm/rad, Nms/rad] in its four quaternion columns.
        """
        return self._row_gains[0].copy(), self._row_gains[1].copy()

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Copies of ``qpos`` (N, nq) and ``qvel`` (N, nv)."""
        return self._task_state(self._qpos, self._qvel)

    def _task_state(
        self, qpos: np.ndarray, qvel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stepped states (N, ..., nq'), (N, ..., nv') copied into the task's layout."""
        if self._q_map is None:
            return qpos.copy(), qvel.copy()
        shape = (self.num_worlds, *(1,) * (qpos.ndim - 2), -1)
        full_qpos = np.broadcast_to(
            self._held[0].reshape(shape), (*qpos.shape[:-1], self.model.nq)
        ).copy()
        full_qvel = np.broadcast_to(
            self._held[1].reshape(shape), (*qvel.shape[:-1], self.model.nv)
        ).copy()
        full_qpos[..., self._q_map] = qpos
        full_qvel[..., self._v_map] = qvel
        return full_qpos, full_qvel

    def step(
        self,
        targets: np.ndarray,
        nstep: int = 1,
        xfrc_applied: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance every world ``nstep`` physics steps with targets held.

        Args:
            targets: Rows of the benchmark's target layout, (width,) or
                (N, width): a position per scalar joint, a world pose
                ``[x, y, z, qw, qx, qy, qz]`` per pose joint. They are treated as
                the server treats a command: rounded to float32, quaternions
                normalised, scalar targets clipped to a limited control range.
                With a ``loop``, they are the set-points the loop's targets
                are computed from, once per period of the loop.
            nstep: Number of physics steps.
            xfrc_applied: World-frame wrenches at body centres of mass held for
                these steps, (nbody, 6) or (N, nbody, 6), in float32 as the
                server applies its seed disturbance to the objects; None for none.

        Returns:
            The worlds whose simulation has failed, (N,) bool. A failed world
            is not stepped again until :meth:`set_state` resets it.
        """
        targets = np.asarray(targets, dtype=np.float64)
        if self._loop is None:
            self._command(targets)
        elif targets.shape[-1] != self.width or targets.ndim > 2:
            raise ValueError(f"targets must be (N, {self.width}), got {targets.shape}")
        external = None
        if xfrc_applied is not None:
            self._xfrc[:] = np.asarray(xfrc_applied, dtype=np.float32)
            external = np.ascontiguousarray(self._state[:, self._wrench_columns].T)
        elif self._external:
            self._xfrc[:] = 0.0
        self._external = xfrc_applied is not None
        # The wrist servos are evaluated before every physics step, from the
        # state at that moment.
        for _ in range(int(nstep)):
            if self._loop is not None:
                if self._loop_clock % self._loop_steps == 0:
                    self._command(self._loop.targets(targets, *self._frame()))
                self._loop_clock += 1
            self._servo(external)
            ids = ~self._failed if self._failed.any() else None
            try:
                self._batch.step(ids, nstep=1)
            except self._simulation_error as error:
                self._failed[np.asarray(error.ids, dtype=np.int64)] = True
        self._flag_invalid()
        self._poses_current = False
        return self._failed.copy()

    def rollout(
        self, targets: np.ndarray, nstep: int = 1, poses: bool = False
    ) -> tuple[np.ndarray, ...]:
        """Advance every world through a sequence of targets, each held ``nstep`` steps.

        The same states as one :meth:`step` and :meth:`get_state` (and
        :meth:`body_poses`) per target.

        Args:
            targets: Rows of the benchmark's target layout, (K, width) or
                (N, K, width), treated as :meth:`step` treats them.
            nstep: Number of physics steps per target.
            poses: Whether to return the body poses as well.

        Returns:
            ``qpos`` (N, K, nq) and ``qvel`` (N, K, nv) after each target's
            steps, and the worlds whose simulation has failed, (N,) bool; what
            is returned for a failed world after its failure has no meaning.
            With ``poses``, also the body positions (N, K, nbody, 3) and
            quaternions (N, K, nbody, 4) at those states.
        """
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape[-1] != self.width or targets.ndim not in (2, 3):
            raise ValueError(
                f"targets must be (N, K, {self.width}), got {targets.shape}"
            )
        count, periods = self.num_worlds, targets.shape[-2]
        qpos = np.empty((count, periods, self._qpos.shape[1]))
        qvel = np.empty((count, periods, self._qvel.shape[1]))
        if poses:
            xpos = np.empty((count, periods, self.model.nbody, 3))
            xquat = np.empty((count, periods, self.model.nbody, 4))
        for k in range(periods):
            self.step(targets[..., k, :], nstep)
            qpos[:, k], qvel[:, k] = self._qpos, self._qvel
            if poses:
                xpos[:, k], xquat[:, k] = self.body_poses()
        if self._q_map is not None:
            qpos, qvel = self._task_state(qpos, qvel)
        out = (qpos, qvel, self._failed.copy())
        return (*out, xpos, xquat) if poses else out

    def body_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """Body positions (N, nbody, 3) and quaternions wxyz (N, nbody, 4), world frame.

        At the current state, computed on demand (the position stage of
        ``mj_forward`` without collisions and constraints, which the poses do
        not depend on); the state and the warm start are left as they are.
        """
        if not self._poses_current:
            self._flags[:] = self._pose_flags
            try:
                self._batch.forward(stage=int(mujoco.mjtStage.mjSTAGE_POS))
            except self._simulation_error as error:
                self._failed[np.asarray(error.ids, dtype=np.int64)] = True
            finally:
                self._flags[:] = self._step_flags
            self._poses_current = True
        if self._body_map is None:
            return self._xpos.copy(), self._xquat.copy()
        # A hand that is left out stands where its held coordinates put it.
        stepped, task = self._body_map
        if self._held_poses is None:
            xpos = np.empty((self.num_worlds, self.model.nbody, 3))
            xquat = np.empty((self.num_worlds, self.model.nbody, 4))
            data = mujoco.MjData(self.model)
            held = self._held[0]
            same = bool((held == held[0]).all())
            for world in range(1 if same else self.num_worlds):
                data.qpos[:] = held[world]
                mujoco.mj_kinematics(self.model, data)
                rows = slice(None) if same else world
                xpos[rows], xquat[rows] = data.xpos, data.xquat
            self._held_poses = (xpos, xquat)
        xpos, xquat = self._held_poses[0].copy(), self._held_poses[1].copy()
        xpos[:, task], xquat[:, task] = self._xpos[:, stepped], self._xquat[:, stepped]
        return xpos, xquat

    def close(self) -> None:
        """Release the batch, its arrays and its threads."""
        for name in (
            "_batch",
            "_state",
            "_qpos",
            "_qvel",
            "_ctrl",
            "_xfrc",
            "_xpos",
            "_xquat",
            "_flags",
            "_warning",
            "_scaled",
        ):
            setattr(self, name, None)

    def _flag_invalid(self) -> None:
        """Fail the worlds MuJoCo has reset since their last ``set_state``.

        MuJoCo resets a world whose position, velocity or acceleration is not
        finite or is huge, and counts it; such a world is no longer the rollout.
        """
        self._failed |= (self._bad_counts() != self._bad).any(axis=1)

    def _bad_counts(self) -> np.ndarray:
        """How often each world's position, velocity or acceleration was invalid."""
        warning = mujoco.mjtWarning
        kinds = [warning.mjWARN_BADQPOS, warning.mjWARN_BADQVEL, warning.mjWARN_BADQACC]
        # Rows of mjWarningStat: (lastinfo, number).
        return self._warning[:, [int(kind) for kind in kinds], 1].copy()

    def _frame(self) -> tuple[np.ndarray, np.ndarray]:
        """The robot's state as a frame of the server carries it.

        Returns:
            ``robot_q`` (N, width) and ``robot_dq`` (N, speeds): the state's
            columns of the robot joints, rounded to float32.
        """
        qpos, qvel = self._task_state(self._qpos, self._qvel)
        with np.errstate(over="ignore", invalid="ignore"):
            robot_q = qpos[:, self.q_indices].astype(np.float32)
            robot_dq = qvel[:, self.dq_indices].astype(np.float32)
        return robot_q.astype(np.float64), robot_dq.astype(np.float64)

    def _treat(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Targets (..., width) as the server executes them.

        The treatment of a command by the benchmark's server (``PhysicsBatch``
        of h2r-bench ``95f0c91`` on UniSim 2.9.2), reproduced in SPIDER's own
        statements: rounded to float32, wrist quaternions normalised, finger
        targets clipped to the actuators' control range.

        Returns:
            The controls of the scalar joints (..., S) in float32, and the
            servo target positions (..., H, 3) and quaternions (..., H, 4).
        """
        with np.errstate(over="ignore"):
            rows = targets.astype(np.float32)
        scalar = np.clip(
            rows[..., self._scalar_columns], self._ctrl_low, self._ctrl_high
        )
        pose = rows[..., self._pose_columns].astype(np.float64)  # (..., H, 7)
        quat = pose[..., 3:]
        # Normalised twice in double, by the benchmark and then by UniSim.
        quat = quat / np.sqrt((quat * quat).sum(axis=-1, keepdims=True))
        quat = quat / np.sqrt((quat * quat).sum(axis=-1, keepdims=True))
        quat = quat.astype(np.float32).astype(np.float64)
        return scalar, pose[..., :3], quat

    def _command(self, targets: np.ndarray) -> None:
        """Targets -> actuator controls and servo targets, as the server does it."""
        if targets.shape[-1] != self.width or targets.ndim > 2:
            raise ValueError(f"targets must be (N, {self.width}), got {targets.shape}")
        scalar, position, quat = self._treat(np.atleast_2d(targets))
        self._ctrl[:, self._ctrl_indices] = scalar
        self._target_pos[:] = position.transpose(2, 1, 0)
        products = quat[..., _PRODUCT_ORDER] * _PRODUCT_SIGN  # (N or 1, H, 4, 4)
        self._target_quat[:] = products.transpose(2, 3, 1, 0)

    def _servo(self, external: np.ndarray | None) -> None:
        """Write the wrist servos' wrenches for the next physics step.

        UniSim's floating-root servo (``FloatingRootServo`` of ``mjbatch-uni``
        0.3.4, which the MuJoCo backend of UniSim 2.9.2 runs in its workers; the
        law is ``FloatingRootServo.evaluate`` of ``unisim/floating_root_servo.py``)
        with its operations in its order, so that the wrench it adds to
        ``xfrc_applied`` is reproduced to the last bit. The law is written again
        here in NumPy; no code of UniSim is carried.

        Args:
            external: The caller's wrenches on the servos' bodies, (6 H, N), or None.
        """
        hands = len(self._kp_t)
        state = np.ascontiguousarray(self._state[:, self._servo_columns].T)
        state = state.reshape(13, hands, self.num_worlds)
        position, quat, linear, angular = state[:3], state[3:7], state[7:10], state[10:]
        square = quat * quat
        quat = quat / np.sqrt(square[0] + square[1] + square[2] + square[3])
        force = _cyclic(
            self._kp_t * (self._target_pos - position) - self._kd_t * linear
        )

        # The target in the wrist frame, conj(q) * target, the short way round.
        a, b, c, d = self._target_quat
        relative = quat[0] * a + quat[1] * b + quat[2] * c + quat[3] * d
        flip = relative[0] < 0.0
        zero = relative[0] == 0.0
        if zero.any():  # half a turn exactly: by the first component that is not zero
            for component in relative[1:]:
                nonzero = component != 0.0
                flip |= zero & nonzero & (component < 0.0)
                zero &= ~nonzero
        np.negative(relative, out=relative, where=flip)
        vector = relative[1:]
        square = vector * vector
        sine = np.sqrt(square[0] + square[1] + square[2])
        if self._numpy_atan2:
            half = np.arctan2(sine, relative[0])
        else:
            half = _elementwise(math.atan2, sine, relative[0])
        angle = 2.0 * half
        small = angle < 1e-6
        ratio = np.sin(half) if self._numpy_sin else _elementwise(math.sin, half)
        ratio /= np.where(small, 1.0, angle)
        if small.any():
            ratio[small] = 0.5 - angle[small] * angle[small] / 48.0
        torque = self._kp_r * (vector / ratio) - self._kd_r * angular

        # xfrc_applied acts at the centre of mass, in the world frame: rotate
        # the torque, and the centre's offset for the force's moment about it.
        axis = _cyclic(quat[1:])
        after, before = axis[1:4], axis[2:5]
        vectors = np.empty((2, 5, hands, self.num_worlds))
        vectors[0, :3], vectors[1, :3] = torque, self._com
        vectors[:, 3:] = vectors[:, :2]
        twice = _cyclic(2.0 * (after * vectors[:, 2:5] - before * vectors[:, 1:4]))
        turned = (
            vectors[:, :3]
            + quat[0] * twice[:, :3]
            + after * twice[:, 2:5]
            - before * twice[:, 1:4]
        )
        offset = _cyclic(turned[1])
        torque = turned[0] + (offset[2:5] * force[1:4] - offset[1:4] * force[2:5])
        wrench = np.concatenate([force[:3], torque]).reshape(6 * hands, self.num_worlds)
        if external is not None:
            wrench = external + wrench
        self._state[:, self._wrench_columns] = wrench.T
