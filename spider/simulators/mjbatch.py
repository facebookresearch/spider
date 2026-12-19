# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SPIDER's simulator interface for the MJWP workflow's scenes on CPU worlds.

The functions here are the set a runner hands to
``spider.optimizers.sampling`` (``setup_env``, ``step_env``, ``save_state``,
``load_state``, ``get_reward``, ...), with the names and call shapes of
``spider.simulators.mjwp``, on the scenes SPIDER's preprocess steps generate.
They are written once and talk to a small set of worlds, of which there are
two kinds, chosen by ``config.simulator``:

- ``mjbatch``: MuJoCo's own batch API (``mujoco.batch``), in this module. One
  batch holds the stepped world and the rollout worlds. A rollout starts from
  a copy of the stepped world's whole state (double precision, the solver's
  warm start) and gets its pair margins written per world. Needs MuJoCo only.
- ``unisim``: UniSim's batched MuJoCo worlds, in ``spider.simulators.unisim``.

A set of worlds has one world that is only ever stepped, the trajectory a run
saves, and ``num_samples`` rollout worlds that restart from it.

Each compiles the trial's ``scene.xml`` as a runtime scene: the asset folders
made absolute and the solver settings that ``mjwp`` writes on its compiled
model put into ``<option>``.

Contact is made as the MJWP workflow makes it, which SPIDER's settings were
found with. MuJoCo Warp 3.7, like MuJoCo 3.7, makes one contact point per pair
of convex geoms unless a model asks for more, and lets a sphere or capsule
sink into a mesh by half of a negative pair margin; MuJoCo 4.0 makes several
points unless told otherwise, and lets them sink by all of the margin. So
every world's scene turns the several points off, and a rollout group's
negative margin is halved on those pairs (``_CONTACT_FLAGS``,
``_ROUND_ON_MESH_MARGIN``). Positive margins are written as they are. Both
kinds of worlds therefore need MuJoCo 4.0 or later.

Not here: contact guidance (per-iteration gains on object actuators) and the
equality-constraint scenes of ``mjwp_eq``.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from spider.config import Config
from spider.math import quat_sub

_HANDS = ("bimanual", "right", "left")
_HUMANOIDS = ("humanoid", "humanoid_object")
# Solver settings per kind of embodiment: the values the mjwp backend sets.
_SOLVER = {
    _HANDS: {
        "iterations": "20",
        "ls_iterations": "50",
        "o_solref": "0.02 1",
        "o_solimp": "0 0.95 0.03 0.5 2",
        "integrator": "implicitfast",
    },
    _HUMANOIDS: {
        "iterations": "5",
        "ls_iterations": "10",
        "o_solref": "0.02 1",
        "o_solimp": "0.9 0.95 0.001 0.5 2",
        "integrator": "implicitfast",
    },
}
# Contact as the MJWP workflow makes it (see the module docstring): one contact
# point per pair of convex geoms, in every world, and the share of a rollout
# group's negative margin that acts where a sphere or capsule meets a mesh.
_CONTACT_FLAGS = {"multiccd": "disable"}
_ROUND_ON_MESH_MARGIN = 0.5
_ROUND = (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE))
_MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
_OBJECT_BODIES = ("right_object", "left_object")


@dataclass
class WorldsEnv:
    """The worlds of one run and what the rewards need to know of the model.

    Attributes:
        model: The model the worlds compiled.
        worlds: The stepped world and the rollout worlds (``BatchWorlds`` or
            ``spider.simulators.unisim.UniSimWorlds``).
        rollout: Whether ``step_env`` and the rewards act on the rollout
            worlds (otherwise on the stepped world).
        linear_q: qpos addresses whose error is a plain difference.
        linear_v: Their places in an ``nv`` wide error.
        quaternions: ``(qpos address, error place)`` of every quaternion.
        roots: ``(qpos address, error place)`` of every free joint.
        weight: Weight of every error coordinate, ``(nv,)``.
        object_bodies: Body ids the perturbation pushes.
        kept: The last tracking error with the positions and the reference
            row it belongs to (see ``_kept_tracking_error``).
    """

    model: mujoco.MjModel
    worlds: Any
    rollout: bool
    linear_q: torch.Tensor
    linear_v: torch.Tensor
    quaternions: list[tuple[int, int]]
    roots: list[tuple[int, int]]
    weight: torch.Tensor
    object_bodies: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    kept: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def _element(parent: ET.Element, tag: str) -> ET.Element:
    """A child element of a tag; a new last one if the parent has none."""
    found = parent.find(tag)
    return ET.SubElement(parent, tag) if found is None else found


def runtime_scene(config: Config) -> ET.Element:
    """The scene of a trial as the worlds compile it.

    A copy of ``config.model_path`` that compiles from any folder (absolute
    asset folders), steps at ``config.sim_dt`` with the solver settings of the
    embodiment, and makes one contact point per pair of convex geoms.

    Args:
        config: The run's configuration.

    Returns:
        The root element; the scene's file is not touched.
    """
    scene = Path(config.model_path).resolve()
    root = ET.parse(scene).getroot()
    compiler = _element(root, "compiler")
    shared = compiler.attrib.pop("assetdir", "")
    for key in ("meshdir", "texturedir"):
        folder = scene.parent / compiler.get(key, shared)
        compiler.set(key, str(folder.resolve()))

    option = _element(root, "option")
    option.set("timestep", repr(float(config.sim_dt)))
    for kinds, settings in _SOLVER.items():
        if config.embodiment_type in kinds:
            option.attrib.update(settings)
    _element(option, "flag").attrib.update(_CONTACT_FLAGS)
    return root


def rollout_pair_margins(model: mujoco.MjModel, margin: float) -> np.ndarray:
    """A rollout group's margin for every contact pair of a model.

    A negative margin is to act as in the MJWP workflow: there a sphere or
    capsule sinks into a mesh by half of it, in MuJoCo 4.0 by all of it, so
    those pairs get ``_ROUND_ON_MESH_MARGIN`` of it. Other pairs and positive
    margins get the value as it is.

    Args:
        model: A model compiled from the runtime scene.
        margin: The group's margin.

    Returns:
        The margins, ``(npair,)``.
    """
    first = model.geom_type[model.pair_geom1]
    second = model.geom_type[model.pair_geom2]
    is_round = np.isin(first, _ROUND) | np.isin(second, _ROUND)
    round_on_mesh = is_round & ((first == _MESH) | (second == _MESH))
    share = np.where(round_on_mesh & (margin < 0.0), _ROUND_ON_MESH_MARGIN, 1.0)
    return share * float(margin)


def setup_mj_model(config: Config) -> mujoco.MjModel:
    """The trial's scene as a plain MuJoCo model, for viewers and renderers.

    Compiled from the same runtime scene as the worlds, so its solver settings
    are theirs (the settings of ``spider.simulators.mjwp.setup_mj_model``).

    Args:
        config: The run's configuration.

    Returns:
        The model, with its visual geoms.
    """
    xml = ET.tostring(runtime_scene(config), encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml)


class BatchWorlds:
    """The worlds of a run in one ``mujoco.batch.Batch``.

    Simulation 0 is the stepped world, simulations 1 to ``count`` are the
    rollout worlds. Results do not depend on the number of threads, which is
    the number of CPUs the process may run on.

    Attributes:
        model: The compiled runtime scene.
        count: Number of rollout worlds.
    """

    def __init__(
        self,
        config: Config,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        ctrl: torch.Tensor,
    ) -> None:
        """Build the worlds, the stepped one at a state and one step in.

        Args:
            config: The run's configuration (after ``process_config``).
            qpos: The stepped world's first positions, ``(nq,)``.
            qvel: Its first velocities, ``(nv,)``.
            ctrl: The controls of its first step, ``(nu,)``.
        """
        if tuple(int(part) for part in mujoco.__version__.split(".")[:2]) < (4, 0):
            raise RuntimeError(
                "The mjbatch simulator makes contact as written for MuJoCo 4.0 or "
                f"later (see the module's docstring); this is {mujoco.__version__}."
            )
        from mujoco import batch

        self.model = setup_mj_model(config)
        self.count = int(config.num_samples)
        cpus = getattr(os, "sched_getaffinity", None)
        threads = len(cpus(0)) if cpus else 0  # 0: every CPU of the machine
        self._batch = batch.Batch(self.model, 1 + self.count, nthread=threads)
        self._ids = {False: np.arange(1), True: np.arange(1, 1 + self.count)}
        self._rows = {False: slice(0, 1), True: slice(1, None)}
        self._state = self._batch.state
        self._qpos = self._batch.bind("qpos")
        self._qvel = self._batch.bind("qvel")
        self._ctrl = self._batch.bind("ctrl")
        self._wrench = self._batch.bind("xfrc_applied")
        self._sites = self._batch.bind("site_xpos")
        self._margin = self._batch.expand("pair_margin")
        self._pushed = False
        self._batch.reset(stage=int(mujoco.mjtStage.mjSTAGE_NONE))
        self._qpos[0] = qpos.detach().cpu().numpy()
        self._qvel[0] = qvel.detach().cpu().numpy()
        # The first step is taken here, as the mjwp backend takes it at set-up.
        self.step(ctrl.detach().cpu().numpy()[None], rollout=False)

    def state(self, rollout: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions ``(n, nq)`` and velocities ``(n, nv)``; live views."""
        rows = self._rows[rollout]
        return torch.from_numpy(self._qpos[rows]), torch.from_numpy(self._qvel[rows])

    def site_positions(self, sites: Any, rollout: bool) -> torch.Tensor:
        """World positions of sites by id, ``(n, len(sites), 3)``.

        As MuJoCo leaves them after a step: where the step started from.
        """
        index = np.asarray(torch.as_tensor(sites).cpu(), dtype=np.int64)
        return torch.from_numpy(self._sites[self._rows[rollout]][:, index])

    def step(self, ctrl: np.ndarray, rollout: bool) -> None:
        """One physics step of the stepped world or of the rollout worlds."""
        rows = self._rows[rollout]
        self._ctrl[rows] = ctrl
        self._batch.step(self._ids[rollout])
        if self._pushed:
            self._wrench[rows] = 0.0
            self._pushed = False

    def push(
        self, bodies: np.ndarray, force: float, torque: float, rollout: bool
    ) -> None:
        """A wrench on bodies during the next step of the worlds."""
        wrench = self._wrench[self._rows[rollout]]
        wrench[:, bodies, :3] = force
        wrench[:, bodies, 3:] = torque
        self._pushed = True

    def save(self) -> np.ndarray:
        """The stepped world's whole state, the one rollouts start from."""
        return self._state[0].copy()

    def start_rollouts(self, state: np.ndarray, margin: float, shift: Any) -> None:
        """Put every rollout world at a saved state, under a group's parameters.

        Args:
            state: A state of ``save``.
            margin: The group's pair margin.
            shift: ``(qpos addresses, offset)`` added to the positions, or None.
        """
        self._state[1:] = state
        self._margin[1:] = rollout_pair_margins(self.model, margin)
        if shift is not None:
            self._qpos[1:, shift[0]] += shift[1]

    def restore_rollouts(self, state: np.ndarray) -> None:
        """Put every rollout world back at a saved state."""
        self._state[1:] = state

    def copy_rollouts(self, source: np.ndarray, destination: np.ndarray) -> None:
        """Give rollout worlds the whole state of other rollout worlds."""
        self._state[1 + destination] = self._state[1 + source]

    def close(self) -> None:
        """Nothing to release: the batch goes with the object."""


def _error_weight(config: Config) -> torch.Tensor:
    """Weight of every coordinate of the tracking error, as the mjwp backend.

    A hand's coordinates are three base translations, three base rotations
    and its joints; every object (one per hand) and a humanoid's base are
    three translations and three rotations.
    """
    weight = torch.ones(config.nv, device=config.device)
    kind = config.embodiment_type
    if kind in _HANDS:
        sides = 2 if kind == "bimanual" else 1
        weight[: config.nu] = config.joint_rew_scale
        for start in (0, config.nu // 2)[:sides]:
            weight[start : start + 3] = config.base_pos_rew_scale
            weight[start + 3 : start + 6] = config.base_rot_rew_scale
        for start in range(config.nv - 6 * sides, config.nv, 6):
            weight[start : start + 3] = config.pos_rew_scale
            weight[start + 3 : start + 6] = config.rot_rew_scale
    elif kind == "humanoid":
        weight[:3] = config.pos_rew_scale
        weight[3:6] = config.rot_rew_scale
        weight[6:] = config.joint_rew_scale
    elif kind == "humanoid_object":
        weight[:3] = config.base_pos_rew_scale
        weight[3:6] = config.base_rot_rew_scale
        weight[6:-6] = config.joint_rew_scale
        weight[-6:-3] = config.pos_rew_scale
        weight[-3:] = config.rot_rew_scale
    else:
        raise ValueError(f"Invalid embodiment_type: {kind}")
    return weight


def _environment(config: Config, worlds: Any) -> WorldsEnv:
    """The environment around a set of worlds: what the rewards read of the model."""
    model = worlds.model
    linear_q, linear_v, quaternions, roots = [], [], [], []
    for joint in range(model.njnt):
        q, v = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        kind = model.jnt_type[joint]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            linear_q += [q, q + 1, q + 2]
            linear_v += [v, v + 1, v + 2]
            quaternions.append((q + 3, v + 3))
            roots.append((q, v))
        elif kind == mujoco.mjtJoint.mjJNT_BALL:
            quaternions.append((q, v))
        else:
            linear_q.append(q)
            linear_v.append(v)
    bodies = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in _OBJECT_BODIES
    ]
    return WorldsEnv(
        model=model,
        worlds=worlds,
        rollout=False,
        linear_q=torch.as_tensor(linear_q, device=config.device),
        linear_v=torch.as_tensor(linear_v, device=config.device),
        quaternions=quaternions,
        roots=roots,
        weight=_error_weight(config),
        object_bodies=np.asarray([body for body in bodies if body != -1], dtype=int),
    )


def setup_env(config: Config, ref_data: tuple[torch.Tensor, ...]) -> WorldsEnv:
    """Build the worlds, the stepped one at the reference's first state.

    Args:
        config: The run's configuration (after ``process_config``).
        ref_data: ``(qpos, qvel, ctrl, contact, contact_pos)`` references.

    Returns:
        The environment, with the stepped world active.
    """
    if config.contact_guidance:
        raise NotImplementedError(
            f"The {config.simulator} simulator has no contact guidance: it needs "
            "per-iteration gains on the object actuators of scene_act.xml. Use "
            "simulator mjwp."
        )
    build = BatchWorlds
    if config.simulator == "unisim":
        from spider.simulators import unisim

        build = unisim.UniSimWorlds
    qpos_ref, qvel_ref, ctrl_ref = ref_data[:3]
    return _environment(config, build(config, qpos_ref[0], qvel_ref[0], ctrl_ref[0]))


def close_env(env: WorldsEnv) -> None:
    """Release what the worlds hold (worker pools, runtime scene files)."""
    env.worlds.close()


def _state(config: Config, env: WorldsEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and velocities of the active worlds, ``(N, nq)`` and ``(N, nv)``."""
    qpos, qvel = env.worlds.state(env.rollout)
    return qpos.to(config.device), qvel.to(config.device)


def _tracking_error(
    env: WorldsEnv, qpos: torch.Tensor, qpos_ref: torch.Tensor
) -> torch.Tensor:
    """Position error against a reference in velocity coordinates, ``(N, nv)``.

    Scalar joints and translations by difference, rotations by the rotation
    vector between the two quaternions.
    """
    qpos_ref = qpos_ref.to(qpos.dtype)
    error = qpos.new_zeros((qpos.shape[0], env.model.nv))
    error[:, env.linear_v] = qpos[:, env.linear_q] - qpos_ref[env.linear_q]
    for q, v in env.quaternions:
        reference = qpos_ref[q : q + 4].expand(qpos.shape[0], 4)
        error[:, v : v + 3] = quat_sub(qpos[:, q : q + 4], reference)
    return error


def _kept_tracking_error(
    env: WorldsEnv, qpos: torch.Tensor, qpos_ref: torch.Tensor
) -> torch.Tensor:
    """The tracking error, computed once per state and reference row.

    The sampler asks for the reward and then for the terminate mask after
    every step, on the same state against the same reference row; both read
    this error, and its quaternion part is most of their time. The error is
    kept with copies of the positions and the row it was computed from and
    handed out again only while both are equal to what is asked for, so it is
    always what ``_tracking_error`` would return.
    """
    kept = env.kept
    if (
        kept is None
        or not torch.equal(kept[0], qpos)
        or not torch.equal(kept[1], qpos_ref)
    ):
        error = _tracking_error(env, qpos, qpos_ref)
        kept = env.kept = (qpos.clone(), qpos_ref.clone(), error)
    return kept[2]


def get_reward(
    config: Config, env: WorldsEnv, ref: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, dict]:
    """Tracking reward of every active world at one reference step.

    Args:
        config: The run's configuration.
        env: The environment.
        ref: ``(qpos, qvel, ctrl, contact, contact_pos)`` of the step.

    Returns:
        The reward ``(N,)`` and its parts.
    """
    qpos_ref, qvel_ref, _, contact_ref, contact_pos_ref = ref
    qpos, qvel = _state(config, env)
    error = _kept_tracking_error(env, qpos, qpos_ref) * env.weight.to(qpos.dtype)
    qpos_dist = torch.norm(error, p=2, dim=1)
    qvel_dist = torch.norm(qvel - qvel_ref.to(qvel.dtype), p=2, dim=1)
    qpos_rew = -qpos_dist
    qvel_rew = -config.vel_rew_scale * qvel_dist
    reward = qpos_rew + qvel_rew
    if config.contact_rew_scale > 0.0 and len(config.contact_site_ids) > 0:
        sites = env.worlds.site_positions(config.contact_site_ids, env.rollout)
        distance = torch.norm(sites.to(config.device) - contact_pos_ref, p=2, dim=-1)
        reward = reward - (distance * contact_ref.unsqueeze(0)).sum(dim=1)
    info = {
        "qpos_dist": qpos_dist,
        "qvel_dist": qvel_dist,
        "qpos_rew": qpos_rew,
        "qvel_rew": qvel_rew,
    }
    return reward, info


def get_terminal_reward(
    config: Config, env: WorldsEnv, ref_slice: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, dict]:
    """The reward of a rollout's last step, scaled by ``terminal_rew_scale``."""
    reward, info = get_reward(config, env, ref_slice)
    return config.terminal_rew_scale * reward, info


def get_terminate(
    config: Config, env: WorldsEnv, ref_slice: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Which active worlds have left the reference too far to be worth rolling.

    For hands: an object beyond the position or the rotation threshold (an
    object of a bimanual scene whose reference sits at the origin is not
    there). For humanoids: the base beyond its thresholds.

    Args:
        config: The run's configuration.
        env: The environment.
        ref_slice: ``(qpos, qvel, ctrl, contact, contact_pos)`` of the step.

    Returns:
        A bool mask ``(N,)``.
    """
    qpos_ref = ref_slice[0]
    qpos, _ = _state(config, env)
    error = _kept_tracking_error(env, qpos, qpos_ref)
    kind = config.embodiment_type
    if kind in _HANDS:
        roots = env.roots
        limits = config.object_pos_threshold, config.object_rot_threshold
    elif kind in _HUMANOIDS:
        roots = env.roots[:1]
        limits = config.base_pos_threshold, config.base_rot_threshold
    else:
        raise ValueError(f"Invalid embodiment_type: {kind}")
    terminate = torch.zeros(qpos.shape[0], dtype=torch.bool, device=qpos.device)
    for q, v in roots:
        absent = torch.all(qpos_ref[q : q + 3].abs() < 1e-4)
        if kind == "bimanual" and absent:
            continue
        terminate |= torch.norm(error[:, v : v + 3], p=2, dim=1) > limits[0]
        terminate |= torch.norm(error[:, v + 3 : v + 6], p=2, dim=1) > limits[1]
    return terminate


def get_qpos(config: Config, env: WorldsEnv) -> torch.Tensor:
    """Positions of the active worlds, ``(N, nq)``; a copy."""
    return _state(config, env)[0].clone()


def get_qvel(config: Config, env: WorldsEnv) -> torch.Tensor:
    """Velocities of the active worlds, ``(N, nv)``; a copy."""
    return _state(config, env)[1].clone()


def get_trace(config: Config, env: WorldsEnv) -> torch.Tensor:
    """Positions of the trace sites in the active worlds, ``(N, K, 3)``.

    As MuJoCo leaves them after a step: at the positions the step started from.
    """
    sites = env.worlds.site_positions(config.trace_site_ids, env.rollout)
    return sites.to(config.device, torch.float32)


def save_state(env: WorldsEnv) -> Any:
    """The stepped world's state, the one rollouts start from."""
    return env.worlds.save()


def load_state(env: WorldsEnv, state: Any) -> WorldsEnv:
    """Put active rollout worlds back to a saved state.

    The stepped world is never set back: with it active there is nothing to do.
    """
    if env.rollout:
        env.worlds.restore_rollouts(state)
    return env


def step_env(config: Config, env: WorldsEnv, ctrl: torch.Tensor) -> None:
    """Step the active worlds once.

    Args:
        config: The run's configuration.
        env: The environment.
        ctrl: MuJoCo controls, ``(nu,)`` for every world or ``(N, nu)``.
    """
    count = env.worlds.count if env.rollout else 1
    ctrl = ctrl.detach().to("cpu", torch.float32)
    if ctrl.dim() == 1:
        ctrl = ctrl.unsqueeze(0).expand(count, -1)
    if ctrl.shape[0] != count:
        raise ValueError(
            f"{ctrl.shape[0]} control rows for {count} active worlds: "
            "rollout controls need load_env_params before step_env"
        )
    push = config.perturb_force != 0.0 or config.perturb_torque != 0.0
    if push and len(env.object_bodies) > 0:
        env.worlds.push(
            env.object_bodies, config.perturb_force, config.perturb_torque, env.rollout
        )
    env.worlds.step(ctrl.contiguous().numpy(), env.rollout)


def save_env_params(config: Config, env: WorldsEnv) -> dict:
    """The token that makes ``load_env_params`` leave the rollout worlds."""
    return {"rollout": False}


def load_env_params(config: Config, env: WorldsEnv, env_param: dict) -> WorldsEnv:
    """Start a rollout under a set of parameters, or end it.

    A rollout's parameters put the rollout worlds at the stepped world's
    state, with the contact pairs at ``pair_margin`` and every object moved
    by ``xy_offset`` in x and y. The token of ``save_env_params`` makes the
    stepped world active again.

    Args:
        config: The run's configuration.
        env: The environment.
        env_param: ``pair_margin`` and ``xy_offset`` of a rollout (0 where
            absent), or the token of ``save_env_params``.

    Returns:
        The environment.
    """
    if not env_param.get("rollout", True):
        env.rollout = False
        return env
    if "kp" in env_param or "kd" in env_param:
        raise NotImplementedError(
            f"The {config.simulator} simulator cannot anneal actuator gains"
        )
    shift = None
    offset = float(env_param.get("xy_offset", 0.0))
    if offset != 0.0 and config.embodiment_type in _HANDS:
        shift = ([q + axis for q, _ in env.roots for axis in (0, 1)], offset)
    margin = float(env_param.get("pair_margin", 0.0))
    env.worlds.start_rollouts(env.worlds.save(), margin, shift)
    env.rollout = True
    return env


def sync_env(config: Config, env: WorldsEnv, mj_data: mujoco.MjData) -> None:
    """Nothing to do: rollout worlds restart from the stepped world.

    Kept for the runner's call after it has executed a control segment.
    """


def copy_sample_state(
    config: Config,
    env: WorldsEnv,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
) -> None:
    """Give rollout worlds the state of other ones.

    Args:
        config: The run's configuration.
        env: The environment.
        src_indices: Worlds to copy from, ``(n,)``.
        dst_indices: Worlds to copy to, ``(n,)``, without repeats.
    """
    env.worlds.copy_rollouts(
        src_indices.detach().cpu().numpy().astype(np.int64),
        dst_indices.detach().cpu().numpy().astype(np.int64),
    )
