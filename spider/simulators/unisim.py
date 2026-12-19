# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""UniSim's batched MuJoCo worlds for ``spider.simulators.mjbatch``.

``simulator=unisim`` makes ``spider.simulators.mjbatch.setup_env`` build its
worlds here; the function set, the rewards, the runtime scene and the contact
settings are that module's. Only UniSim's public interface is used
(``unisim-core`` 2.9.2 with its CPU executor ``mjbatch-uni`` 0.3.4 and MuJoCo
4.0.1 is the version it was written against), and UniSim is imported when the
worlds are built, so the module imports without it.

Two kinds of UniSim worlds, because UniSim can set a state only as a float32
reset (time, warm start and controls are cleared) and has no per-world contact
margin:

- one world that is only ever stepped. It is the trajectory a run saves: it
  keeps double precision and its solver's warm start, like a plain MuJoCo
  simulation;
- per pair margin of the domain randomization, ``num_samples`` rollout worlds
  compiled with that margin. They are reset to the stepped world's state
  (plus the randomization's object offset) when a rollout starts.

UniSim compiles a scene from a file, so each kind of world gets a copy of the
runtime scene in a temporary folder, with one ``framepos`` sensor per named
site (UniSim hands out sensors, not site positions). UniSim drops the visual
geoms and re-exports the model; joints, actuators, sites, contact pairs and
their order stay.
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from spider.config import Config
from spider.simulators.mjbatch import rollout_pair_margins, runtime_scene

_SITE_SENSOR = "spider_site_"


class _Backend:
    """One UniSim backend: worlds that share a compiled model."""

    def __init__(
        self, config: Config, folder: Path, count: int, margin: float | None
    ) -> None:
        """Compile the runtime scene into ``count`` worlds.

        Args:
            config: The run's configuration.
            folder: Where the scene file is written.
            count: Number of worlds.
            margin: A rollout group's pair margin (single precision worlds);
                None for the stepped world (the scene's own margins, double
                precision).
        """
        from unisim import create_backend
        from unisim.scene import SceneCfg

        root = runtime_scene(config)
        sites = [name for site in root.iter("site") if (name := site.get("name"))]
        sensors = root.find("sensor")
        if sensors is None:
            sensors = ET.SubElement(root, "sensor")
        for index, name in enumerate(sites):
            ET.SubElement(
                sensors,
                "framepos",
                name=f"{_SITE_SENSOR}{index}",
                objtype="site",
                objname=name,
            )
        if margin is not None:
            # The compiled pairs are not in the document's order: match by geoms.
            model = mujoco.MjModel.from_xml_string(
                ET.tostring(root, encoding="unicode")
            )
            margins = rollout_pair_margins(model, margin)
            geoms = zip(model.pair_geom1, model.pair_geom2, margins, strict=True)
            value = {frozenset((int(a), int(b))): float(m) for a, b, m in geoms}
            for pair in root.iterfind("contact/pair"):
                ids = (int(model.geom(pair.get(key)).id) for key in ("geom1", "geom2"))
                pair.set("margin", repr(value[frozenset(ids)]))
        path = folder / f"scene_{count}_{0.0 if margin is None else margin:+.6f}.xml"
        ET.ElementTree(root).write(path, encoding="unicode")
        self.backend = create_backend(
            "mujoco",
            scene=SceneCfg(model_file=str(path)),
            num_envs=count,
            sim_dt=float(config.sim_dt),
            np_dtype=np.float32 if margin is not None else np.float64,
        )
        self.backend.materialize()
        self.count = count
        self.rows = torch.arange(count, dtype=torch.int64)
        names = [f"{_SITE_SENSOR}{index}" for index in range(len(sites))]
        self.sites = self.backend.bind_sensor_data(names) if names else None
        model = self.backend.model
        self.column = torch.full((model.nsite,), -1, dtype=torch.long)
        for column, name in enumerate(sites):
            site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
            self.column[site] = column

    def reset(self, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
        """Reset every world to a state, ``(nq,)`` and ``(nv,)`` or one row each."""
        state = []
        for value in (qpos, qvel):
            rows = value.detach().to("cpu", torch.float32).reshape(-1, value.shape[-1])
            state.append(rows.expand(self.count, -1).contiguous())
        self.backend.set_state_tensor(self.rows, *state)

    def close(self) -> None:
        """Release the worker pool."""
        self.sites = None  # a view into the pool keeps its threads alive
        self.backend.close()


class UniSimWorlds:
    """The worlds of a run on UniSim.

    Attributes:
        model: The model UniSim compiled for the stepped world.
        count: Number of rollout worlds per pair margin.
    """

    def __init__(
        self,
        config: Config,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        ctrl: torch.Tensor,
    ) -> None:
        """Build the stepped world at a state and one step in.

        The rollout worlds of a pair margin are built when a rollout first
        asks for it.

        Args:
            config: The run's configuration (after ``process_config``).
            qpos: The stepped world's first positions, ``(nq,)``.
            qvel: Its first velocities, ``(nv,)``.
            ctrl: The controls of its first step, ``(nu,)``.
        """
        self._config = config
        self._folder = tempfile.TemporaryDirectory(prefix="spider-unisim-")
        self._real = _Backend(config, Path(self._folder.name), 1, None)
        self._rollouts: dict[float, _Backend] = {}
        self._active = self._real
        self.model = self._real.backend.model
        self.count = int(config.num_samples)
        self._real.reset(qpos, qvel)
        # The first step is taken here, as the mjwp backend takes it at set-up.
        self.step(ctrl.detach().cpu().numpy()[None], rollout=False)

    def _worlds(self, rollout: bool) -> _Backend:
        return self._active if rollout else self._real

    def state(self, rollout: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions ``(n, nq)`` and velocities ``(n, nv)``; UniSim's views."""
        views = self._worlds(rollout).backend.get_state_views(("qpos", "qvel"))
        return views["qpos"], views["qvel"]

    def site_positions(self, sites: Any, rollout: bool) -> torch.Tensor:
        """World positions of sites by id, ``(n, len(sites), 3)``.

        As MuJoCo leaves them after a step: where the step started from.
        """
        worlds = self._worlds(rollout)
        columns = worlds.column[torch.as_tensor(sites, dtype=torch.long).cpu()]
        if worlds.sites is None:
            return torch.zeros((worlds.count, 0, 3))
        values = torch.as_tensor(np.asarray(worlds.sites.read()), dtype=torch.float32)
        return values.reshape(worlds.count, -1, 3)[:, columns]

    def step(self, ctrl: np.ndarray, rollout: bool) -> None:
        """One physics step of the stepped world or of the rollout worlds."""
        control = torch.as_tensor(ctrl, dtype=torch.float32).contiguous()
        self._worlds(rollout).backend.step_tensor(control, 1)

    def push(
        self, bodies: np.ndarray, force: float, torque: float, rollout: bool
    ) -> None:
        """A wrench on bodies during the next step of the worlds."""
        worlds = self._worlds(rollout)
        shape = (worlds.count, len(bodies), 3)
        worlds.backend.apply_body_force(
            bodies, np.full(shape, force), np.full(shape, torque)
        )

    def save(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The stepped world's positions and velocities, ``(1, nq)``, ``(1, nv)``."""
        qpos, qvel = self.state(rollout=False)
        return qpos.clone(), qvel.clone()

    def start_rollouts(
        self, state: tuple[torch.Tensor, torch.Tensor], margin: float, shift: Any
    ) -> None:
        """Reset the rollout worlds of a pair margin to a saved state.

        Args:
            state: A state of ``save``.
            margin: The group's pair margin; its worlds are built on first use.
            shift: ``(qpos addresses, offset)`` added to the positions, or None.
        """
        if margin not in self._rollouts:
            folder = Path(self._folder.name)
            self._rollouts[margin] = _Backend(self._config, folder, self.count, margin)
        qpos = state[0].clone()
        if shift is not None:
            qpos[:, shift[0]] += shift[1]
        self._active = self._rollouts[margin]
        self._active.reset(qpos, state[1])

    def restore_rollouts(self, state: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Reset the rollout worlds in use back to a saved state."""
        if self._active is not self._real:
            self._active.reset(*state)

    def copy_rollouts(self, source: np.ndarray, destination: np.ndarray) -> None:
        """Give rollout worlds the positions and velocities of other ones.

        The destination worlds are reset to that state, so their solver starts
        the next step without the source's warm start.
        """
        worlds = self._active
        views = worlds.backend.get_state_views(("qpos", "qvel"))
        rows = torch.as_tensor(source, dtype=torch.int64)
        worlds.backend.set_state_tensor(
            torch.as_tensor(destination, dtype=torch.int64),
            views["qpos"][rows].to(torch.float32).contiguous(),
            views["qvel"][rows].to(torch.float32).contiguous(),
        )

    def close(self) -> None:
        """Release every world's worker pool and the runtime scene files."""
        for worlds in (self._real, *self._rollouts.values()):
            worlds.close()
        self._rollouts.clear()
        self._folder.cleanup()
