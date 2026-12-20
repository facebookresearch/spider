# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Rehearse an open-loop plan of a DexRetargetBench task before it is evaluated.

A plan here is any sequence of targets, one per control tick, that a controller
would send without looking at the scene: the targets of a ``reference.npz``
(what ``run_h2r.py simulator=none`` sends), or the ``targets`` of a plan made
by ``plan_h2r.py``. Whether the bench will accept it depends on the seed
disturbance, which the plan has not seen. So the plan is sent to
``rehearse.count`` worlds of the planner's simulator (``simulator``:
:mod:`spider.simulators.h2r` or :mod:`spider.simulators.h2r_unisim`, both the
server's physics), each with a seed disturbance of its own, and every replay
is scored by the bench's success rules with ``rehearse.margin`` x its
thresholds (:class:`Score`).

The share of passing replays predicts the plan's result in the bench: a plan
whose replays all pass can be sent as it is, any other needs a controller that
looks (or another plan). The rule does not depend on how the plan was made.

Examples:
    python examples/rehearse_h2r.py --task TASK_DIR reference_dir=REF
    python examples/rehearse_h2r.py --task TASK_DIR reference_dir=REF \
        --plan PLAN_DIR/plan.npz

Writes ``rehearsal.json`` beside the plan (or in ``output_dir``): per replay
the four success flags (``verified``), its AUC10 and when it first left the
bench's limits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h2r_io
import loguru
import mujoco
import numpy as np
from run_h2r import Layout, Reference, load_settings, resolve_paths, worlds_class

from spider.preprocess.h2r_reference import Scene
from spider.simulators.h2r_loop import InnerLoop, loop_settings


class Score:
    """The bench's success rules on executed states at the scoring clock.

    The distance of an object is the mean distance of the vertices of its
    collision meshes from where the reference has them (the bench samples
    surface points); a hinged object counts as one object for the distance, and
    every part has its own rotation error. The rules are those of h2r-bench's
    metrics (``evaluation/metrics.py``, with the thresholds of
    ``conf/evaluation/metrics/default.yaml``; commit ``95f0c91``), restated
    here to predict a plan's result before it is sent; the benchmark's own
    scorer gives the reported numbers.
    """

    def __init__(self, task_dir: str | Path, points_per_body: int = 256):
        """Read the task's scene and sample the objects' surface points.

        Args:
            task_dir: The task directory.
            points_per_body: Most mesh vertices kept per scored body.
        """
        self.task_dir = Path(task_dir)
        self.scene = scene = Scene(task_dir)
        model = scene.model
        rng = np.random.default_rng(0)
        self.bodies = list(scene.scoring_bodies)
        self.points = []
        for body in self.bodies:
            points = []
            for geom in np.flatnonzero(model.geom_bodyid == body):
                if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mesh = model.geom_dataid[geom]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                mat = np.zeros(9)
                mujoco.mju_quat2Mat(mat, model.geom_quat[geom])
                points.append(
                    model.mesh_vert[start : start + count] @ mat.reshape(3, 3).T
                    + model.geom_pos[geom]
                )
            points = np.concatenate(points) if points else np.zeros((1, 3))
            if len(points) > points_per_body:
                points = points[rng.choice(len(points), points_per_body, replace=False)]
            self.points.append(points)
        roots = [int(model.body_rootid[body]) for body in self.bodies]
        self.objects = [
            [p for p, root in enumerate(roots) if root == wanted]
            for wanted in sorted(set(roots))
        ]
        self.hinges = [
            int(model.jnt_qposadr[j])
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            and int(model.jnt_bodyid[j]) in scene.object_bodies
        ]

    def _poses(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions (T, B, 3) and rotations (T, B, 3, 3) of the scored bodies."""
        model = self.scene.model
        data = mujoco.MjData(model)
        pos = np.zeros((len(qpos), len(self.bodies), 3))
        mat = np.zeros((len(qpos), len(self.bodies), 3, 3))
        for i, row in enumerate(qpos):
            data.qpos[:] = row
            mujoco.mj_kinematics(model, data)
            pos[i] = data.xpos[self.bodies]
            mat[i] = data.xmat[self.bodies].reshape(-1, 3, 3)
        return pos, mat

    def object_errors(self, qpos: np.ndarray, qpos_ref: np.ndarray) -> dict:
        """How far the objects are from their reference.

        Args:
            qpos: Executed states, (T, nq).
            qpos_ref: Reference states at the same times, (T, nq).

        Returns:
            ``distance``: surface distance [m] per object, (T, O);
            ``rotation``: rotation error [deg] per part, (T, P); ``hinge``:
            error [deg] of every object joint, (T, J).
        """
        pos, mat = self._poses(qpos)
        pos_ref, mat_ref = self._poses(qpos_ref)
        distance = np.zeros((len(qpos), len(self.bodies)))
        for p, points in enumerate(self.points):
            moved = np.einsum("tij,nj->tni", mat[:, p], points) + pos[:, p, None]
            wanted = (
                np.einsum("tij,nj->tni", mat_ref[:, p], points) + pos_ref[:, p, None]
            )
            distance[:, p] = np.linalg.norm(moved - wanted, axis=-1).mean(axis=1)
        trace = np.einsum("tpij,tpij->tp", mat, mat_ref)
        rotation = np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
        counts = np.array([len(points) for points in self.points])
        per_object = np.stack(
            [
                (distance[:, parts] * counts[parts]).sum(axis=1) / counts[parts].sum()
                for parts in self.objects
            ],
            axis=1,
        )
        hinge = np.degrees(np.abs(qpos[:, self.hinges] - qpos_ref[:, self.hinges]))
        return {"distance": per_object, "rotation": rotation, "hinge": hinge}

    def __call__(
        self,
        qpos: np.ndarray,
        qpos_ref: np.ndarray,
        frames: np.ndarray,
        margin: float = 1.0,
    ) -> dict:
        """Success flags and the errors behind them.

        Args:
            qpos: Executed states, (T, nq).
            qpos_ref: Reference states at the same times, (T, nq).
            frames: The demo frames of those times, (T,).
            margin: Scale of the bench's thresholds (0.8: pass with a fifth
                to spare).

        Returns:
            The four success flags (``sr_mean``, ``sr_max``, ``sr_obj_mean``,
            ``sr_obj_max``), ``auc10``, the errors behind them, and
            ``margin``: the largest error over its limit among all the rules
            at the bench's own thresholds (under 1 the four flags pass, and
            the smaller it is the more room the motion has).
        """
        scene, m = self.scene, margin
        errors = self.object_errors(qpos, qpos_ref)
        angle = np.concatenate([errors["rotation"], errors["hinge"]], axis=1)
        object_mean = bool(
            (errors["distance"].mean(axis=0) < 0.025 * m).all()
            and (angle.mean(axis=0) < 15.0 * m).all()
        )
        object_max = bool(
            (errors["distance"] < 0.05 * m).all() and (angle < 30.0 * m).all()
        )
        hands = scene.hand_errors(qpos[:, scene.q_indices], frames)
        hand_mean = all(
            tip.mean() < 0.05 * m and wrist.mean() < 0.10 * m and turn.mean() < 45.0 * m
            for tip, wrist, turn in hands.values()
        )
        hand_max = all(
            tip.max() < 0.10 * m and wrist.max() < 0.20 * m and turn.max() < 90.0 * m
            for tip, wrist, turn in hands.values()
        )
        distance = errors["distance"]
        ratios = [distance.max() / 0.05, distance.mean(axis=0).max() / 0.025]
        if angle.shape[1]:
            ratios += [angle.max() / 30.0, angle.mean(axis=0).max() / 15.0]
        for tip, wrist, turn in hands.values():
            ratios += [tip.max() / 0.10, wrist.max() / 0.20, turn.max() / 90.0]
            ratios += [tip.mean() / 0.05, wrist.mean() / 0.10, turn.mean() / 45.0]
        return {
            "sr_mean": object_mean and hand_mean,
            "sr_max": object_max and hand_max,
            "sr_obj_mean": object_mean,
            "sr_obj_max": object_max,
            "auc10": float(
                np.maximum(1.0 - distance.mean(axis=1) / 0.10, 0.0).mean() * 100.0
            ),
            "margin": float(max(ratios)),
            "object_distance_cm_mean": (100 * distance.mean(axis=0)).round(2).tolist(),
            "object_distance_cm_max": (100 * distance.max(axis=0)).round(2).tolist(),
            "rotation_deg_mean": angle.mean(axis=0).round(1).tolist(),
            "rotation_deg_max": angle.max(axis=0).round(1).tolist(),
            "first_over": {
                "distance_5cm_s": _first(distance.max(axis=1) > 0.05, frames, scene),
                "rotation_30deg_s": _first(
                    angle.max(axis=1) > 30.0 if angle.shape[1] else None, frames, scene
                ),
            },
            "fingertip_cm": {
                side: [round(100 * tip.mean(), 2), round(100 * tip.max(), 2)]
                for side, (tip, _, _) in hands.items()
            },
            "wrist_cm": {
                side: [round(100 * wrist.mean(), 2), round(100 * wrist.max(), 2)]
                for side, (_, wrist, _) in hands.items()
            },
        }


def _first(over: np.ndarray | None, frames: np.ndarray, scene: Scene) -> float | None:
    """Time [s] of the first true entry of ``over`` (per demo frame), or None."""
    if over is None or not over.any():
        return None
    return round(float(frames[int(np.argmax(over))] / scene.rate_hz), 2)


class Disturbance:
    """A seed disturbance like the server's, with draws of its own.

    Every free object gets a random linear and angular acceleration, drawn anew
    for every held segment and applied as a wrench at its root body. Modelled
    on the seed disturbance of h2r-bench (``evaluation/randomization.py``, with
    the default sizes of ``conf/evaluation/evaluate.yaml``; commit ``95f0c91``):
    the same kind of push and the same sizes, in SPIDER's own statements and
    with a random stream of its own.
    """

    def __init__(
        self, model: mujoco.MjModel, layout: Layout, rehearse: dict, seed: int
    ):
        """Set up the draws for a task's free objects.

        Args:
            model: The task's model.
            layout: The task's target layout (its free objects' roots).
            rehearse: The ``rehearse`` settings (``linear_std`` [m/s2] and
                ``angular_std`` [rad/s2] of the accelerations).
            seed: Seed of the draws.
        """
        self.rng = np.random.default_rng([int(seed), 977])
        self.linear, self.angular = rehearse["linear_std"], rehearse["angular_std"]
        self.nbody = model.nbody
        self.roots = []
        for body, _, _ in layout.roots:
            root = model.body(body).id
            parts = [b for b in range(model.nbody) if model.body_rootid[b] == root]
            mass = float(model.body_mass[parts].sum())
            inertia = float(model.body_inertia[parts].sum(axis=0).mean())
            self.roots.append((root, mass, inertia))

    def wrench(self) -> np.ndarray:
        """World-frame wrenches (nbody, 6) of the next held segment."""
        wrench = np.zeros((self.nbody, 6))
        for root, mass, inertia in self.roots:
            wrench[root, :3] = mass * self.linear * self.rng.standard_normal(3)
            wrench[root, 3:] = inertia * self.angular * self.rng.standard_normal(3)
        return wrench


FLAGS = ("sr_mean", "sr_max", "sr_obj_mean", "sr_obj_max")


def flag_text(result: dict) -> str:
    """The four success flags of a score as Y / n."""
    return "".join("Y" if result[key] else "n" for key in FLAGS)


def scoring_frames(task, first: int, last: int, ctrl_dt: float) -> np.ndarray:
    """The demo frames of the control ticks ``first`` to ``last`` (inclusive)."""
    return np.clip(
        np.round(np.arange(first, last + 1) * ctrl_dt * task.demo.reference_hz),
        0,
        len(task.demo.time_s) - 1,
    ).astype(int)


def replay(
    task_dir: str | Path,
    layout: Layout,
    targets: np.ndarray,
    qpos: np.ndarray,
    qvel: np.ndarray,
    first_tick: int,
    ctrl_ticks: int,
    rehearse: dict,
    num_threads: int,
    simulator: str = "mjbatch",
    loop: dict | None = None,
) -> np.ndarray:
    """The targets sent open loop under ``rehearse["count"]`` seed disturbances.

    Args:
        task_dir: The task directory.
        layout: The task's target layout.
        targets: The target of every control tick, (T, width).
        qpos: The state the plan starts from, (nq,).
        qvel: Its velocity, (nv,).
        first_tick: The control tick of the first target (the disturbance is
            held over the same physics steps as the server's).
        ctrl_ticks: Physics steps per control tick.
        rehearse: The ``rehearse`` settings.
        num_threads: Threads of the worlds.
        simulator: The ``simulator`` setting whose worlds replay the plan.
        loop: The loop on the targets the plan was made with
            (``loop_settings``); the targets are then its set-points, and the
            worlds run the loop as the controller would against the server.

    Returns:
        The states at the control ticks, (count, T + 1, nq).
    """
    count = int(rehearse["count"])
    options = {} if loop is None else {"loop": loop}
    worlds = worlds_class(simulator)(
        str(task_dir), count, min(num_threads, count), None, **options
    )
    worlds.set_state(qpos, qvel)
    hold = max(int(round(rehearse["hold_s"] / worlds.dt)), 1)
    disturbances = [
        Disturbance(worlds.model, layout, rehearse, 1000 + world)
        for world in range(count)
    ]
    states = [worlds.get_state()[0]]
    for index, target in enumerate(targets):
        done, tick = 0, first_tick + index
        while done < ctrl_ticks:
            steps = min(hold - (tick * ctrl_ticks + done) % hold, ctrl_ticks - done)
            wrench = np.stack([disturbance.wrench() for disturbance in disturbances])
            worlds.step(target, steps, wrench)
            done += steps
        states.append(worlds.get_state()[0])
    worlds.close()
    return np.stack(states, axis=1)


def rehearsal(
    score: Score,
    layout: Layout,
    targets: np.ndarray,
    qpos: np.ndarray,
    qvel: np.ndarray,
    qpos_ref: np.ndarray,
    frames: np.ndarray,
    first_tick: int,
    ctrl_ticks: int,
    rehearse: dict,
    num_threads: int,
    simulator: str = "mjbatch",
    loop: dict | None = None,
) -> dict:
    """Replay a plan under other seed disturbances and score every replay.

    Args:
        score: The task's :class:`Score`.
        layout: The task's target layout.
        targets: The target of every control tick, (T, width).
        qpos: The state the plan starts from, (nq,).
        qvel: Its velocity, (nv,).
        qpos_ref: The reference states at the control ticks, (T + 1, nq).
        frames: The demo frames of the control ticks, (T + 1,).
        first_tick: The control tick of the first target.
        ctrl_ticks: Physics steps per control tick.
        rehearse: The ``rehearse`` settings.
        num_threads: Threads of the worlds.
        simulator: The ``simulator`` setting whose worlds replay the plan.
        loop: The loop on the targets the plan was made with (see :func:`replay`).

    Returns:
        ``verified``: per replay the four success flags as ``Y`` / ``n``;
        ``passes``: per flag how many replays pass; ``passed``: whether every
        replay passes all four; ``results``: the replays' scores.
    """
    states = replay(
        score.task_dir,
        layout,
        targets,
        qpos,
        qvel,
        first_tick,
        ctrl_ticks,
        rehearse,
        num_threads,
        simulator,
        loop,
    )
    results = [score(world, qpos_ref, frames, rehearse["margin"]) for world in states]
    passes = [sum(bool(result[key]) for result in results) for key in FLAGS]
    return {
        "count": len(results),
        "margin": rehearse["margin"],
        "verified": [flag_text(result) for result in results],
        "verified_auc10": [round(result["auc10"], 1) for result in results],
        "passes": passes,
        "passed": bool(results) and min(passes) == len(results),
        "results": results,
    }


def main() -> None:
    """Rehearse the targets of a reference, or of a plan, of one task."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", help="suite case; finds the task and reference")
    parser.add_argument("--task", help="task directory (overrides task_dir)")
    parser.add_argument("--plan", help="npz with `targets` (T, width) per control tick")
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="threads of the worlds (0: num_threads, or else the CPUs the process may use)",
    )
    parser.add_argument("overrides", nargs="*", help="settings, key=value")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    settings = load_settings(args.overrides)
    if args.plan and not settings["output_dir"]:
        settings["output_dir"] = str(Path(args.plan).parent)
    paths = resolve_paths(settings, args.task, args.case)
    if paths["reference"] is None:
        raise ValueError(
            "give the task's reference (reference_dir= or reference_root=)"
        )
    task = h2r_io.load_task(paths["task"])
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    layout = Layout.from_task(task, model)
    world = worlds_class(settings["simulator"])(str(paths["task"]), 1, 1, None)
    ctrl_ticks = int(round(settings["ctrl_dt"] / world.dt))
    ctrl_dt = ctrl_ticks * world.dt
    duration = task.demo.time_s[-1] - task.demo.time_s[0]
    loop = loop_settings(settings, float(task.timestep_s))
    law = None
    if loop is not None:
        law = InnerLoop(model, task.robot.semantics, task.hand_sides, **loop)
    reference = Reference(
        paths["reference"],
        layout,
        model,
        ctrl_dt,
        duration,
        1,
        settings["target_phase"],
        loop=law,
    )
    last = reference.num_ticks
    targets = reference.targets[:last]
    if args.plan:
        with np.load(args.plan, allow_pickle=False) as archive:
            targets = archive["targets"][:last]
            made_with = {}
            if "loop" in archive.files:
                made_with = json.loads(str(archive["loop"]))
        if made_with != (loop or {}):  # set-points of one loop are not another's
            raise ValueError(
                f"{args.plan}: planned with another loop on the targets "
                f"({made_with or 'none'})"
            )
    last = len(targets)
    qpos, qvel = world.initial_state(reference.initial_robot)
    world.close()
    threads = (
        args.threads or int(settings["num_threads"]) or len(os.sched_getaffinity(0))
    )
    record = rehearsal(
        Score(paths["task"]),
        layout,
        targets,
        qpos,
        qvel,
        reference.qpos[: last + 1],
        scoring_frames(task, 0, last, ctrl_dt),
        0,
        ctrl_ticks,
        settings["rehearse"],
        threads,
        settings["simulator"],
        loop,
    )
    record["plan"] = str(args.plan or paths["reference"])
    (paths["output"] / "rehearsal.json").write_text(json.dumps(record, indent=1))
    loguru.logger.info(
        f"{last} ticks replayed under {record['count']} seed disturbances: "
        f"{' '.join(record['verified'])}; pass {record['passes']} of "
        f"{record['count']} (SR-Mean, SR-Max, SR-Obj-Mean, SR-Obj-Max) at "
        f"{record['margin']:g} x the bench's limits; AUC10 {record['verified_auc10']}"
    )


if __name__ == "__main__":
    sys.exit(main())
