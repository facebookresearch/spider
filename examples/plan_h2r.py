# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Plan a DexRetargetBench task offline, in the planner's own simulator.

The controller of ``run_h2r.py`` is run against one world of the planner's
simulator (``simulator``: :mod:`spider.simulators.h2r`, or UniSim's
:mod:`spider.simulators.h2r_unisim`) instead of the bench's server; the
rehearsals run in the same simulator. That world has the server's physics and
a seed disturbance of its own (a random acceleration of every free object, as
the server's), so the run is what an evaluation episode would be, with two
differences that only an offline run can have:

- it can go back: when an object slips (further than ``build.back_tolerance``
  from its reference, or turned more than ``build.back_rot_tolerance``, for
  ``build.back_frames`` control ticks), the run returns to before the slip
  began and plans the stretch again with new samples;
- it is scored at once, by the bench's success rules (approximately: the
  surface distance is taken over the collision meshes' vertices), and
  rehearsed: replayed open loop under other seed disturbances.

Up to ``build.attempts`` plans are made (:func:`plan_task`). The targets sent
at every control tick of the best one are saved as ``plan.npz`` with the
record of the build, ``summary.json``; given to ``run_h2r.py`` (``plan_root=``
or ``plan_dir=``) they replace the reference's targets as what the online
residual is added to. The wall time of the build is the method's processing
time for the task.

Examples:
    python examples/plan_h2r.py --task TASK_DIR +override=h2r_set1 \
        reference_dir=REF output_dir=OUT
    python examples/plan_h2r.py --case CASE_ID +override=h2r_set1 \
        suite_dir=SUITE reference_root=REFS plan_root=PLANS
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import h2r_io
import loguru
import numpy as np
from rehearse_h2r import FLAGS, Disturbance, Score, flag_text, rehearsal, scoring_frames
from run_h2r import (
    Episode,
    case_name,
    fallback_settings,
    load_settings,
    make_reference,
    resolve_paths,
    worlds_class,
)

from spider.simulators.h2r_loop import loop_settings


def plan_once(
    settings: dict,
    paths: dict,
    real,
    score: Score,
    seed: int,
    num_threads: int,
) -> dict:
    """One run of the controller against the planner's own world, going back on slips.

    Args:
        settings: The controller's settings (``load_settings``).
        paths: The task, its reference and, to track one, a plan
            (``resolve_paths``).
        real: The one world that stands in for the server (a ``Worlds`` of
            the settings' simulator).
        score: The task's :class:`rehearse_h2r.Score`.
        seed: Seed of the world's disturbance and of the sampling.
        num_threads: Threads of the planner worlds.

    Returns:
        ``targets``: the targets sent at every control tick (T, width);
        ``qpos``, ``qvel``: the states at the ticks, (T + 1, nq) and
        (T + 1, nv); ``last``: the clip's last tick T; ``returns``: the
        returns made; ``planned_ticks``: the ticks planned, those planned
        again included; ``episode``: the controller's episode (its records
        are the run's); ``wall_s``: the time the run took.
    """
    build = settings["build"]
    started = time.perf_counter()
    task = h2r_io.load_task(paths["task"])
    dt = real.dt
    end_tick = int(round((task.demo.time_s[-1] - task.demo.time_s[0]) / dt))
    episode = Episode(
        settings,
        str(paths["task"]),
        str(paths["reference"]),
        {"episode_id": "plan", "seed": seed, "controller_seed": seed},
        dt,
        end_tick,
        num_threads,
        str(paths["plan"]) if paths.get("plan") else None,
    )
    reference, ticks = episode.reference, episode.ctrl_ticks
    hold = max(int(round(settings["rehearse"]["hold_s"] / dt)), 1)
    last = reference.num_ticks
    qpos, qvel = real.initial_state(reference.initial_robot)
    real.set_state(qpos, qvel)
    disturbance = Disturbance(
        episode.worlds.model, episode.layout, settings["rehearse"], seed
    )
    back_ticks = max(int(round(build["backtrack_seconds"] / episode.ctrl_dt)), 1)
    growth = int(round(build["backtrack_growth"] / episode.ctrl_dt))
    onset_ticks = int(round(build["onset_seconds"] / episode.ctrl_dt))
    back_rot = np.degrees(build["back_rot_tolerance"])
    calm_rot = np.degrees(build["calm_rot_tolerance"])

    history: list[tuple] = []  # per tick: the world's state and the controller's
    targets_sent: list[np.ndarray] = []
    errors: list[tuple[float, float]] = []  # per tick: distance [m], rotation [deg]
    tries: dict[int, int] = {}  # tick a slip began at -> returns made for it
    returns, over = [], 0
    # The work budget: ticks planned in this run, the clip's and those planned
    # again after returns, against max_work times the clip's (0: no budget).
    planned, budget = 0, float(build["max_work"]) * last
    tick = 0
    while tick < last:
        state = real.get_state()
        qpos, qvel = state[0][0], state[1][0]
        del history[tick:], targets_sent[tick:], errors[tick:]
        history.append((qpos, qvel, episode.snapshot()))
        off = score.object_errors(qpos[None], reference.demo_qpos[tick][None])
        angles = np.concatenate([off["rotation"][0], off["hinge"][0]])
        errors.append((float(off["distance"].max()), float(angles.max(initial=0.0))))
        slipping = errors[-1][0] > build["back_tolerance"] or errors[-1][1] > back_rot
        over = over + 1 if slipping else 0
        spent = budget > 0.0 and planned > budget
        if spent and over == build["back_frames"]:
            loguru.logger.info(
                f"tick {tick}: object off {errors[-1][0] * 100:.1f} cm, "
                f"{errors[-1][1]:.0f} deg; {planned} ticks planned, over "
                f"{build['max_work']:g} times the clip's {last}: no return"
            )
        if (
            over >= build["back_frames"]
            and len(returns) < build["max_returns"]
            and not spent
        ):
            # The slip began after the last tick at which the objects were calm,
            # but not longer ago than onset_seconds: objects that are never calm
            # (a hand-over) would send every slip back to the same place.
            calm = [
                index
                for index, (distance, turn) in enumerate(errors)
                if distance < build["calm_tolerance"] and turn < calm_rot
            ]
            onset = max(calm[-1] if calm else 0, tick - onset_ticks)
            place = next((p for p in tries if abs(p - onset) <= back_ticks), onset)
            if tries.get(place, 0) < build["max_backtracks"]:
                tries[place] = tries.get(place, 0) + 1
                to = max(onset - back_ticks - growth * (tries[place] - 1), 0)
                loguru.logger.info(
                    f"tick {tick}: object off {errors[-1][0] * 100:.1f} cm, "
                    f"{errors[-1][1]:.0f} deg; slip began at tick {onset}; "
                    f"back to tick {to} (try {tries[place]} there)"
                )
                returns.append({"at": tick, "onset": onset, "to": to})
                qpos, qvel, snapshot = history[to]
                real.set_state(qpos, qvel)
                episode.restore(snapshot)
                tick, over = to, 0
                continue
        targets = episode.control_state(qpos, qvel, tick * ticks, tick * ticks * dt)
        targets_sent.append(targets)
        planned += 1
        done = 0
        while done < ticks:  # the disturbance changes every ``hold`` physics steps
            steps = min(hold - (tick * ticks + done) % hold, ticks - done)
            real.step(targets, steps, disturbance.wrench())
            done += steps
        tick += 1
        if tick % int(settings["log_every"]) == 0:
            elapsed = time.perf_counter() - started
            loguru.logger.info(
                f"tick {tick}/{last}: object off {errors[-1][0] * 100:.1f} cm, "
                f"{errors[-1][1]:.0f} deg; {len(returns)} returns; {elapsed:.0f} s"
            )
    state = real.get_state()
    return {
        "targets": np.stack(targets_sent),
        "qpos": np.stack([entry[0] for entry in history] + [state[0][0]]),
        "qvel": np.stack([entry[1] for entry in history] + [state[1][0]]),
        "last": last,
        "returns": returns,
        "planned_ticks": planned,
        "episode": episode,
        "wall_s": time.perf_counter() - started,
    }


def save_plan(path: Path, plan: dict) -> None:
    """Write a plan (:func:`plan_once`) as ``run_h2r.py`` reads it."""
    episode = plan["episode"]
    np.savez_compressed(
        path,
        targets=plan["targets"],
        qpos=plan["qpos"],
        qvel=plan["qvel"],
        first_tick=np.asarray(0),
        ctrl_dt=np.asarray(episode.ctrl_dt),
        joint_names=np.array(episode.layout.joint_names),
        # the loop on the targets the plan's targets are set-points of
        loop=np.asarray(
            json.dumps({} if episode.loop is None else episode.loop.settings)
        ),
    )


def own_world(settings: dict, task_dir: str | Path):
    """One world of the settings' simulator that stands in for the server.

    With a loop on the targets it runs the loop on its own state, as the
    controller would against the server.

    Args:
        settings: The controller's settings.
        task_dir: The task directory.

    Returns:
        A ``Worlds`` of one world at the task's own physics step.
    """
    task = h2r_io.load_task(task_dir)
    loop = loop_settings(settings, float(task.timestep_s))
    options = {} if loop is None else {"loop": loop}
    return worlds_class(settings["simulator"])(str(task_dir), 1, 1, None, **options)


def _closed_loop_run(
    settings: dict,
    paths: dict,
    plan_file: Path | None,
    seed: int,
    margin: float,
    num_threads: int,
) -> dict:
    """One run of the controller as an evaluation episode would be; its score.

    Against a world of its own with a seed disturbance and a sampling seed of
    its own, without going back.

    Args:
        settings: The controller's settings.
        paths: The task and its reference (``resolve_paths``).
        plan_file: The plan to track, or None for the online controller alone.
        seed: Seed of the disturbance and of the sampling.
        margin: Scale of the bench's thresholds the run is scored with.
        num_threads: Threads of the planner worlds.

    Returns:
        The run's score (:class:`rehearse_h2r.Score`).
    """
    task = h2r_io.load_task(paths["task"])
    real = own_world(settings, paths["task"])
    score = Score(paths["task"])
    once = {**settings, "build": {**settings["build"], "max_returns": 0}}
    run = plan_once(once, {**paths, "plan": plan_file}, real, score, seed, num_threads)
    episode, last = run["episode"], run["last"]
    result = score(
        run["qpos"],
        episode.reference.demo_qpos[: last + 1],
        scoring_frames(task, 0, last, episode.ctrl_dt),
        margin,
    )
    episode.close()
    real.close()
    return result


def closed_loop_rehearsal(
    settings: dict,
    paths: dict,
    plan_file: Path | None,
    count: int,
    first_seed: int,
    margin: float,
    num_threads: int,
) -> list[dict]:
    """The controller rehearsed closed loop under other seed disturbances.

    What an evaluation episode will be when a plan is tracked rather than
    replayed, or when the task is planned online only: ``count`` runs
    (:func:`_closed_loop_run`), up to four at a time in processes that share
    the threads.

    Args:
        settings: The controller's settings.
        paths: The task and its reference (``resolve_paths``).
        plan_file: The plan to track, or None for the online controller alone.
        count: Number of runs.
        first_seed: Seed of the first run; the others follow it.
        margin: Scale of the bench's thresholds the runs are scored with.
        num_threads: Threads shared by the runs.

    Returns:
        The scores of the runs.
    """
    seeds = range(first_seed, first_seed + count)
    workers = min(count, 4)
    if workers <= 1:
        return [
            _closed_loop_run(settings, paths, plan_file, seed, margin, num_threads)
            for seed in seeds
        ]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        return list(
            pool.map(
                _closed_loop_run,
                repeat(settings),
                repeat(paths),
                repeat(plan_file),
                seeds,
                repeat(margin),
                repeat(max(num_threads // workers, 1)),
            )
        )


def plan_task(settings: dict, paths: dict, num_threads: int) -> dict:
    """Plan the task, up to ``build.attempts`` times; save the best plan.

    Every attempt is one run of the controller against the planner's own world
    (:func:`plan_once`), scored by the bench's rules and then rehearsed:
    replayed open loop under ``rehearse.count`` other seed disturbances
    (:func:`rehearse_h2r.rehearsal`). A plan whose replays all pass can be sent
    as it is, and the attempts stop. Any other plan will be tracked: it is good
    enough when it passes the rules itself with room to spare (its margin, the
    largest error over its limit, is at most ``build.margin``); otherwise
    another attempt is made. Of several attempts a replayable plan is kept
    first, then one that passes the rules itself, then the one with the
    smallest margin.

    With ``build.margin`` 0 the attempts follow another rule: they also stop
    after a plan that passes the rules itself and has no passing replay at all
    (another would not be replayed either), and the plan whose replays pass
    most often is kept, then the one that passes itself, then the higher
    AUC10.

    A kept plan that fails the rules in its own world is no certain guide, and
    neither is dropping it: with ``rehearse.decide`` both are rehearsed closed
    loop, tracking the plan and planning online with the ``fallback``
    settings, and the record says which passed more often (``decision``; the
    controller follows it).

    Args:
        settings: The controller's settings (``load_settings``).
        paths: The task, its reference and the output directory
            (``resolve_paths``); ``plan.npz`` and ``summary.json`` are written
            to the output directory.
        num_threads: Threads of the planner worlds.

    Returns:
        The summary of the build, as written to ``summary.json``.
    """
    build = settings["build"]
    started = time.perf_counter()
    task = h2r_io.load_task(paths["task"])
    # With a loop on the targets, the plan's own world and the rehearsals'
    # worlds run it as the controller would against the server.
    loop = loop_settings(settings, float(task.timestep_s))
    real = own_world(settings, paths["task"])
    score = Score(paths["task"])
    output = Path(paths["output"])
    best, attempts, decision = None, [], None

    def write_summary(finished: bool, new_plan: bool = False) -> dict:
        """Save the record of the build so far (the best attempt is ``chosen``).

        With ``new_plan`` the plan saved aside for it takes its place at the
        same moment, so that a build that is interrupted leaves a plan and the
        record that belongs to it.
        """
        _, plan, result, entry = best
        last = plan["last"]
        wall = time.perf_counter() - started
        motion = last * plan["episode"].ctrl_dt
        summary = {
            "task": str(paths["task"]),
            "finished": finished,  # False: more attempts were to come
            "ticks": [0, last],
            "score": result,
            "chosen": entry,
            # for a kept plan that fails the rules: track it, or plan online
            "decision": decision,
            "attempts": attempts,
            "returns": plan["returns"],
            "wall_s": wall,
            "motion_s": motion,
            "wall_s_per_motion_s": wall / max(motion, 1e-9),
            "threads": num_threads,
            # as in the summary of run_h2r.py
            "totals": {
                "planning_s_per_motion_s": wall / max(motion, 1e-9),
                "threads_per_episode": num_threads,
            },
            "paths": {key: str(value) for key, value in paths.items()},
        }
        (output / "summary.tmp.json").write_text(json.dumps(summary, indent=1))
        if new_plan:
            os.replace(output / "plan.tmp.npz", output / "plan.npz")
        os.replace(output / "summary.tmp.json", output / "summary.json")
        return summary

    first_rule = build["margin"] <= 0.0  # no margin asked: the rule without one

    def rank(candidate: dict) -> tuple:
        """The order in which plans are preferred.

        A plan that can be replayed first; of those that will be tracked, one
        that passes the rules itself, then the one with the most room to the
        bench's limits. Without a margin: the plan whose replays pass most
        often, then the rules it passes itself, its AUC10.
        """
        if first_rule:
            passes = candidate["passes"]
            return (
                min(passes) if candidate["entry"]["verified"] else 0,
                sum(passes),
                sum(bool(candidate["result"][key]) for key in FLAGS),
                candidate["result"]["auc10"],
            )
        return (
            candidate["replayable"],
            candidate["clean"],
            -candidate["result"]["margin"],
            candidate["whole"],
        )

    def consider(candidate: dict) -> None:
        """Keep the plan if it is the best so far; save the build's record."""
        nonlocal best
        improved = best is None or rank(candidate) > best[0]
        if improved:
            plan = candidate["plan"]
            best = (rank(candidate), plan, candidate["result"], candidate["entry"])
            save_plan(output / "plan.tmp.npz", plan)
            done = plan["episode"]
            done.finish(
                {"reason": "plan", "ended_tick": plan["last"] * done.ctrl_ticks},
                str(output),
            )
        write_summary(False, improved)

    for attempt in range(max(int(build["attempts"]), 1)):
        seed = int(build["seed"]) + attempt
        plan = plan_once(settings, paths, real, score, seed, num_threads)
        episode, last = plan["episode"], plan["last"]
        frames = scoring_frames(task, 0, last, episode.ctrl_dt)
        qpos_ref = episode.reference.demo_qpos[: last + 1]
        result = score(plan["qpos"], qpos_ref, frames)
        verified, passes = [], [0] * len(FLAGS)
        if int(settings["rehearse"]["count"]) > 0:
            record = rehearsal(
                score,
                episode.layout,
                plan["targets"],
                plan["qpos"][0],
                plan["qvel"][0],
                qpos_ref,
                frames,
                0,
                episode.ctrl_ticks,
                settings["rehearse"],
                num_threads,
                settings["simulator"],
                loop,
            )
            verified, passes = record["results"], record["passes"]
        episode.close()
        whole = sum(flag_text(v) == "YYYY" for v in verified)
        entry = {
            "seed": seed,
            "flags": flag_text(result),
            "auc10": result["auc10"],
            "margin": round(result["margin"], 3),
            "returns": len(plan["returns"]),
            "planned_ticks": plan["planned_ticks"],
            "wall_s": plan["wall_s"],
            "verified": [flag_text(v) for v in verified],
            "verified_auc10": [round(v["auc10"], 1) for v in verified],
        }
        candidate = {
            "plan": plan,
            "result": result,
            "entry": entry,
            "clean": all(result[key] for key in FLAGS),
            "replayable": bool(verified) and whole == len(verified),
            "whole": whole,
            "passes": passes,
        }
        attempts.append(entry)
        loguru.logger.info(
            f"attempt {attempt} (seed {seed}): {last} ticks in "
            f"{plan['wall_s']:.0f} s, {len(plan['returns'])} returns; flags "
            f"{entry['flags']}, AUC10 {result['auc10']:.1f}, margin "
            f"{result['margin']:.2f}; replays pass "
            f"{passes} of {len(verified)} (SR-Mean, SR-Max, SR-Obj-Mean, SR-Obj-Max); "
            f"objects mean {result['object_distance_cm_mean']} max "
            f"{result['object_distance_cm_max']} cm, rotation max "
            f"{result['rotation_deg_max']} deg; first over {result['first_over']}"
        )
        consider(candidate)
        if candidate["replayable"]:
            break  # every replay passes: the plan can be sent as it is
        if first_rule:
            if candidate["clean"] and whole == 0:
                # A clean plan none of whose replays passes (or that was not
                # rehearsed): another attempt would not be replayed either.
                break
        elif candidate["clean"] and result["margin"] <= build["margin"]:
            break  # a plan to track, with room to the bench's limits
    decide = int(settings["rehearse"]["decide"])
    if decide > 0 and not all(best[2][key] for key in FLAGS):
        # The kept plan fails the rules in its own world. Tracking it may still
        # be better than planning online, or worse: rehearse both.
        options = {
            "track": closed_loop_rehearsal(
                settings, paths, output / "plan.npz", decide, 3000, 1.0, num_threads
            ),
            "online": closed_loop_rehearsal(
                fallback_settings(settings), paths, None, decide, 3000, 1.0, num_threads
            ),
        }
        passes = {
            name: [sum(bool(run[key]) for run in runs) for key in ("sr_mean", "sr_max")]
            for name, runs in options.items()
        }
        decision = {
            "use": "online" if passes["online"] > passes["track"] else "track",
            "runs": decide,
            "fallback": dict(settings.get("fallback") or {}),
        }
        for name, runs in options.items():
            decision[name] = [flag_text(run) for run in runs]
            decision[f"{name}_auc10"] = [round(run["auc10"], 1) for run in runs]
        loguru.logger.info(
            f"the kept plan fails the rules itself; closed loop, tracking it passes "
            f"{passes['track']} of {decide} (SR-Mean, SR-Max), planning online "
            f"{passes['online']}: {decision['use']}"
        )
    summary = write_summary(True)
    _, plan, result, entry = best
    last = plan["last"]
    wall, motion = summary["wall_s"], summary["motion_s"]
    replays = entry["verified"]
    passed = sum(flags[3] == "Y" for flags in replays)
    loguru.logger.info(
        f"plan of {last} ticks ({motion:.1f} s) in {wall:.0f} s "
        f"({wall / max(motion, 1e-9):.0f} s per s), {len(attempts)} attempts, "
        f"{len(plan['returns'])} returns; flags "
        f"(SR-Mean, SR-Max, SR-Obj-Mean, SR-Obj-Max) {entry['flags']}, AUC10 "
        f"{result['auc10']:.1f}; objects mean {result['object_distance_cm_mean']} max "
        f"{result['object_distance_cm_max']} cm, rotation max "
        f"{result['rotation_deg_max']} deg; first over {result['first_over']}; "
        f"replays {passed}/{len(replays)} {' '.join(replays)}"
    )
    return summary


def main() -> None:
    """Plan one task offline."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", help="suite case; finds the task and reference")
    parser.add_argument("--task", help="task directory (overrides task_dir)")
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="planner threads (0: num_threads, or else the CPUs the process may use)",
    )
    parser.add_argument("overrides", nargs="*", help="settings, key=value")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    settings = load_settings(args.overrides)
    # The plan is written where run_h2r.py looks for it, unless output_dir is given.
    plan_root, settings["plan_root"] = settings["plan_root"], ""
    plan_dir, settings["plan_dir"] = settings["plan_dir"], ""
    if not settings["output_dir"] and (plan_dir or plan_root):
        name = case_name(args.case) if args.case else Path(args.task).name
        settings["output_dir"] = plan_dir or str(Path(plan_root).expanduser() / name)
    paths = resolve_paths(settings, args.task, args.case)
    (paths["output"] / "settings.json").write_text(json.dumps(settings, indent=1))
    if paths["reference"] is None:
        output = paths["output"] / "reference"
        make_reference(
            paths["task"],
            output,
            int(settings["reference_workers"]),
            settings["reference"],
            bool(settings["hold_unsupported"]),
        )
        paths["reference"] = output / "reference.npz"
    threads = (
        args.threads or int(settings["num_threads"]) or len(os.sched_getaffinity(0))
    )
    plan_task(settings, paths, threads)


if __name__ == "__main__":
    sys.exit(main())
