# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Physics-based retargeting of the MJWP workflow's scenes on CPU worlds.

The loop of ``examples/run_mjwp.py`` on ``spider.simulators.mjbatch``: sampling
MPC over the reference of a preprocessed trial, in the worlds of MuJoCo's own
batch API (``simulator=mjbatch``, the default) or of UniSim
(``simulator=unisim``). Contact guidance, Gibbs sampling and the initial-state
sanity check of the MJWP runner are not here.

    python examples/run_mjbatch.py +override=gigahand task=p36-tea \
        embodiment_type=bimanual robot_type=xhand data_id=0

Outputs go to the trial's folder as the MJWP runner's do, under the simulator's
name: ``trajectory_mjbatch.npz``, ``visualization_mjbatch.mp4`` and
``config_mjbatch.yaml``.
"""

from __future__ import annotations

import os
import time
from dataclasses import fields

# torch's idle OpenMP threads spin by default and starve the worlds' worker
# threads on the same cores (a control tick took over twice as long). Let them
# sleep; libgomp reads this when torch is imported, so it is set before that.
os.environ.setdefault("OMP_WAIT_POLICY", "passive")

import hydra  # noqa: E402
import imageio  # noqa: E402
import loguru  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from spider.config import Config, filter_config_fields, process_config  # noqa: E402
from spider.interp import get_slice  # noqa: E402
from spider.io import load_data  # noqa: E402
from spider.optimizers.sampling import (  # noqa: E402
    make_optimize_fn,
    make_optimize_once_fn,
    make_rollout_fn,
)
from spider.postprocess.get_success_rate import compute_object_tracking_error  # noqa: E402
from spider.simulators.mjbatch import (  # noqa: E402
    close_env,
    copy_sample_state,
    get_qpos,
    get_qvel,
    get_reward,
    get_terminal_reward,
    get_terminate,
    get_trace,
    load_env_params,
    load_state,
    save_env_params,
    save_state,
    setup_env,
    setup_mj_model,
    step_env,
    sync_env,
)
from spider.viewers import (  # noqa: E402
    log_frame,
    render_image,
    setup_renderer,
    setup_viewer,
    update_viewer,
)


def _trace_site_ids(model: mujoco.MjModel) -> list[int]:
    """Ids of the ``trace*`` sites, the objects' before the robot's."""
    objects, robot = [], []
    for site in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, site) or ""
        if name.startswith("trace"):
            (objects if "object" in name else robot).append(site)
    return objects + robot


def _rollout_params(config: Config) -> list[dict]:
    """One set of rollout parameters per domain-randomization group."""
    if config.num_dr == 0:
        return [{"xy_offset": 0.0, "pair_margin": 0.0}]
    offsets = np.linspace(*config.xy_offset_range, config.num_dr)
    margins = np.linspace(*config.pair_margin_range, config.num_dr)
    return [
        {"xy_offset": float(offset), "pair_margin": float(margin)}
        for offset, margin in zip(offsets, margins, strict=True)
    ]


def _save_config(config: Config) -> None:
    """Write the processed configuration beside the run's outputs."""
    skipped = ("noise_scale", "env_params_list", "viewer_body_entity_and_ids")
    values = {}
    for item in fields(config):
        value = getattr(config, item.name)
        if item.name in skipped:
            continue
        if isinstance(value, torch.Tensor | np.ndarray):
            value = value.tolist()
        values[item.name] = list(value) if isinstance(value, tuple) else value
    path = f"{config.output_dir}/config_{config.simulator}.yaml"
    OmegaConf.save(config=OmegaConf.create(values), f=path)
    loguru.logger.info(f"Saved config to {path}")


def _show(config: Config, env, mj_data: mujoco.MjData) -> None:
    """Copy the stepped world's state into the viewer's data."""
    mj_data.qpos[:] = get_qpos(config, env)[0].detach().cpu().numpy()
    mj_data.qvel[:] = get_qvel(config, env)[0].detach().cpu().numpy()


def main(config: Config) -> dict | None:
    """Retarget one trial on CPU worlds.

    Args:
        config: The run's configuration.

    Returns:
        The object tracking errors of the retargeted trajectory.
    """
    config = process_config(config)

    ref_data = load_data(config, config.data_path)
    qpos_ref, _, ctrl_ref = ref_data[:3]
    if config.max_sim_steps <= 0:
        config.max_sim_steps = (
            qpos_ref.shape[0] - config.horizon_steps - config.ctrl_steps
        )

    env = setup_env(config, ref_data)
    mj_model = setup_mj_model(config)
    mj_data = mujoco.MjData(mj_model)
    mj_data_ref = mujoco.MjData(mj_model)
    _show(config, env, mj_data)
    mujoco.mj_forward(mj_model, mj_data)
    config.trace_site_ids = _trace_site_ids(mj_model)
    config.env_params_list = [_rollout_params(config)] * config.max_num_iterations
    if config.save_config:
        _save_config(config)

    run_viewer = setup_viewer(config, mj_model, mj_data)
    renderer = setup_renderer(config, mj_model)
    rollout = make_rollout_fn(
        step_env,
        save_state,
        load_state,
        get_reward,
        get_terminal_reward,
        get_terminate,
        get_trace,
        save_env_params,
        load_env_params,
        copy_sample_state,
    )
    optimize = make_optimize_fn(make_optimize_once_fn(rollout))

    ctrls = ctrl_ref[: config.horizon_steps]
    frame_every = int(np.round(config.render_dt / config.sim_dt))
    live = "rerun" in config.viewer or "viser" in config.viewer
    info_list, images = [], []
    t_start = time.perf_counter()
    with run_viewer() as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()
            sim_step = int(np.round(mj_data.time / config.sim_dt))
            ref_slice = get_slice(
                ref_data, sim_step + 1, sim_step + config.horizon_steps + 1
            )
            ctrls, infos = optimize(config, env, ctrls, ref_slice)

            if len(config.trace_site_ids) > 0:
                # Where the trace sites are on the reference over the horizon.
                trace_ref = []
                for qpos in ref_slice[0]:
                    mj_data_ref.qpos[:] = qpos.detach().cpu().numpy()
                    mujoco.mj_kinematics(mj_model, mj_data_ref)
                    trace_ref.append(mj_data_ref.site_xpos[config.trace_site_ids])
                infos["trace_ref"] = np.stack(trace_ref)[None, None]

            # Execute the first control segment in the stepped world.
            steps = {"qpos": [], "qvel": [], "time": [], "ctrl": []}
            for i in range(config.ctrl_steps):
                step_env(config, env, ctrls[i])
                _show(config, env, mj_data)
                mj_data.ctrl[:] = ctrls[i].detach().cpu().numpy()
                mj_data.time += config.sim_dt
                mj_data_ref.qpos[:] = qpos_ref[sim_step + i].detach().cpu().numpy()
                if renderer is not None and i % frame_every == 0:
                    images.append(
                        render_image(config, renderer, mj_model, mj_data, mj_data_ref)
                    )
                if live:
                    mujoco.mj_kinematics(mj_model, mj_data_ref)
                    log_frame(
                        mj_data,
                        sim_time=mj_data.time,
                        viewer_body_entity_and_ids=config.viewer_body_entity_and_ids,
                        data_ref=mj_data_ref,
                    )
                steps["qpos"].append(mj_data.qpos.copy())
                steps["qvel"].append(mj_data.qvel.copy())
                steps["time"].append(mj_data.time)
                steps["ctrl"].append(mj_data.ctrl.copy())
            infos.update({key: np.stack(value) for key, value in steps.items()})
            sync_env(config, env, mj_data)

            # Receding horizon: drop what was executed, append the reference.
            sim_step = int(np.round(mj_data.time / config.sim_dt))
            kept = ctrls[config.ctrl_steps :]
            start = sim_step + kept.shape[0]
            ctrls = torch.cat([kept, ctrl_ref[start : start + config.ctrl_steps]])

            mj_data_ref.qpos[:] = qpos_ref[sim_step].detach().cpu().numpy()
            update_viewer(config, viewer, mj_model, mj_data, mj_data_ref, infos)
            rate = config.ctrl_dt / (time.perf_counter() - t0)
            print(
                f"Realtime rate: {rate:.2f}, sim_steps: {sim_step}/"
                f"{config.max_sim_steps}, opt_steps: {infos['opt_steps'][0]}",
                end="\r",
            )
            info_list.append({k: v for k, v in infos.items() if k != "trace_sample"})
            if sim_step >= config.max_sim_steps:
                break
    print(f"Total time: {time.perf_counter() - t_start:.4f}s")
    close_env(env)

    if config.save_info and info_list:
        path = f"{config.output_dir}/trajectory_{config.simulator}.npz"
        np.savez(
            path, **{k: np.stack([info[k] for info in info_list]) for k in info_list[0]}
        )
        loguru.logger.info(f"Saved info to {path}")
    if config.save_video and images:
        path = f"{config.output_dir}/visualization_{config.simulator}.mp4"
        imageio.mimsave(path, images, fps=int(1 / config.render_dt))
        loguru.logger.info(f"Saved video to {path}")
    if not info_list:
        return None
    qpos_traj = np.concatenate([info["qpos"] for info in info_list])
    errors = compute_object_tracking_error(
        qpos_traj,
        qpos_ref[: qpos_traj.shape[0]].detach().cpu().numpy(),
        config.embodiment_type,
        config.simulator,
    )
    loguru.logger.info(
        "Final object tracking error: pos={:.4f}, quat={:.4f}",
        errors["obj_pos_err"],
        errors["obj_quat_err"],
    )
    if config.show_viewer and "viser" in config.viewer and config.wait_on_finish:
        # As run_mjwp.py: the Viser server lives in this process.
        loguru.logger.info("Done. The Viser viewer stays up until Ctrl+C.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    return errors


@hydra.main(version_base=None, config_path="config", config_name="mjbatch")
def run_main(cfg: DictConfig) -> None:
    """Build the configuration from Hydra's and run."""
    config_dict = filter_config_fields(dict(cfg))
    if config_dict.get("noise_scale") is None:
        config_dict.pop("noise_scale", None)  # the default factory fills it
    for key in ("pair_margin_range", "xy_offset_range"):
        if key in config_dict:
            config_dict[key] = tuple(config_dict[key])
    main(Config(**config_dict))


if __name__ == "__main__":
    run_main()
