# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the CPU simulators for MJWP scenes on a small scene they write themselves.

Three groups: the scene and the rewards (always run); the rewards against the
MJWP backend's (where ``warp`` and ``mujoco_warp`` are installed); the worlds of
each kind that can be built here: ``mjbatch`` with MuJoCo 4.0 or later, ``unisim``
where UniSim is installed (see ``docs/workflows/workflow-mjbatch.md``).

    python -m pytest spider/simulators/mjbatch_test.py
"""

from __future__ import annotations

import copy
import importlib.util
import json
import types
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

import spider
from spider.config import Config
from spider.optimizers.sampling import make_rollout_fn
from spider.simulators import mjbatch, unisim

WORLDS = 6
WEDGE = (
    "v 0 0 0\nv 0.04 0 0\nv 0 0.04 0\nv 0 0 0.04\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
)
HAND = """
    <body name="{side}_hand" pos="{x} 0 0.2">
      <joint name="{side}_tx" type="slide" axis="1 0 0" range="-1 1"/>
      <joint name="{side}_ty" type="slide" axis="0 1 0" range="-1 1"/>
      <joint name="{side}_tz" type="slide" axis="0 0 1" range="-1 1"/>
      <joint name="{side}_rx" axis="1 0 0" range="-3 3"/>
      <joint name="{side}_ry" axis="0 1 0" range="-3 3"/>
      <joint name="{side}_rz" axis="0 0 1" range="-3 3"/>
      <geom name="{side}_palm_geom" type="box" size="0.04 0.04 0.01" mass="0.3"/>
      <site name="{side}_palm"/>
      <body name="{side}_finger" pos="0.04 0 0">
        <joint name="{side}_curl" axis="0 1 0" range="-1 1"/>
        <geom name="{side}_finger_geom" type="capsule" size="0.008"
              fromto="0 0 0 0.05 0 0" mass="0.05"/>
        <site name="trace_hand_{side}_tip" pos="0.05 0 0"/>
      </body>
    </body>"""
OBJECT = """
    <body name="{side}_object" pos="{x} 0 0.05">
      <joint name="{side}_object_joint" type="free"/>
      <geom name="{side}_object_0" type="mesh" mesh="wedge" density="500"/>
      <site name="trace_object_{side}" pos="0.01 0.01 0.01"/>
    </body>"""
PAIRS = """
    <pair geom1="floor" geom2="{side}_object_0"/>
    <pair geom1="{side}_palm_geom" geom2="{side}_object_0"/>
    <pair geom1="{side}_finger_geom" geom2="{side}_object_0"/>"""
JOINTS = ("tx", "ty", "tz", "rx", "ry", "rz", "curl")


def write_scene(folder: Path, sides: tuple[str, ...]) -> Path:
    """A scene laid out as SPIDER generates them: hands first, then one object each."""
    (folder / "assets").mkdir(parents=True)
    (folder / "assets" / "wedge.obj").write_text(WEDGE)
    places = dict(zip(sides, (0.0, 0.4), strict=False))
    hands = "".join(HAND.format(side=s, x=x) for s, x in places.items())
    objects = "".join(OBJECT.format(side=s, x=x + 0.05) for s, x in places.items())
    pairs = "".join(PAIRS.format(side=s) for s in sides)
    actuators = "".join(
        f'\n    <position name="{s}_{j}" joint="{s}_{j}" kp="80" kv="8"/>'
        for s in sides
        for j in JOINTS
    )
    path = folder / "scene.xml"
    path.write_text(f"""<mujoco model="toy">
  <compiler angle="radian" meshdir="assets"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <asset><mesh name="wedge" file="wedge.obj"/></asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>{hands}{objects}
  </worldbody>
  <contact>{pairs}
  </contact>
  <actuator>{actuators}
  </actuator>
</mujoco>
""")
    return path


def several_points_per_pair(model: mujoco.MjModel) -> bool:
    """Whether a model asks for several contact points per pair of convex geoms."""
    disable = getattr(mujoco.mjtDisableBit, "mjDSBL_MULTICCD", None)
    if disable is not None:  # MuJoCo 4.0 on: on unless disabled
        return not model.opt.disableflags & int(disable)
    return bool(model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_MULTICCD))


def pair_margins(config: Config, margin: float) -> np.ndarray:
    """What a negative group margin becomes per pair: half where a finger is in it."""
    model = mujoco.MjModel.from_xml_path(config.model_path)
    fingers = [
        any(model.geom(geom).name.endswith("finger_geom") for geom in pair)
        for pair in zip(model.pair_geom1, model.pair_geom2, strict=True)
    ]
    return np.where(fingers, 0.5 * margin, margin)


def mujoco_4() -> bool:
    """Whether this MuJoCo is 4.0 or later, the contact the settings are written for."""
    return tuple(int(part) for part in mujoco.__version__.split(".")[:2]) >= (4, 0)


def can_build(kind: str) -> bool:
    """Whether the worlds of a kind can be built in this environment."""
    if kind == "unisim":
        return importlib.util.find_spec("unisim") is not None
    return mujoco_4() and importlib.util.find_spec("mujoco.batch") is not None


def make_config(scene: Path, sides: tuple[str, ...], **changes) -> Config:
    """A configuration for a scene, with what ``process_config`` would derive."""
    model = mujoco.MjModel.from_xml_path(str(scene))
    return Config(
        model_path=str(scene),
        embodiment_type="bimanual" if len(sides) == 2 else sides[0],
        device="cpu",
        num_samples=WORLDS,
        nq=model.nq,
        nv=model.nv,
        nu=model.nu,
        nq_obj=7 * len(sides),
        **changes,
    )


def reference(config: Config, steps: int = 40) -> tuple[torch.Tensor, ...]:
    """A reference in which the hands sink a little and the fingers curl."""
    model = mujoco.MjModel.from_xml_path(config.model_path)
    qpos = torch.as_tensor(model.qpos0, dtype=torch.float32).repeat(steps, 1)
    ramp = torch.linspace(0.0, 1.0, steps)
    for joint in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if name.endswith("_tz"):
            qpos[:, model.jnt_qposadr[joint]] = -0.05 * ramp
        if name.endswith("_curl"):
            qpos[:, model.jnt_qposadr[joint]] = 0.4 * ramp
    qvel = torch.zeros((steps, model.nv))
    contact = torch.zeros((steps, 2))
    return qpos, qvel, qpos[:, : model.nu].clone(), contact, torch.zeros((steps, 2, 3))


class FixedWorlds:
    """Stands in for a set of worlds: hands out states and sites it was given."""

    def __init__(self, model, qpos, qvel, sites=None):
        self.model, self.count = model, qpos.shape[0]
        self.qpos, self.qvel, self.sites = qpos, qvel, sites

    def state(self, rollout):
        """The state, whichever worlds are asked for."""
        return self.qpos, self.qvel

    def site_positions(self, sites, rollout):
        """The positions of sites by id."""
        return self.sites[:, sites]


def fixed_env(config: Config, qpos, qvel, sites=None) -> mjbatch.WorldsEnv:
    """An environment over given states, without an engine."""
    model = mjbatch.setup_mj_model(config)
    return mjbatch._environment(config, FixedWorlds(model, qpos, qvel, sites))


def random_states(config: Config, count: int = 16):
    """States around the model's rest state, a reference row and a velocity."""
    model = mujoco.MjModel.from_xml_path(config.model_path)
    generator = torch.Generator().manual_seed(0)
    rest = torch.as_tensor(model.qpos0, dtype=torch.float32)
    qpos = rest + 0.2 * torch.randn((count + 1, model.nq), generator=generator)
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            q = model.jnt_qposadr[joint] + 3
            qpos[:, q : q + 4] /= qpos[:, q : q + 4].norm(dim=1, keepdim=True)
    qvel = torch.randn((count + 1, model.nv), generator=generator)
    return qpos[:-1], qvel[:-1], qpos[-1], qvel[-1]


@pytest.fixture(params=[("right",), ("right", "left")], ids=["right", "bimanual"])
def sides(request):
    """The hands of the scene under test."""
    return request.param


@pytest.fixture
def config(tmp_path, sides):
    """A configuration on a freshly written scene."""
    return make_config(write_scene(tmp_path / "trial", sides), sides)


def test_imports():
    """Both modules import without the engines they build worlds on."""
    assert isinstance(spider.ROOT, str)
    assert isinstance(mjbatch, types.ModuleType)
    assert isinstance(unisim, types.ModuleType)


def test_runtime_scene_compiles_from_any_folder(config, tmp_path, monkeypatch):
    """The runtime scene finds its assets and carries the solver settings."""
    monkeypatch.chdir(tmp_path)  # not the scene's folder
    model = mjbatch.setup_mj_model(config)
    direct = mujoco.MjModel.from_xml_path(config.model_path)
    assert (model.nq, model.nv, model.nu) == (direct.nq, direct.nv, direct.nu)
    assert model.nmesh == direct.nmesh == 1
    np.testing.assert_array_equal(model.body_mass, direct.body_mass)
    # the settings the MJWP backend puts on its compiled model for hands
    assert model.opt.timestep == config.sim_dt
    assert (model.opt.iterations, model.opt.ls_iterations) == (20, 50)
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    np.testing.assert_array_equal(model.opt.o_solref, [0.02, 1.0])
    np.testing.assert_array_equal(model.opt.o_solimp, [0.0, 0.95, 0.03, 0.5, 2.0])
    assert not several_points_per_pair(model)
    np.testing.assert_array_equal(model.pair_margin, 0.0)  # the scene's own


def test_negative_margin_is_halved_between_finger_and_object(config):
    """Capsule on mesh takes half of a negative margin, the other pairs all."""
    model = mjbatch.setup_mj_model(config)  # every pair has the mesh object
    capsule = model.geom_type[model.pair_geom1] == mujoco.mjtGeom.mjGEOM_CAPSULE
    capsule |= model.geom_type[model.pair_geom2] == mujoco.mjtGeom.mjGEOM_CAPSULE
    assert capsule.any() and not capsule.all()
    margins = mjbatch.rollout_pair_margins(model, -0.004)
    np.testing.assert_array_equal(margins[capsule], -0.002)
    np.testing.assert_array_equal(margins[~capsule], -0.004)
    np.testing.assert_array_equal(margins, pair_margins(config, -0.004))
    np.testing.assert_array_equal(mjbatch.rollout_pair_margins(model, 0.003), 0.003)
    np.testing.assert_array_equal(mjbatch.rollout_pair_margins(model, 0.0), 0.0)


def test_contact_of_this_mujoco_is_what_the_settings_assume():
    """MuJoCo 4.0 on: several points are a default, and a negative margin acts in full.

    A sphere 3 mm inside a mesh makes no contact at a pair margin of -5 mm and
    does at the -2.5 mm the settings write for such a pair.
    """
    if not mujoco_4():
        pytest.skip("the contact settings are written for MuJoCo 4.0 or later")
    assert hasattr(mujoco.mjtDisableBit, "mjDSBL_MULTICCD")
    corners = " ".join(
        f"{x} {y} {z}" for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)
    )
    model = mujoco.MjModel.from_xml_string(f"""<mujoco>
  <asset><mesh name="slab" vertex="{corners}" scale="0.1 0.1 0.01"/></asset>
  <worldbody>
    <geom name="slab" type="mesh" mesh="slab" contype="0" conaffinity="0"/>
    <body pos="0 0 0.027"><freejoint/>
      <geom name="ball" size="0.02" contype="0" conaffinity="0"/></body>
  </worldbody>
  <contact><pair geom1="ball" geom2="slab"/></contact>
</mujoco>""")
    data = mujoco.MjData(model)
    contacts = {}
    for margin in (0.0, -0.005, *mjbatch.rollout_pair_margins(model, -0.005)):
        model.pair_margin[:] = margin
        mujoco.mj_forward(model, data)
        contacts[float(margin)] = data.ncon
    assert contacts == {0.0: 1, -0.005: 0, -0.0025: 1}


def test_tracking_error_and_its_weight(config, sides):
    """Known displacements give the expected error; the weights follow the layout."""
    model = mujoco.MjModel.from_xml_path(config.model_path)
    rest = torch.as_tensor(model.qpos0, dtype=torch.float32)
    moved = rest.clone()
    moved[1] += 0.03  # the first hand's y
    moved[6] += 0.2  # its finger
    root = model.nu  # the first object
    moved[root + 2] += 0.01
    turn = torch.tensor([np.cos(0.15), 0.0, 0.0, np.sin(0.15)])  # 0.3 rad about z
    moved[root + 3 : root + 7] = turn
    env = fixed_env(config, moved[None], torch.zeros((1, model.nv)))
    error = mjbatch._tracking_error(env, moved[None], rest)[0]
    expected = torch.zeros(model.nv)
    expected[1], expected[6], expected[root + 2], expected[root + 5] = (
        0.03,
        0.2,
        0.01,
        0.3,
    )
    torch.testing.assert_close(error, expected, atol=1e-6, rtol=0)

    hand = [config.base_pos_rew_scale] * 3 + [config.base_rot_rew_scale] * 3
    hand += [config.joint_rew_scale]
    thing = [config.pos_rew_scale] * 3 + [config.rot_rew_scale] * 3
    layout = hand * len(sides) + thing * len(sides)
    torch.testing.assert_close(env.weight, torch.tensor(layout))


def test_reward_and_terminate(config, sides):
    """The reward is the weighted error norm; an object too far off terminates."""
    qpos, qvel, qpos_ref, qvel_ref = random_states(config)
    env = fixed_env(config, qpos, qvel)
    ref = (qpos_ref, qvel_ref, None, torch.zeros(2), torch.zeros((2, 3)))
    reward, info = mjbatch.get_reward(config, env, ref)
    error = mjbatch._tracking_error(env, qpos, qpos_ref) * env.weight
    expected = -error.norm(dim=1) - config.vel_rew_scale * (qvel - qvel_ref).norm(dim=1)
    torch.testing.assert_close(reward, expected)
    assert set(info) == {"qpos_dist", "qvel_dist", "qpos_rew", "qvel_rew"}
    terminal, _ = mjbatch.get_terminal_reward(config, env, ref)
    torch.testing.assert_close(terminal, config.terminal_rew_scale * reward)

    # an object 0.2 m off is beyond the 0.1 m threshold; 0.05 m is not
    near, far = qpos_ref.repeat(2, 1), qpos_ref.repeat(2, 1)
    near[1, config.nu] += 0.05
    far[1, config.nu] += 0.2
    for states, verdict in ((near, [False, False]), (far, [False, True])):
        env = fixed_env(config, states, torch.zeros((2, config.nv)))
        assert mjbatch.get_terminate(config, env, ref).tolist() == verdict
    if len(sides) == 2:  # an object whose reference is at the origin is not there
        absent = qpos_ref.clone()
        absent[config.nu : config.nu + 3] = 0.0
        env = fixed_env(config, far, torch.zeros((2, config.nv)))
        gone = (absent, qvel_ref, None, torch.zeros(2), torch.zeros((2, 3)))
        assert mjbatch.get_terminate(config, env, gone).tolist() == [False, False]


def test_error_is_kept_for_the_same_state_and_reference_only(config, monkeypatch):
    """The terminate mask reads the reward's error; a new state or row is computed."""
    qpos, qvel, qpos_ref, qvel_ref = random_states(config)
    env = fixed_env(config, qpos, qvel)
    ref = (qpos_ref, qvel_ref, None, torch.zeros(2), torch.zeros((2, 3)))
    plain, calls = mjbatch._tracking_error, []

    def counted(*args):
        calls.append(1)
        return plain(*args)

    monkeypatch.setattr(mjbatch, "_tracking_error", counted)
    reward, _ = mjbatch.get_reward(config, env, ref)
    mask = mjbatch.get_terminate(config, env, ref)
    assert len(calls) == 1
    env.kept = None  # the same answers with nothing kept
    assert torch.equal(mask, mjbatch.get_terminate(config, env, ref))
    assert torch.equal(reward, mjbatch.get_reward(config, env, ref)[0])
    assert len(calls) == 2

    # the worlds move (their state is a live array): computed again
    qpos[:, config.nu] += 0.5
    assert mjbatch.get_terminate(config, env, ref).all()
    assert len(calls) == 3
    # another reference row, also one changed in place: computed again
    shifted = qpos_ref.clone()
    shifted[config.nu] += 0.5
    other = (shifted, qvel_ref, None, torch.zeros(2), torch.zeros((2, 3)))
    assert torch.equal(mjbatch.get_terminate(config, env, other), mask)
    shifted[config.nu] -= 0.5
    assert mjbatch.get_terminate(config, env, other).all()
    assert len(calls) == 5


def test_contact_reward_reads_the_sites(config):
    """Contact reward and traces read the sites by site id."""
    qpos, qvel, qpos_ref, qvel_ref = random_states(config, count=3)
    model = mjbatch.setup_mj_model(config)
    sites = torch.randn((3, model.nsite, 3))
    config.contact_rew_scale, config.contact_site_ids = 1.0, [1, 2]
    env = fixed_env(config, qpos, qvel, sites)
    targets, active = torch.randn((2, 3)), torch.tensor([1.0, 0.0])
    with_contact, _ = mjbatch.get_reward(
        config, env, (qpos_ref, qvel_ref, None, active, targets)
    )
    config.contact_rew_scale = 0.0
    without, _ = mjbatch.get_reward(
        config, env, (qpos_ref, qvel_ref, None, active, targets)
    )
    distance = (sites[:, 1] - targets[0]).norm(dim=1)
    torch.testing.assert_close(without - with_contact, distance)
    config.trace_site_ids = [2, 0]
    torch.testing.assert_close(mjbatch.get_trace(config, env), sites[:, [2, 0]])


def test_rewards_are_the_mjwp_backend_s(config):
    """Error, weights, reward and terminate equal the MJWP backend's functions."""
    wp = pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    from spider.simulators import mjwp

    theirs = mjwp.setup_mj_model(config).opt
    ours = mjbatch.setup_mj_model(config).opt
    for name in ("timestep", "iterations", "ls_iterations", "integrator"):
        assert getattr(ours, name) == getattr(theirs, name), name
    for name in ("o_solref", "o_solimp", "gravity"):
        np.testing.assert_array_equal(getattr(ours, name), getattr(theirs, name))

    qpos, qvel, qpos_ref, qvel_ref = random_states(config)
    model = mjbatch.setup_mj_model(config)
    sites = torch.randn((qpos.shape[0], model.nsite, 3))
    env = fixed_env(config, qpos, qvel, sites)
    warp_env = types.SimpleNamespace(
        data_wp=types.SimpleNamespace(
            qpos=wp.from_torch(qpos.clone()),
            qvel=wp.from_torch(qvel.clone()),
            site_xpos=wp.from_torch(sites.clone()),
        )
    )
    repeated = qpos_ref.repeat(qpos.shape[0], 1)
    torch.testing.assert_close(
        mjbatch._tracking_error(env, qpos, qpos_ref),
        mjwp._diff_qpos(config, qpos, repeated),
    )
    torch.testing.assert_close(env.weight, mjwp._weight_diff_qpos(config))
    targets, active = torch.randn((2, 3)), torch.tensor([1.0, 0.0])
    ref = (qpos_ref, qvel_ref, None, active, targets)
    for scale in (0.0, 1.0):
        config.contact_rew_scale, config.contact_site_ids = scale, [1, 2]
        torch.testing.assert_close(
            mjbatch.get_reward(config, env, ref)[0],
            mjwp.get_reward(config, warp_env, ref)[0],
        )
    for shift in (0.0, 0.05, 0.2):
        for place in range(config.nu, config.nq, 7):
            moved = qpos_ref.clone()
            moved[place] += shift
            ref = (moved, qvel_ref, None, active, targets)
            assert torch.equal(
                mjbatch.get_terminate(config, env, ref),
                mjwp.get_terminate(config, warp_env, ref),
            )


def test_light_overlay_changes_the_budget_only():
    """``+override=[DATASET,light]`` is the dataset's override with half the samples."""
    hydra = pytest.importorskip("hydra")
    folder = Path(spider.ROOT).parent / "examples" / "config"
    with hydra.initialize_config_dir(config_dir=str(folder), version_base=None):
        for dataset in ("gigahand", "oakinkv2", "arcticv2"):
            plain = hydra.compose("mjbatch", overrides=[f"+override={dataset}"])
            light = hydra.compose("mjbatch", overrides=[f"+override=[{dataset},light]"])
            changed = {key for key in plain if plain[key] != light[key]}
            assert changed == {"num_samples"}, dataset
            assert (plain.num_samples, light.num_samples) == (1024, 512)
            assert light.temperature == plain.temperature == 1.0
            assert light.simulator == "mjbatch" and light.device == "cpu"


def test_mjbatch_asks_for_mujoco_4(config):
    """On an older MuJoCo the mjbatch worlds refuse with the reason."""
    if mujoco_4():
        pytest.skip("this MuJoCo is 4.0 or later")
    config.simulator = "mjbatch"
    with pytest.raises(RuntimeError, match=r"MuJoCo 4\.0"):
        mjbatch.setup_env(config, reference(config))


@pytest.mark.parametrize("kind", ["mjbatch", "unisim"])
def test_contact_guidance_is_refused(config, kind):
    """Contact guidance is refused with a message, before an engine is needed."""
    config.simulator, config.contact_guidance = kind, True
    with pytest.raises(NotImplementedError, match="contact guidance"):
        mjbatch.setup_env(config, reference(config))


# --- the worlds: these need MuJoCo 4.0 or later (mjbatch) or UniSim (unisim) ---


@pytest.fixture(params=["mjbatch", "unisim"])
def kind(request):
    """A kind of worlds that can be built here."""
    if not can_build(request.param):
        pytest.skip(f"the {request.param} worlds cannot be built in this environment")
    return request.param


@pytest.fixture
def env(config, kind):
    """An environment on worlds of a kind, closed after the test."""
    config.simulator = kind
    environment = mjbatch.setup_env(config, reference(config))
    yield environment
    mjbatch.close_env(environment)


def plain(model: mujoco.MjModel, qpos, qvel) -> mujoco.MjData:
    """Plain MuJoCo at a state, as a world is after a reset."""
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = qpos, qvel
    mujoco.mj_forward(model, data)
    return data


def after_setup(config: Config, env: mjbatch.WorldsEnv) -> mujoco.MjData:
    """Plain MuJoCo where set-up leaves the stepped world: one step in."""
    qpos_ref, qvel_ref, ctrl_ref = reference(config)[:3]
    data = mujoco.MjData(env.model)
    data.qpos[:], data.qvel[:] = qpos_ref[0].numpy(), qvel_ref[0].numpy()
    data.ctrl[:] = ctrl_ref[0].numpy()
    mujoco.mj_step(env.model, data)
    return data


def rollout_controls(config: Config) -> torch.Tensor:
    """Eight steps of controls that differ between the rollout worlds."""
    generator = torch.Generator().manual_seed(1)
    noise = torch.randn((WORLDS, 8, config.nu), generator=generator)
    return reference(config)[2][5] + 0.05 * noise


def test_worlds_compile_the_scene(config, env):
    """The worlds' model has the scene's names, constants and solver settings."""
    scene = mjbatch.setup_mj_model(config)
    model = env.model
    for name, count in (("joint", "njnt"), ("actuator", "nu"), ("site", "nsite")):
        ours = [getattr(model, name)(i).name for i in range(getattr(model, count))]
        theirs = [getattr(scene, name)(i).name for i in range(getattr(scene, count))]
        assert ours == theirs, name
    names = ("body_mass", "body_inertia", "body_pos", "jnt_range", "dof_armature")
    names += ("actuator_gainprm", "actuator_biasprm", "pair_friction", "site_pos")
    for name in names:
        np.testing.assert_array_equal(getattr(model, name), getattr(scene, name), name)
    for name in ("timestep", "iterations", "ls_iterations", "integrator"):
        assert getattr(model.opt, name) == getattr(scene.opt, name), name
    np.testing.assert_array_equal(model.pair_margin, 0.0)
    assert not several_points_per_pair(model)
    assert env.worlds.count == WORLDS and not env.rollout


def test_stepped_world_is_plain_mujoco(config, env):
    """The stepped world equals plain MuJoCo on its model, bit for bit."""
    qpos_ref, qvel_ref, ctrl_ref = reference(config)[:3]
    data = plain(env.model, qpos_ref[0].numpy(), qvel_ref[0].numpy())
    for step in range(20):  # the first of them is the one set-up takes
        data.ctrl[:] = ctrl_ref[step].numpy()
        mujoco.mj_step(env.model, data)
        if step > 0:
            mjbatch.step_env(config, env, ctrl_ref[step])
        qpos, qvel = mjbatch.get_qpos(config, env), mjbatch.get_qvel(config, env)
        assert qpos.dtype == torch.float64 and qpos.shape == (1, config.nq)
        np.testing.assert_array_equal(qpos[0].numpy(), data.qpos)
        np.testing.assert_array_equal(qvel[0].numpy(), data.qvel)


def test_perturbation_is_a_wrench_on_the_objects(config, env):
    """The perturbation is the wrench the MJWP backend applies to the objects."""
    config.perturb_force, config.perturb_torque = 0.3, 0.002
    data, still = after_setup(config, env), after_setup(config, env)
    control = reference(config)[2][5]
    for _ in range(10):
        mjbatch.step_env(config, env, control)
        data.ctrl[:] = control.numpy()
        data.xfrc_applied[env.object_bodies, :3] = config.perturb_force
        data.xfrc_applied[env.object_bodies, 3:] = config.perturb_torque
        mujoco.mj_step(env.model, data)
    pushed = mjbatch.get_qpos(config, env)[0].numpy()
    np.testing.assert_allclose(pushed, data.qpos, atol=1e-9, rtol=0)
    for _ in range(10):
        still.ctrl[:] = control.numpy()
        mujoco.mj_step(env.model, still)
    assert np.abs(pushed - still.qpos).max() > 1e-4
    config.perturb_force, config.perturb_torque = 0.0, 0.0
    mjbatch.step_env(config, env, control)  # the wrench does not outlast its step
    data.xfrc_applied[:] = 0.0
    mujoco.mj_step(env.model, data)
    after = mjbatch.get_qpos(config, env)[0].numpy()
    np.testing.assert_allclose(after, data.qpos, atol=1e-9, rtol=0)


def test_batch_rollouts_continue_the_stepped_world(config):
    """mjbatch: a rollout goes on from the stepped world's whole state."""
    if not can_build("mjbatch"):
        pytest.skip("the mjbatch worlds cannot be built in this environment")
    config.simulator = "mjbatch"
    env = mjbatch.setup_env(config, reference(config))
    before = mjbatch.save_state(env)
    token = mjbatch.save_env_params(config, env)
    mjbatch.load_env_params(config, env, {"pair_margin": -0.005, "xy_offset": 0.01})
    assert env.rollout
    # plain MuJoCo where the stepped world is, moved and with the group's margins
    data = after_setup(config, env)
    for q, _ in env.roots:
        data.qpos[q : q + 2] += 0.01
    model = copy.copy(env.model)
    model.pair_margin[:] = pair_margins(config, -0.005)
    start = mjbatch.get_qpos(config, env)
    assert start.dtype == torch.float64 and start.shape == (WORLDS, config.nq)
    for world in range(WORLDS):
        np.testing.assert_array_equal(start[world].numpy(), data.qpos)

    controls = rollout_controls(config)
    for step in range(8):
        mjbatch.step_env(config, env, controls[:, step])
        data.ctrl[:] = controls[2, step].numpy()
        mujoco.mj_step(model, data)
    rolled = mjbatch.get_qpos(config, env)
    assert not torch.equal(rolled[0], rolled[1])
    np.testing.assert_array_equal(rolled[2].numpy(), data.qpos)  # warm start and all

    mjbatch.copy_sample_state(config, env, torch.tensor([2]), torch.tensor([4]))
    copied = mjbatch.get_qpos(config, env)
    assert torch.equal(copied[4], rolled[2]) and torch.equal(copied[3], rolled[3])
    same = controls[:, 0].clone()
    same[4] = same[2]
    mjbatch.step_env(config, env, same)  # the whole state was copied
    stepped = mjbatch.get_qpos(config, env)
    assert torch.equal(stepped[4], stepped[2])

    mjbatch.load_state(env, before)
    held = mjbatch.get_qpos(config, env)
    mjbatch.load_env_params(config, env, token)
    assert not env.rollout
    stepped_world = mjbatch.get_qpos(config, env)
    for world in range(WORLDS):
        assert torch.equal(held[world], stepped_world[0])
    np.testing.assert_array_equal(mjbatch.save_state(env), before)  # not touched
    with pytest.raises(ValueError, match="load_env_params"):
        mjbatch.step_env(config, env, controls[:, 0])
    mjbatch.close_env(env)


def test_unisim_rollouts_restart_from_a_reset(config):
    """unisim: a rollout is reset to the stepped world's state in float32."""
    if not can_build("unisim"):
        pytest.skip("the unisim worlds cannot be built in this environment")
    config.simulator = "unisim"
    env = mjbatch.setup_env(config, reference(config))
    before = mjbatch.save_state(env)
    token = mjbatch.save_env_params(config, env)
    mjbatch.load_env_params(config, env, {"pair_margin": -0.005, "xy_offset": 0.01})
    assert env.rollout
    model = env.worlds._active.backend.model  # compiled with the group's margins
    np.testing.assert_array_equal(model.pair_margin, pair_margins(config, -0.005))
    assert not several_points_per_pair(model)
    start = before[0].clone()
    for q, _ in env.roots:
        start[:, q : q + 2] += 0.01
    start = start.to(torch.float32).repeat(WORLDS, 1)
    torch.testing.assert_close(mjbatch.get_qpos(config, env), start, rtol=0, atol=0)

    controls = rollout_controls(config)
    for step in range(8):
        mjbatch.step_env(config, env, controls[:, step])
    rolled = mjbatch.get_qpos(config, env)
    assert not torch.equal(rolled[0], rolled[1])
    # every world is plain MuJoCo on the rollout model from the reset state
    data = plain(model, start[2].numpy(), before[1][0].to(torch.float32).numpy())
    for step in range(8):
        data.ctrl[:] = controls[2, step].numpy()
        mujoco.mj_step(model, data)
    np.testing.assert_array_equal(rolled[2].numpy(), data.qpos.astype(np.float32))

    mjbatch.copy_sample_state(config, env, torch.tensor([2]), torch.tensor([4]))
    copied = mjbatch.get_qpos(config, env)
    torch.testing.assert_close(copied[4], rolled[2], rtol=0, atol=0)
    torch.testing.assert_close(copied[3], rolled[3], rtol=0, atol=0)

    mjbatch.load_state(env, before)
    torch.testing.assert_close(
        mjbatch.get_qpos(config, env),
        before[0].to(torch.float32).repeat(WORLDS, 1),
        rtol=0,
        atol=0,
    )
    mjbatch.load_env_params(config, env, token)
    assert not env.rollout
    for now, then in zip(mjbatch.save_state(env), before, strict=True):
        assert torch.equal(now, then)  # the stepped world was not touched
    with pytest.raises(ValueError, match="load_env_params"):
        mjbatch.step_env(config, env, controls[:, 0])
    mjbatch.close_env(env)


def test_trace_is_where_the_step_left_the_sites(config, env):
    """Traces are MuJoCo's site positions after a step."""
    model = env.model
    config.trace_site_ids = [
        site for site in range(model.nsite) if model.site(site).name.startswith("trace")
    ]
    data = after_setup(config, env)
    control = reference(config)[2][5]
    for _ in range(3):
        mjbatch.step_env(config, env, control)
        data.ctrl[:] = control.numpy()
        mujoco.mj_step(model, data)
    trace = mjbatch.get_trace(config, env)
    assert trace.shape == (1, len(config.trace_site_ids), 3)
    assert trace.dtype == torch.float32
    np.testing.assert_allclose(
        trace[0].numpy(), data.site_xpos[config.trace_site_ids], atol=1e-6, rtol=0
    )


def test_sampling_rolls_out_on_the_worlds(config, env):
    """SPIDER's rollout function runs on the function set and restores the state."""
    rollout = make_rollout_fn(
        mjbatch.step_env,
        mjbatch.save_state,
        mjbatch.load_state,
        mjbatch.get_reward,
        mjbatch.get_terminal_reward,
        mjbatch.get_terminate,
        mjbatch.get_trace,
        mjbatch.save_env_params,
        mjbatch.load_env_params,
        mjbatch.copy_sample_state,
    )
    config.trace_site_ids = [0]
    references = reference(config)
    horizon = 12
    before = mjbatch.get_qpos(config, env), mjbatch.get_qvel(config, env)
    controls = references[2][1 : horizon + 1].repeat(WORLDS, 1, 1)
    controls[1:] += 0.05 * torch.randn(controls[1:].shape)
    ref_slice = tuple(value[1 : horizon + 1] for value in references)
    group = {"pair_margin": -0.005, "xy_offset": -0.005}
    _, rewards, terminate, info = rollout(config, env, controls, ref_slice, group)
    assert rewards.shape == (WORLDS,) and torch.isfinite(rewards).all()
    assert terminate.shape == (WORLDS,)
    assert info["trace"].shape == (WORLDS, horizon, 1, 3)
    assert not env.rollout
    after = mjbatch.get_qpos(config, env), mjbatch.get_qvel(config, env)
    for now, then in zip(after, before, strict=True):
        assert torch.equal(now, then)


def test_runner_writes_what_the_postprocessing_reads(tmp_path, kind):
    """The runner retargets a toy trial and writes the trajectory fields."""
    pytest.importorskip("rerun")  # spider.viewers needs the viewers' packages
    path = Path(spider.ROOT).parent / "examples" / "run_mjbatch.py"
    spec = importlib.util.spec_from_file_location("run_mjbatch", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    sides = ("right",)
    task = tmp_path / "data/processed/toy/hand/right/sink"
    scene = write_scene(task, sides)
    trial = task / "0"
    trial.mkdir()
    qpos, qvel = reference(make_config(scene, sides), steps=30)[:2]
    np.savez(trial / "trajectory_kinematic.npz", qpos=qpos.numpy(), qvel=qvel.numpy())
    (task / "task_info.json").write_text(json.dumps({"ref_dt": 0.02}))
    config = Config(
        dataset_dir=str(tmp_path / "data"),
        dataset_name="toy",
        robot_type="hand",
        embodiment_type="right",
        task="sink",
        simulator=kind,
        device="cpu",
        num_samples=32,  # the optimizer weighs the best tenth: at least two
        max_num_iterations=2,
        horizon=0.2,
        knot_dt=0.1,
        ctrl_dt=0.1,
        max_sim_steps=20,
        show_viewer=False,
        save_video=False,
        use_torch_compile=False,
    )
    errors = runner.main(config)
    assert np.isfinite(errors["obj_pos_err"])
    saved = np.load(trial / f"trajectory_{kind}.npz")
    assert saved["qpos"].shape == (2, 10, 14)
    assert saved["ctrl"].shape == (2, 10, 7)
    assert saved["time"].shape == (2, 10)
    assert (trial / f"config_{kind}.yaml").is_file()
