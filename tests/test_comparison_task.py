"""Exercise extracted task methods with the existing two-row tensor stand-in."""

from types import SimpleNamespace

import pytest
import torch

from test_episode_independence import commands, setup
from test_motor_forces import DEVICES
from uav_control.controllers import CONTROLLERS, TEAM
from uav_control.experiment import resolve
from uav_control.isaaclab_adapters import IsaacLabMARLAdapter, IsaacLabSARLAdapter
from uav_control.tasks import _comparison, _navigation
from uav_control.tasks._actuation import ControlLimits, decoupled_moments
from uav_control.tasks._wind import WindConfig


def fixture(task, radius=.4, stagger=False):
    native, _ = setup(task != "SARL", stagger=stagger, diagnostics=False)
    cfg = resolve(task, {"preset": "comparison-v1", "goal": {"radius": radius}})
    native.cfg.comparison_controller = task
    native.cfg.goal = _navigation.GoalConfig(**cfg["goal"])
    native.cfg.rewards = _navigation.RewardConfig(**cfg["rewards"])
    native.cfg.wind = WindConfig(**cfg["wind"])
    native.actuators.limits = native.cfg.control = ControlLimits(**cfg["control"])
    native.max_episode_length = 1000
    native.cfg.state_space = 22 if task == "SARL" else 45
    if task != "SARL":
        def state():
            native.obs_dict = native.obs
            return native._get_states()
        native.state = state
    adapter = (IsaacLabSARLAdapter if task == "SARL" else IsaacLabMARLAdapter)(native)
    adapter.enable_physical_diagnostics()
    return native, adapter


def action(task):
    return commands(True) if task != "SARL" else {"policy": commands(False)}


@pytest.mark.parametrize("task", CONTROLLERS)
@pytest.mark.parametrize("stagger", [True, False])
def test_prefix_feedback_age_and_reset(task, stagger):
    native, adapter = fixture(task, stagger=stagger)
    obs = adapter.reset()
    torch.testing.assert_close(obs.states[:, -1], 1 - native.episode_length_buf / 1000)
    assert obs.states.shape == (2, 22 if task == "SARL" else 45)
    assert torch.equal(obs.states[:, :-1], torch.cat(list(obs.observations.values()), 1))
    native.episode_length_buf[:] = torch.tensor([999, 30])
    native._desired_pos_w.copy_(native.data.root_link_pos_w)
    native.data.root_com_ang_vel_b[1] = torch.tensor([1., 2., -3.])
    output = adapter.step(action(task))
    post = output.observations
    assert post.states[:, -1].tolist() == pytest.approx([1., .969])
    for name, local in post.observations.items():
        assert local[:, -1].tolist() == pytest.approx([0., 1 / 150])
        if name != "Yaw":
            assert local[:, -2].tolist() == pytest.approx([.95 / 3.45] * 2)
            motors = local[:, -6:-2]
        else:
            assert local[1, [10, 11, 6]].tolist() == [1., 2., -3.]
            motors = local[:, -5:-1]
        torch.testing.assert_close(motors, native.actuators.applied / .16)
        assert not motors[0].any() and motors[1].any()
    assert torch.equal(post.states[:, :-1], torch.cat(list(post.observations.values()), 1))
    assert adapter.physical_diagnostics.drain()["physical/outcome/timeout_only/count"] == 1


@pytest.mark.parametrize("task", CONTROLLERS)
@pytest.mark.parametrize("radius", [.4, .25])
def test_149_150_interruption_failure_and_precision(task, radius):
    native, adapter = fixture(task, radius)
    adapter.reset()
    native.actuators.constrain(native.Forces, native.M)
    native._desired_pos_w.copy_(native.data.root_link_pos_w)
    native._desired_pos_w[:, 0] = radius
    native.data.root_link_pos_w[:, 0] = 0
    native.check_count.fill_(149)
    native.training_hold.fill_(149)
    term = _navigation.advance(native, torch.zeros(2, dtype=torch.bool))
    assert not term.any() and not native.check_count.any()
    if radius == .4:
        assert not native.training_hold.any()
    else:
        assert (native.training_hold == 150).all()
        native._desired_pos_w[:, 0] = .3
        assert not _navigation.advance(native, torch.zeros(2, dtype=torch.bool)).any()
        assert (native.training_hold > 150).all() and not native.check_count.any()
    native._desired_pos_w[:, 0] = .1
    native.check_count.fill_(148)
    native.training_hold.clamp_min_(148)
    assert not _navigation.advance(native, torch.zeros(2, dtype=torch.bool)).any()
    assert (native.check_count == 149).all()
    native.data.root_link_pos_w[1, 2] = 0
    native._desired_pos_w[1, 2] = 0
    assert _navigation.advance(native, torch.ones(2, dtype=torch.bool)).all()
    assert native.bonus.tolist() == [200., 0.]
    assert native.physical_failure.tolist() == [False, True]
    assert native._get_observations()["policy" if task == "SARL" else "Translation"][0, -1] == 1
    native._reset_idx(torch.tensor([0]))
    assert native.training_hold[0] == 0 and native.training_hold[1] >= 150


@pytest.mark.parametrize("task", CONTROLLERS)
def test_actual_reward_history_and_intervention(task):
    native, adapter = fixture(task)
    adapter.reset()
    inputs = action(task)
    first = inputs["Translation" if task != "SARL" else "policy"]
    first[:, 0] = .5
    first[:, 1] = 1
    native._pre_physics_step(inputs["policy"] if task == "SARL" else inputs)
    native.data.root_link_pos_w[:, 0] += .1
    _navigation.advance(native, torch.zeros(2, dtype=torch.bool))
    native.Forces.copy_(native.actuators.applied)
    native.Forces[:, 2] += .04
    terms = _navigation.components(native)
    for key in ("thrust_smoothing", "moment_smoothing_xy", "moment_smoothing_z", "time_penalty"):
        assert not terms[key].any()
    torch.testing.assert_close(terms["motor_violation"], torch.full((2,), -.625))
    torch.testing.assert_close(terms["encouraging"], torch.ones(2))
    torch.testing.assert_close(terms["distance_to_goal"], -.4 * torch.tanh(.75 * native.goal_distance))
    if task != "SARL":
        t, y = _navigation.split_rewards(terms, task)
        for agent in (t, y):
            torch.testing.assert_close(agent["motor_violation"], terms["motor_violation"] * (1 if task == TEAM else .5))
    native.data.root_com_ang_vel_b.fill_(5.)
    native._pre_physics_step(inputs["policy"] if task == "SARL" else inputs)
    assert not _comparison.smooth(native)["moment_smoothing_xy"].any()
    first[:, 1] = 0
    if task == "SARL":
        first[:, 3] = 1
    else:
        inputs["Yaw"].fill_(1)
    native._pre_physics_step(inputs["policy"] if task == "SARL" else inputs)
    for value in _comparison.smooth(native).values():
        torch.testing.assert_close(value, torch.full((2,), -.002))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_one_axis_delta_and_gyro_exclusion(device, axis):
    c = ControlLimits()
    omega = torch.tensor([[3., -6., 8.]], device=device)
    roll = torch.zeros(1, 4, device=device)
    yaw = torch.zeros(1, 1, device=device)
    if axis == 2:
        yaw.fill_(1)
    else:
        roll[0, 1 + axis] = 1.
    moment, gyro, command = decoupled_moments(roll, yaw, torch.eye(3, device=device)[None], omega,
                                               c, return_command=True)
    torch.testing.assert_close(moment[:, :2], command[:, :2] + gyro)
    task = SimpleNamespace(command=command, previous_command=torch.zeros_like(command), step_dt=.02,
                           cfg=SimpleNamespace(control=c, rewards=SimpleNamespace(moment_smoothing=-.1)))
    xy, z = _comparison.smooth(task).values()
    assert xy.item() == pytest.approx(-.002 if axis != 2 else 0)
    assert z.item() == pytest.approx(-.002 if axis == 2 else 0)


@pytest.mark.parametrize("task", CONTROLLERS[1:])
def test_exact_allocation(task):
    terms = dict(distance_to_goal=-3., encouraging=1., goal=200., failure_penalty=0., time_penalty=0.,
                 motor_violation=0., lin_vel=-1., ang_vel_xy=-.5, thrust_smoothing=-1., moment_smoothing_xy=-.5,
                 ang_vel_z=-.5, moment_smoothing_z=-.5)
    translation, yaw = _comparison.route(terms, task)
    assert sum(terms.values()) == 194
    t, y = sum(translation.values()), sum(yaw.values())
    if task == TEAM:
        assert t == y == 194
    else:
        assert (t, y) == (95, 97)
        assert t + y - (-2) == sum(terms.values())


@pytest.mark.parametrize("task", CONTROLLERS)
def test_arrival_and_component_diagnostics(task):
    native, adapter = fixture(task)
    adapter.reset()
    native._desired_pos_w.copy_(native.data.root_link_pos_w)
    native._desired_pos_w[1, 0] += 1.
    diag = adapter.physical_diagnostics
    diag.reset(torch.arange(2), native._desired_pos_w, native.data.root_link_pos_w)
    adapter.step(action(task))
    assert "approach/all/completed" not in diag.drain()
    native.check_count[0] = 149
    native.episode_length_buf[1] = 999
    result = adapter.step(action(task))
    d = diag.drain()
    assert d["approach/all/completed"] == 2
    assert d["approach/all/start_inside"] == d["approach/all/arrived"] == 1
    assert d["approach/all/entry_s_mean"] == d["approach/all/post_entry_rms_m_mean"] == 0.
    assert d["approach/all/hold25_partial_s_mean"] == pytest.approx(.02)
    assert d["approach/sector0/completed"] == 2
    assert d["physical/control/applied_violations"] == 0
    assert d["physical/system_reward/reconstruction_error_max"] < 1e-4
    if task not in ("SARL", TEAM):
        assert d["components/system/success/goal/episode_return_mean"] == 200
        assert d["returns/system/timeout_only/episode_return_mean"] == pytest.approx(
            d["physical/outcome/timeout_only/return_mean"])
    for a in (["team"] if task == TEAM else result.rewards):
        assert d[f"components/{a}/success/goal/episode_return_mean"] == (200 if a in ("team", "policy") else 100)
        assert d[f"returns/{a}/timeout_only/episode_return_mean"] < 0
    assert d["physical/outcome/success/count"] == d["physical/outcome/timeout_only/count"] == 1


@pytest.mark.parametrize("task", CONTROLLERS)
def test_precision_continuation_and_arrival_failures(task):
    native, adapter = fixture(task, .25)
    adapter.reset()
    native._desired_pos_w.copy_(native.data.root_link_pos_w)
    native._desired_pos_w[:, 1] += torch.tensor([.3, -1.])
    diag = adapter.physical_diagnostics
    diag.reset(torch.arange(2), native._desired_pos_w, native.data.root_link_pos_w)
    native.training_hold[0] = 149
    post = adapter.step(action(task))
    assert not any(t.any() for t in post.terminated.values())
    assert all(o[0, -1] == 1 for o in post.observations.observations.values())
    native._desired_pos_w[0, 1] -= .2
    adapter.step(action(task))
    native.data.root_link_pos_w[:, 2] = 0.
    adapter.step(action(task))
    d = diag.drain()
    assert d["approach/sector2/failure_after_entry"] == d["approach/sector6/failure_before_entry"] == 1
    assert d["approach/all/entry_s_mean"] == pytest.approx(.04)
    assert d["approach/all/post_entry_s_mean"] == pytest.approx(.04)
    assert d["approach/all/hold25_s_mean"] == pytest.approx(.01)
    assert "approach/all/hold25_partial_s_mean" not in d
