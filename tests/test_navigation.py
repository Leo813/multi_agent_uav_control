"""Script the real task methods with controlled positions and pre-reset boundaries."""

import math

import pytest
import torch

from test_episode_independence import commands, setup
from uav_control.experiment import resolve
from uav_control.tasks._navigation import GoalConfig, RewardConfig, components


@pytest.mark.parametrize("seconds,dt,steps", [
    (3., .02, 150), (3., .01, 300), (.07, .01, 7), (.3, .1, 3),
    (.1 + .2, .1, 3), (.300001, .1, 4), (.001, .02, 1),
])
def test_minimum_whole_control_intervals(seconds, dt, steps):
    assert GoalConfig(hover_seconds=seconds).required_steps(dt) == steps


@pytest.mark.parametrize("multi", [False, True])
def test_strict_radius_interrupted_streak_and_partial_reset_across_drains(multi):
    task, adapter = setup(multi)
    adapter.reset()
    task.max_episode_length = 1000
    diag = adapter.physical_diagnostics
    task._desired_pos_w.copy_(task.data.root_link_pos_w)
    assert not task.check_count.any()
    a = commands(multi)
    for _ in range(149):
        adapter.step(a)
        assert not task.reset_buf.any()
    assert task.check_count.tolist() == [149, 149]
    d = diag.drain()
    assert d["physical/navigation/hover_seconds_max"] == pytest.approx(2.98)
    assert d["physical/bonus/count"] == 0
    assert "physical/outcome/success/fraction" not in d
    task._desired_pos_w[1, 0] += .25
    adapter.step(a)
    assert task.reset_buf.tolist() == [True, False]
    assert task.check_count.tolist() == [0, 0]
    final = diag.drain()
    assert final["physical/navigation/occupancy_fraction"] == .5
    assert final["physical/bonus/count"] == 1
    assert final["physical/bonus/amount_mean"] == 200
    assert final["physical/outcome/success/count"] == 1
    assert final["physical/navigation/episode_max_hover_seconds_mean"] == 3
    expected = 150 * .4 * (1 - math.tanh(-1.5)) + 200
    assert final["physical/system_reward/episode_return_mean"] == pytest.approx(expected)
    task._desired_pos_w[1, 0] -= .25
    adapter.step(a)
    assert task.check_count.tolist() == [0, 1]
    task.episode_length_buf[0] = task.max_episode_length - 1
    adapter.step(a)
    assert task.check_count.tolist() == [0, 2]
    task.episode_length_buf[1] = task.max_episode_length - 1
    adapter.step(a)
    d = diag.drain()
    assert d["physical/bonus/count"] == 0
    assert d["physical/outcome/timeout_only/count"] == 2
    assert d["physical/navigation/episode_max_hover_seconds_max"] == pytest.approx(2.98)
    assert d["physical/navigation/episode_max_hover_seconds_mean"] == pytest.approx(1.49)


@pytest.mark.parametrize("multi", [False, True])
def test_failure_and_timeout_priority_at_threshold(multi):
    task, adapter = setup(multi)
    adapter.reset()
    task.cfg.goal = GoalConfig(radius=.5, hover_seconds=.02, bonus=18)
    task.hover_steps = task.cfg.goal.required_steps(task.step_dt)
    task._desired_pos_w.copy_(task.data.root_link_pos_w)
    task._desired_pos_w[:, 0] += .4
    task.episode_length_buf[:] = task.max_episode_length - 1
    a = commands(multi)
    (a["Translation"] if multi else a)[0, :2] = torch.tensor([-1., 1.])
    _, raw, term, trunc, _ = task.step(a)
    for agent in ("Translation", "Yaw") if multi else ("policy",):
        assert (term[agent] if multi else term).all()
        assert (trunc[agent] if multi else trunc).all()
        reward = raw[agent] if multi else raw
        assert (reward[1] - reward[0]).item() == pytest.approx(9 if multi else 18)
    d = adapter.physical_diagnostics.drain()
    assert d["physical/termination/goal_occupancy/count"] == 2
    assert d["physical/termination/both/count"] == d["physical/termination/simultaneous/count"] == 2
    assert d["physical/outcome/success/fraction"] == d["physical/outcome/physical_failure/fraction"] == .5
    assert d["physical/outcome/timeout_only/count"] == 0
    assert d["physical/bonus/count"] == 1 and d["physical/bonus/amount_mean"] == 18
    assert d["physical/system_reward/reconstruction_error_max"] < 2e-6


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("distance", [0., .25, 2., 5.])
def test_distance_allocation_and_system_return(multi, distance):
    task, adapter = setup(multi)
    adapter.reset()
    task._desired_pos_w.copy_(task.data.root_link_pos_w)
    task._desired_pos_w[:, 0] += distance
    task.data.root_com_lin_vel_b.fill_(1.)
    task.data.root_com_ang_vel_b.fill_(2.)
    task.last_pos.copy_(task.data.root_link_pos_w)
    task.last_pos[:, 0] -= 1.
    task._thrust[:, 0, 2] = .5
    task._moment[:, 0, 1] = .1
    task.actuators.constrain(task.Forces, task.M)
    task.episode_length_buf[:] = task.max_episode_length
    task.dones(task)
    task.reset_buf = torch.ones(2, dtype=torch.bool)
    raw = task.rewards(task)
    d = adapter.physical_diagnostics.drain()
    navigation = .4 * (1 - math.tanh(.75 * (distance - 2))) + .8 * .02
    velocity = (-.05 * 3 - .01 * 12) * .02
    smoothing = -1.5 * (.5**2 + .1**2) * .02
    expected = navigation + velocity + smoothing
    if multi:
        assert raw["Translation"].tolist() == pytest.approx([navigation + velocity] * 2)
        assert raw["Yaw"].tolist() == pytest.approx([navigation + smoothing] * 2)
    else:
        assert raw.tolist() == pytest.approx([expected] * 2)
    assert d["physical/system_reward/mean"] == pytest.approx(expected)
    assert d["physical/system_reward/episode_return_mean"] == pytest.approx(expected)
    assert d["physical/system_reward/reconstruction_error_max"] < 1e-6


@pytest.mark.parametrize("task", ["SARL", "MARL"])
def test_custom_reward_settings_use_same_terms(task):
    cfg = resolve(task, {"rewards": dict(distance_factor=.5, distance_offset=1., distance_reward_scale=5.,
                                         progress=.3, linear_velocity=-.2, angular_velocity=-.1,
                                         thrust_smoothing=-.5, moment_smoothing=-.25)})
    assert resolve(task, cfg) == cfg
    env, adapter = setup(task == "MARL")
    adapter.reset()
    env.cfg.rewards = RewardConfig(**cfg["rewards"])
    env.goal_distance = torch.full((2,), 1.)
    env.last_pos.copy_(env._desired_pos_w)
    env.data.root_com_lin_vel_b.fill_(1.)
    env.data.root_com_ang_vel_b.fill_(2.)
    env._thrust.fill_(1.)
    env._moment.fill_(1.)
    terms = components(env)
    assert {k: v[0].item() for k, v in terms.items()} == pytest.approx(dict(
        distance_to_goal=.1, encouraging=-.006, lin_vel=-.012, ang_vel=-.024,
        thrust_smoothing=-.01, moment_smoothing=-.015, goal=0.))


@pytest.mark.parametrize("section,values", [
    ("goal", {"radius": 0}), ("goal", {"hover_seconds": -1}), ("goal", {"bonus": True}),
    ("goal", {"terminate_on_success": False}), ("goal", {"bonus": -1}),
    ("rewards", {"distance_offset": float("inf")}), ("rewards", {"distance_factor": 0}),
    ("rewards", {"distance_reward_scale": -1}), ("rewards", {"linear_velocity": .1}),
    ("rewards", {"moment_smoothing": float("nan")}), ("rewards", {"Yaw": {}}),
])
def test_invalid_navigation_settings_before_launch(section, values):
    with pytest.raises(ValueError, match=section):
        resolve("SARL", {section: values})
