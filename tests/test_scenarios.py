"""Scenario resolution, device sampling and the two native reset paths."""

import json
import math
import random

import pytest
import torch

from test_episode_independence import commands, setup
from test_motor_forces import DEVICES
from test_workflow import assert_tree_equal, clone_tree, learning_state, make_learner
from uav_control.experiment import read_config, resolve
from uav_control.tasks._scenario import ScenarioConfig
from uav_control.training import Trainer


START = (.5, -.25, 1.25)
FIXED = dict(mode="fixed", start_position=START, goal_position=(-1., 2., 2.5))
BOX = dict(mode="uniform_box", start_position=START, goal_x_range=(-2., 2.), goal_y_range=(1., 3.),
           goal_z_range=(.75, 1.75))
RADIAL = dict(mode="radial", start_position=START, horizontal_distance_range=(.5, 2.), goal_z_range=(1.5, 2.))


@pytest.mark.parametrize("task", ["SARL", "MARL"])
@pytest.mark.parametrize("scenario", [FIXED, BOX, RADIAL])
def test_resolved_scenario_round_trip_and_legacy_defaults(task, scenario, tmp_path):
    baseline = dict(mode="fixed", start_position=(0., 0., 1.), goal_position=(1., 0., 1.))
    state = torch.get_rng_state()
    assert resolve(task, {"runtime": {"seed": 4}})["scenario"] == baseline
    assert resolve(task, {"scenario": {}})["scenario"] == baseline
    resolved = resolve(task, {"scenario": scenario})
    assert resolved["scenario"] == scenario
    path = tmp_path / "config.json"
    path.write_text(json.dumps(resolved))
    assert resolve(task, read_config(path)) == resolved
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize("scenario", [
    None, [], {"mode": "other"}, {"mode": []}, {"velocity": [0, 0, 0]},
    {"start_position": [0, 1]}, {"goal_position": [0, 0, 1, 0]}, {"goal_position": None},
    {"start_position": [False, 0, 1]}, {"start_position": ["1", 0, 1]},
    {"goal_position": [math.nan, 0, 1]}, {"start_position": [0, math.inf, 1]},
    {"goal_position": [1e40, 0, 1]}, {"goal_position": [0, 0, .04]},
    {"start_position": [0, 0, 3.51]}, {"goal_z_range": [1, 1]},
    {"mode": "uniform_box"}, {"mode": "radial", "goal_z_range": [1, 1]},
    dict(BOX, goal_position=[1, 0, 1]), dict(BOX, horizontal_distance_range=None),
    dict(BOX, goal_x_range=[1]), dict(BOX, goal_y_range=[2, 1]), dict(BOX, goal_z_range=[0, 1]),
    dict(BOX, goal_y_range=[-3e38, 3e38]), dict(BOX, goal_x_range=[0, math.inf]),
    dict(RADIAL, goal_x_range=[1, 2]), dict(RADIAL, horizontal_distance_range=[-.1, 1]),
    dict(RADIAL, horizontal_distance_range=[2, 1]), dict(RADIAL, goal_z_range=[1, 4]),
    dict(RADIAL, horizontal_distance_range=[0, True]), dict(RADIAL, goal_z_range=[2, 1]),
])
def test_invalid_scenarios(scenario):
    with pytest.raises(ValueError, match="scenario"):
        resolve("MARL", {"scenario": scenario})


def test_altitudes_follow_resolved_inclusive_control_limits():
    control = dict(min_altitude=1.25, max_altitude=4.)
    for scenario in ({}, BOX, dict(FIXED, goal_position=[0, 0, 4.1])):
        with pytest.raises(ValueError, match="altitude"):
            resolve("SARL", dict(control=control, scenario=scenario))
    scenario = dict(RADIAL, goal_z_range=(1.25, 4.))
    assert resolve("SARL", dict(control=control, scenario=scenario))["scenario"] == scenario


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scenario", [BOX, RADIAL])
def test_independent_uniform_draws_and_local_geometry(scenario, device, dtype):
    config = ScenarioConfig(**scenario)
    origins = torch.tensor([3., -4., .5], dtype=dtype, device=device).repeat(256, 1)
    starts = torch.empty_like(origins)
    torch.manual_seed(91)
    goals = config.place(origins, starts)
    torch.testing.assert_close(starts - origins, origins.new_tensor(START).expand_as(origins))
    local = goals - origins
    assert local.unique(dim=0).size(0) == len(origins)
    # Reconstruct every sample independently from three uniform unit draws per row.
    torch.manual_seed(91)
    u, v, w = [torch.rand(len(origins), device=device, dtype=dtype) for _ in range(3)]
    if config.mode == "radial":
        radius, angle = .5 + 1.5 * u, math.tau * v
        xy = (goals - starts)[:, :2].norm(dim=1)
        assert xy.min() >= .5 and xy.max() <= 2.
        expected = (START[0] + radius * angle.cos(), START[1] + radius * angle.sin(), 1.5 + .5 * w)
    else:
        expected = (-2. + 4. * u, 1. + 2. * v, .75 + w)
        for axis, bounds in enumerate((config.goal_x_range, config.goal_y_range, config.goal_z_range)):
            assert local[:, axis].min() >= bounds[0] and local[:, axis].max() <= bounds[1]
    torch.testing.assert_close(local, torch.stack(expected, dim=1))


@pytest.mark.parametrize("scenario", [
    dict(BOX, goal_x_range=(.5, .5), goal_y_range=(-.25, -.25), goal_z_range=(1.25, 1.25)),
    dict(RADIAL, horizontal_distance_range=(0., 0.), goal_z_range=(1.25, 1.25)),
])
def test_hover_is_not_filtered(scenario):
    origins = torch.zeros(8, 3)
    starts = torch.empty_like(origins)
    assert torch.equal(ScenarioConfig(**scenario).place(origins, starts), starts)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("scenario", [FIXED, BOX, RADIAL])
def test_partial_reset_repeatability_and_actual_initial_distances(multi, scenario):
    task, adapter = setup(multi)
    task.cfg.scenario = ScenarioConfig(**scenario)
    runs = []
    for _ in range(2):
        torch.manual_seed(57)
        adapter.reset()
        origins = task.scene.env_origins
        position = task.data.root_link_pos_w
        assert torch.equal(position - origins, torch.tensor([START] * 2))
        initial = task._desired_pos_w.clone()
        if scenario == FIXED:
            assert torch.equal(initial - origins, torch.tensor([FIXED["goal_position"]] * 2))
        task.episode_length_buf[1] = task.max_episode_length - 1
        adapter.step(commands(multi))
        metrics = adapter.physical_diagnostics.drain()
        assert metrics["physical/navigation/starts"] == 2
        assert metrics["physical/navigation/initial_distance_mean"] == pytest.approx(
            (initial - position).norm(dim=1).mean().item())
        assert task.episode_length_buf.tolist() == [1, 0]
        goals = task._desired_pos_w.clone()
        assert torch.equal(goals[0], initial[0])
        assert torch.equal(goals[1], initial[1]) == (scenario == FIXED)
        adapter.step(commands(multi))
        metrics = adapter.physical_diagnostics.drain()
        assert metrics["physical/navigation/starts"] == 1
        assert metrics["physical/navigation/initial_distance_mean"] == pytest.approx(
            (goals[1] - position[1]).norm().item())
        runs.append((initial, goals, torch.get_rng_state()))
    assert_tree_equal(*runs)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("scenario", [BOX, RADIAL])
def test_random_goals_and_learning_state_are_independent_of_diagnostics(multi, scenario):
    runs = []
    for enabled in (False, True):
        learner = make_learner(multi, shuffle=True)
        task, adapter = setup(multi, diagnostics=enabled)
        task.cfg.scenario = ScenarioConfig(**scenario)
        task.max_episode_length = 3
        with Trainer(learner, adapter) as trainer:
            records = trainer.run(2)
        if enabled:
            for record in records:
                assert record.pop("diagnostics")["physical/completed_episodes"] >= 2
        runs.append((records, task._desired_pos_w.clone(), clone_tree(learning_state(learner)),
                     torch.get_rng_state(), random.getstate()))
    assert_tree_equal(*runs)
