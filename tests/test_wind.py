"""Wind assignment, stationary statistics and native control/observation ordering."""

import json
import math
import random

import pytest
import torch

from test_episode_independence import commands, setup
from test_motor_forces import DEVICES
from test_workflow import assert_tree_equal, clone_tree, learning_state, make_learner
from uav_control.experiment import read_config, resolve
from uav_control.tasks._wind import WindConfig, WindState
from uav_control.training import Trainer


FIXED = dict(mode="constant", assignment="fixed_vector", vector=[1., -2., .5])
EIGHT = dict(mode="constant", assignment="eight_directions", speed_range=[2., 2.])
RANDOM = dict(mode="constant", assignment="random_direction", speed_range=[.5, 2.5])
GAUSSIAN = dict(RANDOM, mode="gaussian", sigma=[.2, .4, .1], correlation_time=.1)


def make_state(config, n, device="cpu", dt=.02):
    return WindState(torch.zeros(n, 3, device=device), WindConfig(**config), dt)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("speed", [0., .5, 1.5])
def test_noise_free_navigation_endpoints(multi, speed):
    torch.manual_seed(91)
    config = dict(RANDOM, speed_range=[0., speed]) if speed else {}
    task, adapter = native(multi, dict(config, force_observation_std=0.))
    adapter.reset()
    initial = task.wind_vel.clone()
    assert (initial[:, 2] == 0).all() and initial.norm(dim=1).max() <= speed
    if speed:
        assert not torch.equal(initial[0], initial[1])
    for vx in (1., 2.):
        task.data.root_com_lin_vel_b[:, 0] = vx
        adapter.step(commands(multi))
        assert torch.equal(initial, task.wind_vel) and not task.wind_state.delta.any()
        torch.testing.assert_close(task.external_forces, .01 * (initial - task.data.root_com_lin_vel_b))
        for agent, obs in task.obs.items():
            assert torch.equal(obs[:, 7:10] if agent == "Yaw" else obs[:, -7:-4], task.external_forces)
    task.episode_length_buf[0] = task.max_episode_length - 1
    adapter.step(commands(multi))
    assert torch.equal(initial[1], task.wind_vel[1])
    if speed:
        assert not torch.equal(initial[0], task.wind_vel[0])
    adapter.close()


def native(multi, config, diagnostics=True):
    task, adapter = setup(multi, diagnostics=diagnostics)
    task.cfg.wind = WindConfig(**config)
    task.wind_state = WindState(task.wind_vel, task.cfg.wind, task.step_dt)
    return task, adapter


@pytest.mark.parametrize("wind", [{}, FIXED, EIGHT, RANDOM, GAUSSIAN,
                                  dict(EIGHT, mode="gaussian", sigma=.25, correlation_time=0)])
def test_effective_config_round_trip_both_architectures(tmp_path, wind):
    baseline = {"mode": "zero", "force_observation_std": .003}
    rng = torch.get_rng_state()
    for task in ("SARL", "MARL"):
        assert resolve(task, {"scenario": {"mode": "fixed"}})["wind"] == baseline
        cfg = resolve(task, {"wind": wind})
        assert cfg["wind"].keys() == baseline.keys() | wind.keys()
        assert cfg["wind"]["force_observation_std"] == .003
        if wind.get("sigma") == .25:
            assert cfg["wind"]["sigma"] == (.25,) * 3
        path = tmp_path / "config.json"
        path.write_text(json.dumps(cfg))
        assert resolve(task, read_config(path)) == cfg
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("wind", [
    None, [], {"mode": "gust"}, {"mode": []}, {"assignment": "random_direction"},
    {"speed_range": [1, 2]}, {"vector": [0, 0, 0]}, {"sigma": 0}, {"mode": "constant"},
    {"mode": "constant", "assignment": "fixed_vector"}, {"mode": "gaussian", "assignment": "random_direction"},
    {"force_observation_std": -.1}, {"force_observation_std": True}, {"force_observation_std": math.inf},
    dict(FIXED, vector=[1, 2]), dict(FIXED, vector=[1, math.nan, 0]), dict(FIXED, vector=[1e40, 0, 0]),
    dict(FIXED, vector=[1, "0", 0]), dict(FIXED, vector=None), dict(FIXED, speed_range=[1, 2]),
    dict(EIGHT, vector=[1, 2, 3]), dict(EIGHT, speed_range=[-.1, 2]), dict(RANDOM, speed_range=[2, 1]),
    dict(RANDOM, speed_range=[0, False]), dict(RANDOM, speed_range=[1]), dict(RANDOM, assignment="bad"),
    dict(RANDOM, correlation_time=1), dict(RANDOM, mode="gaussian", sigma=1),
    dict(RANDOM, mode="gaussian", correlation_time=1), dict(GAUSSIAN, sigma=[1, -1, 0]),
    dict(GAUSSIAN, sigma=-.1), dict(GAUSSIAN, sigma=[.5]), dict(GAUSSIAN, sigma=math.inf),
    dict(GAUSSIAN, correlation_time=-.1), dict(GAUSSIAN, correlation_time=math.nan), dict(GAUSSIAN, clip=2),
])
def test_invalid_wind_config(wind):
    with pytest.raises(ValueError, match="wind"):
        resolve("SARL", {"wind": wind})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config", [{}, FIXED, dict(FIXED, mode="gaussian", sigma=0., correlation_time=.5)])
def test_deterministic_winds_consume_no_rng(device, config):
    state = torch.cuda.get_rng_state if device == "cuda" else torch.get_rng_state
    before = state()
    w = make_state(config, 7, device)
    w.reset(torch.arange(7, device=device))
    w.advance()
    expected = w.actual.new_tensor(config.get("vector", [0., 0., 0.])).expand_as(w.actual)
    assert torch.equal(w.actual, expected) and torch.equal(w.mean, expected)
    assert not w.delta.any() and torch.equal(before, state())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config", [EIGHT, dict(EIGHT, speed_range=[.5, 2.5]), RANDOM])
def test_horizontal_assignment_statistics(device, config):
    torch.manual_seed(813)
    n = 4096
    w = make_state(config, n, device)
    w.reset(torch.arange(n, device=device))
    x, y, z = w.actual.double().T
    assert not z.any()
    speed = torch.hypot(x, y)
    angle = torch.atan2(y, x) * (4 / math.pi)
    if config["assignment"] == "eight_directions":
        torch.testing.assert_close(angle, angle.round(), atol=1e-6, rtol=0)
    else:
        assert (angle - angle.round()).abs().mean() > .2
    if config == EIGHT:
        torch.testing.assert_close(speed, torch.full_like(speed, 2.))
    else:
        assert .5 - 1e-6 <= speed.min() and speed.max() <= 2.5 + 1e-6
        # Six standard errors for U[.5, 2.5] and its correlation with direction.
        assert abs(speed.mean() - 1.5) < 6 * 2 / math.sqrt(12 * n)
        for axis in (x, y):
            assert abs(torch.corrcoef(torch.stack((speed, axis / speed)))[0, 1]) < 6 / math.sqrt(n)
        speed_counts = torch.histc(speed, bins=8, min=.5, max=2.5)
        assert (speed_counts - n / 8).abs().max() < 6 * math.sqrt(n * 7 / 64)
    # Each angular bin has marginal count Binomial(n, 1/8).
    counts = torch.bincount(angle.round().long() % 8, minlength=8)
    assert (counts - n / 8).abs().max() < 6 * math.sqrt(n * 7 / 64)
    assert counts.unique().numel() > 1
    before = w.actual.clone()
    for _ in range(3):
        w.advance()
    assert torch.equal(w.actual, before)


@pytest.mark.parametrize("config", [EIGHT, RANDOM])
def test_zero_sigma_matches_constant_assignment_and_rng(config):
    runs = []
    for settings in (config, dict(config, mode="gaussian", sigma=[0., 0., 0.], correlation_time=.1)):
        torch.manual_seed(90)
        w = make_state(settings, 12)
        w.reset(torch.arange(12))
        w.advance()
        w.reset(torch.tensor([1, 7, 3]))
        w.advance()
        runs.append((w.actual, torch.get_rng_state()))
    assert_tree_equal(*runs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dt,tau", [(.01, .1), (.04, .1), (.02, 0.)])
def test_stationary_gaussian_and_lag_correlations(device, dt, tau):
    # Each column uses independent rows at one instant, never pooled autocorrelated time samples.
    torch.manual_seed(825)
    n = 4096
    w = make_state(dict(GAUSSIAN, correlation_time=tau), n, device, dt)
    w.reset(torch.arange(n, device=device))
    sigma = w.delta.new_tensor(GAUSSIAN["sigma"]).double()
    initial = w.delta.double() / sigma
    mean = w.mean.clone()
    for lag in range(4):
        if lag:
            w.advance()
        assert torch.equal(mean, w.mean)
        torch.testing.assert_close(w.actual, mean + w.delta)
        current = w.delta.double() / sigma
        # Six standard errors for normal means and unbiased sample variances.
        assert current.mean(0).abs().max() < 6 / math.sqrt(n)
        assert (current.var(0) - 1).abs().max() < 6 * math.sqrt(2 / (n - 1))
        assert (torch.corrcoef(current.T) - torch.eye(3, device=device)).abs().max() < 6 / math.sqrt(n)
        if lag:
            target = math.exp(-lag * dt / tau) if tau else 0.
            corr = torch.corrcoef(torch.cat((initial, current), dim=1).T).diagonal(offset=3)
            # Fisher z transform has approximate standard error 1/sqrt(n-3).
            assert (corr.atanh() - math.atanh(target)).abs().max() < 6 / math.sqrt(n - 3)


@pytest.mark.parametrize("config", [EIGHT, RANDOM, GAUSSIAN, dict(EIGHT, mode="gaussian", sigma=[.1, .2, 0],
                                                                correlation_time=.02)])
def test_seeded_sequence_and_partial_reset_isolation(config):
    def run():
        torch.manual_seed(17)
        w = make_state(config, 12)
        w.reset(torch.arange(12))
        w.advance()
        buffers = (w.actual, w.mean, w.delta)
        before = clone_tree(buffers)
        w.reset(torch.arange(0, 12, 2))
        for current, previous in zip(buffers, before):
            assert torch.equal(current[1::2], previous[1::2])
        assert not torch.equal(w.mean[::2], before[1][::2])
        if config["mode"] == "gaussian":
            assert not torch.equal(w.delta[::2], before[2][::2])
        if config["assignment"] == "eight_directions":
            assert not w.actual[:, 2].any()
        after = clone_tree(buffers)
        w.advance()
        return before, after, buffers, torch.get_rng_state()
    assert_tree_equal(run(), run())


@pytest.mark.parametrize("multi", [False, True])
def test_reset_force_body_frame_and_applied_diagnostics(multi):
    task, adapter = native(multi, dict(FIXED, force_observation_std=0.))
    adapter.reset()
    for agent, obs in task.obs.items():
        force = obs[:, 7:10] if agent == "Yaw" else obs[:, -7:-4]
        torch.testing.assert_close(force, .01 * task.wind_vel)
    # +90 degree yaw sends world (1,-2,.5) to body (-2,-1,.5).
    task.data.root_link_quat_w[:] = torch.tensor([.5**.5, 0., 0., .5**.5])
    task.data.root_com_lin_vel_b[:] = torch.tensor([.25, -.5, .75])
    task.episode_length_buf[0] = task.max_episode_length - 1
    adapter.step(commands(multi))
    drag = -.01 * torch.tensor([2.25, .5, .25])
    assert task.reset_buf.tolist() == [True, False]
    for agent, obs in task.obs.items():
        force = obs[:, 7:10] if agent == "Yaw" else obs[:, -7:-4]
        torch.testing.assert_close(force[0], .01 * task.wind_vel[0])
        torch.testing.assert_close(force[1], drag)
    metrics = adapter.physical_diagnostics.drain()
    for key in ("wind_speed_mean", "wind_speed_max", "mean_wind_norm_mean"):
        assert metrics["physical/disturbance/" + key] == pytest.approx(math.sqrt(5.25))
    assert metrics["physical/disturbance/fluctuation_norm_mean"] == 0
    assert metrics["physical/disturbance/external_force_norm_mean"] == pytest.approx(drag.norm().item())


@pytest.mark.parametrize("multi", [False, True])
def test_noise_changes_only_measurements_for_identical_commands(multi):
    runs = []
    for std in (0., .03):
        task, adapter = native(multi, dict(GAUSSIAN, force_observation_std=std))
        torch.manual_seed(41)
        adapter.reset()
        samples = []
        for _ in range(4):
            adapter.step(commands(multi))
            values = [obs[:, 7:10] if a == "Yaw" else obs[:, -7:-4] for a, obs in task.obs.items()]
            assert all(torch.equal(v, values[0]) for v in values)
            assert torch.equal(values[0], task.external_forces) == (std == 0)
            samples.append(clone_tree((task.wind_vel, task.external_forces, task.actuators.wrench)))
        runs.append((samples, adapter.physical_diagnostics.drain(), torch.get_rng_state()))
    assert_tree_equal(*runs)


@pytest.mark.parametrize("multi", [False, True])
def test_diagnostics_preserve_gaussian_trajectory_learning_and_rng(multi):
    runs = []
    for enabled in (False, True):
        learner = make_learner(multi, shuffle=True)
        task, adapter = native(multi, GAUSSIAN, diagnostics=enabled)
        task.max_episode_length = 3
        with Trainer(learner, adapter) as trainer:
            records = trainer.run(2)
        if enabled:
            for record in records:
                d = record.pop("diagnostics")
                assert d["physical/completed_episodes"] >= 2
                assert d["physical/disturbance/fluctuation_norm_mean"] > 0
        runs.append((records, task.wind_vel, task.wind_state.mean, task.wind_state.delta,
                     clone_tree(learning_state(learner)), torch.get_rng_state(), random.getstate()))
    assert_tree_equal(*runs)
