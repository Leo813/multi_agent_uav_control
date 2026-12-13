"""Profile defaults, exact legacy routing and refined pre-reset accounting."""

from dataclasses import asdict
import json
import math
import random
from types import SimpleNamespace

import pytest
import torch

from test_episode_independence import commands, setup
from test_motor_forces import DEVICES
from test_workflow import assert_tree_equal, clone_tree, learning_state, make_learner
from uav_control.experiment import resolve
from uav_control.tasks._navigation import RewardConfig, components, split_rewards
from uav_control.training import Trainer


@pytest.mark.parametrize("task", ["SARL", "MARL"])
@pytest.mark.parametrize("profile", ["legacy", "refined"])
def test_profile_defaults_and_explicit_overrides(task, profile):
    rng = torch.get_rng_state()
    legacy = resolve(task, {"rewards": {"distance_factor": .75}})
    assert legacy["rewards"] == asdict(RewardConfig(profile="legacy"))
    cfg = resolve(task, {"rewards": {"profile": profile}})
    values = cfg["rewards"]
    expected = (2., .8, 0., 0.) if profile == "legacy" else (0., 10., -1., -100.)
    assert tuple(values[k] for k in ("distance_offset", "progress", "time_penalty", "failure_penalty")) == expected
    for k in ("linear_velocity", "angular_velocity", "thrust_smoothing", "moment_smoothing",
              "distance_reward_scale", "distance_factor"):
        assert values[k] == legacy["rewards"][k]
    assert resolve(task, json.loads(json.dumps(cfg))) == cfg
    custom = dict(profile=profile, distance_offset=0., progress=0., time_penalty=0., failure_penalty=0.)
    assert resolve(task, {"rewards": custom})["rewards"].items() >= custom.items()
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("rewards", [
    {"profile": "unknown"}, {"profile": []}, {"profile": None}, {"progress": None},
    {"time_penalty": -1}, {"failure_penalty": -100}, {"profile": "refined", "failure_penalty": .1},
    {"profile": "refined", "time_penalty": .1}, {"profile": "refined", "failure_penalty": False},
    {"profile": "refined", "time_penalty": -math.inf}, {"profile": "refined", "progress": -1},
    {"profile": "refined", "distance_offset": -1}, {"profile": "refined", "failure_penalty": math.nan},
])
def test_reject_invalid_reward_settings(rewards):
    with pytest.raises(ValueError, match="rewards"):
        resolve("MARL", {"rewards": rewards})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("offset", [0., .37, 2.])
@pytest.mark.parametrize("dt", [.01, .02, .04])
def test_refined_distance_bounds_and_progress_units(device, offset, dt):
    cfg = RewardConfig(profile="refined", distance_factor=.71, distance_offset=offset,
                       time_penalty=-2.5, failure_penalty=-45.)
    d = torch.tensor([0., 1e-7, .25, 1., 2., 50.], device=device)
    delta = d.new_tensor([.5, 0., -.25, .25, -1., 0.])
    zero = d.new_zeros(len(d), 3)
    previous = zero.clone()
    previous[:, 0] = d + delta
    data = SimpleNamespace(root_com_lin_vel_b=zero, root_com_ang_vel_b=zero)
    task = SimpleNamespace(cfg=SimpleNamespace(rewards=cfg), step_dt=dt, _robot=SimpleNamespace(data=data),
                           goal_distance=d, _desired_pos_w=zero, last_pos=previous, bonus=zero[:, 0],
                           physical_failure=d == 1., _thrust=zero[:, None], _moment=zero[:, None],
                           last_thrust=zero[:, 0], last_moment=zero)
    terms = components(task)
    distance = terms["distance_to_goal"]
    reference = 20 * dt * (math.tanh(-.71 * offset) - torch.tanh(.71 * (d.double() - offset)))
    torch.testing.assert_close(distance, reference.float(), atol=2e-7, rtol=1e-6)
    assert distance[0] == 0 and (distance <= 0).all() and (distance >= -40 * dt).all()
    assert (distance.diff() <= 0).all()
    torch.testing.assert_close(terms["encouraging"], 10 * delta)
    torch.testing.assert_close(terms["time_penalty"], torch.full_like(d, -2.5 * dt))
    torch.testing.assert_close(terms["failure_penalty"], -45. * (d == 1.))


def test_legacy_order_and_values_are_unchanged():
    task, adapter = setup(False)
    adapter.reset()
    task.last_pos.copy_(task.data.root_link_pos_w)
    task.last_pos[:, 0] -= .5
    task.goal_distance = torch.tensor([.125, 2.])
    terms = components(task)
    assert tuple(terms) == ("lin_vel", "ang_vel", "distance_to_goal", "encouraging",
                            "thrust_smoothing", "moment_smoothing", "goal")
    assert torch.equal(terms["encouraging"], .8 * (1.5 - task.goal_distance) * .02)
    assert torch.equal(terms["distance_to_goal"], (1 - torch.tanh(.75 * (task.goal_distance - 2))) * 20 * .02)
    translation, yaw = split_rewards(terms)
    assert tuple(translation) == ("lin_vel", "ang_vel", "distance_to_goal", "encouraging", "goal")
    assert tuple(yaw) == ("distance_to_goal", "encouraging", "thrust_smoothing", "moment_smoothing", "goal")


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("threshold,timeout", [(True, False), (False, True), (True, True)])
def test_failure_precedence_and_terminal_allocation(multi, threshold, timeout):
    task, adapter = setup(multi)
    task.cfg.rewards = RewardConfig(profile="refined")
    adapter.reset()
    if threshold:
        task._desired_pos_w.copy_(task.data.root_link_pos_w)
        task.check_count[:] = task.hover_steps - 1
    if timeout:
        task.episode_length_buf[:] = task.max_episode_length - 1
    actions = commands(multi)
    (actions["Translation"] if multi else actions)[0, :2] = torch.tensor([-1., 1.])
    _, raw, term, trunc, _ = task.step(actions)
    common = -.02 if threshold else -.02 - .4 * math.tanh(.75)
    bonus = 200. if threshold else 0.
    d = adapter.physical_diagnostics.drain()
    for agent, reward in (raw if multi else {"policy": raw}).items():
        share = .5 if multi else 1.
        assert reward.tolist() == pytest.approx([common - 100 * share, common + bonus * share])
        assert (term[agent] if multi else term).tolist() == [True, threshold]
        assert (trunc[agent] if multi else trunc).tolist() == [timeout] * 2
        prefix = f"reward_components/{agent}/"
        assert d[prefix + "failure_penalty/mean"] == -50 * share
        assert d[prefix + "goal/mean"] == bonus * share / 2
        assert d[prefix + "time_penalty/mean"] == pytest.approx(-.02)
    assert d["physical/outcome/physical_failure/count"] == 1
    assert d["physical/outcome/success/count"] == int(threshold)
    assert d["physical/outcome/timeout_only/count"] == int(not threshold)
    assert d["physical/system_reward/mean"] == pytest.approx(common + (bonus - 100) / 2)
    assert d["physical/system_reward/reconstruction_error_max"] < 2e-5
    adapter.step(commands(multi))
    assert adapter.physical_diagnostics.drain()["physical/outcome/physical_failure/count"] == 0


@pytest.mark.parametrize("multi", [False, True])
def test_authoritative_failure_once_and_partial_episode_carry(multi, monkeypatch):
    task, adapter = setup(multi)
    task.cfg.rewards = RewardConfig(profile="refined")
    adapter.reset()
    diag = adapter.physical_diagnostics
    calls = []
    original = task.actuators.failure_reasons

    def reasons(altitude):
        result = original(altitude)
        calls.append(True)
        if len(calls) == 2:
            # Two simultaneous reasons on the same row, independent of the command.
            result["minimum_altitude"][0] = result["maximum_altitude"][0] = True
        return result

    monkeypatch.setattr(task.actuators, "failure_reasons", reasons)
    step = -.4 * math.tanh(.75) - .02
    adapter.step(commands(multi))
    assert diag.drain()["physical/completed_episodes"] == 0
    adapter.step(commands(multi))
    d = diag.drain()
    assert task.episode_length_buf.tolist() == [0, 2]
    assert d["physical/system_reward/episode_return_mean"] == pytest.approx(2 * step - 100)
    assert d["physical/termination/simultaneous/count"] == 1
    task.episode_length_buf[1] = task.max_episode_length - 1
    adapter.step(commands(multi))
    d = diag.drain()
    assert len(calls) == 3
    assert d["physical/navigation/starts"] == 1
    assert d["physical/system_reward/mean"] == pytest.approx(step)
    assert d["physical/system_reward/episode_return_mean"] == pytest.approx(3 * step)
    for agent in ("Translation", "Yaw") if multi else ("policy",):
        prefix = f"reward_components/{agent}/"
        assert d[prefix + "failure_penalty/episode_return_mean"] == 0
        assert d[prefix + "time_penalty/episode_return_mean"] == pytest.approx(-.06)


@pytest.mark.parametrize("multi", [False, True])
def test_refined_diagnostics_preserve_learning_state_and_rng(multi):
    runs = []
    for enabled in (False, True):
        learner = make_learner(multi, shuffle=True)
        task, adapter = setup(multi, diagnostics=enabled)
        task.cfg.rewards = RewardConfig(profile="refined")
        task.max_episode_length = 3
        with Trainer(learner, adapter) as trainer:
            records = trainer.run(2)
        if enabled:
            for record in records:
                d = record.pop("diagnostics")
                for agent, stats in record["rollout"].items():
                    total = sum(v for k, v in d.items() if k.startswith(f"reward_components/{agent}/")
                                and k.endswith("/episode_return_mean"))
                    assert total == pytest.approx(stats["mean_reward"], abs=1e-5)
        runs.append((records, clone_tree(learning_state(learner)), torch.get_rng_state(), random.getstate()))
    assert_tree_equal(*runs)
