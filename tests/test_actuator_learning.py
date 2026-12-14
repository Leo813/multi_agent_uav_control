"""Native task methods with two independent rows and real motor allocation."""
from dataclasses import replace
import json

import pytest
import torch

from test_episode_independence import commands, setup
from test_physical_diagnostics import setup_task
from uav_control.experiment import resolve
from uav_control.launcher import validate_learner
from uav_control.networks import ActorCritic, NetworkConfig
from uav_control.ppo import PPOLearner
from uav_control.mappo import MAPPOLearner
from uav_control.tasks._navigation import RewardConfig, components, split_rewards


def configure(task, mode="recovery", **limits):
    task.actuators.limits = task.cfg.control = replace(task.cfg.control, request_violation_mode=mode, **limits)
    task.cfg.rewards = RewardConfig(profile="refined", motor_violation_penalty=-10.)


@pytest.mark.parametrize("task", ["SARL", "MARL"])
def test_control_and_reward_settings(task):
    original = resolve(task)
    assert original["control"]["request_violation_mode"] == "strict"
    assert original["rewards"]["motor_violation_penalty"] == 0
    cfg = resolve(task, {"control": {"request_violation_mode": "recovery"},
                         "rewards": {"profile": "refined", "motor_violation_penalty": -10}})
    assert resolve(task, json.loads(json.dumps(cfg))) == cfg
    cfg["control"]["request_violation_mode"] = "strict"
    assert resolve(task, cfg) == cfg


@pytest.mark.parametrize("bad", [None, False, 0, "recover", "STRICT", []])
def test_invalid_mode(bad):
    with pytest.raises(ValueError, match="request_violation_mode"):
        resolve("MARL", {"control": {"request_violation_mode": bad}})


@pytest.mark.parametrize("bad", [None, False, 1, "0", float("-inf"), float("nan")])
def test_invalid_coefficient(bad):
    with pytest.raises(ValueError, match="rewards"):
        resolve("SARL", {"rewards": {"profile": "refined", "motor_violation_penalty": bad}})


def test_legacy_rejects_cost_and_zero_preserves_terms():
    with pytest.raises(ValueError, match="refined"):
        RewardConfig(motor_violation_penalty=-1.)
    task, adapter = setup(False)
    adapter.reset()
    adapter.step(commands(False))
    for profile in ("legacy", "refined"):
        task.cfg.rewards = RewardConfig(profile=profile)
        assert "motor_violation" not in components(task)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("mode", ["strict", "recovery"])
def test_request_penalty_and_termination_are_independent(multi, mode):
    task, adapter = setup_task(multi)
    configure(task, mode, max_motor_force=.2)
    adapter.reset()
    task.Forces[:] = torch.tensor([[-.02, .24, .15, .2], [-.04, .28, .15, .2]])
    _, raw, term, _, _ = task.step(None)
    strict = mode == "strict"
    assert (term["Translation"] if multi else term).tolist() == [strict, strict]
    assert task.actuators.applied_change.count_nonzero() == 0
    expected = torch.tensor([[0., .2, .15, .2]] * 2) @ task.M.T
    # Automatic strict resets clear the applied wrench after diagnostics sample it.
    torch.testing.assert_close(task.actuators.wrench, torch.zeros_like(expected) if strict else expected)
    assert task.actuators.first.tolist() == [strict, strict]
    diag = adapter.physical_diagnostics.drain()
    assert diag["physical/control/applied_thrust_mean"] == pytest.approx(.55)
    assert diag["physical/control/bounded_fraction"] == diag["physical/request/any/fraction"] == 1
    assert diag["physical/request/motor_force_change/count"] == 0
    for reason in ("negative_motor_force", "excessive_motor_force"):
        assert diag[f"physical/request/{reason}/count"] == 2
        assert diag[f"physical/termination/{reason}/count"] == 2 * strict
    assert diag["physical/control/correction_l2_mean"] == pytest.approx(.03 * 5**.5)
    assert diag["physical/control/correction_l2_max"] == pytest.approx(.04 * 5**.5)
    assert diag["physical/system_reward/reconstruction_error_max"] < 2e-5
    for a in (["Translation", "Yaw"] if multi else ["policy"]):
        share = .5 if multi else 1.
        assert diag[f"reward_components/{a}/motor_violation/mean"] == pytest.approx(-1.25 * share)
        assert diag[f"reward_components/{a}/failure_penalty/mean"] == -100 * share * strict
    if not strict:
        terms = components(task)
        torch.testing.assert_close(terms["motor_violation"], torch.tensor([-.5, -2.]))
        if multi:
            tr, yaw = split_rewards(terms)
            for a, parts in (("Translation", tr), ("Yaw", yaw)):
                torch.testing.assert_close(raw[a], sum(parts.values()))
        else:
            torch.testing.assert_close(raw, sum(terms.values()))
        assert diag["physical/system_reward/mean"] == pytest.approx(sum(terms.values()).mean().item())


@pytest.mark.parametrize("multi", [False, True])
def test_first_command_exemption_and_rate_only_cost(multi):
    task, adapter = setup_task(multi)
    configure(task)
    adapter.reset()
    task.Forces.fill_(.15)
    adapter.step(commands(multi))
    assert not components(task)["motor_violation"].any()
    assert not task.actuators.violations["motor_force_change"].any()
    task.Forces.zero_()
    result = adapter.step(commands(multi))
    # ScriptedTask times out only row zero on the second command.
    term = result.terminated["Yaw"] if multi else result.terminated
    assert not term.any() and task.reset_buf.tolist() == [True, False]
    torch.testing.assert_close(task.actuators.applied[1], torch.full((4,), .05))
    assert components(task)["motor_violation"][1].item() == pytest.approx(-10 * 4 * (.05/.16)**2)
    d = adapter.physical_diagnostics.drain()
    assert d["physical/request/motor_force_change/fraction"] == .5
    assert d["physical/control/bounded_fraction"] == .5
    assert d["physical/termination/motor_force_change/count"] == 0


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("mode", ["strict", "recovery"])
def test_episode_history_across_drains_and_simultaneous_goal(multi, mode):
    task, adapter = setup(multi)
    configure(task, mode)
    adapter.reset()
    task._desired_pos_w.copy_(task.data.root_link_pos_w)
    actions = commands(multi)
    (actions["Translation"] if multi else actions)[0, :2] = torch.tensor([-1., 1.])
    adapter.step(actions)
    d = adapter.physical_diagnostics.drain()
    assert "physical/success/violation_free_fraction" not in d
    assert task.reset_buf.tolist() == [mode == "strict", False]
    task._desired_pos_w.copy_(task.data.root_link_pos_w)
    task.check_count[:] = task.hover_steps - 1
    adapter.step(commands(multi) if mode == "recovery" else actions)
    d = adapter.physical_diagnostics.drain()
    assert d["physical/success/violation_free_count"] == 1
    assert d["physical/success/with_violation_count"] == d["physical/success/with_correction_count"] == int(mode == "recovery")
    assert d["physical/success/violation_free_fraction"] == (.5 if mode == "recovery" else 1.)
    assert d["physical/outcome/physical_failure/count"] == int(mode == "strict")
    task._desired_pos_w.copy_(task.data.root_link_pos_w)
    task.check_count[:] = task.hover_steps - 1
    adapter.step(commands(multi))
    assert adapter.physical_diagnostics.drain()["physical/success/violation_free_count"] == 2


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("altitude", [.04, 3.51])
def test_recovery_keeps_altitude_and_post_reset_observations(multi, altitude):
    task, adapter = setup(multi)
    configure(task, max_motor_force=.2)
    adapter.reset()
    assert all(not v[:, -4:].any() for v in task.obs.values())
    task.data.root_com_ang_vel_b[:] = torch.tensor([1., -2., 3.])
    adapter.step(commands(multi, -1., 1.))
    assert (task.Forces < 0).any() and not task.reset_buf.any()
    for v in task.obs.values():
        torch.testing.assert_close(v[:, -4:], task.actuators.applied / .2)
        assert (v[:, -4:] >= 0).all() and (v[:, -4:] <= 1).all()
    if multi:
        yaw = task.obs["Yaw"]
        assert yaw[:, [10, 11, 6]].tolist() == [[1., -2., 3.]] * 2
        assert task.state().shape == (2, 41)
        assert torch.equal(task.state(), torch.cat((task.obs["Translation"], yaw), 1))
    task.data.root_link_pos_w[0, 2] = altitude
    adapter.step(commands(multi))
    assert task.reset_buf.tolist() == [True, False]
    for v in task.obs.values():
        assert not v[0, -4:].any() and v[1, -4:].any()
    assert adapter.physical_diagnostics.had_violation.tolist() == [False, True]
    d = adapter.physical_diagnostics.drain()
    assert d["physical/outcome/physical_failure/count"] == 1
    agent = "Translation" if multi else "policy"
    assert d[f"reward_components/{agent}/failure_penalty/episode_return_mean"] == (-50 if multi else -100)


def test_historical_native_dimensions_are_rejected():
    with pytest.raises(ValueError, match="19 inputs.*originating revision"):
        validate_learner("SARL", PPOLearner(ActorCritic(NetworkConfig(15))))
    old = {a: ActorCritic(NetworkConfig(n, k, shared=False, critic_observation_dim=31))
           for a, n, k in (("Translation", 21, 4), ("Yaw", 10, 1))}
    with pytest.raises(ValueError, match="10 Yaw inputs.*16 Yaw inputs.*41"):
        validate_learner("MARL", MAPPOLearner(old))
