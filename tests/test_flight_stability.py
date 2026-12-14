"""Body-axis observations, angular cost routing and pre-reset stability summaries."""

from dataclasses import asdict
import json
import math

import pytest
import torch

from test_episode_independence import commands, setup
from test_isaaclab_adapters import NativeStandIn
from test_physical_diagnostics import setup_task
from uav_control.experiment import resolve
from uav_control.isaaclab_adapters import IsaacLabMARLAdapter
from uav_control.launcher import validate_learner
from uav_control.mappo import MAPPOLearner
from uav_control.networks import ActorCritic, NetworkConfig
from uav_control.tasks._navigation import RewardConfig, components, split_rewards


def test_signed_body_rate_before_shared_force_and_after_partial_reset():
    task, adapter = setup(True)
    adapter.reset()
    data = task.data
    data.root_com_ang_vel_b[:, 2] = torch.tensor([-3., 3.])
    data.root_com_ang_vel_w = torch.zeros_like(data.root_com_ang_vel_b)
    task.cfg.wind = type(task.cfg.wind)(force_observation_std=0.)
    obs = adapter.step(commands(True)).observations
    yaw, translation = obs.observations["Yaw"], obs.observations["Translation"]
    assert yaw.shape == (2, 16) and translation.shape == (2, 25)
    assert yaw[:, 6].tolist() == [-3., 3.]
    assert (yaw[0] != yaw[1]).nonzero().flatten().tolist() == [6]
    assert torch.equal(yaw[:, :6], translation[:, 6:12])
    assert torch.equal(yaw[:, 7:10], translation[:, 18:21])
    assert torch.equal(yaw[:, 6], translation[:, 5])
    assert torch.equal(obs.states, torch.cat((translation, yaw), dim=1))
    task.episode_length_buf[0] = task.max_episode_length - 1
    post = adapter.step(commands(True)).observations
    assert task.reset_buf.tolist() == [True, False]
    assert post.observations["Yaw"][:, 6].tolist() == [0., 3.]
    assert post.states.shape == (2, 41)
    assert torch.equal(post.states[:, 31], post.states[:, 5])


def test_old_native_contract_rejected():
    native = NativeStandIn(True)
    native.obs["Yaw"] = torch.zeros(2, 9)
    with pytest.raises(ValueError, match="shape"):
        IsaacLabMARLAdapter(native).reset()
    native.obs["Yaw"] = torch.zeros(2, 16)
    native.state = lambda: torch.zeros(2, 30)
    with pytest.raises(ValueError, match="41"):
        IsaacLabMARLAdapter(native).reset()
    models = {a: ActorCritic(NetworkConfig(width, actions, (32, 32), shared=False, critic_observation_dim=30))
              for a, width, actions in (("Translation", 21, 4), ("Yaw", 9, 1))}
    with pytest.raises(ValueError, match="9 Yaw inputs.*16 Yaw inputs.*41"):
        validate_learner("MARL", MAPPOLearner(models))


@pytest.mark.parametrize("extra,expected", [
    ({}, (-.01, -.01)),
    ({"angular_velocity": -.04}, (-.04, -.04)),
    ({"angular_velocity": -.03, "angular_velocity_xy": 0.}, (0., -.03)),
    ({"angular_velocity_z": -.02}, (-.01, -.02)),
    ({"angular_velocity_xy": -.02, "angular_velocity_z": -.03}, (-.02, -.03)),
])
def test_refined_fallback_is_per_axis(extra, expected):
    for task in ("SARL", "MARL"):
        cfg = resolve(task, {"rewards": dict(profile="refined", **extra)})
        reward = cfg["rewards"]
        assert (reward["angular_velocity_xy"], reward["angular_velocity_z"]) == expected
        assert resolve(task, json.loads(json.dumps(cfg))) == cfg
        assert asdict(RewardConfig(**reward)) == reward


@pytest.mark.parametrize("field", ["angular_velocity_xy", "angular_velocity_z"])
@pytest.mark.parametrize("invalid", [True, .01, float("nan"), float("-inf"), None])
def test_reject_invalid_axis_settings(field, invalid):
    with pytest.raises(ValueError, match="rewards"):
        resolve("SARL", {"rewards": {"profile": "refined", field: invalid}})


@pytest.mark.parametrize("field", ["angular_velocity_xy", "angular_velocity_z"])
def test_reject_conflicting_legacy_axis_overrides(field):
    with pytest.raises(ValueError, match="refined"):
        RewardConfig(**{field: -.05})


@pytest.mark.parametrize("profile", ["legacy", "refined"])
def test_equal_system_rewards_and_separate_angular_costs(profile):
    totals = []
    for multi in (False, True):
        task, adapter = setup(multi)
        task.cfg.rewards = (RewardConfig(angular_velocity=-.03) if profile == "legacy" else
                            RewardConfig(profile="refined", angular_velocity_xy=-.02, angular_velocity_z=-.04))
        adapter.reset()
        task.data.root_com_ang_vel_b[:] = torch.tensor([[3., 4., -2.], [0., 0., 2.]])
        _, raw, _, _, _ = task.step(commands(multi))
        terms = components(task)
        tr, yaw = split_rewards(terms)
        if profile == "legacy":
            assert "ang_vel" not in yaw and "ang_vel" in tr
            torch.testing.assert_close(tr["ang_vel"], torch.tensor([29., 4.]) * -.03 * .02)
        else:
            assert "ang_vel" not in terms and "ang_vel_xy" not in yaw and "ang_vel_z" not in tr
            torch.testing.assert_close(tr["ang_vel_xy"], torch.tensor([25., 0.]) * -.02 * .02)
            torch.testing.assert_close(yaw["ang_vel_z"], torch.full((2,), -.04 * .02 * 4))
        system = sum(terms.values())
        if multi:
            for agent, parts in (("Translation", tr), ("Yaw", yaw)):
                torch.testing.assert_close(raw[agent], sum(parts.values()))
            shared = terms["distance_to_goal"] + terms["encouraging"] + terms.get("time_penalty", 0)
            torch.testing.assert_close(raw["Translation"] + raw["Yaw"] - shared, system)
        else:
            torch.testing.assert_close(raw, system)
        diag = adapter.physical_diagnostics.drain()
        assert diag["physical/system_reward/mean"] == pytest.approx(system.mean().item())
        assert diag["physical/system_reward/reconstruction_error_max"] < 1e-6
        totals.append(system)
    torch.testing.assert_close(*totals, rtol=0, atol=0)


@pytest.mark.parametrize("multi", [False, True])
def test_stability_window_denominators_and_pre_reset_timing(multi):
    task, adapter = setup_task(multi)
    adapter.reset()
    task._desired_pos_w[:, 0] = torch.tensor([2., 9.])
    task.data.root_com_ang_vel_b[:] = torch.tensor([[3., 4., -2.], [0., 0., 4.]])
    task.step(None)
    task.data.root_com_ang_vel_b[0] = torch.tensor([0., 4., -3.])
    task.data.root_com_lin_vel_b[0] = torch.tensor([0., 0., 7.])
    task.step(None)  # Only row 0 is inside, on its timeout transition.
    report = adapter.physical_diagnostics.drain()
    d = {k.removeprefix("physical/flight/"): v for k, v in report.items()}
    assert d["angular_speed_rms"] == pytest.approx(math.sqrt((29 + 16 + 25 + 16) / 4))
    assert d["roll_pitch_speed_mean"] == pytest.approx(9 / 4)
    assert d["roll_pitch_speed_max"] == 5
    assert d["yaw_rate_abs_mean"] == pytest.approx(13 / 4)
    assert d["yaw_rate_abs_rms"] == pytest.approx(math.sqrt(45 / 4))
    assert d["yaw_rate_abs_max"] == 4
    for name, value in (("linear_speed", 7), ("angular_speed", 5), ("roll_pitch_speed", 4), ("yaw_rate_abs", 3)):
        assert d[f"in_goal/{name}_mean"] == value
    task.step(None)
    empty = adapter.physical_diagnostics.drain()
    assert empty["physical/navigation/occupancy_fraction"] == 0
    assert not any("/in_goal/" in key for key in empty)
    assert empty["physical/flight/roll_pitch_speed_max"] == 4
