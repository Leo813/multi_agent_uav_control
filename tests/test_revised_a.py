"""Revised MARL A contract tests. Only synthetic tensors and stand-ins."""
import json
from pathlib import Path

import pytest
import torch

from dev.mock_environments import MultiAgentMock
from test_episode_independence import commands, setup
from test_motor_forces import DEVICES
from test_native_launcher import FakeAppLauncher
from test_workflow import assert_tree_equal, learning_state
from uav_control import launcher, ppo
from uav_control.checkpoints import configuration, load_checkpoint, resume_training, save_checkpoint
from uav_control.controllers import A_PRESETS, PRESET, REVISED_A, revised_contract
from uav_control.experiment import read_config, resolve
from uav_control.mappo import AGENTS, MAPPOLearner, RevisedALearner
from uav_control.tasks import _comparison, _navigation
from uav_control.tasks._actuation import ControlLimits
from uav_control.tasks._wind import WindConfig
from uav_control.training import Trainer, seed_everything


def settings(**kwargs):
    return resolve("MARL", dict(preset=REVISED_A, **kwargs))


def learner(device="cpu", preset=REVISED_A):
    return launcher.make_learner("MARL", device, resolve("MARL", {"preset": preset}))


def test_config_and_cli(tmp_path):
    parser = launcher.build_parser(FakeAppLauncher)
    path = Path(__file__).parents[1] / "examples/marl-a-v2.json"
    args = parser.parse_args(["--task", "MARL", "--config", str(path)])
    cfg = launcher.prepare_experiment(args)
    assert cfg["contract"] == revised_contract()
    assert cfg["wind"] == {"mode": "zero", "force_observation_std": 0.}
    assert cfg["runtime"]["physical_diagnostics"] and cfg["runtime"]["headless"]
    assert cfg["control"]["request_violation_mode"] == "recovery"
    copy = tmp_path / "resolved.json"
    copy.write_text(json.dumps(cfg))
    assert resolve("MARL", read_config(copy)) == cfg
    assert resolve("MARL")["networks"]["Yaw"]["observation_dim"] == 16
    assert resolve("MARL", {"preset": PRESET})["networks"]["Yaw"]["observation_dim"] == 17
    for task in ("SARL", "MARL_1C1H", "MARL_1C2H"):
        with pytest.raises(ValueError):
            resolve(task, {"preset": REVISED_A})
    for override in [dict(learners={"Translation": {"gamma": .995}}), dict(learners={"Yaw": {"max_lr": .01}}),
                     dict(networks={"Yaw": {"observation_dim": 17}}), dict(rewards={"moment_smoothing": -.1}),
                     dict(rewards={"time_penalty": -1}), dict(goal={"radius": .25}),
                     dict(wind={"force_observation_std": .1}), dict(control={"roll_pitch_moment": .003}),
                     dict(contract=dict(revised_contract(), state=["Yaw", "Translation"])),
                     dict(networks={"Translation": {"critic_observation_dim": 45}})]:
        with pytest.raises(ValueError):
            settings(**override)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("preset", A_PRESETS)
def test_capacity_and_inference(device, monkeypatch, preset):
    m = learner(device, preset)
    critic = 2689 if preset == REVISED_A else 5969
    assert isinstance(m, RevisedALearner) and len(m.optimizers) == 2
    seen = set()
    for a, width, count in zip(AGENTS, (25, 16), (3308, 1982)):
        model = m.models[a]
        ids = {p.data_ptr() for p in model.parameters()}
        assert not ids & seen
        seen |= ids
        assert ids == {p.data_ptr() for p in m.optimizers[a].param_groups[0]["params"]}
        assert sum(p.numel() for k, p in model.named_parameters() if k.startswith("value_")) == critic
        assert sum(p.numel() for p in model.parameters()) == count + critic
        monkeypatch.setattr(model.value_trunk, "forward", lambda *_: pytest.fail("critic in inference"))
        m.act(a, torch.zeros(2, width, device=device), deterministic=True)
        assert m.observation_normalizers[a].count == 1


def stand_in():
    native, adapter = setup(True, diagnostics=False)
    cfg = settings()
    native.cfg.revised_a = True
    native.cfg.goal = _navigation.GoalConfig(**cfg["goal"])
    native.cfg.rewards = _navigation.RewardConfig(**cfg["rewards"])
    native.cfg.wind = WindConfig(**cfg["wind"])
    native.actuators.limits = native.cfg.control = ControlLimits(**cfg["control"])
    native.max_episode_length = 1000
    adapter.enable_physical_diagnostics()
    return native, adapter


def test_original_features_counters_and_reset():
    t, env = stand_in()
    initial = env.reset()
    assert initial.states.shape == (2, 41)
    t.episode_length_buf[0] = 999
    t._desired_pos_w.copy_(t.data.root_link_pos_w)
    t.data.root_com_ang_vel_b[1] = torch.tensor([1., 2., -3.])
    t.data.root_com_lin_vel_b[1] = torch.tensor([.2, .3, .4])
    actions = commands(True, .3, 1.2)
    saved = {k: v.clone() for k, v in actions.items()}
    result = env.step(actions)
    assert_tree_equal(actions, saved)
    obs = result.observations
    tr, yaw = (obs.observations[a] for a in AGENTS)
    assert torch.equal(obs.states, torch.cat((tr, yaw), 1))
    assert (tr.shape[1], yaw.shape[1]) == (25, 16)
    assert tr[1, :6].tolist() == pytest.approx([.2, .3, .4, 1, 2, -3])
    assert tr[1, 12:18].tolist() == [1, 0, 0, 0, 1, 0]
    assert torch.equal(yaw[:, :6], tr[:, 6:12])
    assert torch.equal(yaw[:, 7:10], tr[:, 18:21])
    assert torch.equal(yaw[:, [10, 11, 6]], tr[:, 3:6])
    assert torch.equal(yaw[:, -4:], tr[:, -4:])
    assert not t.command[0].any() and t.command[1].any()
    assert not tr[0, -4:].any() and tr[1, -4:].any()
    assert t.check_count.tolist() == [0, 1]
    d = env.physical_diagnostics.drain()
    assert d["physical/outcome/timeout_only/count"] == 1
    assert d["physical/system_reward/reconstruction_error_max"] < 1e-4
    t._desired_pos_w[:, 0] += .5
    assert env.step(actions).observations.states.shape == (2, 41)
    assert not t.check_count.any()


def test_command_allocation_and_terminal_priority():
    t, env = stand_in()
    env.reset()
    act = commands(True, .5, 1.)
    t._pre_physics_step(act)
    _navigation.advance(t, torch.zeros(2, dtype=torch.bool))
    t.Forces.copy_(t.actuators.applied)
    t.Forces[:, 2] += .04
    terms = _navigation.components(t)
    for k in ("time_penalty", "moment_smoothing_xy", "moment_smoothing_z", "thrust_smoothing"):
        assert not terms[k].any()
    torch.testing.assert_close(terms["motor_violation"], torch.full((2,), -.625))
    t.data.root_com_ang_vel_b.fill_(5)
    t._pre_physics_step(act)
    assert t.actuators.gyro.any()
    assert all(not v.any() for v in _comparison.smooth(t).values())
    act["Translation"][:, 1] = 0
    t._pre_physics_step(act)
    assert not _comparison.smooth(t)["moment_smoothing_z"].any()
    torch.testing.assert_close(_comparison.smooth(t)["moment_smoothing_xy"], torch.full((2,), -.0001))
    act["Yaw"].fill_(1)
    act["Translation"][:, 0] = 0
    t._pre_physics_step(act)
    t._desired_pos_w.copy_(t.data.root_link_pos_w)
    t.data.root_link_pos_w[1, 2] = t._desired_pos_w[1, 2] = 0
    t.check_count.fill_(149)
    t.reset_buf = _navigation.advance(t, torch.ones(2, dtype=torch.bool))
    assert t.reset_buf.all()
    assert t.bonus.tolist() == [200., 0.]
    terms = _navigation.components(t)
    tr, yaw = _navigation.split_rewards(terms, "MARL")
    torch.testing.assert_close(yaw["moment_smoothing_z"], torch.full((2,), -.0001))
    assert not tr["moment_smoothing_xy"].any() and tr["thrust_smoothing"].lt(0).all()
    assert "thrust_smoothing" not in yaw and "moment_smoothing_xy" not in yaw and "moment_smoothing_z" not in tr
    actual = t.rewards(t)
    torch.testing.assert_close(actual["Translation"], sum(tr.values()))
    torch.testing.assert_close(actual["Yaw"], sum(yaw.values()))
    torch.testing.assert_close(sum(actual.values()) - terms["distance_to_goal"] - terms["encouraging"],
                               sum(terms.values()))


@pytest.mark.parametrize("stops", [(), ("Translation",), ("Yaw",), AGENTS])
@pytest.mark.parametrize("preset", A_PRESETS)
def test_independent_joint_steps(stops, monkeypatch, preset):
    seed_everything(123)
    m = learner(preset=preset)
    old_loss, old_clip = ppo.ppo_loss, torch.nn.utils.clip_grad_norm_
    signals = iter([v for a in AGENTS for v in ([.04] * 2 if a in stops else [0.] * 16)])
    clips = []
    for opt in m.optimizers.values():
        opt.param_groups[0]["lr"] = .007

    def forced(*args, **kwargs):
        loss = old_loss(*args, **kwargs)
        return loss._replace(approx_kl=loss.approx_kl.new_tensor(next(signals)))

    def check(params, limit, **kwargs):
        params = list(params)
        assert limit == 1. and all(p.grad is not None for p in params)
        assert all(x.count == 1 for group in (m.observation_normalizers, m.state_normalizers,
                                              m.value_normalizers) for x in group.values())
        clips.append({id(p) for p in params})
        return old_clip(params, limit, **kwargs)

    monkeypatch.setattr(ppo, "ppo_loss", forced)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", check)
    with Trainer(m, MultiAgentMock()) as trainer:
        reports = trainer.run(1)[0]["optimization"]
    for a, opt in m.optimizers.items():
        steps = 2 if a in stops else 16
        assert reports[a]["optimizer_steps"] == steps
        assert reports[a]["stopped_early"] == int(a in stops)
        assert clips.count({id(p) for p in m.models[a].parameters()}) == steps
        assert all(opt.state[p]["step"] == steps for p in m.models[a].parameters())
        assert opt.param_groups[0]["lr"] == pytest.approx(.007 / 1.5 if a in stops else .008)
        assert m.value_normalizers[a].count == m.state_normalizers[a].count == m.observation_normalizers[a].count == 65


def test_joint_reference_and_exact_resume(tmp_path):
    seed_everything(33)
    m = learner()
    reference = MAPPOLearner(**reference_args(m))
    for a in AGENTS:
        reference.models[a].load_state_dict(m.models[a].state_dict())
    seed_everything(15)
    with Trainer(reference, MultiAgentMock()) as t:
        ref = t.run(1)
    seed_everything(15)
    first, second, replay = [tmp_path / name for name in ("first.pt", "second.pt", "replay.pt")]
    with Trainer(m, MultiAgentMock()) as t:
        assert ref == t.run(1)
        assert_tree_equal(learning_state(reference), learning_state(m))
        save_checkpoint(first, t, include_environment=True)
        expected = t.run(1)
        save_checkpoint(second, t, include_environment=True)
    cp = load_checkpoint(first, expected_learner=m)
    assert resolve("MARL", checkpoint_configuration=configuration(cp.learner)) == settings()
    with resume_training(cp, MultiAgentMock(), exact=True) as t:
        assert expected == t.run(1)
        save_checkpoint(replay, t, include_environment=True)
    load = lambda p: torch.load(p, map_location="cpu", weights_only=True)
    assert_tree_equal(load(second), load(replay))
    for other in [reference, launcher.make_learner("MARL", "cpu", resolve("MARL", {"preset": PRESET}))]:
        with pytest.raises(ValueError):
            load_checkpoint(first, expected_learner=other)
        with pytest.raises(ValueError):
            resolve("MARL", {"preset": REVISED_A}, checkpoint_configuration=configuration(other))
    for field in ("format_version", "contract", "rate"):
        payload = load(first)
        assert payload["format_version"] == 4
        if field == "format_version":
            payload[field] = 3
        elif field == "contract":
            payload["configuration"][field]["state"].reverse()
        else:
            payload["agents"]["Yaw"]["optimizer"]["param_groups"][0]["lr"] = .009
        torch.save(payload, tmp_path / "bad.pt")
        with pytest.raises(ValueError):
            load_checkpoint(tmp_path / "bad.pt")


def reference_args(m):
    from uav_control.networks import ActorCritic
    return dict(models={a: ActorCritic(model.config) for a, model in m.models.items()}, configs=m.configs)
