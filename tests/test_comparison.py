"""Real preset, synthetic tensors only. Never load historical artifacts."""

import json
from pathlib import Path

import pytest
import torch

from dev.comparison_mock import ComparisonMock
from test_motor_forces import DEVICES
from test_workflow import assert_tree_equal
from uav_control import ppo
from uav_control.checkpoints import configuration, load_checkpoint, resume_training, save_checkpoint
from uav_control.controllers import CONTROLLERS, DUAL, PRESET, TEAM
from uav_control.curriculum import resolve_curriculum
from uav_control.evaluation import evaluate
from uav_control.experiment import resolve
from uav_control.launcher import make_learner, validate_learner
from uav_control.losses import value_loss
from uav_control.policy_diagnostics import PolicyDiagnostics
from uav_control.training import Trainer, seed_everything


EXAMPLES = Path(__file__).resolve().parents[1] / "examples/comparison"
COUNTS = {"SARL": (5448, 5697), "MARL": (5414, 5698), TEAM: (5414, 5717), DUAL: (5414, 5804)}


def small(task, device="cpu", **options):
    settings = dict(horizon=3, learning_epochs=2, mini_batches=1)
    settings.update(options)
    cfg = resolve(task, dict(preset=PRESET, learners={
        a: settings for a in (["policy"] if task == "SARL" else ["Translation", "Yaw"])}))
    return make_learner(task, device, cfg)


@pytest.mark.parametrize("task", CONTROLLERS)
@pytest.mark.parametrize("device", DEVICES)
def test_capacity_ownership_and_actor_only(task, device, monkeypatch):
    document = json.loads((EXAMPLES / f"{task}.json").read_text())
    cfg = resolve_curriculum(document)["stages"][0]["train"]
    model = make_learner(task, device, cfg)
    validate_learner(task, model)
    owned = set()
    measured = []
    for group, hidden in [(model.models, 160), (model.critics, 128)]:
        neurons = count = 0
        for key, network in group.items():
            params = list(network.parameters())
            opt = (model.optimizers if group is model.models else model.critic_optimizers)[key]
            assert [id(p) for p in params] == [id(p) for p in opt.param_groups[0]["params"]]
            trunk = network.policy_trunk if group is model.models else network.trunk
            assert [type(layer) for layer in trunk] == [torch.nn.Linear, torch.nn.ELU] * 2
            neurons += sum(layer.out_features for layer in trunk if isinstance(layer, torch.nn.Linear))
            if group is model.models and task != "SARL":
                assert sum(p.numel() for p in params) == (3396 if key == "Translation" else 2018)
            for p in params:
                assert p.requires_grad and p.data_ptr() not in owned
                owned.add(p.data_ptr())
                count += p.numel()
        assert neurons == hidden
        measured.append(count)
    assert tuple(measured) == COUNTS[task]
    for key, critic in model.critics.items():
        output = critic(torch.ones(1, model.state_dim, device=device))
        assert list(output) == model.layout[key] and all(t.shape == (1,) for t in output.values())
        monkeypatch.setattr(critic, "forward", lambda *_: pytest.fail("actor called critic"))
    for a, (dim, act) in model.dimensions.items():
        for n in (1, 4):
            obs = torch.randn(n, dim, device=device)
            sample = model.act(a, obs, deterministic=True)
            assert sample.actions.shape == (n, act) and sample.actions.dtype == obs.dtype
            assert sample.actions.device == obs.device and torch.isfinite(sample.log_probs).all()
            assert sample.log_probs.shape == (n,)
            with pytest.raises(ValueError):
                model.act(a, torch.cat((obs, obs[:, :1]), 1))
            with pytest.raises((TypeError, ValueError)):
                model.act(a, obs.double())
            with pytest.raises(ValueError):
                model.act(a, obs.fill_(float("nan")))
    before = [m.count.item() for m in model.observation_normalizers.values()]
    assert evaluate(model, ComparisonMock(task, device=device), max_steps=3)["transitions"] == 12
    assert before == [m.count.item() for m in model.observation_normalizers.values()]


def test_matched_actor_initialization_and_custom_widths():
    saved = []
    for task in CONTROLLERS[1:]:
        seed_everything(32)
        learner = small(task)
        saved.append({a: m.state_dict() for a, m in learner.models.items()})
    assert_tree_equal(saved[0], saved[1])
    assert_tree_equal(saved[0], saved[2])
    custom = resolve(TEAM, {"networks": {a: dict(critic_hidden_sizes=[8, 12]) for a in saved[0]}})
    assert make_learner(TEAM, "cpu", custom).critics["shared"].heads["team"].in_features == 12
    with pytest.raises(ValueError):
        resolve(TEAM, {"networks": {"Yaw": dict(critic_hidden_sizes=[8, 12])}})


@pytest.mark.parametrize("task", CONTROLLERS)
@pytest.mark.parametrize("device", DEVICES)
def test_hand_gae_and_isolated_value_loss(task, device):
    learner = small(task, device, learning_epochs=1)
    buf = learner.new_buffer(1)
    returns = {"policy": 194, "Translation": 95, "Yaw": 97}
    for step in range(3):
        def both(value):
            return {a: torch.tensor([value], device=device) for a in learner.agents}
        buf.add(states=torch.zeros(1, learner.state_dim, device=device),
                observations={a: torch.zeros(1, o, device=device) for a, (o, _) in learner.dimensions.items()},
                actions={a: torch.zeros(1, d, device=device) for a, (_, d) in learner.dimensions.items()},
                log_probs=both(0.), values=both(0.), next_values=both(0. if not step else 999.),
                terminated=both(step == 1), truncated=both(step == 2),
                rewards={a: torch.tensor([float(194 if learner.team else returns[a])], device=device)
                         for a in learner.agents})
    batch = learner.prepare_batch(buf)
    for a, data in batch.agents.items():
        r = (194 if learner.team else returns[a]) * .01
        torch.testing.assert_close(data.reward_returns, torch.tensor([r * (1 + .995 * .95), r, r], device=device))
        assert not data.returns.requires_grad
    if learner.team:
        assert batch.agents["Translation"].advantages is batch.agents["Yaw"].advantages
        assert set(learner.value_normalizers) == {"team"}
    if task == DUAL:
        indices = torch.tensor([2, 0], device=device)
        heads = learner.critics["shared"]
        assert list(heads.heads) == ["Translation", "Yaw"]
        predictions = heads(batch.critic_states["shared"][indices])
        expected = sum(value_loss(predictions[a], b.returns[indices], old_values=b.old_values[indices], clip_range=.2)
                       for a, b in batch.agents.items()) / 2
        torch.testing.assert_close(learner._critic_loss("shared", batch, indices), expected)
    report = learner.optimize(batch)
    assert all(report["critic_" + k].optimizer_steps == 1 for k in learner.critics)
    for opt in learner.critic_optimizers.values():
        assert all(s["step"] == 1 for s in opt.state.values())
    with pytest.raises(ValueError):
        learner.optimize(batch)


@pytest.mark.parametrize("task", CONTROLLERS)
def test_isolated_kl_stop_gradient_and_ownership(task, monkeypatch, tmp_path):
    seed_everything(4)
    learner = small(task, learning_epochs=3, mini_batches=2, shuffle_minibatches=True)
    learner.diagnostics = PolicyDiagnostics(tmp_path / "trace")
    original = ppo.clipped_policy_loss
    signals = iter([.1] * 2 + [0.] * 6)

    def controlled(*args, **kwargs):
        result = original(*args, **kwargs)
        return result._replace(approx_kl=result.approx_kl.new_tensor(next(signals)))

    monkeypatch.setattr(ppo, "clipped_policy_loss", controlled)
    first = learner.agents[0]
    saved = []
    if "Yaw" in learner.models:
        before = [p.detach().clone() for p in learner.models["Yaw"].parameters()]

    def capture(*_):
        saved.append([p.detach().clone() for p in learner.models[first].parameters()])

    learner.optimizers[first].register_step_post_hook(capture)
    with Trainer(learner, ComparisonMock(task)) as trainer:
        report = trainer.run(1)[0]
    stats = report["optimization"]
    assert len(saved) == 2 and stats[first]["stopped_early"] == 1
    assert stats[first]["kl_boundary"] == (.032 if task == "SARL" else .016)
    for p, ref in zip(learner.models[first].parameters(), saved[-1]):
        assert torch.equal(p, ref)
    if task != "SARL":
        assert stats["Yaw"]["optimizer_steps"] == 6 and stats["Yaw"]["stopped_early"] == 0
        assert any(not torch.equal(p, ref) for p, ref in zip(learner.models["Yaw"].parameters(), before))
    for k, opt in learner.critic_optimizers.items():
        assert stats["critic_" + k]["optimizer_steps"] == 6 and opt.param_groups[0]["lr"] == learner.config.learning_rate
    assert all(s.count == 13 for _, (_, _, _, scalers) in learner.parts() for s in scalers.values())
    initial = json.loads((tmp_path / "trace/trace.jsonl").read_text().splitlines()[0])
    assert all(initial["matches"].values())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("task", CONTROLLERS)
def test_exact_mock_resume_and_rejections(task, device, tmp_path):
    seed_everything(123)
    learner = small(task, device)
    path = tmp_path / "one.pt"
    after = tmp_path / "two.pt"
    restored = tmp_path / "restored.pt"
    with Trainer(learner, ComparisonMock(task, device=device)) as trainer:
        trainer.run(1)
        save_checkpoint(path, trainer, include_environment=True)
        with pytest.raises(FileExistsError):
            save_checkpoint(path, trainer)
        second = trainer.run(1)
        save_checkpoint(after, trainer, include_environment=True)
    loaded = load_checkpoint(path, device=device, expected_learner=learner)
    assert loaded.progress.transitions == 12
    with resume_training(loaded, ComparisonMock(task, device=device), exact=True) as trainer:
        assert trainer.run(1) == second
        save_checkpoint(restored, trainer, include_environment=True)
    load = lambda p: torch.load(p, map_location="cpu", weights_only=True)
    assert_tree_equal(load(after), load(restored))
    for a, (width, _) in learner.dimensions.items():
        obs = torch.ones(1, width, device=device)
        assert torch.equal(learner.act(a, obs, deterministic=True).actions,
                           loaded.learner.act(a, obs, deterministic=True).actions)
    other = TEAM if task != TEAM else DUAL
    with pytest.raises(ValueError):
        resolve(other, checkpoint_configuration=configuration(learner))
    with pytest.raises(ValueError):
        load_checkpoint(path, enable_legacy_kl=True)
    for fault in ("contract", "optimizer", "critic_lr", "nonfinite", "missing"):
        payload = load(path)
        assert payload["format_version"] == 3
        owner = next(k for k in payload["agents"] if k.startswith("critic_"))
        state = payload["agents"][owner]["optimizer"]
        if fault == "contract":
            payload["configuration"]["contract"]["state"].reverse()
        elif fault == "optimizer":
            state["state"][0]["exp_avg_sq"].fill_(-1)
        elif fault == "critic_lr":
            state["param_groups"][0]["lr"] *= 2
        elif fault == "missing":
            del state["state"][0]
        else:
            state["state"][0]["exp_avg"].fill_(float("inf"))
        bad = tmp_path / "bad.pt"
        torch.save(payload, bad)
        with pytest.raises(ValueError):
            load_checkpoint(bad)


@pytest.mark.parametrize("task", CONTROLLERS)
def test_underflow_consumes_batch(task):
    learner = small(task)
    with Trainer(learner, ComparisonMock(task)) as trainer:
        buf, _ = trainer.collector.collect()
        batch = learner.prepare_batch(buf)
        batch.agents[learner.agents[0]].old_log_probs.fill_(1000)
        with pytest.raises(ValueError, match="underflow"):
            learner.optimize(batch)
        with pytest.raises(ValueError):
            learner.optimize(batch)
        with pytest.raises(ValueError):
            learner.prepare_batch(buf)


@pytest.mark.parametrize("device", DEVICES)
def test_dual_head_gradient_and_alignment(device):
    seed_everything(42)
    learner = small(DUAL, device, mini_batches=2, shuffle_minibatches=True)
    with Trainer(learner, ComparisonMock(DUAL, device=device)) as trainer:
        buf, _ = trainer.collector.collect()
        batch = learner.prepare_batch(buf)
        indices = torch.tensor([8, 1, 7, 2], device=device)
        critic = learner.critics["shared"]
        predictions = critic(batch.critic_states["shared"][indices])
        independent = []
        for a in learner.agents:
            local = batch.agents[a]
            independent.append(value_loss(predictions[a], local.returns[indices],
                                          old_values=local.old_values[indices], clip_range=.2))
        params = tuple(critic.parameters())
        actual = torch.autograd.grad(learner._critic_loss("shared", batch, indices), params)
        expected = torch.autograd.grad(sum(independent) / 2, params)
        torch.testing.assert_close(actual, expected)
        assert all(torch.isfinite(g).all() for g in actual)
        assert all(head.weight.grad is None for head in critic.heads.values())
        assert not torch.equal(batch.agents["Translation"].returns, batch.agents["Yaw"].returns)


@pytest.mark.parametrize("task", CONTROLLERS)
def test_partial_update_is_consumed(task, monkeypatch):
    learner = small(task)
    with Trainer(learner, ComparisonMock(task)) as trainer:
        buf, _ = trainer.collector.collect()
        batch = learner.prepare_batch(buf)
        broken = next(iter(learner.critic_optimizers.values()))

        def fail():
            raise RuntimeError("deliberate critic error")

        monkeypatch.setattr(broken, "step", fail)
        with pytest.raises(RuntimeError, match="deliberate"):
            learner.optimize(batch)
        assert all(opt.state for opt in learner.optimizers.values())
        with pytest.raises(ValueError):
            learner.optimize(batch)
        with pytest.raises(ValueError):
            learner.update(buf)
        assert all(s.count == 1 for _, (_, _, _, scalers) in learner.parts() for s in scalers.values())
