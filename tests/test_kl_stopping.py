"""Deterministic epoch control with real losses, gradients and Adam steps."""
from dataclasses import asdict, replace
import hashlib

import pytest
import torch

from test_workflow import make_learner, make_env, learning_state, clone_tree, assert_tree_equal
from test_policy_diagnostics import prepared
from uav_control import ppo
from uav_control.checkpoints import _parts, configuration, load_checkpoint, save_checkpoint, resume_training
from uav_control.experiment import resolve
from uav_control.training import Trainer
from uav_control.run_outputs import scalar_metrics


def inject_kl(monkeypatch, values):
    # Override only the reported scalar. PPO still computes the full objective.
    original = ppo.ppo_loss
    it = iter(values)

    def controlled(*args, **kwargs):
        result = original(*args, **kwargs)
        return result._replace(approx_kl=result.approx_kl.new_tensor(next(it)))

    monkeypatch.setattr(ppo, "ppo_loss", controlled)


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("enabled,means,first,epochs", [
    (True, [0., .125, .125, .125], 0, 2),  # second epoch equals the boundary
    (True, [.5, 0.], 1, 1),
    (False, [.5, 0., 0., 0.], 1, 2),
    (True, [.125, .125, .25, .25], 2, 2),
    (True, [.25, 0., 0., 0.], 0, 2),  # one high minibatch, equal mean
])
def test_epoch_mean_and_rate(monkeypatch, adaptive, enabled, means, first, epochs):
    learner = make_learner()
    learner.config = replace(learner.config, kl_threshold=.0625, kl_early_stopping=enabled,
                             adaptive_lr=adaptive)
    inject_kl(monkeypatch, means + [.125] * 4)
    with Trainer(learner, make_env(False)) as trainer:
        report = trainer.run(1)[0]
        d = report["optimization"]["policy"]
        assert d["planned_epochs"] == 2 and d["completed_epochs"] == epochs
        assert d["optimizer_steps"] == epochs * 2 and d["skipped_steps"] == 4 - epochs * 2
        assert d["first_crossing_epoch"] == first and d["stopped_early"] == int(epochs < 2)
        assert d["approx_kl"] == d["mean_epoch_kl"] == sum(means) / len(means)
        assert d["peak_minibatch_kl"] == max(means)
        assert d["kl_boundary"] == .125
        assert d["max_epoch_kl"] == max((x + y) / 2 for x, y in zip(means[::2], means[1::2]))
        expected = learner.config.learning_rate
        if adaptive:
            for left, right in zip(means[::2], means[1::2]):
                if (left + right) / 2 > .125:
                    expected /= 1.5
                elif (left + right) / 2 < .03125:
                    expected *= 1.5
        assert d["learning_rate"] == pytest.approx(expected)
        assert scalar_metrics(report)["optimizer/policy/skipped_steps"] == d["skipped_steps"]
        assert {int(s["step"]) for s in learner.optimizer.state.values()} == {epochs * 2}
        assert trainer.progress.transitions == 12 and trainer.progress.updates == 1
        assert learner.observation_normalizer.count == 13
        assert trainer.run(1)[0]["optimization"]["policy"]["completed_epochs"] == 2
        assert learner.value_normalizer.count == 25


@pytest.mark.parametrize("enabled", [("Yaw",), ("Translation",), ("Translation", "Yaw"), ()])
def test_independent_stops(monkeypatch, enabled):
    learner = make_learner(True)
    learner.configs = {a: replace(c, kl_early_stopping=a in enabled) for a, c in learner.configs.items()}
    inject_kl(monkeypatch, [.05] * 8)
    with Trainer(learner, make_env(True)) as trainer:
        result = trainer.run(1)[0]
        for a, d in result["optimization"].items():
            steps = 2 if a in enabled else 4
            assert d["optimizer_steps"] == steps and d["first_crossing_epoch"] == 1
            assert d["kl_boundary"] == .016 and d["stopped_early"] == (a in enabled)
            assert {int(s["step"]) for s in learner.optimizers[a].state.values()} == {steps}
            assert learner.state_normalizers[a].count == learner.observation_normalizers[a].count == 13


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("multi", [False, True])
def test_enabled_trace_equivalence(monkeypatch, tmp_path, device, multi):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    inject_kl(monkeypatch, [.1] * 8)

    def run(directory):
        learner, batch = prepared(device, multi, directory)
        if multi:
            learner.configs = {a: replace(c, kl_early_stopping=True) for a, c in learner.configs.items()}
        else:
            learner.config = replace(learner.config, kl_early_stopping=True)
        before = asdict(batch)
        result = learner.optimize(batch)
        torch.testing.assert_close(asdict(batch), before, rtol=0, atol=0)
        with pytest.raises(ValueError, match="unconsumed"):
            learner.optimize(batch)
        for d in result.values() if multi else [result]:
            assert d.stopped_early and d.optimizer_steps == 2
        return before, learning_state(learner), torch.get_rng_state(), (
            torch.cuda.get_rng_state() if device == "cuda" else [])

    torch.testing.assert_close(run(None), run(tmp_path / "trace"), rtol=0, atol=0)


@pytest.mark.parametrize("multi", [False, True])
def test_legacy_import_and_resume(tmp_path, multi):
    p = tmp_path / "v1.pt"
    q = tmp_path / "v2.pt"
    with Trainer(make_learner(multi), make_env(multi)) as trainer:
        trainer.run(1)
        save_checkpoint(q, trainer)
        old = clone_tree(learning_state(trainer.learner))
    data = torch.load(q, weights_only=True)
    assert data["format_version"] == 2
    name = next(iter(data["configuration"]["learners"]))
    del data["configuration"]["learners"][name]["kl_early_stopping"]
    torch.save(data, p)
    with pytest.raises(ValueError):
        load_checkpoint(p)
    data["format_version"] = 1
    if multi:
        torch.save(data, p)
        with pytest.raises(ValueError):
            load_checkpoint(p)
        del data["configuration"]["learners"]["Yaw"]["kl_early_stopping"]
    torch.save(data, p)
    assert not any(c.kl_early_stopping for _, _, c, _ in _parts(load_checkpoint(p).learner).values())
    loaded = load_checkpoint(p, enable_legacy_kl=True)
    assert loaded.legacy_import["parent_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert loaded.legacy_import["original"] == data["configuration"]["learners"]
    assert_tree_equal(learning_state(loaded.learner), old)
    task = "MARL" if multi else "SARL"
    cfg = configuration(loaded.learner)
    for conflict in ({"kl_early_stopping": False}, {"gamma": .2}):
        with pytest.raises(ValueError, match="conflict"):
            resolve(task, {"learners": {name: conflict}}, checkpoint_configuration=cfg)
    with resume_training(loaded, make_env(multi)) as trainer:
        trainer.run(1)
        save_checkpoint(q, trainer)
    new = load_checkpoint(q)
    assert new.progress.updates == 2
    assert all(c.kl_early_stopping for _, _, c, _ in _parts(new.learner).values())
    with pytest.raises(ValueError):
        load_checkpoint(q, enable_legacy_kl=True)
    del data["configuration"]["learners"][name]["gamma"]
    torch.save(data, p)
    with pytest.raises(ValueError):
        load_checkpoint(p, enable_legacy_kl=True)


def test_config():
    assert resolve("SARL")["learners"]["policy"]["kl_early_stopping"] is False
    cfg = resolve("MARL", {"learners": {"Yaw": {"kl_early_stopping": True}}})
    assert cfg["learners"]["Yaw"]["kl_early_stopping"]
    assert not cfg["learners"]["Translation"]["kl_early_stopping"]
    for bad in ({"Yaw": {"kl_early_stopping": 1}}, {"policy": {"kl_early_stopping": True}}):
        with pytest.raises(ValueError):
            resolve("MARL", {"learners": bad})


def test_near_constant_channels_and_exploration():
    learner = make_learner()
    scaler = learner.observation_normalizer
    scaler.variance.zero_()
    x = torch.zeros(4, 19)
    x[:, -7:-4] = 1e-7
    assert torch.isfinite(scaler.normalize(x)).all() and scaler.normalize(x).abs().max() == 5
    assert not torch.equal(learner.act(x).actions, learner.act(x).actions)
    with pytest.raises(ValueError, match="finite"):
        learner.act(torch.full_like(x, float("nan")))
