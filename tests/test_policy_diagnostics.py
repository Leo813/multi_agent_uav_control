import json
from dataclasses import asdict

import pytest
import torch

from uav_control.checkpoints import _parts
from uav_control.mappo import AGENTS, MAPPOConfig, MAPPOLearner
from uav_control.networks import ActorCritic, NetworkConfig
from uav_control.policy_diagnostics import PolicyDiagnostics
from uav_control.ppo import PPOConfig, PPOLearner


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def prepared(device, multi, directory, n=8):
    torch.manual_seed(135)
    options = dict(horizon=2, mini_batches=2, learning_epochs=2, shuffle_minibatches=True)
    if multi:
        models = {a: ActorCritic(NetworkConfig(3, 1, (8,), shared=False,
                                               critic_observation_dim=6)).to(device) for a in AGENTS}
        learner = MAPPOLearner(models, {a: MAPPOConfig(**options) for a in AGENTS})
    else:
        learner = PPOLearner(ActorCritic(NetworkConfig(3, 1, (8,))).to(device), PPOConfig(**options))
    if directory:
        learner.diagnostics = PolicyDiagnostics(directory, 800)
    buffer = learner.new_buffer(n)
    for _ in range(2):
        samples = {}
        states = torch.randn(n, 6, device=device)
        for agent, obs in zip(_parts(learner), states.chunk(2, dim=1)):
            step = learner.act(agent, obs) if multi else learner.act(obs)
            values = learner.predict_values(agent, states) if multi else step.values
            done = torch.zeros(n, device=device, dtype=torch.bool)
            samples[agent] = dict(observations=obs, actions=step.actions, log_probs=step.log_probs,
                                  rewards=torch.randn_like(values), values=values, next_values=values,
                                  terminated=done, truncated=done)
        if multi:
            buffer.add(states=states, **{k: {a: samples[a][k] for a in AGENTS}
                                        for k in samples["Yaw"]})
        else:
            buffer.add(**samples["policy"])
    return learner, learner.prepare_batch(buffer)


def records(directory):
    return [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("multi", [False, True])
def test_read_only_and_identical_updates(tmp_path, device, multi):
    def run(directory):
        learner, batch = prepared(device, multi, directory)
        before = asdict(batch)
        learner.optimize(batch)
        torch.testing.assert_close(before, asdict(batch), rtol=0, atol=0)
        states = {a: (model.state_dict(), opt.state_dict(),
                      [s.state_dict() for s in scalers.values() if s is not None])
                  for a, (model, opt, _, scalers) in _parts(learner).items()}
        return before, states, torch.get_rng_state(), torch.cuda.get_rng_state() if device == "cuda" else []

    directory = tmp_path / "trace"
    torch.testing.assert_close(run(None), run(directory), rtol=0, atol=0)
    rows = records(directory)
    count = 2 if multi else 1
    assert len(rows) == count * 5
    for row in rows[:count]:
        assert row["kind"] == "initial" and row["outside"] == 0
        assert len(row["matches"]) == 4 and all(row["matches"].values())
    assert all(r["kind"] == "step" and r["actor_step"] > 0 for r in rows[count:])
    assert not (directory / "failure.pt").exists()


@pytest.mark.parametrize("multi", [False, True])
def test_underflow_after_step_is_preserved_and_bounded(tmp_path, device, multi):
    directory = tmp_path / "trace"
    learner, batch = prepared(device, multi, directory, n=80)
    agent = "Yaw" if multi else "policy"
    model, opt, _, _ = _parts(learner)[agent]

    @torch.no_grad()
    def force_shift(*args):
        model.policy_head.bias.add_(100)

    opt.register_step_post_hook(force_shift)
    with pytest.raises(ValueError, match="probability ratio underflowed to zero"):
        learner.optimize(batch)
    with pytest.raises(ValueError, match="unconsumed"):
        learner.optimize(batch)
    saved = torch.load(directory / "failure.pt", weights_only=True)
    row = records(directory)[-1]
    assert row == saved["context"] and row["agent"] == agent and row["update"] == 801
    assert row["epoch"] == 1 and row["minibatch"] == 2 and len(saved["gradients"]) == 1
    assert row["zeros"] == 80 and row["nonfinite"] == 0 and saved["indices"].numel() == 64
    assert (saved["ratio"] == 0).all() and torch.isfinite(saved["new"]).all()
    source = batch.agents[agent] if multi else batch
    assert torch.equal(saved["actions"], source.actions.cpu()[saved["indices"]])


def test_diagnostic_flags_mismatched_rollout(tmp_path):
    directory = tmp_path / "trace"
    learner, batch = prepared("cpu", False, directory)
    batch.actions.clamp_(-0.01, 0.01)
    batch.observations.add_(0.1)
    learner.diagnostics.begin("policy", learner.model, batch)
    row, = records(directory)
    assert not row["matches"]["actions"] and not row["matches"]["observations"]
    assert row["matches"]["old_log_probs"] and row["outside"] > 0


def test_overflow_diagnostic_keeps_nonfinite_guard(tmp_path, device):
    directory = tmp_path / "trace"
    learner, batch = prepared(device, False, directory)
    batch.old_log_probs.sub_(150)
    with pytest.raises(ValueError, match="probability ratio"):
        learner.optimize(batch)
    initial, failure = records(directory)
    assert not initial["matches"]["old_log_probs"] and initial["ratio"]["nonfinite"] == 16
    assert failure["nonfinite"] == 8 and failure["zeros"] == 0
    assert failure["kind"] == "failure" and not learner.optimizer.state
