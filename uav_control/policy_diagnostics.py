"""Optional read-only traces for the feedforward PPO and MAPPO learners.

Attach learner.diagnostics = PolicyDiagnostics(fresh_directory, completed_updates)
before collection. Use one instance per training run. Counts attempted updates
per policy. Retains at most one rollout per agent and writes scalar summaries
plus up to 64 offending rows on a ratio failure. Never resume a failed update.
"""
from collections import deque
import json
from pathlib import Path

import torch


def _summary(values):
    values = values.detach().double().cpu()
    finite = values[torch.isfinite(values)]
    result = {"nonfinite": values.numel() - finite.numel()}
    if finite.numel():
        q = torch.tensor([0., .01, .5, .99, .999, 1.], dtype=torch.float64)
        result.update(zip(("min", "p01", "median", "p99", "p999", "max"),
                          torch.quantile(finite, q).tolist()))
        result["mean"] = finite.mean().item()
    return result


def _std(model):
    return model.log_std.clamp(model.config.min_log_std, model.config.max_log_std).exp()


def _actor(model):
    return torch.cat([p.flatten() for p in (*model.policy_trunk.parameters(),
                                            *model.policy_head.parameters(), model.log_std)])


class PolicyDiagnostics:
    def __init__(self, directory, completed_updates=0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.completed = completed_updates
        self.updates = {}
        self.samples = {}

    def record(self, **data):
        with (self.directory / "trace.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(data, allow_nan=False) + "\n")

    @torch.no_grad()
    def collect(self, agent, raw, inputs, step, horizon):
        samples = self.samples.setdefault(agent, deque(maxlen=horizon))
        samples.append(tuple(x.clone() for x in (raw, inputs, step.actions, step.log_probs)))

    @torch.no_grad()
    def begin(self, agent, model, batch):
        update = self.updates.get(agent, self.completed) + 1
        self.updates[agent] = update
        samples = self.samples.pop(agent, ())
        matches = {}
        for key, collected in zip(("raw_observations", "observations", "actions", "old_log_probs"),
                                  zip(*samples)):
            matches[key] = torch.equal(torch.cat(collected), getattr(batch, key))
        log_probs = model.policy_log_probs(batch.observations, batch.actions)
        delta = log_probs - batch.old_log_probs
        ratio = delta.exp()
        # Different GEMM batch shapes can round differently. Absolute log and
        # ratio tolerances are reporting thresholds only, never loss guards.
        tolerance = 1e-4 if delta.dtype == torch.float32 else 1e-10
        context = dict(agent=agent, update=update, dtype=str(delta.dtype), device=str(delta.device))
        self.record(**context, kind="initial", matches=matches, tolerance=tolerance,
                    delta=_summary(delta), ratio=_summary(ratio),
                    outside=int((~((delta.abs() <= tolerance) &
                                   ((ratio - 1).abs() <= tolerance))).sum()),
                    obs_abs_max=batch.observations.abs().amax(0).tolist(),
                    std=_std(model).tolist())
        return _Trace(self, context, model, batch, samples[0][0].shape[0] if samples else None)


class _Trace:
    def __init__(self, writer, context, model, batch, num_envs):
        self.writer, self.context = writer, context
        self.model, self.batch, self.num_envs = model, batch, num_envs
        self.old_mean = model.policy_mean(batch.observations)
        self.old_std = _std(model)
        self.parameters = _actor(model)
        self.gradients = []

    @torch.no_grad()
    def before(self, epoch, minibatch, indices, new, rate):
        batch = self.batch
        old = batch.old_log_probs[indices]
        delta = new - old
        ratio = delta.exp()
        invalid = ~torch.isfinite(ratio)
        bad = (ratio == 0) | invalid
        mean = self.model.policy_mean(batch.observations[indices])
        shift = ((mean - self.old_mean[indices]) / self.old_std).norm(dim=-1)
        std = _std(self.model)
        worst = delta.argmin()
        row = indices[worst]
        self.step = dict(**self.context, epoch=epoch, minibatch=minibatch, lr=rate,
                         min_index=int(row), min_shift=float(shift[worst]),
                         min_obs_abs_max=float(batch.observations[row].abs().max()),
                         previous_grad=self.gradients[-1] if self.gradients else None,
                         old=_summary(old), new=_summary(new), delta=_summary(delta),
                         kl=_summary(torch.expm1(delta) - delta), shift=_summary(shift),
                         std=std.tolist(), old_std=self.old_std.tolist(),
                         zeros=int((ratio == 0).sum()), nonfinite=int(invalid.sum()))
        if bad.any():
            # Persist before the original loss validation raises. No optimizer
            # step or gradient is attributed to this minibatch.
            self.step["kind"] = "failure"
            self.writer.record(**self.step)
            rows = bad.nonzero().flatten()[:64]
            flat = indices[rows]
            tensors = dict(indices=flat, actions=batch.actions[flat], old=old[rows],
                           new=new[rows], delta=delta[rows], ratio=ratio[rows],
                           raw_observations=batch.raw_observations[flat],
                           observations=batch.observations[flat], advantages=batch.advantages[flat],
                           old_mean=self.old_mean[flat], mean=mean[rows], old_scale=self.old_std,
                           scale=std)
            torch.save(dict(context=self.step, num_envs=self.num_envs, gradients=self.gradients,
                            **{k: v.detach().cpu().clone() for k, v in tensors.items()}),
                       self.writer.directory / "failure.pt")

    @torch.no_grad()
    def after(self, grad_norm):
        parameters = _actor(self.model)
        self.gradients.append(grad_norm.item())
        self.writer.record(**self.step, kind="step", grad=grad_norm.item(),
                           actor_step=(parameters - self.parameters).norm().item())
        self.parameters = parameters
