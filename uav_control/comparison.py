"""Comparison-v1 PPO/MAPPO. Each actor and each value network has one owner."""

from dataclasses import dataclass, replace

import torch
from torch import nn

from ._validation import finite
from .controllers import TEAM, contract, validate_comparison
from .losses import value_loss
from .mappo import MAPPOBatch, MAPPOConfig
from .networks import GaussianActor, NetworkConfig, dense_trunk
from .normalization import RunningNormalizer
from .ppo import PPOConfig, _optimize_ppo, _prepare_ppo_batch
from .rollout import StateRolloutBuffer, minibatch_indices


class Critic(nn.Module):
    def __init__(self, network, heads):
        super().__init__()
        widths = network.critic_hidden_sizes
        self.trunk = dense_trunk(network.critic_observation_dim, widths, network.activation)
        self.heads = nn.ModuleDict({name: nn.Linear(widths[-1], 1) for name in heads})

    def forward(self, states):
        hidden = self.trunk(states)
        return {a: head(hidden).squeeze(-1) for a, head in self.heads.items()}


@dataclass(frozen=True)
class CriticReport:
    value_loss: float
    grad_norm: float
    optimizer_steps: int
    learning_rate: float


class ComparisonLearner:
    """Local action sampling, explicit timed critic state and aligned frozen targets."""

    def __init__(self, experiment, device, dtype=torch.float32):
        validate_comparison(experiment)
        self.task = experiment["task"]
        self.contract = contract(self.task)
        self.control = {k: v for k, v in experiment["control"].items() if k != "request_violation_mode"}
        self.rewards = experiment["rewards"].copy()
        self.agents = tuple(self.contract["features"])
        self.team = self.task == TEAM
        self.layout = self.contract["critics"]
        config = PPOConfig if self.task == "SARL" else MAPPOConfig
        self.configs = {a: config(**experiment["learners"][a]) for a in self.agents}
        self.config = self.configs[self.agents[0]]
        self.horizon = self.config.horizon
        networks = {a: NetworkConfig(**experiment["networks"][a]) for a in self.agents}
        self.dimensions = {a: (c.observation_dim, c.action_dim) for a, c in networks.items()}
        self.state_dim = networks[self.agents[0]].critic_observation_dim
        # Always initialize all local policies first, in a stable order.
        self.models = {a: GaussianActor(c).to(device=device, dtype=dtype) for a, c in networks.items()}
        self.critics = {key: Critic(networks.get(key, networks[self.agents[0]]), heads).to(device=device, dtype=dtype)
                        for key, heads in self.layout.items()}
        self.device = self.models[self.agents[0]].log_std.device
        self.dtype = dtype
        self.optimizers = {a: torch.optim.Adam(m.parameters(), lr=self.configs[a].learning_rate)
                           for a, m in self.models.items()}
        self.critic_optimizers = {k: torch.optim.Adam(m.parameters(), lr=self.config.learning_rate)
                                  for k, m in self.critics.items()}
        params = [p.untyped_storage().data_ptr() for m in (*self.models.values(), *self.critics.values())
                  for p in m.parameters()]
        if len(set(params)) != len(params):
            raise ValueError("Comparison owners must not share parameter storage")
        options = dict(device=self.device, epsilon=self.config.normalization_epsilon)
        self.observation_normalizers = {a: RunningNormalizer(c.observation_dim, clip=self.config.observation_clip,
                                                             **options) for a, c in networks.items()}
        self.state_normalizers = {k: RunningNormalizer(self.state_dim, clip=getattr(self.config, "state_clip", 5.),
                                                      **options) for k in self.critics}
        self.value_normalizers = {h: RunningNormalizer(1, clip=None, **options)
                                  for heads in self.layout.values() for h in heads}
        self.diagnostics = self._pending = None
        self.goal_metrics = {}

    def parts(self):
        for a, model in self.models.items():
            yield a, (model, self.optimizers[a], self.configs[a], {"observation": self.observation_normalizers[a]})
        for key, model in self.critics.items():
            scalers = {"state": self.state_normalizers[key]}
            scalers.update({h: self.value_normalizers[h] for h in self.layout[key]})
            yield "critic_" + key, (model, self.critic_optimizers[key], self.config, scalers)

    def _ready_for_collection(self):
        if self._pending is not None:
            raise RuntimeError("Optimize the pending comparison batch before collection")

    @torch.no_grad()
    def act(self, agent, observations, *, deterministic=False):
        self._ready_for_collection()
        inputs = self.observation_normalizers[agent].normalize(observations)
        step = self.models[agent].sample_policy(inputs, deterministic=deterministic)
        if self.diagnostics is not None:
            self.diagnostics.collect(agent, observations, inputs, step, self.horizon)
        return step

    @torch.no_grad()
    def values(self, states):
        self._ready_for_collection()
        values = {}
        for key, model in self.critics.items():
            for head, value in model(self.state_normalizers[key].normalize(states)).items():
                values[head] = self.value_normalizers[head].denormalize(value[:, None]).squeeze(-1)
        return {a: values["team" if self.team else a] for a in self.agents}

    def new_buffer(self, num_envs):
        return StateRolloutBuffer(self.horizon, num_envs, self.dimensions, self.state_dim,
                                  device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def prepare_batch(self, buffer):
        self._ready_for_collection()
        if buffer.prepared or buffer.agent_dimensions != self.dimensions or buffer.state_dim != self.state_dim:
            raise ValueError("Consumed or incompatible comparison rollout")
        n = self.horizon * buffer.num_envs
        if buffer.horizon != self.horizon or n % self.config.mini_batches:
            raise ValueError("Inconsistent horizon or minibatch partition")
        rollout = buffer.snapshot()
        if rollout.states.dtype != self.dtype or rollout.states.device != self.device:
            raise ValueError("Rollout dtype/device mismatch")
        raw = rollout.states.reshape(n, self.state_dim)
        states = {k: s.normalize(raw) for k, s in self.state_normalizers.items()}
        batches = {}
        for a in self.agents:
            r = rollout.agents[a]
            obs = self.observation_normalizers[a]
            if self.team and a == "Yaw":
                # Both physical reward slots must be exact copies of the common reward.
                for field in ("rewards", "values", "terminated", "truncated", "next_values"):
                    left, right = getattr(r, field), getattr(rollout.agents["Translation"], field)
                    if not torch.allclose(left, right, rtol=0, atol=0, equal_nan=True):
                        raise ValueError(f"Inconsistent team {field}")
                local = r.observations.reshape(n, -1)
                batches[a] = replace(batches["Translation"], observations=obs.normalize(local),
                                     raw_observations=local, actions=r.actions.reshape(n, -1),
                                     old_log_probs=r.log_probs.reshape(n))
            else:
                value = self.value_normalizers["team" if self.team else a]
                batches[a] = _prepare_ppo_batch(r, self.configs[a], obs, value)
        buffer.prepared = True
        self._pending = MAPPOBatch(batches, states, raw)
        return self._pending

    def _critic_loss(self, key, batch, indices):
        predictions = self.critics[key](batch.critic_states[key][indices])
        losses = []
        for head, prediction in predictions.items():
            target = batch.agents["Translation" if head == "team" else head]
            losses.append(value_loss(prediction, target.returns[indices], old_values=target.old_values[indices],
                                     clip_range=self.config.value_clip))
        return torch.stack(losses).mean()

    def optimize(self, batch, *, generator=None):
        if batch is None or batch is not self._pending:
            raise ValueError("Expected this learner's pending unconsumed batch")
        self._pending = None
        c = self.config
        schedule = [tuple(minibatch_indices(len(batch.raw_states), c.mini_batches, device=self.device,
                                            shuffle=c.shuffle_minibatches, generator=generator))
                    for _ in range(c.learning_epochs)]
        reports = {}
        for a, model in self.models.items():
            local = batch.agents[a]
            trace = self.diagnostics.begin(a, model, local) if self.diagnostics is not None else None
            reports[a] = _optimize_ppo(model, self.optimizers[a], local, self.configs[a],
                                       schedule=schedule, trace=trace)
        for key, model in self.critics.items():
            optimizer = self.critic_optimizers[key]
            totals = torch.zeros(2, dtype=torch.float64, device=self.device)
            for epoch in schedule:
                for indices in epoch:
                    loss = self._critic_loss(key, batch, indices)
                    optimizer.zero_grad(set_to_none=True)
                    (c.value_coefficient * loss).backward()
                    norm = nn.utils.clip_grad_norm_(model.parameters(), c.max_grad_norm, error_if_nonfinite=True)
                    optimizer.step()
                    totals += torch.stack((loss.detach(), norm))
            for p in model.parameters():
                finite(p, "updated critic")
            steps = c.learning_epochs * c.mini_batches
            reports["critic_" + key] = CriticReport(*(totals / steps).tolist(), steps, c.learning_rate)
        for a, scaler in self.observation_normalizers.items():
            local = batch.agents[a]
            start = 3 if a == "Yaw" else 9
            cols = slice(start, start + 3)
            normalized = local.observations[:, cols]
            raw = local.raw_observations[:, cols].double()
            z = (raw - scaler.mean[cols]) / (scaler.variance[cols].sqrt() + scaler.epsilon)
            self.goal_metrics.update({f"goal_input/{a}/normalized_abs_max": normalized.abs().max().item(),
                                      f"goal_input/{a}/clipped_fraction": (z.abs() > scaler.clip).float().mean().item()})
            scaler.update(local.raw_observations)
        for scaler in self.state_normalizers.values():
            scaler.update(batch.raw_states)
        for h, scaler in self.value_normalizers.items():
            scaler.update(batch.agents["Translation" if h == "team" else h].reward_returns[:, None])
        return reports

    def update(self, buffer, *, generator=None):
        return self.optimize(self.prepare_batch(buffer), generator=generator)
