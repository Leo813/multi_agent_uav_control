"""Tensor-only adapters for the Isaac Lab 2.2.1 direct-environment API."""

import torch

from .environments import MultiObservation, MultiStepResult, StepResult


AGENTS = ("Translation", "Yaw")


class _Adapter:
    def __init__(self, environment, *, bootstrap_truncations=False):
        if bootstrap_truncations:
            raise ValueError("Isaac Lab 2.2.1 step() does not supply final pre-reset inputs; "
                             "bootstrap_truncations must be False")
        self.environment = environment
        self.native = environment.unwrapped
        self.num_envs = self.native.num_envs
        self.device = torch.device(self.native.device)
        self.dtype = torch.float32
        self.controller = getattr(getattr(self.native, "cfg", None), "comparison_controller", None)
        self.closed = False
        self.physical_diagnostics = None

    def enable_physical_diagnostics(self):
        """Attach before reset. Native extras may be stale and are never sampled."""
        from .physical_diagnostics import PhysicalDiagnostics

        self.physical_diagnostics = PhysicalDiagnostics(self.num_envs, self.device)
        # Revised A shares the measurements but keeps the native, untimed state.
        if self.controller or getattr(getattr(self.native, "cfg", None), "revised_a", False):
            from .approach import Approach
            self.physical_diagnostics.approach = Approach(self.num_envs, self.device,
                                                          self.native.cfg.scenario, self.native.cfg.goal.radius)
        self.native._physical_diagnostics = self.physical_diagnostics

    def _tensor(self, value, shape, *, boolean=False):
        dtype = torch.bool if boolean else self.dtype
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or value.dtype != dtype or value.device != self.device):
            raise ValueError(f"Native tensor must have shape {shape}, dtype {dtype}, device {self.device}")
        return value

    def _flags(self, value):
        return self._tensor(value, (self.num_envs,), boolean=True)

    def close(self):
        if not self.closed:
            self.closed = True
            if self.physical_diagnostics is not None:
                self.native._physical_diagnostics = None
            self.environment.close()


class IsaacLabSARLAdapter(_Adapter):
    """Native observations are already post-reset; never reset again in step()."""
    def _observations(self, observations):
        if self.controller:
            return MultiObservation({"policy": self._tensor(observations["policy"], (self.num_envs, 21))},
                                    self._tensor(observations["critic"], (self.num_envs, 22)))
        return self._tensor(observations["policy"], (self.num_envs, 19))

    def reset(self):
        observations, _extras = self.environment.reset()
        return self._observations(observations)

    def step(self, actions):
        if self.controller:
            actions = actions["policy"]
        actions = self._tensor(actions, (self.num_envs, 4)).detach().clone()
        observations, rewards, terminated, truncated, _extras = self.environment.step(actions)
        if self.controller:
            return MultiStepResult(self._observations(observations), {"policy": self._tensor(rewards, (self.num_envs,))},
                                   {"policy": self._flags(terminated)}, {"policy": self._flags(truncated)})
        return StepResult(self._observations(observations),
                          self._tensor(rewards, (self.num_envs,)),
                          self._flags(terminated), self._flags(truncated))


class IsaacLabMARLAdapter(_Adapter):
    """One physical step, separate rewards/flags, Translation-then-Yaw critic state."""
    def __init__(self, environment, *, bootstrap_truncations=False):
        super().__init__(environment, bootstrap_truncations=bootstrap_truncations)
        expected = 45 if self.controller else -1
        if tuple(self.native.possible_agents) != AGENTS or self.native.cfg.state_space != expected:
            raise ValueError(f"Expected Translation/Yaw order and native state_space = {expected}")

    def _mapping(self, values, dimensions=None, *, boolean=False):
        if set(values) != set(AGENTS):
            raise ValueError("Expected exactly Translation and Yaw")
        return {a: self._tensor(values[a], (self.num_envs,) if dimensions is None
                                else (self.num_envs, dimensions[a]), boolean=boolean) for a in AGENTS}

    def _observations(self, observations):
        if self.controller:
            return MultiObservation(self._mapping(observations, {"Translation": 27, "Yaw": 17}),
                                    self._tensor(self.native.state(), (self.num_envs, 45)))
        local = self._mapping(observations, {"Translation": 25, "Yaw": 16})
        # v2.2.1 state() concatenates obs_dict in possible_agents order. The
        # constructor checks that order and state_space; no CPU round trip.
        states = self._tensor(self.native.state(), (self.num_envs, 41))
        return MultiObservation(local, states)

    def reset(self):
        observations, _extras = self.environment.reset()
        return self._observations(observations)

    def step(self, actions):
        owned = {a: v.detach().clone() for a, v in
                 self._mapping(actions, {"Translation": 4, "Yaw": 1}).items()}
        observations, rewards, terminated, truncated, _extras = self.environment.step(owned)
        # Native reset = all(terminated) OR all(truncated). Thus every physical
        # reset bounds both trajectories. Preserve individual flags, including
        # boundaries which do not reset the physical environment.
        return MultiStepResult(self._observations(observations), self._mapping(rewards),
                               self._mapping(terminated, boolean=True),
                               self._mapping(truncated, boolean=True))
