"""Restorable comparison-v1 tensor fixture. No physics or simulator dependencies."""

import torch

from uav_control.controllers import TEAM, contract
from uav_control.environments import MultiObservation, MultiStepResult
from uav_control.tasks._comparison import timed_state


class ComparisonMock:
    def __init__(self, controller, num_envs=4, device="cpu", dtype=torch.float32):
        self.controller = controller
        self.agents = tuple(contract(controller)["features"])
        self.num_envs, self.dtype = num_envs, dtype
        self.x = torch.zeros(num_envs, 4, device=device, dtype=dtype)
        self.device = self.x.device
        self.index = torch.arange(num_envs, device=device)
        self.age = torch.zeros_like(self.index)
        self.closed = False

    def _observe(self):
        local = {}
        for a in self.agents:
            width = {"Translation": 27, "Yaw": 17, "policy": 21}[a]
            obs = self.x.new_zeros(self.num_envs, width)
            obs[:, :3] = self.x[:, :3]
            start = 3 if a == "Yaw" else 9
            obs[:, start:start + 3] = .5 - self.x[:, :3]
            motors = -5 if a == "Yaw" else -6
            obs[:, motors:motors + 4] = self.x.abs().clamp_max(1)
            if a != "Yaw":
                obs[:, -2] = .25
            obs[:, -1] = (self.x[:, 0] > 0).to(self.dtype) / 150
            local[a] = obs
        return MultiObservation(local, timed_state(local, self.age, 1000))

    def reset(self):
        self.age.zero_()
        self.x.zero_()
        return self._observe()

    def step(self, actions):
        for value in actions.values():
            value.clamp_(-.5, .5)  # Deliberate in-place mutation of execution actions.
        self.x.add_(.1 * actions[self.agents[0]])
        if "Yaw" in actions:
            self.x[:, 3:].add_(.05 * actions["Yaw"])
        self.age.add_(1)
        done = self.age >= 2 + self.index % 3
        terminated = done & (self.index % 2 == 0)
        truncated = done & ~terminated
        system = 1 - self.x.square().sum(1)
        rewards = {a: system if self.controller == TEAM or a != "Yaw" else 2 - self.x[:, 3].square()
                   for a in self.agents}
        self.x[done] = 0
        self.age[done] = 0
        return MultiStepResult(self._observe(), rewards, {a: terminated for a in self.agents},
                               {a: truncated for a in self.agents})

    def state_dict(self):
        return dict(controller=self.controller, x=self.x.clone(), age=self.age.clone())

    def load_state_dict(self, state):
        if state["controller"] != self.controller:
            raise ValueError("Incompatible mock controller")
        self.x.copy_(state["x"])
        self.age.copy_(state["age"])
        return self._observe()

    def close(self):
        self.closed = True
