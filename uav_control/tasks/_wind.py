"""World-frame episode winds and control-rate Gaussian disturbances."""

from dataclasses import asdict, dataclass
import math

import torch

from ._compat import quat_apply_inverse


def _number(value, name, *, signed=False):
    if type(value) not in (float, int) or not abs(value) <= torch.finfo(torch.float32).max:
        raise ValueError(f"wind.{name} requires finite float32 numbers")
    if not signed and value < 0:
        raise ValueError(f"wind.{name} must be nonnegative")
    return float(value)


def _components(value, name, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"wind.{name} requires {length} components")
    return tuple(_number(x, name, signed=name == "vector") for x in value)


@dataclass(frozen=True)
class WindConfig:
    mode: str = "zero"
    force_observation_std: float = 0.003
    assignment: str | None = None
    vector: tuple[float, float, float] | None = None
    speed_range: tuple[float, float] | None = None
    sigma: float | tuple[float, float, float] | None = None
    correlation_time: float | None = None

    def __post_init__(self):
        if self.mode not in ("zero", "constant", "gaussian"):
            raise ValueError("wind.mode must be zero, constant or gaussian")
        _number(self.force_observation_std, "force_observation_std")
        if self.mode != "gaussian" and (self.sigma is not None or self.correlation_time is not None):
            raise ValueError("wind.sigma and wind.correlation_time require gaussian mode")
        if self.mode == "zero":
            if any(x is not None for x in (self.assignment, self.vector, self.speed_range)):
                raise ValueError("zero wind does not accept an assignment, vector or speed_range")
            return
        if self.assignment == "fixed_vector":
            if self.speed_range is not None:
                raise ValueError("wind.speed_range is unsupported for fixed_vector")
            object.__setattr__(self, "vector", _components(self.vector, "vector", 3))
        elif self.assignment in ("eight_directions", "random_direction"):
            if self.vector is not None:
                raise ValueError("wind.vector requires fixed_vector")
            bounds = _components(self.speed_range, "speed_range", 2)
            if bounds[0] > bounds[1]:
                raise ValueError("wind.speed_range endpoints must be ordered")
            object.__setattr__(self, "speed_range", bounds)
        else:
            raise ValueError("wind.assignment must be fixed_vector, eight_directions or random_direction")
        if self.mode == "gaussian":
            sigma = (self.sigma,) * 3 if type(self.sigma) in (int, float) else self.sigma
            object.__setattr__(self, "sigma", _components(sigma, "sigma", 3))
            _number(self.correlation_time, "correlation_time")

    def to_dict(self):
        return {key: value for key, value in asdict(self).items() if value is not None}


class WindState:
    """Keep the task's actual wind buffer and per-row mean and deviation on device."""

    def __init__(self, actual, config, control_dt):
        self.actual = actual
        self.config = config
        self.mean = torch.zeros_like(actual)
        self.delta = torch.zeros_like(actual)
        if config.assignment == "fixed_vector":
            self.vector = actual.new_tensor(config.vector)
        elif config.assignment == "eight_directions":
            d = math.sqrt(0.5)
            self.directions = actual.new_tensor([(1, 0), (d, d), (0, 1), (-d, d),
                                                 (-1, 0), (-d, -d), (0, -1), (d, -d)])
        self.sigma = None
        if config.mode == "gaussian" and any(config.sigma):
            self.sigma = actual.new_tensor(config.sigma)
            tau = config.correlation_time
            ratio = control_dt / tau if tau else math.inf
            self.alpha = math.exp(-ratio)
            # Stable sqrt(1 - alpha**2) even for very long correlation times.
            self.innovation_std = self.sigma * math.sqrt(-math.expm1(-2 * ratio))

    def reset(self, ids):
        """Assign only the new episodes, starting fluctuations in stationarity."""
        if self.config.mode == "zero":
            self.actual[ids] = 0
            return
        if self.config.assignment == "fixed_vector":
            self.mean[ids] = self.vector
        else:
            count = len(ids)
            speeds = self.actual.new_empty((count, 1)).uniform_(*self.config.speed_range)
            if self.config.assignment == "eight_directions":
                indices = torch.randint(8, (count,), device=self.actual.device)
                directions = self.directions[indices]
            else:
                angles = self.actual.new_empty(count).uniform_(0, math.tau)
                directions = torch.stack((angles.cos(), angles.sin()), dim=1)
            self.mean[ids, :2] = speeds * directions
        if self.sigma is not None:
            self.delta[ids] = self.actual.new_empty((len(ids), 3)).normal_() * self.sigma
        self.actual[ids] = self.mean[ids] + self.delta[ids]

    def advance(self):
        """Take one exact OU transition before the control interval's physics steps."""
        if self.sigma is not None:
            self.delta.mul_(self.alpha).addcmul_(self.innovation_std, torch.randn_like(self.delta))
            torch.add(self.mean, self.delta, out=self.actual)


def reset_wind(task, ids, root):
    """Reset observations use the new pose and COM velocity, both supplied in world axes."""
    task.wind_state.reset(ids)
    if task.cfg.wind.mode == "zero":
        task.external_forces[ids] = 0
    else:
        relative = root[:, 7:10] - task.wind_vel[ids]
        task.external_forces[ids] = -task.w_coefficient * quat_apply_inverse(root[:, 3:7], relative)
