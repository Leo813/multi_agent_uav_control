"""Local navigation coordinates shared by both native tasks."""

from dataclasses import dataclass, fields
import math

import torch


_GOAL_FIELDS = {
    "fixed": ("goal_position",),
    "uniform_box": ("goal_x_range", "goal_y_range", "goal_z_range"),
    "radial": ("horizontal_distance_range", "goal_z_range"),
}


@dataclass(frozen=True)
class ScenarioConfig:
    mode: str = "fixed"
    start_position: tuple[float, float, float] = (0.0, 0.0, 1.0)
    goal_position: tuple[float, float, float] | None = None
    goal_x_range: tuple[float, float] | None = None
    goal_y_range: tuple[float, float] | None = None
    goal_z_range: tuple[float, float] | None = None
    horizontal_distance_range: tuple[float, float] | None = None

    def __post_init__(self):
        if not isinstance(self.mode, str) or self.mode not in _GOAL_FIELDS:
            raise ValueError("scenario.mode must be fixed, uniform_box or radial")
        if self.mode == "fixed" and self.goal_position is None:
            object.__setattr__(self, "goal_position", (1.0, 0.0, 1.0))
        maximum = torch.finfo(torch.float32).max
        for field in fields(self):
            name = field.name
            if name == "mode":
                continue
            value = getattr(self, name)
            if name != "start_position" and name not in _GOAL_FIELDS[self.mode]:
                if value is not None:
                    raise ValueError(f"scenario.{name} is unsupported in {self.mode} mode")
                continue
            length = 2 if name.endswith("_range") else 3
            if not isinstance(value, (list, tuple)) or len(value) != length:
                raise ValueError(f"scenario.{name} requires an array of length {length}")
            if any(type(x) not in (int, float) or not abs(x) <= maximum for x in value):
                raise ValueError(f"scenario.{name} requires finite float32 numbers")
            if length == 2 and not 0 <= value[1] - value[0] <= maximum:
                raise ValueError(f"scenario.{name} requires ordered endpoints with finite float32 span")
            object.__setattr__(self, name, tuple(map(float, value)))
        if self.mode == "radial":
            low, high = self.horizontal_distance_range
            if low < 0 or any(abs(x) + high > maximum for x in self.start_position[:2]):
                raise ValueError("scenario.horizontal_distance_range requires nonnegative radii and finite targets")

    def validate_altitudes(self, control):
        targets = (self.goal_position[2],) if self.mode == "fixed" else self.goal_z_range
        if not all(control.min_altitude <= z <= control.max_altitude for z in (self.start_position[2], *targets)):
            raise ValueError("scenario start and goal altitudes must lie within the control altitude limits")

    def to_dict(self):
        """Only active fields are valid in a reusable JSON experiment."""
        return {"mode": self.mode, "start_position": self.start_position,
                **{name: getattr(self, name) for name in _GOAL_FIELDS[self.mode]}}

    def place(self, origins, positions):
        """Write batched world starts and return world goals for just the reset rows."""
        for axis, offset in enumerate(self.start_position):
            positions[:, axis] = origins[:, axis] + offset
        goals = torch.empty_like(origins)
        if self.mode == "fixed":
            for axis, offset in enumerate(self.goal_position):
                goals[:, axis] = origins[:, axis] + offset
            return goals

        if self.mode == "uniform_box":
            goals[:, 0].uniform_(*self.goal_x_range)
            goals[:, 1].uniform_(*self.goal_y_range)
        else:
            radius = torch.empty_like(origins[:, 0]).uniform_(*self.horizontal_distance_range)
            angle = torch.empty_like(radius).uniform_(0.0, math.tau)
            goals[:, 0] = self.start_position[0] + radius * angle.cos()
            goals[:, 1] = self.start_position[1] + radius * angle.sin()
        goals[:, 2].uniform_(*self.goal_z_range)
        return goals + origins
