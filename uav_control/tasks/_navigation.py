"""Shared post-physics goal criterion and raw navigation reward components."""

from dataclasses import dataclass, fields
import math

import torch


def _validate_numbers(config, section):
    for field in fields(config):
        value = getattr(config, field.name)
        if field.type is bool:
            continue
        if type(value) not in (int, float) or not abs(value) <= torch.finfo(torch.float32).max:
            raise ValueError(f"{section}.{field.name} must be a finite float32 number")


@dataclass(frozen=True)
class GoalConfig:
    radius: float = 0.25
    hover_seconds: float = 3.0
    bonus: float = 200.0
    terminate_on_success: bool = True

    def __post_init__(self):
        _validate_numbers(self, "goal")
        if self.radius <= 0 or self.hover_seconds <= 0 or self.bonus < 0:
            raise ValueError("goal requires positive radius and hover_seconds and nonnegative bonus")
        if self.terminate_on_success is not True:
            raise ValueError("goal.terminate_on_success must be true for these episodic tasks")

    def required_steps(self, step_dt):
        if not math.isfinite(step_dt) or step_dt <= 0:
            raise ValueError("step_dt must be finite and positive")
        ratio = self.hover_seconds / step_dt
        # Allow a few rounding units from forming dt and dividing at an integer.
        nearest = round(ratio)
        return max(1, nearest if abs(ratio - nearest) <= 4 * math.ulp(ratio) else math.ceil(ratio))


@dataclass(frozen=True)
class RewardConfig:
    distance_reward_scale: float = 20.0
    distance_factor: float = 0.75
    distance_offset: float = 2.0
    progress: float = 0.8
    linear_velocity: float = -0.05
    angular_velocity: float = -0.01
    thrust_smoothing: float = -1.5
    moment_smoothing: float = -1.5

    def __post_init__(self):
        _validate_numbers(self, "rewards")
        if self.distance_factor <= 0 or min(self.distance_reward_scale, self.distance_offset, self.progress) < 0:
            raise ValueError("rewards requires a positive distance factor and nonnegative scales and offset")
        if max(self.linear_velocity, self.angular_velocity, self.thrust_smoothing, self.moment_smoothing) > 0:
            raise ValueError("rewards penalties must be nonpositive")


def advance(task, timeout):
    """Called once per control step before rewards and automatic row resets."""
    position = task._robot.data.root_link_pos_w
    task.goal_distance = torch.linalg.vector_norm(task._desired_pos_w - position, dim=1)
    task.check = task.goal_distance < task.cfg.goal.radius
    task.check_count = torch.where(task.check, task.check_count + 1, 0)
    threshold = task.check_count == task.hover_steps

    reasons = task.actuators.failure_reasons(position[:, 2])
    failure = torch.stack(tuple(reasons.values())).any(dim=0)
    success = threshold & ~failure
    task.bonus = success * task.cfg.goal.bonus
    terminated = failure | success
    diagnostics = getattr(task, "_physical_diagnostics", None)
    if diagnostics is not None:
        diagnostics.boundaries(dict(reasons, goal_occupancy=threshold), failure, success, timeout)
    return terminated


def components(task):
    """Compute each physical term once, using the requested wrench for smoothing."""
    cfg, dt = task.cfg.rewards, task.step_dt
    data = task._robot.data
    distance = task.goal_distance
    previous = torch.linalg.vector_norm(task._desired_pos_w - task.last_pos, dim=1)
    mapped = 1 - torch.tanh(cfg.distance_factor * (distance - cfg.distance_offset))
    return {
        "lin_vel": data.root_com_lin_vel_b.square().sum(dim=1) * cfg.linear_velocity * dt,
        "ang_vel": data.root_com_ang_vel_b.square().sum(dim=1) * cfg.angular_velocity * dt,
        "distance_to_goal": mapped * cfg.distance_reward_scale * dt,
        "encouraging": cfg.progress * (previous - distance) * dt,
        "thrust_smoothing": cfg.thrust_smoothing * (task._thrust[:, 0, 2] - task.last_thrust).square() * dt,
        "moment_smoothing": cfg.moment_smoothing * (task._moment[:, 0] - task.last_moment).square().sum(dim=1) * dt,
        "goal": task.bonus,
    }


def split_rewards(terms):
    shared = {key: terms[key] for key in ("distance_to_goal", "encouraging")}
    half = terms["goal"] * 0.5
    translation = dict(lin_vel=terms["lin_vel"], ang_vel=terms["ang_vel"], **shared, goal=half)
    yaw = dict(**shared, thrust_smoothing=terms["thrust_smoothing"],
               moment_smoothing=terms["moment_smoothing"], goal=half)
    return translation, yaw
