"""Shared post-physics goal criterion and raw navigation reward components."""

from dataclasses import dataclass, fields
import math

import torch

from . import _comparison


def _validate_numbers(config, section):
    for field in fields(config):
        value = getattr(config, field.name)
        if field.type in (bool, str):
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
    distance_offset: float | None = None
    progress: float | None = None
    linear_velocity: float = -0.05
    angular_velocity: float = -0.01
    thrust_smoothing: float = -1.5
    moment_smoothing: float = -1.5
    profile: str = "legacy"
    time_penalty: float | None = None
    failure_penalty: float | None = None
    angular_velocity_xy: float | None = None
    angular_velocity_z: float | None = None
    motor_violation_penalty: float = 0.0

    def __post_init__(self):
        if self.profile not in ("legacy", "refined"):
            raise ValueError("rewards.profile must be legacy or refined")
        refined = self.profile == "refined"
        defaults = dict(distance_offset=0.0 if refined else 2.0, progress=10.0 if refined else 0.8,
                        time_penalty=-1.0 if refined else 0.0, failure_penalty=-100.0 if refined else 0.0)
        for name, value in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        for name in ("angular_velocity_xy", "angular_velocity_z"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, self.angular_velocity)
        _validate_numbers(self, "rewards")
        if self.motor_violation_penalty > 0:
            raise ValueError("rewards.motor_violation_penalty must be nonpositive")
        if not refined and self.motor_violation_penalty:
            raise ValueError("Nonzero rewards.motor_violation_penalty requires the refined profile")
        if not refined and (self.angular_velocity_xy != self.angular_velocity
                            or self.angular_velocity_z != self.angular_velocity):
            raise ValueError("rewards axis-specific angular penalties require the refined profile")
        if max(self.angular_velocity_xy, self.angular_velocity_z) > 0:
            raise ValueError("rewards angular penalties must be nonpositive")
        if not refined and (self.time_penalty or self.failure_penalty):
            raise ValueError("nonzero rewards.time_penalty and failure_penalty require the refined profile")
        if self.time_penalty > 0 or self.failure_penalty > 0:
            raise ValueError("rewards time and failure penalties must be nonpositive")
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
    if getattr(task.cfg, "comparison_controller", None):
        _comparison.advance_hold(task)
    threshold = task.check_count == task.hover_steps

    reasons = task.actuators.failure_reasons(position[:, 2])
    failure = torch.stack(tuple(reasons.values())).any(dim=0)
    task.physical_failure = failure
    success = threshold & ~failure
    amount = getattr(task.cfg, "outer_bonus", 0)
    task.bonus = success * task.cfg.goal.bonus
    if amount:
        task.bonus = _comparison.split_payment(task, success, failure, timeout, amount)
    terminated = failure | success
    diagnostics = getattr(task, "_physical_diagnostics", None)
    if diagnostics is not None:
        diagnostics.boundaries(dict(reasons, goal_occupancy=threshold), failure, success, timeout,
                               task.actuators.violations)
    return terminated


def components(task):
    """Compute each physical term once, using the requested wrench for smoothing."""
    cfg, dt = task.cfg.rewards, task.step_dt
    data = task._robot.data
    distance = task.goal_distance
    previous = torch.linalg.vector_norm(task._desired_pos_w - task.last_pos, dim=1)
    refined = cfg.profile == "refined"
    if refined:
        # Evaluate the origin with the same dtype and device arithmetic as the distance.
        offset = cfg.distance_offset
        origin = torch.tanh(cfg.distance_factor * torch.full_like(distance, -offset)) if offset else 0.0
        mapped = origin - torch.tanh(cfg.distance_factor * (distance - offset))
    else:
        mapped = 1 - torch.tanh(cfg.distance_factor * (distance - cfg.distance_offset))
    terms = {"lin_vel": data.root_com_lin_vel_b.square().sum(dim=1) * cfg.linear_velocity * dt}
    omega_sq = data.root_com_ang_vel_b.square()
    if refined:
        terms["ang_vel_xy"] = omega_sq[:, :2].sum(dim=1) * cfg.angular_velocity_xy * dt
        terms["ang_vel_z"] = omega_sq[:, 2] * cfg.angular_velocity_z * dt
    else:
        terms["ang_vel"] = omega_sq.sum(dim=1) * cfg.angular_velocity * dt
    terms.update({
        "distance_to_goal": mapped * cfg.distance_reward_scale * dt,
        "encouraging": cfg.progress * (previous - distance) if refined else cfg.progress * (previous - distance) * dt,
        "thrust_smoothing": cfg.thrust_smoothing * (task._thrust[:, 0, 2] - task.last_thrust).square() * dt,
    })
    if _comparison.uses_command_history(task.cfg):
        terms.update(_comparison.smooth(task))
    else:
        terms["moment_smoothing"] = cfg.moment_smoothing * (task._moment[:, 0] - task.last_moment).square().sum(dim=1) * dt
    terms["goal"] = task.bonus
    if refined:
        terms["time_penalty"] = torch.full_like(distance, cfg.time_penalty * dt)
        terms["failure_penalty"] = task.physical_failure * cfg.failure_penalty
        if cfg.motor_violation_penalty:
            correction = (task.Forces - task.actuators.applied) / task.cfg.control.max_motor_force
            terms["motor_violation"] = cfg.motor_violation_penalty * correction.square().sum(dim=1)
    return terms


def split_rewards(terms, controller=None):
    if controller:
        return _comparison.route(terms, controller)
    shared = {key: terms[key] for key in ("distance_to_goal", "encouraging")}
    half = terms["goal"] * 0.5
    translation = {"lin_vel": terms["lin_vel"]}
    angular = "ang_vel_xy" if "ang_vel_xy" in terms else "ang_vel"
    translation[angular] = terms[angular]
    translation.update(shared, goal=half)
    yaw = dict(**shared, thrust_smoothing=terms["thrust_smoothing"],
               moment_smoothing=terms["moment_smoothing"], goal=half)
    if "time_penalty" in terms:
        yaw["ang_vel_z"] = terms["ang_vel_z"]
        translation["time_penalty"] = yaw["time_penalty"] = terms["time_penalty"]
        translation["failure_penalty"] = yaw["failure_penalty"] = terms["failure_penalty"] * 0.5
    if "motor_violation" in terms:
        translation["motor_violation"] = yaw["motor_violation"] = terms["motor_violation"] * 0.5
    return translation, yaw
