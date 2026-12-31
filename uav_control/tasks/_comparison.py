"""Opt-in additions to the original task methods. No simulator imports."""

import torch

from ..controllers import HOLD_RADIUS, TEAM


def uses_command_history(cfg):
    return getattr(cfg, "comparison_controller", None) or getattr(cfg, "revised_a", False)


def reset(task, ids):
    if not hasattr(task, "training_hold"):
        task.training_hold = torch.zeros_like(task.check_count)
        task.command = torch.zeros_like(task._moment[:, 0])
        task.previous_command = torch.zeros_like(task.command)
    if getattr(task.cfg, "outer_bonus", 0):
        if not hasattr(task, "outer_paid"):
            task.outer_paid = torch.zeros_like(task.check_count, dtype=torch.bool)
        task.outer_paid[ids] = False
    task.training_hold[ids] = 0
    task.command[ids] = 0
    task.previous_command[ids] = 0


def record_command(task, command):
    task.previous_command.copy_(torch.where(task.actuators.first[:, None], command, task.command))
    task.command.copy_(command)


def advance_hold(task):
    # Independent of scoring. Precision flights continue past the training threshold.
    task.training_hold = torch.where(task.goal_distance < HOLD_RADIUS, task.training_hold + 1, 0)


def split_payment(task, success, failure, timeout, amount):
    """One outer credit per flight. Both holds start on the same tick."""
    advance_hold(task)
    credit = ((task.training_hold == task.hover_steps) & ~task.outer_paid
              & ~failure & ~timeout & ~success)
    balance = task.cfg.goal.bonus - amount * task.outer_paid
    task.outer_paid.logical_or_(credit)
    return torch.where(success, balance, credit * float(amount))


def extend(task, observations):
    c = task.cfg.control
    z = task._robot.data.root_link_pos_w[:, 2] - task.scene.env_origins[:, 2]
    altitude = ((z - c.min_altitude) / (c.max_altitude - c.min_altitude)).clamp(0, 1)
    hold = (task.training_hold.to(z.dtype) / task.hover_steps).clamp(0, 1)
    extra = torch.stack((altitude, hold), dim=1)
    return {a: torch.cat((obs, hold[:, None] if a == "Yaw" else extra), dim=1)
            for a, obs in observations.items()}


def timed_state(observations, age, limit):
    names = ("policy",) if "policy" in observations else ("Translation", "Yaw")
    remaining = (1 - age.to(observations[names[0]].dtype) / limit).clamp(0, 1)
    return torch.cat((*(observations[a] for a in names), remaining[:, None]), dim=1)


def smooth(task):
    c = task.cfg.control
    change = task.command - task.previous_command
    weight = task.cfg.rewards.moment_smoothing * task.step_dt
    return {"moment_smoothing_xy": weight * (change[:, :2] / c.roll_pitch_moment).square().sum(dim=1),
            "moment_smoothing_z": weight * (change[:, 2] / c.yaw_moment).square()}


def route(terms, controller):
    if controller == TEAM:
        return terms, terms
    common = {name: terms[name] for name in ("encouraging", "distance_to_goal", "time_penalty")}
    common.update({name: .5 * terms[name] for name in ("goal", "failure_penalty", "motor_violation")
                   if name in terms})
    translation = ("lin_vel", "ang_vel_xy", "thrust_smoothing", "moment_smoothing_xy")
    yaw = ("ang_vel_z", "moment_smoothing_z")
    return (dict(common, **{name: terms[name] for name in translation}),
            dict(common, **{name: terms[name] for name in yaw}))
