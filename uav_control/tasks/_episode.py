"""Shared reset and command history for the two native UAV tasks."""

import torch


def initialize_age(task, ids):
    """The direct base class already zeroed these rows. Consume the opt-in once."""
    if task._randomize_initial_age and len(ids) == task.num_envs:
        task.episode_length_buf.random_(task.max_episode_length)
    task._randomize_initial_age = False


def place_scenario(task, ids, root):
    """Assign only the resetting clones, leaving orientation and velocity intact."""
    origins = task.scene.env_origins[ids]
    task._desired_pos_w[ids] = task.cfg.scenario.place(origins, root[:, :3])


def clear_history(task, ids):
    """Clear only reset rows. The actuator mask marks their next command."""
    task.last_pos[ids] = 0
    task._thrust[ids] = 0
    task._moment[ids] = 0
    task.last_thrust[ids] = 0
    task.last_moment[ids] = 0
    task.Forces[ids] = 0
    task.last_forces[ids] = 0


def reference_first_command(task):
    """Establish the smoothing reference before the first allocation is applied."""
    first = task.actuators.first
    task.last_thrust = torch.where(first, task._thrust[:, 0, 2], task.last_thrust)
    task.last_moment = torch.where(first[:, None], task._moment[:, 0], task.last_moment)
    task.last_forces = torch.where(first[:, None], task.Forces, task.last_forces)
