"""Physical command mapping, applied-wrench checks and independent bounds."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from test_episode_independence import commands, setup
from test_motor_forces import DEVICES, native_motor_math
from uav_control.experiment import resolve
from uav_control.tasks._actuation import Actuators, ControlLimits, YAW_INERTIA, bounded_vector, decoupled_moments


def test_body_frame_projection_gyro_and_independent_yaw():
    # A cyclic permutation has different rows and columns and mixes all rates.
    rotation = torch.tensor([[[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]])
    omega = torch.tensor([[2., -3., 4.]])
    translation = torch.tensor([[0., .2, -.4, .6]])
    yaw = torch.tensor([[.5]])
    limits = ControlLimits()
    moments, gyro = decoupled_moments(translation, yaw, rotation, omega, limits)
    assert moments.shape == (1, 3)
    torch.testing.assert_close(gyro, torch.tensor([[-12., -8.]]) * YAW_INERTIA, atol=1e-10, rtol=1e-6)
    torch.testing.assert_close(moments[:, :2], torch.tensor([[-.0008, .0012]]) + gyro)
    assert moments[0, 2] == pytest.approx(.00025)
    scaled, other = decoupled_moments(translation, -yaw, rotation, omega, ControlLimits(roll_pitch_moment=.001))
    assert torch.equal(gyro, other)
    assert scaled[0, 2] == -moments[0, 2]
    torch.testing.assert_close(scaled[:, :2] - gyro, (moments[:, :2] - gyro) / 2, atol=1e-10, rtol=1e-6)


def test_native_mapping_reads_body_rates_instead_of_world_rates():
    task, adapter = setup(True)
    adapter.reset()
    task.data.root_link_quat_w[:] = torch.tensor([.5, .5, .5, .5])
    task.data.root_com_ang_vel_b[:] = torch.tensor([2., -3., 4.])
    task.data.root_com_ang_vel_w = torch.tensor([[4., 2., -3.]] * 2)
    a = commands(True)
    a["Translation"][:, 1:] = torch.tensor([.2, -.4, .6])
    a["Yaw"][:] = .5
    task._pre_physics_step(a)
    expected = torch.tensor([-.0008 - 12 * YAW_INERTIA, .0012 - 8 * YAW_INERTIA, .00025])
    torch.testing.assert_close(task._moment[:, 0], expected.expand(2, 3), atol=1e-9, rtol=1e-6)


@pytest.mark.parametrize("width", [2, 3])
def test_norm_budget_preserves_small_commands_and_direction(width):
    a = torch.ones(3, width)
    a[0].zero_()
    a[1] *= .25
    result = bounded_vector(a, .002)
    torch.testing.assert_close(result[:2], .002 * a[:2])
    torch.testing.assert_close(result[2], a[2] * (.002 / width**.5))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dt", [.01, .02, .025])
def test_first_command_then_single_motor_limits_and_reset(device, dt):
    mixer = native_motor_math("SARL", device)[0].M
    first = torch.tensor([[0., .16, .08, .08], [-.02, .08, .08, .08], [.2, .08, .08, .08]], device=device)
    motors = Actuators(first, ControlLimits(), dt)
    motors.constrain(first, mixer)
    assert motors.violations["negative_motor_force"].tolist() == [False, True, False]
    assert motors.violations["excessive_motor_force"].tolist() == [False, False, True]
    assert not motors.violations["motor_force_change"].any()
    assert torch.equal(motors.applied, first.clamp(0, .16))
    previous = motors.applied.clone()
    next_request = previous.clone()
    next_request[0, 0] = 5 * dt
    next_request[1, 0] = 5 * dt + .001
    next_request[2, 0] = -6.
    motors.constrain(next_request, mixer)
    assert motors.violations["motor_force_change"].tolist() == [False, True, True]
    assert torch.equal(motors.applied[0], next_request[0])
    assert motors.applied[1, 0].item() == pytest.approx(5 * dt)
    assert motors.applied[2, 0].item() == pytest.approx(.16 - 5 * dt)
    assert (motors.applied_change <= 5 * dt).all()
    motors.reset(torch.tensor([0], device=device))
    keep = motors.applied.clone()
    keep[:2, 0] = .16
    keep[1, 0] = 0.
    motors.constrain(keep, mixer)
    assert motors.requested_change[0, 0] == 0
    assert motors.requested_change[1, 0] > 0
    assert motors.applied[0, 0].item() == pytest.approx(.16)


@pytest.mark.parametrize("device", DEVICES)
def test_random_motor_intervals_and_body_force_api(device):
    state, _, _ = native_motor_math("MARL", device)
    g = torch.Generator().manual_seed(4)
    previous = .16 * torch.rand(2048, 4, generator=g).to(device)
    cmd = torch.randn(2048, 4, generator=g).to(device) * .2
    motors = Actuators(cmd, ControlLimits(), .02)
    motors.constrain(previous, state.M)
    motors.constrain(cmd, state.M)
    ref = torch.maximum(previous - .1, torch.minimum(previous + .1, cmd)).clamp(0, .16)
    torch.testing.assert_close(motors.applied, ref, atol=2e-8, rtol=0)
    assert ((motors.applied >= 0) & (motors.applied <= .16)).all()
    assert (motors.applied_change <= .1).all()
    drag = torch.full((2048, 3), .01, device=device)
    writes = []
    robot = SimpleNamespace(set_external_force_and_torque=lambda f, m, body_ids: writes.append((f, m, body_ids)))
    motors.write(robot, [0], drag)
    f, m, ids = writes[0]
    assert ids == [0] and f.shape == m.shape == (2048, 1, 3)
    torch.testing.assert_close(f[:, 0, :2], drag[:, :2])
    actual = torch.cat((f[:, :, 2] - drag[:, 2:3], m[:, 0]), dim=1)
    torch.testing.assert_close(actual, ref @ state.M.T)
    torch.testing.assert_close(actual @ state.fM_to_forces.T, ref, atol=1e-7, rtol=1e-6)
    assert (drag == .01).all()


@pytest.mark.parametrize("multi", [False, True])
def test_clamping_does_not_hide_violations_or_change_requested_smoothing(multi):
    task, adapter = setup(multi)
    adapter.reset()
    diag = adapter.physical_diagnostics
    adapter.step(commands(multi, -.9))
    diag.drain()
    adapter.step(commands(multi, 1.))
    d = diag.drain()
    assert d["physical/termination/motor_force_change/count"] == d["physical/completed_episodes"] == 2
    assert d["physical/control/bounded_fraction"] == 1.
    assert d["physical/control/requested_motor_change_abs_max"] > .1
    assert d["physical/control/applied_motor_change_abs_max"] == pytest.approx(.1)
    assert d["physical/control/requested_thrust_mean"] > d["physical/control/applied_thrust_mean"]
    prefix = "reward_components/" + ("Yaw" if multi else "policy")
    expected = -1.5 * task.step_dt * (.95 * 1.9 * task._robot_weight)**2
    assert d[prefix + "/thrust_smoothing/mean"] == pytest.approx(expected)
    assert d[prefix + "/reconstruction_error_max"] < 1e-6
    assert task.actuators.first.all() and not task.actuators.applied.any()
    adapter.step(commands(multi, -1., 1.))
    d = diag.drain()
    assert d["physical/termination/negative_motor_force/count"] == 2
    assert d["physical/termination/motor_force_change/count"] == 0
    assert d["physical/control/applied_motor_force_min"] == 0
    assert d["physical/control/requested_motor_force_min"] < 0


@pytest.mark.parametrize("control", [
    {"min_motor_force": -.1}, {"max_motor_force": 0}, {"max_motor_force": float("nan")},
    {"min_altitude": 4}, {"max_altitude": float("inf")}, {"motor_force_rate": 0},
    {"thrust_to_weight": True}, {"roll_pitch_moment": -1}, {"yaw_moment": 0}, {"unknown": 3},
])
def test_reject_bad_control_before_simulator(control):
    with pytest.raises(ValueError, match="control"):
        resolve("MARL", {"control": control})


@pytest.mark.parametrize("task", ["SARL", "MARL"])
def test_shared_limits_and_configurable_exploration(task):
    config = resolve(task)
    assert config["control"] == asdict(ControlLimits())
    assert all(c["initial_log_std"] == -1. for c in config["networks"].values())
    config["control"]["motor_force_rate"] = 3.
    for network in config["networks"].values():
        network["initial_log_std"] = 0.
    assert resolve(task, config) == config
