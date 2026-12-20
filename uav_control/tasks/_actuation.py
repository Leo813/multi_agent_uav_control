"""Body-frame command mapping and discrete rotor constraints. All units are SI."""

from dataclasses import dataclass, fields

import torch


# Crazyflie body Izz plus the offset masses of the four spinning links.
# The free propeller axial inertias do not turn rigidly with the body.
YAW_INERTIA = 2.9262e-5 + 4 * 0.0008 * (0.031**2 + 0.031**2)


@dataclass(frozen=True)
class ControlLimits:
    min_motor_force: float = 0.0
    max_motor_force: float = 0.16
    motor_force_rate: float = 5.0
    min_altitude: float = 0.05
    max_altitude: float = 3.5
    thrust_to_weight: float = 1.9
    roll_pitch_moment: float = 0.002
    yaw_moment: float = 0.0005
    request_violation_mode: str = "strict"

    def __post_init__(self):
        if self.request_violation_mode not in ("strict", "recovery"):
            raise ValueError("control.request_violation_mode must be strict or recovery")
        for field in fields(self):
            if field.type is str:
                continue
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not abs(value) <= torch.finfo(torch.float32).max:
                raise ValueError(f"control.{field.name} must be a finite float32 number")
        if not 0 <= self.min_motor_force < self.max_motor_force:
            raise ValueError("control requires 0 <= min_motor_force < max_motor_force")
        if not self.min_altitude < self.max_altitude:
            raise ValueError("control requires min_altitude < max_altitude")
        for name in ("motor_force_rate", "thrust_to_weight", "roll_pitch_moment", "yaw_moment"):
            if getattr(self, name) <= 0:
                raise ValueError(f"control.{name} must be positive")


def bounded_vector(actions, budget):
    """Project clipped policy coordinates onto the unit ball, then scale once."""
    return actions * (budget / actions.norm(dim=1, keepdim=True).clamp_min(1.0))


def decoupled_moments(translation, yaw, rotation, omega_b, limits, *, return_command=False):
    """World virtual moment, body-to-world R columns and body rates, batched."""
    tau_w = bounded_vector(translation[:, 1:], limits.roll_pitch_moment)
    projected = torch.bmm(tau_w[:, None], rotation[:, :, :2]).squeeze(1)
    x, y, z = omega_b.unbind(dim=1)
    gyro = YAW_INERTIA * torch.stack((y * z, -x * z), dim=1)
    if return_command:
        command = torch.cat((projected, yaw * limits.yaw_moment), dim=1)
        return torch.cat((projected + gyro, command[:, 2:]), dim=1), gyro, command
    return torch.cat((projected + gyro, yaw * limits.yaw_moment), dim=1), gyro


class Actuators:
    """Keep the previous applied allocation separate from the task's requests."""

    def __init__(self, template, limits, step_dt):
        self.limits = limits
        self.max_change = limits.motor_force_rate * step_dt
        self.first = torch.ones_like(template[:, 0], dtype=torch.bool)
        self.applied = torch.zeros_like(template)
        self.wrench = torch.zeros_like(template)
        self.gyro = torch.zeros_like(template[:, :2])

    def reset(self, ids):
        self.first[ids] = True
        self.applied[ids] = 0
        self.wrench[ids] = 0
        self.gyro[ids] = 0

    def constrain(self, requested, mixer):
        """Test the request before bounding. The previous command is always feasible."""
        c = self.limits
        previous = self.applied
        first = self.first[:, None]
        self.requested_change = (requested - previous).abs().masked_fill(first, 0)
        self.violations = {
            ("negative_motor_force" if c.min_motor_force == 0 else "below_min_motor_force"):
                (requested < c.min_motor_force).any(dim=1),
            "excessive_motor_force": (requested > c.max_motor_force).any(dim=1),
            "motor_force_change": (self.requested_change > self.max_change).any(dim=1),
        }
        lower = torch.where(first, c.min_motor_force, (previous - self.max_change).clamp_min(c.min_motor_force))
        upper = torch.where(first, c.max_motor_force, (previous + self.max_change).clamp_max(c.max_motor_force))
        bounded = requested.clamp(min=lower, max=upper)
        # A rounded interval endpoint can exceed the step bound by one ULP.
        outside = ~first & ((bounded - previous).abs() > self.max_change)
        self.applied = torch.where(outside, torch.nextafter(bounded, previous), bounded)
        self.applied_change = (self.applied - previous).abs().masked_fill(first, 0)
        self.wrench = self.applied @ mixer.T
        self.first.zero_()

    def failure_reasons(self, altitude):
        # Preserve raw request flags independently of the masks that end episodes.
        reasons = self.violations
        if self.limits.request_violation_mode == "recovery":
            reasons = {key: torch.zeros_like(mask) for key, mask in reasons.items()}
        return dict(reasons, minimum_altitude=altitude < self.limits.min_altitude,
                    maximum_altitude=altitude > self.limits.max_altitude)

    def write(self, robot, body_ids, external_forces):
        """Apply rotor wrench plus body-frame drag throughout the decimation interval."""
        force = external_forces.clone()
        force[:, 2] += self.wrench[:, 0]
        robot.set_external_force_and_torque(force[:, None], self.wrench[:, None, 1:], body_ids=body_ids)
