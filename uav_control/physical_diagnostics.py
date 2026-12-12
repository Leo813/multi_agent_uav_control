"""Device-side, read-only measurements of the native tasks' existing transitions."""

import torch


class PhysicalDiagnostics:
    """Keep episode state across drains. Isaac Lab calls dones, rewards, then reset."""

    def __init__(self, num_envs, device, *, upper_limit):
        self.upper_limit = upper_limit
        self.initial = torch.zeros(num_envs, device=device)
        self.minimum = torch.zeros_like(self.initial)
        self.first = torch.ones_like(self.initial, dtype=torch.bool)
        self.returns = {}
        self.transitions = 0
        self.totals = {}
        self.peaks = {}

    @torch.no_grad()
    def reset(self, ids, goal, start):
        """Called with only the rows reset, including the initial full reset."""
        distance = torch.linalg.vector_norm(goal - start, dim=1)
        self.initial[ids] = distance
        self.minimum[ids] = distance
        self.first[ids] = True
        for values in self.returns.values():
            values[ids] = 0

    def _add(self, name, values):
        total = values.sum(dtype=torch.float64)
        if name in self.totals:
            self.totals[name].add_(total)
        else:
            self.totals[name] = total

    def _peak(self, name, values):
        peak = values.amax()
        self.peaks[name] = torch.maximum(self.peaks[name], peak) if name in self.peaks else peak

    @torch.no_grad()
    def boundaries(self, task, died, time_out, motor_rate):
        # Preserve overlaps. motor_rate already includes the native first-step
        # guard, both strict comparisons, and the count across all four motors.
        z = task._robot.data.root_link_pos_w[:, 2]
        reasons = {
            "minimum_altitude": z < 0.05,
            "maximum_altitude": z > 3.0,
            "negative_motor_force": (task.Forces < 0.0).any(dim=1),
            "motor_force_change": motor_rate > 1.0,
            "goal_occupancy": task.check_count > 301.0,
            "timeout": time_out,
        }
        if self.upper_limit:
            reasons["excessive_motor_force"] = (task.Forces > 0.16).any(dim=1)
        for key, mask in reasons.items():
            self._add(f"termination/{key}/count", mask)
        matches = torch.stack(tuple(reasons.values())).sum(dim=0)
        self._add("termination/simultaneous/count", matches > 1)
        self._add("termination/terminated/count", died)
        self._add("termination/truncated/count", time_out)
        self._add("termination/both/count", died & time_out)

    @torch.no_grad()
    def measure(self, task, distance, rewards):
        """Consume the actual component dictionaries and raw task totals before reset."""
        done = task.reset_buf
        self.transitions += done.numel()
        self._add("completed_episodes", done)
        self._add("starts", self.first)
        self._add("initial_distance", self.initial * self.first)
        self.minimum = torch.minimum(self.minimum, distance)
        self._add("final_distance", distance * done)
        self._add("minimum_distance", self.minimum * done)

        data = task._robot.data
        norm = torch.linalg.vector_norm
        # Projected gravity is a unit vector in the body frame, down at level.
        samples = {
            "navigation/distance_mean": distance,
            "navigation/occupancy_fraction": task.check,
            "flight/altitude_mean": data.root_link_pos_w[:, 2],
            "flight/linear_speed_mean": norm(data.root_com_lin_vel_b, dim=1),
            "flight/angular_speed_mean": norm(data.root_com_ang_vel_b, dim=1),
            "flight/tilt_mean": torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1)),
            "control/thrust_mean": norm(task._thrust[:, 0], dim=1),
            "control/moment_mean": norm(task._moment[:, 0], dim=1),
            "control/net_force_mean": norm(task._thrust[:, 0] + task.external_forces, dim=1),
            "control/motor_force_mean": task.Forces.mean(dim=1),
            "disturbance/wind_speed_mean": norm(task.wind_vel, dim=1),
            "disturbance/external_force_norm_mean": norm(task.external_forces, dim=1),
        }
        for name, values in samples.items():
            self._add(name, values)
        self._peak("motor_force_max", task.Forces)
        self._peak("negated_min", -task.Forces)
        # Exclude reset-to-first-action jumps, never include the guard offset.
        delta = (task.Forces - task.last_forces).abs().masked_fill(self.first[:, None], 0)
        self._add("motor_change", delta.mean(dim=1))
        self._peak("motor_change", delta)
        self.first.zero_()

        for agent, (components, raw) in rewards.items():
            terms = torch.stack(tuple(components.values()), dim=1).double()
            if agent not in self.returns:
                self.returns[agent] = torch.zeros_like(terms)
            running = self.returns[agent]
            running.add_(terms)
            self._peak(agent, (terms.sum(dim=1) - raw.double()).abs())
            for i, key in enumerate(components):
                prefix = f"reward_components/{agent}/{key}"
                self._add(prefix + "/mean", terms[:, i])
                self._add(prefix + "/episode_return_mean", running[:, i] * done)

    def drain(self):
        """One host transfer per reporting window. Omit undefined means and fractions."""
        n = self.transitions
        if not n:
            return {}
        tensors = {**self.totals, **{"peak/" + k: v for k, v in self.peaks.items()}}
        values = dict(zip(tensors, torch.stack(tuple(tensors.values())).tolist()))
        self.totals.clear()
        self.peaks.clear()
        self.transitions = 0
        completed = int(values.pop("completed_episodes"))
        starts = int(values.pop("starts"))
        result = {"physical/transitions": n, "physical/completed_episodes": completed,
                  "physical/navigation/starts": starts,
                  "physical/control/motor_force_min": -values.pop("peak/negated_min"),
                  "physical/control/motor_force_max": values.pop("peak/motor_force_max")}
        if starts:
            result["physical/navigation/initial_distance_mean"] = values["initial_distance"] / starts
        if completed:
            for key in ("final_distance", "minimum_distance"):
                result[f"physical/navigation/{key}_mean"] = values[key] / completed
        if n > starts:
            result["physical/control/motor_change_abs_mean"] = values["motor_change"] / (n - starts)
            result["physical/control/motor_change_abs_max"] = values["peak/motor_change"]
        for agent in self.returns:
            result[f"reward_components/{agent}/reconstruction_error_max"] = values.pop("peak/" + agent)
        for key, value in values.items():
            if key.startswith("termination/"):
                result["physical/" + key] = int(value)
                if completed:
                    result["physical/" + key.removesuffix("count") + "fraction"] = value / completed
            elif key.startswith("reward_components/"):
                count = completed if key.endswith("/episode_return_mean") else n
                if count:
                    result[key] = value / count
            elif key.startswith(("navigation/", "flight/", "control/", "disturbance/")):
                result["physical/" + key] = value / n
        return result
