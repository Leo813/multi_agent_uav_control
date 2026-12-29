"""Device-side, read-only measurements of the native tasks' existing transitions."""

import torch


class PhysicalDiagnostics:
    """Keep episode state across drains. Isaac Lab calls dones, rewards, then reset."""

    def __init__(self, num_envs, device):
        self.initial = torch.zeros(num_envs, device=device)
        self.minimum = torch.zeros_like(self.initial)
        self.first = torch.ones_like(self.initial, dtype=torch.bool)
        self.had_violation = torch.zeros_like(self.first)
        self.had_correction = torch.zeros_like(self.first)
        self.longest = torch.zeros_like(self.initial, dtype=torch.float64)
        self.system_return = torch.zeros_like(self.longest)
        self.returns = {}
        self.transitions = 0
        self.totals = {}
        self.peaks = {}
        self.approach = None
        self.previous_applied = None

    @torch.no_grad()
    def reset(self, ids, goal, start):
        """Called with only the rows reset, including the initial full reset."""
        distance = torch.linalg.vector_norm(goal - start, dim=1)
        self.initial[ids] = distance
        self.minimum[ids] = distance
        self.first[ids] = True
        self.had_violation[ids] = False
        self.had_correction[ids] = False
        self.longest[ids] = 0
        self.system_return[ids] = 0
        if self.approach is not None:
            self.approach.reset(ids, goal, start)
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
    def boundaries(self, reasons, failure, success, time_out, violations):
        # Include this command before classifying successes. Only a row reset clears history.
        for key, mask in violations.items():
            self._add(f"request/{key}/count", mask)
        violated = torch.stack(tuple(violations.values())).any(dim=0)
        self.raw_request = violated
        self._add("request/any/count", violated)
        self.had_violation.logical_or_(violated)
        self._add("clean_successes", success & ~self.had_violation)
        self.success = success
        # Use exactly the masks that determined termination, retaining overlaps.
        died = failure | success
        self.outcomes = {"success": success, "physical_failure": failure, "timeout_only": time_out & ~died}
        for name, mask in self.outcomes.items():
            self._add(f"outcome/{name}/count", mask)
        reasons = dict(reasons, timeout=time_out)
        for key, mask in reasons.items():
            self._add(f"termination/{key}/count", mask)
        matches = torch.stack(tuple(reasons.values())).sum(dim=0)
        self._add("termination/simultaneous/count", matches > 1)
        self._add("termination/terminated/count", died)
        self._add("termination/truncated/count", time_out)
        self._add("termination/both/count", died & time_out)

    @torch.no_grad()
    def measure(self, task, system_terms, rewards):
        """Consume the actual component dictionaries and raw task totals before reset."""
        done = task.reset_buf
        distance = task.goal_distance
        dwell = task.check_count.double() * task.step_dt
        self.longest = torch.maximum(self.longest, dwell)
        self._peak("hover_seconds", dwell)
        self._add("episode_max_hover", self.longest * done)
        self._peak("episode_max_hover", self.longest * done)
        system = self._measure_system(system_terms, rewards, done)
        self.transitions += done.numel()
        self._add("completed_episodes", done)
        self._add("starts", self.first)
        self._add("initial_distance", self.initial * self.first)
        self.minimum = torch.minimum(self.minimum, distance)
        self._add("final_distance", distance * done)
        self._add("minimum_distance", self.minimum * done)

        data = task._robot.data
        motors = task.actuators
        applied_force = task.external_forces.clone()
        applied_force[:, 2] += motors.wrench[:, 0]
        norm = torch.linalg.vector_norm
        wind_speed = norm(task.wind_vel, dim=1)
        self._peak("wind_speed", wind_speed)
        linear = norm(data.root_com_lin_vel_b, dim=1)
        rates = data.root_com_ang_vel_b
        angular = norm(rates, dim=1)
        roll_pitch = norm(rates[:, :2], dim=1)
        yaw = rates[:, 2].abs()
        correction = norm(task.Forces - motors.applied, dim=1)
        bounded = (motors.applied != task.Forces).any(dim=1)
        self.had_correction.logical_or_(bounded)
        if self.approach is not None:
            limits = task.cfg.control
            unsafe = ((motors.applied < limits.min_motor_force) | (motors.applied > limits.max_motor_force)
                      | (motors.applied_change > motors.max_change) | ~torch.isfinite(motors.applied)).any(dim=1)
            if getattr(task.cfg, "revised_a", False):
                # Check observed outputs across drains, independently of the actuator's change field.
                # A reset exempts just the first delta, never the absolute limits.
                if self.previous_applied is None:
                    self.previous_applied = torch.zeros_like(motors.applied)
                delta = (motors.applied - self.previous_applied).abs()
                unsafe |= (~self.first & (delta > limits.motor_force_rate * task.step_dt).any(dim=1))
                unsafe |= ~torch.isfinite(motors.applied_change).all(dim=1)
                self.previous_applied.copy_(motors.applied)
            self._add("control/applied_violations", unsafe)
            self.approach.measure(task, self, self.raw_request, bounded, unsafe, (linear, angular, yaw))
        self._add("assisted_successes", self.success & self.had_correction)
        # Includes the terminal reward and correction before the row is reset.
        for name, mask in self.outcomes.items():
            self._add(f"outcome/{name}/return_sum", self.system_return * mask)
        self._add("clean_return", self.system_return * (self.success & ~self.had_violation))
        self._add("assisted_return", self.system_return * (self.success & self.had_correction))
        self._peak("correction", correction)
        for key, speed in (("linear_speed", linear), ("angular_speed", angular),
                           ("roll_pitch_speed", roll_pitch), ("yaw_rate_abs", yaw)):
            self._add(f"flight/{key}_rms", speed.square())
            self._peak(f"flight/{key}_max", speed)
            self._add(f"flight/in_goal/{key}_mean", speed * task.check)
        # Projected gravity is a unit vector in the body frame, down at level.
        samples = {
            "navigation/distance_mean": distance,
            "navigation/occupancy_fraction": task.check,
            "navigation/hover_seconds_mean": dwell,
            "flight/altitude_mean": data.root_link_pos_w[:, 2],
            "flight/linear_speed_mean": linear,
            "flight/angular_speed_mean": angular,
            "flight/roll_pitch_speed_mean": roll_pitch,
            "flight/yaw_rate_abs_mean": yaw,
            "flight/tilt_mean": torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1)),
            "control/requested_thrust_mean": task._thrust[:, 0, 2],
            "control/requested_moment_mean": norm(task._moment[:, 0], dim=1),
            "control/applied_thrust_mean": motors.wrench[:, 0],
            "control/applied_moment_mean": norm(motors.wrench[:, 1:], dim=1),
            "control/net_force_mean": norm(applied_force, dim=1),
            "control/bounded_fraction": bounded,
            "control/correction_l2_mean": correction,
            "control/gyro_roll_mean": motors.gyro[:, 0],
            "control/gyro_pitch_mean": motors.gyro[:, 1],
            "control/gyro_norm_mean": norm(motors.gyro, dim=1),
            "disturbance/wind_speed_mean": wind_speed,
            "disturbance/mean_wind_norm_mean": norm(task.wind_state.mean, dim=1),
            "disturbance/fluctuation_norm_mean": norm(task.wind_state.delta, dim=1),
            "disturbance/external_force_norm_mean": norm(task.external_forces, dim=1),
        }
        for name, values in samples.items():
            self._add(name, values)
        for kind, forces, delta in (("requested", task.Forces, motors.requested_change),
                                    ("applied", motors.applied, motors.applied_change)):
            self._add(f"control/{kind}_motor_force_mean", forces.mean(dim=1))
            self._peak(f"{kind}_max", forces)
            self._peak(f"{kind}_negated_min", -forces)
            self._add(f"{kind}_change", delta.mean(dim=1))
            self._peak(f"{kind}_change", delta)
        self.first.zero_()

        if self.approach is not None and "Translation" in rewards:
            # Include the undivided components alongside the individual allocations.
            rewards = dict(rewards, system=(system_terms, system))
        for agent, (components, raw) in rewards.items():
            terms = torch.stack(tuple(components.values()), dim=1).double()
            if agent not in self.returns:
                self.returns[agent] = torch.zeros_like(terms)
            running = self.returns[agent]
            running.add_(terms)
            if self.approach is not None:
                for outcome, mask in self.outcomes.items():
                    self._add(f"returns/{agent}/{outcome}", running.sum(1) * mask)
                    for i, key in enumerate(components):
                        self._add(f"components/{agent}/{outcome}/{key}", running[:, i] * mask)
            self._peak(agent, (terms.sum(dim=1) - raw.double()).abs())
            for i, key in enumerate(components):
                prefix = f"reward_components/{agent}/{key}"
                self._add(prefix + "/mean", terms[:, i])
                self._add(prefix + "/episode_return_mean", running[:, i] * done)

    def _measure_system(self, terms, rewards, done):
        # Use raw totals and independently verify them against the unique terms.
        if "team" in rewards:
            system = rewards["team"][1].double()
        elif "policy" in rewards:
            system = rewards["policy"][1].double()
        else:
            shared, yaw = rewards["Yaw"]
            system = (rewards["Translation"][1].double() + yaw.double()
                      - shared["distance_to_goal"].double() - shared["encouraging"].double())
            if "time_penalty" in shared:
                system = system - shared["time_penalty"].double()
        reconstructed = torch.stack(tuple(terms.values())).sum(dim=0, dtype=torch.float64)
        self._peak("system_error", (system - reconstructed).abs())
        self.system_return.add_(system)
        self._add("system_reward", system)
        self._add("system_return", self.system_return * done)
        self._add("bonus_count", terms["goal"] != 0)
        self._add("bonus_total", terms["goal"])
        return system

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
        in_goal = int(values["navigation/occupancy_fraction"])
        result = {"physical/transitions": n, "physical/completed_episodes": completed,
                  "physical/navigation/starts": starts}
        if self.approach is not None:
            result.update(self.approach.drain())
            result["physical/control/applied_violations"] = int(values.pop("control/applied_violations"))
            if self.previous_applied is not None:
                result["physical/control/correction_count"] = int(values["control/bounded_fraction"])
            for outcome in self.outcomes:
                count = values["outcome/" + outcome + "/count"]
                if count:
                    result[f"physical/outcome/{outcome}/return_mean"] = values[f"outcome/{outcome}/return_sum"] / count
            for key in list(values):
                if key.startswith(("returns/", "components/")):
                    count = values["outcome/" + key.split("/")[2] + "/count"]
                    if count:
                        result[key + "/episode_return_mean"] = values[key] / count
        result["physical/navigation/hover_seconds_max"] = values["peak/hover_seconds"]
        result["physical/control/correction_l2_max"] = values["peak/correction"]
        successes = int(values["outcome/success/count"])
        clean = int(values["clean_successes"])
        result["physical/success/violation_free_count"] = clean
        result["physical/success/with_violation_count"] = successes - clean
        result["physical/success/with_correction_count"] = int(values["assisted_successes"])
        result["physical/success/violation_free_return_sum"] = values["clean_return"]
        result["physical/success/with_correction_return_sum"] = values["assisted_return"]
        result["physical/system_reward/episode_return_sum"] = values["system_return"]
        if successes:
            result["physical/success/violation_free_fraction"] = clean / successes
        result["physical/disturbance/wind_speed_max"] = values["peak/wind_speed"]
        result["physical/system_reward/mean"] = values["system_reward"] / n
        result["physical/system_reward/reconstruction_error_max"] = values["peak/system_error"]
        payouts = int(values["bonus_count"])
        result["physical/bonus/count"] = payouts
        result["physical/bonus/fraction"] = payouts / n
        if payouts:
            result["physical/bonus/amount_mean"] = values["bonus_total"] / payouts
        if starts:
            result["physical/navigation/initial_distance_mean"] = values["initial_distance"] / starts
        if completed:
            result["physical/system_reward/episode_return_mean"] = values["system_return"] / completed
            result["physical/navigation/episode_max_hover_seconds_mean"] = values["episode_max_hover"] / completed
            result["physical/navigation/episode_max_hover_seconds_max"] = values["peak/episode_max_hover"]
            for key in ("final_distance", "minimum_distance"):
                result[f"physical/navigation/{key}_mean"] = values[key] / completed
        for kind in ("requested", "applied"):
            prefix = f"physical/control/{kind}_motor_"
            result[prefix + "force_min"] = -values[f"peak/{kind}_negated_min"]
            result[prefix + "force_max"] = values[f"peak/{kind}_max"]
            if n > starts:
                result[prefix + "change_abs_mean"] = values[f"{kind}_change"] / (n - starts)
                result[prefix + "change_abs_max"] = values[f"peak/{kind}_change"]
        for agent in self.returns:
            result[f"reward_components/{agent}/reconstruction_error_max"] = values.pop("peak/" + agent)
        for key, value in values.items():
            if key.startswith("request/"):
                result["physical/" + key] = int(value)
                result["physical/" + key.removesuffix("count") + "fraction"] = value / n
            elif key.startswith("outcome/") and key.endswith("/return_sum"):
                result["physical/" + key] = value
            elif key.startswith(("termination/", "outcome/")):
                result["physical/" + key] = int(value)
                if completed:
                    result["physical/" + key.removesuffix("count") + "fraction"] = value / completed
            elif key.startswith("reward_components/"):
                count = completed if key.endswith("/episode_return_mean") else n
                if count:
                    result[key] = value / count
            elif key.startswith("peak/flight/"):
                result["physical/" + key.removeprefix("peak/")] = value
            elif key.startswith("flight/in_goal/"):
                if in_goal:
                    result["physical/" + key] = value / in_goal
            elif key.startswith("flight/") and key.endswith("_rms"):
                result["physical/" + key] = (value / n) ** 0.5
            elif key.startswith(("navigation/", "flight/", "control/", "disturbance/")):
                result["physical/" + key] = value / n
        return result
