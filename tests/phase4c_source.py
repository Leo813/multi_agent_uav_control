"""Undo only the exact approved navigation edits before the Phase 4B checks."""


def restore_actuation(source):
    source = source.replace('    request_violation_mode: str = "strict"\n', "")
    source = source.replace('''        if self.request_violation_mode not in ("strict", "recovery"):
            raise ValueError("control.request_violation_mode must be strict or recovery")
''', "")
    source = source.replace("            if field.type is str:\n                continue\n", "")
    current = """    def failure_reasons(self, altitude):
        # Preserve raw request flags independently of the masks that end episodes.
        reasons = self.violations
        if self.limits.request_violation_mode == "recovery":
            reasons = {key: torch.zeros_like(mask) for key, mask in reasons.items()}
        return dict(reasons, minimum_altitude=altitude < self.limits.min_altitude,
                    maximum_altitude=altitude > self.limits.max_altitude)"""
    assert source.count(current) == 1
    return source.replace(current, """    def terminated(self, altitude, occupied, timeout, diagnostics):
        reasons = dict(self.violations, minimum_altitude=altitude < self.limits.min_altitude,
                       maximum_altitude=altitude > self.limits.max_altitude, goal_occupancy=occupied)
        died = torch.stack(tuple(reasons.values())).any(dim=0)
        if diagnostics is not None:
            diagnostics.boundaries(reasons, died, timeout)
        return died""")


def restore_phase4b(source):
    def restore(current, previous):
        nonlocal source
        assert source.count(current) == 1, current
        source = source.replace(current, previous)

    restore("""from . import _episode, _navigation""",
            """from . import _episode""")
    restore("""    goal: _navigation.GoalConfig = _navigation.GoalConfig()
    rewards: _navigation.RewardConfig = _navigation.RewardConfig()""",
            """    lin_vel_reward_scale = -0.05
    ang_vel_reward_scale = -0.01
    distance_to_goal_reward_scale = 20.0
    encouraging_scale = 0.8""")
    restore("""        self.hover_steps = self.cfg.goal.required_steps(self.step_dt)
        self.check_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.check = torch.zeros_like(self.check_count, dtype=torch.bool)
        self.bonus = torch.zeros(self.num_envs, device=self.device)""",
            """        self.dFactor = 0.0

        self.check = torch.zeros(self.num_envs, 1, device=self.device)
        self.check_count = torch.zeros(self.num_envs, device=self.device)
        self.bonus = torch.zeros(self.num_envs, 1, device=self.device)""")
    restore("""        # Preserve the historical discarded goal draws and their RNG order.""",
            """        self.dFactor = 0.75""")
    restore("""        self.check[env_ids] = False
        self.check_count[env_ids] = 0
        self.bonus[env_ids] = 0.0""",
            """        self.check[env_ids] = 0.0
        self.check_count[env_ids] = 0.0
        self.bonus[env_ids] = 0.0""")
    if "class QuadcopterEnvMARL(" in source:
        restore("""        terms = _navigation.components(self)
        rewards1, rewards2 = _navigation.split_rewards(terms)
        reward1 = torch.sum(torch.stack(list(rewards1.values())), dim=0)
        reward2 = torch.sum(torch.stack(list(rewards2.values())), dim=0)""",
            """        lin_vel = torch.sum(torch.square(self._robot.data.root_com_lin_vel_b), dim=1)
        ang_vel = torch.sum(torch.square(self._robot.data.root_com_ang_vel_b), dim=1)
        distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_link_pos_w, dim=1)
        distance_to_goal_mapped = 1 - torch.tanh(self.dFactor * (distance_to_goal - 2.0))
        thrust_change = torch.square(self._thrust[:, 0, 2] - self.last_thrust)
        moment_change = torch.sum(torch.square(self._moment.squeeze(dim=1) - self.last_moment), dim=1)


        rewards1 = {
            "lin_vel": lin_vel * self.cfg.lin_vel_reward_scale * self.step_dt,
            "ang_vel": ang_vel * self.cfg.ang_vel_reward_scale * self.step_dt,
            "distance_to_goal": distance_to_goal_mapped * self.cfg.distance_to_goal_reward_scale * self.step_dt,
            "encouraging": self.cfg.encouraging_scale * (torch.linalg.norm(self._desired_pos_w - self.last_pos, dim=1) - distance_to_goal) * self.step_dt,
            "goal": self.bonus,
        }
        reward1 = torch.sum(torch.stack(list(rewards1.values())), dim=0)

        rewards2 = {
            "distance_to_goal": distance_to_goal_mapped * self.cfg.distance_to_goal_reward_scale * self.step_dt,
            "encouraging": self.cfg.encouraging_scale * (torch.linalg.norm(self._desired_pos_w - self.last_pos, dim=1) - distance_to_goal) * self.step_dt,
            "thrust_smoothing": -1.5 * thrust_change * self.step_dt,
            "moment_smoothing": -1.5 * moment_change * self.step_dt,
            "goal": self.bonus,
        }
        reward2 = torch.sum(torch.stack(list(rewards2.values())), dim=0)""")
        restore("""            self._physical_diagnostics.measure(self, terms, {""",
            """            self._physical_diagnostics.measure(self, distance_to_goal, {""")
        restore("""        time_out = self.episode_length_buf >= self.max_episode_length
        died = _navigation.advance(self, time_out)""",
            """        time_out = self.episode_length_buf >= self.max_episode_length

        distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_link_pos_w, dim=1)
        self.check = torch.where(distance_to_goal < 0.25, 1.0, 0.0)
        self.check_count += self.check
        self.bonus = torch.where(self.check_count > 300.0, 100, 0.0)
        died = self.actuators.terminated(
            self._robot.data.root_link_pos_w[:, 2], self.check_count > 301.0, time_out,
            getattr(self, "_physical_diagnostics", None))""")
    else:
        restore("""        rewards = _navigation.components(self)""",
            """        lin_vel = torch.sum(torch.square(self._robot.data.root_com_lin_vel_b), dim=1)
        ang_vel = torch.sum(torch.square(self._robot.data.root_com_ang_vel_b), dim=1)
        distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_link_pos_w, dim=1)
        distance_to_goal_mapped = 1 - torch.tanh(self.dFactor * distance_to_goal - 2.0)
        thrust_change = torch.square(self._thrust[:, 0, 2] - self.last_thrust)
        moment_change = torch.sum(torch.square(self._moment.squeeze(dim=1) - self.last_moment), dim=1)
        rewards = {
            "lin_vel": lin_vel * self.cfg.lin_vel_reward_scale * self.step_dt,
            "ang_vel": ang_vel * self.cfg.ang_vel_reward_scale * self.step_dt,
            "distance_to_goal": distance_to_goal_mapped * self.cfg.distance_to_goal_reward_scale * self.step_dt,
            "encouraging": self.cfg.encouraging_scale * (torch.linalg.norm(self._desired_pos_w - self.last_pos, dim=1) - distance_to_goal) * self.step_dt,
            "thrust_smoothing": -1.5 * thrust_change * self.step_dt,
            "moment_smoothing": -1.5 * moment_change * self.step_dt,
            "goal": self.bonus,
        }""")
        restore("""            self._physical_diagnostics.measure(self, rewards, {"policy": (rewards, reward)})""",
            """            self._physical_diagnostics.measure(self, distance_to_goal, {"policy": (rewards, reward)})""")
        restore("""        time_out = self.episode_length_buf >= self.max_episode_length
        died = _navigation.advance(self, time_out)""",
            """        time_out = self.episode_length_buf >= self.max_episode_length

        distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_link_pos_w, dim=1)
        self.check = torch.where(distance_to_goal < 0.25, 1.0, 0.0)
        self.check_count += self.check
        self.bonus = torch.where(self.check_count > 300.0, 200, 0.0)
        died = self.actuators.terminated(
            self._robot.data.root_link_pos_w[:, 2], self.check_count > 301.0, time_out,
            getattr(self, "_physical_diagnostics", None))""")
    return source
