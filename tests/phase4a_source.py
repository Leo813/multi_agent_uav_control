"""Reverse only the reviewed 4A edits for the upstream class fingerprint check.

The removed MARL logging string is itself a constant in the original AST.
Retain it here, outside the runtime. No Git checkout or simulator is required.
"""

_MARL_SUMS = """        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "lin_vel",
                "ang_vel",
                "distance_to_goal",
                "encouraging",
                "exceeding_thrust_limit1",
                "exceeding_thrust_limit2",
                "exceeding_thrust_limit3",
                "exceeding_thrust_limit4",
                "thrust_smoothing",
                "moment_smoothing",
                "goal",
            ]
        }"""
_MARL_LOG = """        final_distance_to_goal = torch.linalg.norm(
            self._desired_pos_w[env_ids] - self._robot.data.root_link_pos_w[env_ids], dim=1
        ).mean()
        '''
        extras = dict()
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
        extras = dict()
        extras["Episode_Termination/died"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        extras["Metrics/final_distance_to_goal"] = final_distance_to_goal.item()
        self.extras["log"].update(extras)
        '''"""


def restore_phase3(source):
    multi = "class QuadcopterEnvMARL(" in source

    def restore(current, previous=""):
        nonlocal source
        assert source.count(current) == 1, current
        source = source.replace(current, previous)

    restore("    debug_vis = True\n    randomize_initial_age: bool = False\n", "    debug_vis = True\n")
    init = "        super().__init__(cfg, render_mode, **kwargs)\n"
    restore(init + "        self._randomize_initial_age = cfg.randomize_initial_age\n", init)
    restore('''        self.scene.clone_environments(copy_from_source=False)
        # Replicated GPU scenes already filter by environment ID.
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])''',
            "        self.scene.clone_environments(copy_from_source=False)" +
            ("\n        self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])" if multi else ""))
    restore("self.last_pos.copy_(self._robot.data.root_link_pos_w)", "self.last_pos = self._robot.data.root_link_pos_w")
    motor = "        self.Forces.copy_(fM @ self.fM_to_forces.T)\n"
    restore(motor + "        _episode.reference_first_command(self)\n", motor)
    restore("time_out = self.episode_length_buf >= self.max_episode_length\n",
            "time_out = self.episode_length_buf >= self.max_episode_length - 1\n")
    restore("        _episode.initialize_age(self, env_ids)", """        if len(env_ids) == self.num_envs:
            self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))""")
    restore("""        torch.empty_like(self._desired_pos_w[env_ids, :2]).uniform_(-5.0, 5.0)
        torch.empty_like(self._desired_pos_w[env_ids, 2]).uniform_(0.5, 1.5)""",
            """        self._desired_pos_w[env_ids, :2] = torch.zeros_like(self._desired_pos_w[env_ids, :2]).uniform_(-5.0, 5.0)
        self._desired_pos_w[env_ids, :2] += self._terrain.env_origins[env_ids, :2]
        self._desired_pos_w[env_ids, 2] = torch.zeros_like(self._desired_pos_w[env_ids, 2]).uniform_(0.5, 1.5)""")
    restore("        _episode.place_scenario(self, env_ids, default_root_state)",
            """        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        self._desired_pos_w[env_ids, 0] = -2.5
        self._desired_pos_w[env_ids, 1] = -2.5
        self._desired_pos_w[env_ids, 2] = 1.5
        default_root_state[:, 0] = 0.0
        default_root_state[:, 1] = 0.0
        default_root_state[:, 2] = 1.0""")
    restore("self.wind_vel[env_ids] = 0.0", "self.wind_vel[env_ids, 2] = 0.0")
    restore("        _episode.clear_history(self, env_ids)",
            "        self.last_pos[env_ids, :] = 0.0\n        self.Forces[env_ids, :] = 0.0")
    if multi:
        restore("        # Get specific body indices", _MARL_SUMS)
        restore("        W = self._robot.data.root_com_ang_vel_w", "        W = self._robot.data.root_link_state_w[:, 10:13]")
        obs = "        obs1 = torch.cat("
        restore("        rotation = matrix_from_quat(self._robot.data.root_link_quat_w)\n" + obs, obs)
        restore("rotation[:, :, 0],\n                rotation[:, :, 1],",
                "self.o_b1.squeeze(dim=1),\n                self.o_b2.squeeze(dim=1),")
        restore("        # Optional diagnostics own separate per-agent component returns.",
                """        for key, value in rewards1.items():
            self._episode_sums[key] += value
        for key, value in rewards2.items():
            self._episode_sums[key] += value""")
        restore("        self._robot.reset(env_ids)", _MARL_LOG + "\n        self._robot.reset(env_ids)")
    return source
