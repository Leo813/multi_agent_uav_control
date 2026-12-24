"""Reverse only exact comparison-v1 and marl-a-v2 edits before historical fingerprint checks."""


def restore_comparison(source, task):
    def restore(current, previous=""):
        nonlocal source
        assert source.count(current) == 1, current
        source = source.replace(current, previous)

    if task == "actuation":
        restore("omega_b, limits, *, return_command=False):", "omega_b, limits):")
        restore('''    if return_command:
        command = torch.cat((projected, yaw * limits.yaw_moment), dim=1)
        return torch.cat((projected + gyro, command[:, 2:]), dim=1), gyro, command
''')
    elif task == "navigation":
        restore("from . import _comparison\n\n")
        restore('''    if getattr(task.cfg, "comparison_controller", None):
        _comparison.advance_hold(task)
''')
        restore('''    })
    if _comparison.uses_command_history(task.cfg):
        terms.update(_comparison.smooth(task))
    else:
        terms["moment_smoothing"] = cfg.moment_smoothing * (task._moment[:, 0] - task.last_moment).square().sum(dim=1) * dt
    terms["goal"] = task.bonus
''', '''        "moment_smoothing": cfg.moment_smoothing * (task._moment[:, 0] - task.last_moment).square().sum(dim=1) * dt,
        "goal": task.bonus,
    })
''')
        restore('''def split_rewards(terms, controller=None):
    if controller:
        return _comparison.route(terms, controller)
''', "def split_rewards(terms):\n")
    else:
        restore("from . import _comparison, _episode, _navigation", "from . import _episode, _navigation")
        restore("    comparison_controller: str | None = None\n")
        if task == "MARL":
            restore('''    # Stage 8F.8 uses normalized command penalties with the original local observations.
    revised_a: bool = False
''')
            restore('''        if _comparison.uses_command_history(self.cfg):
            _comparison.reset(self, env_ids)
''')
        else:
            restore('''        if getattr(self.cfg, "comparison_controller", None):
            _comparison.reset(self, env_ids)
''')
        restore('''        if getattr(self.cfg, "comparison_controller", None):
            observations = _comparison.extend(self, observations)
''')
        if task == "SARL":
            restore('''        if cfg.comparison_controller:
            del self._episode_sums["moment_smoothing"]
            for key in ("moment_smoothing_xy", "moment_smoothing_z"):
                self._episode_sums[key] = torch.zeros(self.num_envs, device=self.device)
''')
            restore('''        if getattr(self.cfg, "comparison_controller", None):
            _comparison.record_command(self, self._moment[:, 0])
''')
            restore('''            observations["critic"] = _comparison.timed_state(observations, self.episode_length_buf, self.max_episode_length)
''')
        else:
            restore('''            if controller == _comparison.TEAM:
                self._physical_diagnostics.measure(self, terms, {"team": (terms, reward1)})
            else:
                self._physical_diagnostics.measure(self, terms, {
                    "Translation": (rewards1, reward1), "Yaw": (rewards2, reward2)})
''', '''            self._physical_diagnostics.measure(self, terms, {
                "Translation": (rewards1, reward1), "Yaw": (rewards2, reward2)})
''')
            restore('''        if _comparison.uses_command_history(self.cfg):
            moment, self.actuators.gyro, command = decoupled_moments(
                translation, yaw, rotation, self._robot.data.root_com_ang_vel_b, limits, return_command=True)
            _comparison.record_command(self, command)
        else:
            moment, self.actuators.gyro = decoupled_moments(
                translation, yaw, rotation, self._robot.data.root_com_ang_vel_b, limits)
''', '''        moment, self.actuators.gyro = decoupled_moments(
            translation, yaw, rotation, self._robot.data.root_com_ang_vel_b, limits)
''')
            restore('''    def _get_states(self):
        if getattr(self.cfg, "revised_a", False):
            return torch.cat((self.obs_dict["Translation"], self.obs_dict["Yaw"]), dim=1)
        return _comparison.timed_state(self.obs_dict, self.episode_length_buf, self.max_episode_length)

''')
            restore('        controller = "MARL" if getattr(self.cfg, "revised_a", False) else '
                    'getattr(self.cfg, "comparison_controller", None)\n')
            restore('_navigation.split_rewards(terms, controller)', '_navigation.split_rewards(terms)')
            restore('reward1.clone() if controller == _comparison.TEAM else ')
    return source
