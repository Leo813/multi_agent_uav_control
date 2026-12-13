"""Reverse the exact approved Phase 4B fragments before the 4A/upstream checks.

Removed statements retain the historical code (without inert comments). The
runtime never imports these fixtures. The mixer and rewards remain protected.
"""

_SARL_REQUEST = """        self.last_pos.copy_(self._robot.data.root_link_pos_w)
        limits = self.cfg.control
        # Keep the raw requested wrench for the existing smoothing rewards.
        self.last_thrust = self._thrust[:, 0, 2].clone()
        self.last_moment = self._moment[:, 0].clone()
        self.last_forces = self.Forces.clone()
        self._actions = actions.clamp(-1.0, 1.0)
        collective = self._actions[:, 0]
        self._moment[:, 0, :2] = bounded_vector(self._actions[:, 1:3], limits.roll_pitch_moment)
        self._moment[:, 0, 2] = self._actions[:, 3] * limits.yaw_moment
        self._thrust[:, 0, 2] = limits.thrust_to_weight * self._robot_weight * (collective + 1.0) / 2.0
        fM = torch.cat((self._thrust[:, 0, 2:3], self._moment[:, 0]), dim=1)"""
_SARL_ORIGINAL = """        self.last_pos.copy_(self._robot.data.root_link_pos_w)
        self.e1[:, :] = torch.tensor([1.0, 0.0, 0.0], device=self.device)
        self.e2[:, :] = torch.tensor([0.0, 1.0, 0.0], device=self.device)
        self.e3[:, :] = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        self.J = np.diag([0.000023951, 0.000023951, 0.000032347])
        R = matrix_from_quat(self._robot.data.root_link_state_w[:, 3:7])
        W = self._robot.data.root_link_state_w[:, 10:13]
        b1, b2 = R @ self.e1.view(self.num_envs, 3, 1), R @ self.e2.view(self.num_envs, 3, 1)
        self.o_b1 = torch.transpose(b1, 1, 2)
        self.o_b2 = torch.transpose(b2, 1, 2)
        self._actions = actions.clone().clamp(-1.0, 1.0)
        self.last_thrust = 0.0
        self.last_moment = 0.0
        self.last_forces = 0.0
        self.last_thrust += self._thrust[:, 0, 2]
        self.last_moment += self._moment[:, 0, :]
        self.last_forces += self.Forces
        self._thrust[:, 0, :2] = 0.0
        self._thrust[:, 0, 2] = self.cfg.thrust_to_weight * self._robot_weight * (self._actions[:, 0] + 1.0) / 2.0
        self._moment[:, 0, :] = self.cfg.moment_scale * self._actions[:, 1:]
        fM = torch.zeros(self.num_envs, 4, device=self.device)
        fM[:, 0] = self._thrust[:, 0, 2]
        fM[:, 1:4] = self._moment[:, 0, :]"""

_MARL_REQUEST = """        self.last_pos.copy_(self._robot.data.root_link_pos_w)
        limits = self.cfg.control
        # Keep the raw requested wrench for the existing smoothing rewards.
        self.last_thrust = self._thrust[:, 0, 2].clone()
        self.last_moment = self._moment[:, 0].clone()
        self.last_forces = self.Forces.clone()
        translation = actions["Translation"].clamp(-1.0, 1.0)
        yaw = actions["Yaw"].clamp(-1.0, 1.0)
        collective = translation[:, 0]
        rotation = matrix_from_quat(self._robot.data.root_link_quat_w)
        moment, self.actuators.gyro = decoupled_moments(
            translation, yaw, rotation, self._robot.data.root_com_ang_vel_b, limits)
        self._moment[:, 0] = moment
        self._thrust[:, 0, 2] = limits.thrust_to_weight * self._robot_weight * (collective + 1.0) / 2.0
        fM = torch.cat((self._thrust[:, 0, 2:3], self._moment[:, 0]), dim=1)"""
_MARL_ORIGINAL = """        self.last_pos.copy_(self._robot.data.root_link_pos_w)
        act1 = actions["Translation"].clone().clamp(-1.0, 1.0)
        act2 = actions["Yaw"].clone().clamp(-1.0, 1.0)
        self.f = act1[:, 0]
        self.tau = 0.1 * act1[:, 1:]
        self.M3 = 0.2 * act2
        self.e1[:, :] = torch.tensor([1.0, 0.0, 0.0], device=self.device)
        self.e2[:, :] = torch.tensor([0.0, 1.0, 0.0], device=self.device)
        self.e3[:, :] = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        self.J = np.diag([0.000023951, 0.000023951, 0.000032347])
        R = matrix_from_quat(self._robot.data.root_link_state_w[:, 3:7])
        W = self._robot.data.root_com_ang_vel_w
        b1, b2 = R @ self.e1.view(self.num_envs, 3, 1), R @ self.e2.view(self.num_envs, 3, 1)
        self.o_b1 = torch.transpose(b1, 1, 2)
        self.o_b2 = torch.transpose(b2, 1, 2)
        self.M1 = torch.squeeze(torch.matmul(self.o_b1, self.tau.view(self.num_envs, 3, 1))) + 0.000032347 * W[:, 2] * \\
                  W[:, 1]
        self.M2 = torch.squeeze(torch.matmul(self.o_b2, self.tau.view(self.num_envs, 3, 1))) - 0.000032347 * W[:, 2] * \\
                  W[:, 0]
        self.last_thrust = 0.0
        self.last_moment = 0.0
        self.last_forces = 0.0
        self.last_thrust += self._thrust[:, 0, 2]
        self.last_moment += self._moment[:, 0, :]
        self.last_forces += self.Forces
        self._thrust[:, 0, :2] = 0.0
        self._thrust[:, 0, 2] = self.cfg.thrust_to_weight * self._robot_weight * (self.f + 1.0) / 2.0
        self._moment[:, 0, 0] = self.cfg.moment_scale * torch.squeeze(self.M1)
        self._moment[:, 0, 1] = self.cfg.moment_scale * torch.squeeze(self.M2)
        self._moment[:, 0, 2] = self.cfg.moment_scale * torch.squeeze(self.M3)
        fM = torch.zeros(self.num_envs, 4, device=self.device)
        fM[:, 0] = self._thrust[:, 0, 2]
        fM[:, 1:4] = self._moment[:, 0, :]"""


def restore_phase4a(source):
    multi = "class QuadcopterEnvMARL(" in source

    def restore(current, previous):
        nonlocal source
        assert source.count(current) == 1, current
        source = source.replace(current, previous)

    restore("    control: ControlLimits = ControlLimits()",
            """    thrust_to_weight = 1.9
    moment_scale = 0.01""")
    anchor = ("        self._desired_pos_w = torch.zeros(self.num_envs, 3, device=self.device)" if multi else
              "        self.set_debug_vis(self.cfg.debug_vis)")
    restore(anchor, anchor + "\n" + """        self.e1 = torch.zeros(self.num_envs, 3, device=self.device)
        self.e2 = torch.zeros(self.num_envs, 3, device=self.device)
        self.e3 = torch.zeros(self.num_envs, 3, device=self.device)
        self.o_b1 = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self.o_b2 = torch.zeros(self.num_envs, 1, 3, device=self.device)""")
    restore("        self.actuators = Actuators(self.Forces, self.cfg.control, self.step_dt)",
            """        self.Forces += 0.07
        self.f_check = torch.zeros(self.num_envs, device=self.device)
        self.f_check += 10.0""")
    if multi:
        restore(_MARL_REQUEST, _MARL_ORIGINAL)
    else:
        restore(_SARL_REQUEST, _SARL_ORIGINAL)
    restore("""        _episode.reference_first_command(self)
        self.actuators.constrain(self.Forces, self.M)""",
            "        _episode.reference_first_command(self)")
    restore("""    def _apply_action(self):
        self.actuators.write(self._robot, self._body_id, self.external_forces)""",
            """    def _apply_action(self):
        thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        thrust[:, 0, 0] = self._thrust[:, 0, 0] + self.external_forces[:, 0]
        thrust[:, 0, 1] = self._thrust[:, 0, 1] + self.external_forces[:, 1]
        thrust[:, 0, 2] = self._thrust[:, 0, 2] + self.external_forces[:, 2]
        self._robot.set_external_force_and_torque(thrust, self._moment, body_ids=self._body_id)""")
    restore("        time_out = self.episode_length_buf >= self.max_episode_length",
            """        time_out = self.episode_length_buf >= self.max_episode_length
        died = torch.logical_or(
            self._robot.data.root_link_pos_w[:, 2] < 0.05, self._robot.data.root_link_pos_w[:, 2] > 3.0,
        )
        died = torch.logical_or(died, self.Forces[:, 0] < 0.0)
        died = torch.logical_or(died, self.Forces[:, 1] < 0.0)
        died = torch.logical_or(died, self.Forces[:, 2] < 0.0)
        died = torch.logical_or(died, self.Forces[:, 3] < 0.0)""" if multi else
            """        time_out = self.episode_length_buf >= self.max_episode_length
        died = torch.logical_or(self._robot.data.root_link_pos_w[:, 2] < 0.05, self._robot.data.root_link_pos_w[:, 2] > 3.0)
        died = torch.logical_or(died, self.Forces[:, 0] < 0.0)
        died = torch.logical_or(died, self.Forces[:, 1] < 0.0)
        died = torch.logical_or(died, self.Forces[:, 2] < 0.0)
        died = torch.logical_or(died, self.Forces[:, 3] < 0.0)
        died = torch.logical_or(died, self.Forces[:, 0] > 0.16)
        died = torch.logical_or(died, self.Forces[:, 1] > 0.16)
        died = torch.logical_or(died, self.Forces[:, 2] > 0.16)
        died = torch.logical_or(died, self.Forces[:, 3] > 0.16)""")
    restore("""        died = self.actuators.terminated(
            self._robot.data.root_link_pos_w[:, 2], self.check_count > 301.0, time_out,
            getattr(self, "_physical_diagnostics", None))""",
            """        died = torch.logical_or(died, self.check_count > 301.0)
        forces_change = self.Forces - self.last_forces
        forces_change[:, 0] += self.f_check
        forces_change[:, 1] += self.f_check
        forces_change[:, 2] += self.f_check
        forces_change[:, 3] += self.f_check
        self.f_check[:] = 0.0
        condition = torch.logical_and(torch.sqrt(torch.square(forces_change)) < 5.0, torch.sqrt(torch.square(forces_change)) > 0.05)
        motor = torch.where(condition, 1.0, 0.0)
        motor_rate = torch.sum(motor, dim=1)
        died = torch.logical_or(died, motor_rate > 1.0)
        if getattr(self, "_physical_diagnostics", None) is not None:
            self._physical_diagnostics.boundaries(self, died, time_out, motor_rate)""")
    restore("        self.actuators.reset(env_ids)",
            "        self.f_check[env_ids] = 10.0")
    return source
