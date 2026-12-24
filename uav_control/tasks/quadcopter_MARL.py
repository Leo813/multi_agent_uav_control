# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObjectCfg, RigidObject
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.markers import VisualizationMarkers
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms
from . import _comparison, _episode, _navigation
from ._scenario import ScenarioConfig
from ._wind import WindConfig, WindState, reset_wind
from ._actuation import Actuators, ControlLimits, decoupled_moments
from ._compat import quat_apply_inverse
from .telemetry import write_legacy_csv

##
# Pre-defined configs
##
# from omni.isaac.lab_assets import CRAZYFLIE_CFG  # isort: skip
# from omni.isaac.lab.markers import CUBOID_MARKER_CFG  # isort: skip

from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip
from isaaclab.markers import CUBOID_MARKER_CFG  # isort: skip

from math import pi
from isaaclab.utils.math import matrix_from_quat


class QuadcopterEnvWindowMARL(BaseEnvWindow):
    """Window manager for the Quadcopter environment."""

    def __init__(self, env: QuadcopterEnvMARL, window_name: str = "IsaacLab"):
        """Initialize the window.

        Args:
            env: The environment object.
            window_name: The name of the window. Defaults to "IsaacLab".
        """
        # initialize base window
        super().__init__(env, window_name)
        # add custom UI elements
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    # add command manager visualization
                    self._create_debug_vis_ui_element("targets", self.env)


@configclass
class QuadcopterEnvCfgMARL(DirectMARLEnvCfg):
    # env
    episode_length_s = 20.0
    decimation = 2
    #action_space = 4
    ### ------------------------------------------
    possible_agents = ["Translation", "Yaw"]
    action_spaces = {"Translation": 4, "Yaw": 1}
    ### ------------------------------------------
    #observation_space = 12
    # observation_spaces = {"Translation": 18, "Yaw": 12}
    observation_spaces = {"Translation": 25, "Yaw": 16}
    state_space = -1
    debug_vis = True
    randomize_initial_age: bool = False
    comparison_controller: str | None = None
    # Stage 8F.8 uses normalized command penalties with the original local observations.
    revised_a: bool = False
    legacy_telemetry_dir: str | None = None  # Opt-in output; no telemetry during normal training.

    ui_window_class_type = QuadcopterEnvWindowMARL

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=decimation,
        # disable_contact_processing=True,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=True)

    # robot
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    control: ControlLimits = ControlLimits()
    scenario: ScenarioConfig = ScenarioConfig()
    wind: WindConfig = WindConfig()

    goal: _navigation.GoalConfig = _navigation.GoalConfig()
    rewards: _navigation.RewardConfig = _navigation.RewardConfig()

    # obstacles
    # Create separate groups called "Origin1", "Origin2", "Origin3"
    # Each group will have a robot in it
    # Rigid Object
    # cuboid1_cfg: RigidObjectCfg = RigidObjectCfg(
    #     prim_path="/World/envs/env_.*/object1",
    #     spawn=sim_utils.CuboidCfg(
    #         size=[0.5, 1.0, 2.5],
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    #         mass_props=sim_utils.MassPropertiesCfg(mass=1000.0),
    #         collision_props=sim_utils.CollisionPropertiesCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 1.0, 0.0)),
    #         physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5),
    #     ),
    #     init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -1.5, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
    # )
    # cuboid2_cfg: RigidObjectCfg = RigidObjectCfg(
    #     prim_path="/World/envs/env_.*/object2",
    #     spawn=sim_utils.CuboidCfg(
    #         size=[0.5, 1.0, 2.5],
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    #         mass_props=sim_utils.MassPropertiesCfg(mass=1000.0),
    #         collision_props=sim_utils.CollisionPropertiesCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 1.0, 0.0)),
    #         physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5),
    #     ),
    #     init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 1.5, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
    # )


class QuadcopterEnvMARL(DirectMARLEnv):
    cfg: QuadcopterEnvCfgMARL

    def __init__(self, cfg: QuadcopterEnvCfgMARL, render_mode: str | None = None, **kwargs):
        cfg.scenario.validate_altitudes(cfg.control)
        super().__init__(cfg, render_mode, **kwargs)
        self._randomize_initial_age = cfg.randomize_initial_age

        # Total thrust and moment applied to the base of the quadcopter
        # self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        # print("action:")
        # print()
        # print("thrust:")
        # print(self._thrust.shape)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        # Goal position
        self._desired_pos_w = torch.zeros(self.num_envs, 3, device=self.device)


        # Get specific body indices
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()

        # add handle for debug visualization (this is set to a valid handle inside set_debug_vis)
        self.set_debug_vis(self.cfg.debug_vis)

        # wind drag
        self.wind_vel = torch.zeros(self.num_envs, 3, device=self.device)
        self.wind_state = WindState(self.wind_vel, cfg.wind, self.step_dt)
        self.w_coefficient = 0.01
        self.external_forces = torch.zeros(self.num_envs, 3, device=self.device)

        # last step position
        self.last_pos = torch.zeros(self.num_envs, 3, device=self.device)

        # last action
        self.last_moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self.last_thrust = torch.zeros(self.num_envs, 1, device=self.device)
        self.last_forces = torch.zeros(self.num_envs, 4, device=self.device)

        # T1 ~ T4
        self.Forces = torch.zeros(self.num_envs, 4, device=self.device)
        self.actuators = Actuators(self.Forces, self.cfg.control, self.step_dt)

        self.d = 0.05
        self.c_tf = 0.006
        self.forces_to_fM = [[1.0, 1.0, 1.0, 1.0],
                             [0.0, -self.d, 0.0, self.d],
                             [self.d, 0.0, -self.d, 0.0],
                             [-self.c_tf, self.c_tf, -self.c_tf, self.c_tf]]

        self.M = torch.tensor(self.forces_to_fM, device=self.device)
        self.fM_to_forces = torch.linalg.inv(self.M)

        self.hover_steps = self.cfg.goal.required_steps(self.step_dt)
        self.check_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.check = torch.zeros_like(self.check_count, dtype=torch.bool)
        self.bonus = torch.zeros(self.num_envs, device=self.device)

        # for plotting
        self.step_count = 0
        #
        self.thrust = []

        self.moment_x = []
        self.moment_y = []
        self.moment_z = []
        #
        self.pos_x = []
        self.pos_y = []
        self.pos_z = []
        #
        self.l_vel_x = []
        self.l_vel_y = []
        self.l_vel_z = []

        self.a_vel_x = []
        self.a_vel_y = []
        self.a_vel_z = []
        #
        self.pic_count_thrust = 0
        self.pic_count_moment = 0
        self.pic_count_pos = 0
        self.pic_count_l_vel = 0
        self.pic_count_a_vel = 0
        self.pic_count_T = 0
        self.pic_count_drag = 0
        self.change_count = 0
        #
        self.T1 = []
        self.T2 = []
        self.T3 = []
        self.T4 = []
        #
        self.dragX = []
        self.dragY = []
        self.dragZ = []
        self.dragX_n = []
        self.dragY_n = []
        self.dragZ_n = []
        #
        self.w_vel_X = []
        self.w_vel_Y = []

        # self.th_change = []
        # self.mo_change = []
        self.T1_change = []
        self.T2_change = []
        self.T3_change = []
        self.T4_change = []
        ###

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        # #object
        # self.Cuboid_object1 = RigidObject(self.cfg.cuboid1_cfg)
        # self.scene.rigid_objects["object1"] = self.Cuboid_object1
        # self.Cuboid_object2 = RigidObject(self.cfg.cuboid2_cfg)
        # self.scene.rigid_objects["object2"] = self.Cuboid_object2

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # clone, filter, and replicate
        self.scene.clone_environments(copy_from_source=False)
        # Replicated GPU scenes already filter by environment ID.
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self.last_pos.copy_(self._robot.data.root_link_pos_w)
        limits = self.cfg.control
        # Keep the raw requested wrench for the existing smoothing rewards.
        self.last_thrust = self._thrust[:, 0, 2].clone()
        self.last_moment = self._moment[:, 0].clone()
        self.last_forces = self.Forces.clone()
        translation = actions["Translation"].clamp(-1.0, 1.0)
        yaw = actions["Yaw"].clamp(-1.0, 1.0)
        collective = translation[:, 0]
        rotation = matrix_from_quat(self._robot.data.root_link_quat_w)
        if _comparison.uses_command_history(self.cfg):
            moment, self.actuators.gyro, command = decoupled_moments(
                translation, yaw, rotation, self._robot.data.root_com_ang_vel_b, limits, return_command=True)
            _comparison.record_command(self, command)
        else:
            moment, self.actuators.gyro = decoupled_moments(
                translation, yaw, rotation, self._robot.data.root_com_ang_vel_b, limits)
        self._moment[:, 0] = moment
        self._thrust[:, 0, 2] = limits.thrust_to_weight * self._robot_weight * (collective + 1.0) / 2.0
        fM = torch.cat((self._thrust[:, 0, 2:3], self._moment[:, 0]), dim=1)
        self.Forces.copy_(fM @ self.fM_to_forces.T)
        _episode.reference_first_command(self)
        self.actuators.constrain(self.Forces, self.M)

        # thrust_change = self._thrust[:, 0, 2] - self.last_thrust
        # moment_change = self._moment.squeeze() - self.last_moment
        forces_change = self.Forces - self.last_forces

        # for plotting
        if self.cfg.legacy_telemetry_dir is not None:
            self.thrust.append(self._thrust[0, 0, 2].item())

            self.moment_x.append(self._moment[0, 0, 0].item())
            self.moment_y.append(self._moment[0, 0, 1].item())
            self.moment_z.append(self._moment[0, 0, 2].item())
            #
            self.pos_x.append(self._robot.data.root_link_pos_w[0, 0].item())
            self.pos_y.append(self._robot.data.root_link_pos_w[0, 1].item())
            self.pos_z.append(self._robot.data.root_link_pos_w[0, 2].item())
            #
            self.l_vel_x.append(self._robot.data.root_link_state_w[0, 7].item())
            self.l_vel_y.append(self._robot.data.root_link_state_w[0, 8].item())
            self.l_vel_z.append(self._robot.data.root_link_state_w[0, 9].item())

            self.a_vel_x.append(self._robot.data.root_link_state_w[0, 10].item())
            self.a_vel_y.append(self._robot.data.root_link_state_w[0, 11].item())
            self.a_vel_z.append(self._robot.data.root_link_state_w[0, 12].item())
            #
            self.T1.append(self.Forces[0, 0].item())
            self.T2.append(self.Forces[0, 1].item())
            self.T3.append(self.Forces[0, 2].item())
            self.T4.append(self.Forces[0, 3].item())
            #
            # self.th_change.append(thrust_change[0].item())
            # self.mo_change.append(moment_change[0, 2].item())
            self.T1_change.append(forces_change[0, 0].item())
            self.T2_change.append(forces_change[0, 1].item())
            self.T3_change.append(forces_change[0, 2].item())
            self.T4_change.append(forces_change[0, 3].item())
            # print("now")
            # print(self._thrust[0, 0, 2])
            # print(self.last_thrust[0])

        self.wind_state.advance()
        wind_vec_b = quat_apply_inverse(self._robot.data.root_link_state_w[:, 3:7], self.wind_vel)
        self.external_forces = -1.0 * self.w_coefficient * (self._robot.data.root_com_lin_vel_b - wind_vec_b)

        # PLOT
        if self.cfg.legacy_telemetry_dir is not None:
            self.dragX.append(self.external_forces[0, 0].item())
            self.dragY.append(self.external_forces[0, 1].item())
            self.dragZ.append(self.external_forces[0, 2].item())
            # #
            self.w_vel_X.append(self.wind_vel[0, 0].item())
            self.w_vel_Y.append(self.wind_vel[0, 1].item())
            #
        self.step_count += 1                                                                                               # ***
        ###

    def _apply_action(self):
        self.actuators.write(self._robot, self._body_id, self.external_forces)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        desired_pos_b, _ = subtract_frame_transforms(
            self._robot.data.root_link_state_w[:, :3], self._robot.data.root_link_state_w[:, 3:7], self._desired_pos_w
        )

        noise = torch.zeros_like(self.external_forces).normal_(0.0, self.cfg.wind.force_observation_std)

        motors = self.actuators.applied / self.cfg.control.max_motor_force
        # The controller used the pre-step orientation. Read current body axes
        # after physics and any automatic resets (columns of body-to-world R).
        rotation = matrix_from_quat(self._robot.data.root_link_quat_w)
        obs1 = torch.cat(
            [
                self._robot.data.root_com_lin_vel_b,
                self._robot.data.root_com_ang_vel_b,
                self._robot.data.projected_gravity_b,
                desired_pos_b,
                # rotational matrix
                rotation[:, :, 0],
                rotation[:, :, 1],
                # Noisy body-frame drag force
                self.external_forces + noise,
                motors,
            ],
            dim=-1,
        )

        obs2 = torch.cat(
            [
                # self._robot.data.root_com_lin_vel_b,
                # self._robot.data.root_com_ang_vel_b,
                self._robot.data.projected_gravity_b,
                desired_pos_b,
                self._robot.data.root_com_ang_vel_b[:, 2:3],
                # Noisy body-frame drag force
                self.external_forces + noise,
                self._robot.data.root_com_ang_vel_b[:, :2],
                motors,
            ],
            dim=-1,
        )
        observations = {"Translation": obs1,
                        "Yaw": obs2, }

        exf_n = self.external_forces + noise
        if self.cfg.legacy_telemetry_dir is not None:
            self.dragX_n.append(exf_n[0, 0].item())
            self.dragY_n.append(exf_n[0, 1].item())
            self.dragZ_n.append(exf_n[0, 2].item())

        if getattr(self.cfg, "comparison_controller", None):
            observations = _comparison.extend(self, observations)
        return observations

    def _get_states(self):
        if getattr(self.cfg, "revised_a", False):
            return torch.cat((self.obs_dict["Translation"], self.obs_dict["Yaw"]), dim=1)
        return _comparison.timed_state(self.obs_dict, self.episode_length_buf, self.max_episode_length)

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        terms = _navigation.components(self)
        controller = "MARL" if getattr(self.cfg, "revised_a", False) else getattr(self.cfg, "comparison_controller", None)
        rewards1, rewards2 = _navigation.split_rewards(terms, controller)
        reward1 = torch.sum(torch.stack(list(rewards1.values())), dim=0)
        reward2 = reward1.clone() if controller == _comparison.TEAM else torch.sum(torch.stack(list(rewards2.values())), dim=0)

        # Optional diagnostics own separate per-agent component returns.
        if getattr(self, "_physical_diagnostics", None) is not None:
            if controller == _comparison.TEAM:
                self._physical_diagnostics.measure(self, terms, {"team": (terms, reward1)})
            else:
                self._physical_diagnostics.measure(self, terms, {
                    "Translation": (rewards1, reward1), "Yaw": (rewards2, reward2)})
        return {"Translation": reward1, "Yaw": reward2}

    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        time_out = self.episode_length_buf >= self.max_episode_length
        died = _navigation.advance(self, time_out)
        terminated = {agent: died for agent in self.cfg.possible_agents}
        time_outs = {agent: time_out for agent in self.cfg.possible_agents}

        return terminated, time_outs

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        _episode.initialize_age(self, env_ids)

        # self._actions[env_ids] = 0.0

        # Reset robot state
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        default_root_state = self._robot.data.default_root_state[env_ids]
        _episode.place_scenario(self, env_ids, default_root_state)

        self._robot.write_root_link_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_com_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        reset_wind(self, env_ids, default_root_state)

        _episode.clear_history(self, env_ids)

        self.check[env_ids] = False
        self.check_count[env_ids] = 0
        if _comparison.uses_command_history(self.cfg):
            _comparison.reset(self, env_ids)
        self.bonus[env_ids] = 0.0
        self.actuators.reset(env_ids)
        if getattr(self, "_physical_diagnostics", None) is not None:
            self._physical_diagnostics.reset(env_ids, self._desired_pos_w[env_ids], default_root_state[:, :3])

        # for plotting                                                                                                      ***
        if self.cfg.legacy_telemetry_dir is not None and torch.any(env_ids == 0):
            # plt.plot(range(self.step_count), self.thrust)
            # pic_name = "thrust:{:05d}.jpg".format(self.pic_count_thrust)
            # plt.savefig(pic_name)
            # plt.close()
            data_thrust = {'total thrust f': self.thrust, 't': range(self.step_count)}
            write_legacy_csv(self.cfg.legacy_telemetry_dir, "Total thrust:{:05d}.csv".format(self.pic_count_thrust), data_thrust)

            self.pic_count_thrust += 1
            self.thrust = []
            #
            # plt.plot(range(self.step_count), self.moment_x)
            # pic_name = "moment_x:{:05d}.jpg".format(self.pic_count_moment)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.moment_y)
            # pic_name = "moment_y:{:05d}.jpg".format(self.pic_count_moment)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.moment_z)
            # pic_name = "moment_z:{:05d}.jpg".format(self.pic_count_moment)
            # plt.savefig(pic_name)
            # plt.close()
            data_moment = {'moment X': self.moment_x, 'moment Y': self.moment_y, 'moment Z': self.moment_z, 't': range(self.step_count)}
            write_legacy_csv(self.cfg.legacy_telemetry_dir, "Moment:{:05d}.csv".format(self.pic_count_moment), data_moment)

            self.pic_count_moment += 1
            self.moment_x = []
            self.moment_y = []
            self.moment_z = []

            # plt.plot(range(self.step_count), self.pos_x)
            # pic_name = "pos_x:{:05d}.jpg".format(self.pic_count_pos)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.pos_y)
            # pic_name = "pos_y:{:05d}.jpg".format(self.pic_count_pos)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.pos_z)
            # pic_name = "pos_z:{:05d}.jpg".format(self.pic_count_pos)
            # plt.savefig(pic_name)
            # plt.close()
            data_pos = {'pos X': self.pos_x, 'pos Y': self.pos_y, 'pos Z': self.pos_z, 't': range(self.step_count)}
            write_legacy_csv(self.cfg.legacy_telemetry_dir, "Position:{:05d}.csv".format(self.pic_count_pos), data_pos)

            self.pic_count_pos += 1
            self.pos_x = []
            self.pos_y = []
            self.pos_z = []
            #
            # plt.plot(range(self.step_count), self.l_vel_x)
            # pic_name = "linear vel x:{:05d}.jpg".format(self.pic_count_l_vel)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.l_vel_y)
            # pic_name = "linear vel y:{:05d}.jpg".format(self.pic_count_l_vel)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.l_vel_z)
            # pic_name = "linear vel z:{:05d}.jpg".format(self.pic_count_l_vel)
            # plt.savefig(pic_name)
            # plt.close()
            data_l_vel = {'l_vel X': self.l_vel_x, 'l_vel Y': self.l_vel_y, 'l_vel Z': self.l_vel_z, 't': range(self.step_count)}
            write_legacy_csv(self.cfg.legacy_telemetry_dir, "Linear velocity:{:05d}.csv".format(self.pic_count_l_vel), data_l_vel)

            self.pic_count_l_vel += 1
            self.l_vel_x = []
            self.l_vel_y = []
            self.l_vel_z = []
            #
            # plt.plot(range(self.step_count), self.a_vel_x)
            # pic_name = "angular vel x:{:05d}.jpg".format(self.pic_count_a_vel)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.a_vel_y)
            # pic_name = "angular vel y:{:05d}.jpg".format(self.pic_count_a_vel)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.a_vel_z)
            # pic_name = "angular vel z:{:05d}.jpg".format(self.pic_count_a_vel)
            # plt.savefig(pic_name)
            # plt.close()
            data_a_vel = {'a_vel X': self.a_vel_x, 'a_vel Y': self.a_vel_y, 'a_vel Z': self.a_vel_z, 't': range(self.step_count)}
            write_legacy_csv(self.cfg.legacy_telemetry_dir, "Angular velocity:{:05d}.csv".format(self.pic_count_a_vel), data_a_vel)

            self.pic_count_a_vel += 1
            self.a_vel_x = []
            self.a_vel_y = []
            self.a_vel_z = []

            # plt.plot(range(self.step_count), self.T1)
            # pic_name = "T1:{:05d}.jpg".format(self.pic_count_T)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.T2)
            # pic_name = "T2:{:05d}.jpg".format(self.pic_count_T)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.T3)
            # pic_name = "T3:{:05d}.jpg".format(self.pic_count_T)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.T4)
            # pic_name = "T4:{:05d}.jpg".format(self.pic_count_T)
            # plt.savefig(pic_name)
            # plt.close()
            data_T = {'T1': self.T1, 'T2': self.T2, 'T3': self.T3, 'T4': self.T4, 't': range(self.step_count)}
            write_legacy_csv(self.cfg.legacy_telemetry_dir, "Each_thrust:{:05d}.csv".format(self.pic_count_T), data_T)

            self.pic_count_T += 1
            self.T1 = []
            self.T2 = []
            self.T3 = []
            self.T4 = []
            # #
            # plt.plot(range(self.step_count), self.dragX)
            # pic_name = "drag x:{:05d}.jpg".format(self.pic_count_drag)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.dragY)
            # pic_name = "drag y:{:05d}.jpg".format(self.pic_count_drag)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.dragZ)
            # pic_name = "drag z:{:05d}.jpg".format(self.pic_count_drag)
            # plt.savefig(pic_name)
            # plt.close()
            #
            # plt.plot(range(self.step_count), self.w_vel_X)
            # pic_name = "w_vel x:{:05d}.jpg".format(self.pic_count_drag)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.w_vel_Y)
            # pic_name = "w_vel y:{:05d}.jpg".format(self.pic_count_drag)
            # plt.savefig(pic_name)
            # plt.close()

            data_w_vel = {'wind vel X': self.w_vel_X, 'wind vel Y': self.w_vel_Y, 't': range(self.step_count)}
            write_legacy_csv(self.cfg.legacy_telemetry_dir, "Wind_vel:{:05d}.csv".format(self.pic_count_drag), data_w_vel)

            self.w_vel_X = []
            self.w_vel_Y = []

            data_drag = {'drag X': self.dragX, 'drag Y': self.dragY, 'drag Z': self.dragZ, 'X_n': self.dragX_n, 'Y_n': self.dragY_n, 'Z_n': self.dragZ_n, 't': range(self.step_count)}
            write_legacy_csv(self.cfg.legacy_telemetry_dir, "Wind_drag:{:05d}.csv".format(self.pic_count_drag), data_drag)

            self.pic_count_drag += 1
            self.dragX = []
            self.dragY = []
            self.dragZ = []
            self.dragX_n = []
            self.dragY_n = []
            self.dragZ_n = []
            #
            # plt.plot(range(self.step_count), self.th_change)
            # pic_name = "th change:{:05d}.jpg".format(self.change_count)
            # plt.savefig(pic_name)
            # plt.close()
            # plt.plot(range(self.step_count), self.mo_change)
            # pic_name = "mo change:{:05d}.jpg".format(self.change_count)
            # plt.savefig(pic_name)
            # # plt.close()
            # plt.plot(range(self.step_count), self.T_change, marker='o')
            # pic_name = "T change:{:05d}.jpg".format(self.change_count)
            # plt.savefig(pic_name)
            # plt.close()
            data_change = {'T1_change': self.T1_change, 'T2_change': self.T2_change, 'T3_change': self.T3_change, 'T4_change': self.T4_change, 't': range(self.step_count)}
            write_legacy_csv(self.cfg.legacy_telemetry_dir, "Thrust Change:{:05d}.csv".format(self.change_count), data_change)

            self.change_count += 1
            # self.th_change = []
            # self.mo_change = []
            self.T1_change = []
            self.T2_change = []
            self.T3_change = []
            self.T4_change = []
            ###                                                                                                               ***
            self.step_count = 0

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first tome
        if debug_vis:
            if not hasattr(self, "goal_pos_visualizer"):
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.markers["cuboid"].size = (0.05, 0.05, 0.05)
                # -- goal pose
                marker_cfg.prim_path = "/Visuals/Command/goal_position"
                self.goal_pos_visualizer = VisualizationMarkers(marker_cfg)
            # set their visibility to true
            self.goal_pos_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pos_visualizer"):
                self.goal_pos_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # update the markers
        self.goal_pos_visualizer.visualize(self._desired_pos_w)
