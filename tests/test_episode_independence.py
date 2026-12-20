"""Run the corrected task methods on CPU tensors without starting Kit."""

import ast
import random
from types import SimpleNamespace

import pytest
import torch

from test_motor_forces import TASK_DIR, native_motor_math
from test_native_launcher import FakeAppLauncher
from test_physical_diagnostics import ScriptedTask
from test_workflow import assert_tree_equal, clone_tree, learning_state, make_learner
from uav_control import launcher
from uav_control.experiment import resolve
from uav_control.isaaclab_adapters import IsaacLabMARLAdapter, IsaacLabSARLAdapter
from uav_control.tasks import _comparison, _episode
from uav_control.tasks._actuation import bounded_vector, decoupled_moments
from uav_control.tasks._compat import quat_apply_inverse
from uav_control.tasks._scenario import ScenarioConfig
from uav_control.tasks._wind import WindConfig, WindState, reset_wind
from uav_control.training import Trainer


def matrix_from_quat(q):
    # Rows of R are the world basis vectors expressed in body coordinates.
    return torch.stack([quat_apply_inverse(q, e.expand(len(q), 3)) for e in torch.eye(3)], dim=1)


class Base(ScriptedTask):
    """Minimal articulation writers and direct-workflow reset/step ordering."""

    def __init__(self, multi, stagger):
        super().__init__(multi)
        self._randomize_initial_age = stagger
        self.cfg.legacy_telemetry_dir = None
        self.cfg.scenario = ScenarioConfig()
        self.cfg.wind = WindConfig()
        self.wind_state = WindState(self.wind_vel, self.cfg.wind, self.step_dt)
        self.scene = SimpleNamespace(env_origins=torch.tensor([[2., -3., 0.], [-2., 3., 0.]]))
        self._robot_weight, self.w_coefficient, self.step_count = .28, .01, 0
        self.fM_to_forces = native_motor_math("MARL" if multi else "SARL", "cpu")[0].fM_to_forces
        self._actions = torch.zeros(2, 4)
        self.bonus, self.check = torch.zeros(2), torch.zeros(2)
        self.max_episode_length_s = 2.
        self.reset_terminated = self.reset_time_outs = torch.zeros(2, dtype=torch.bool)
        self.extras = {}
        d = self.data
        d.default_root_state = torch.zeros(2, 13)
        d.default_root_state[:, 3] = 1.
        d.default_joint_pos = d.default_joint_vel = torch.zeros(2, 4)
        d.root_link_state_w = d.default_root_state.clone()
        d.root_link_pos_w = d.root_link_state_w[:, :3]
        d.root_link_quat_w = d.root_link_state_w[:, 3:7]
        d.root_com_ang_vel_w = d.root_com_ang_vel_b

        def pose(value, ids):
            d.root_link_state_w[ids, :7] = value

        def velocity(value, ids):
            d.root_com_lin_vel_b[ids] = value[:, :3]
            d.root_com_ang_vel_b[ids] = value[:, 3:]

        self._robot = SimpleNamespace(data=d, reset=lambda ids: None, _ALL_INDICES=torch.arange(2),
                                      write_root_link_pose_to_sim=pose, write_root_com_velocity_to_sim=velocity,
                                      write_joint_state_to_sim=lambda *args: None)

    def _reset_idx(self, ids):
        self.episode_length_buf[ids] = 0

    def reset(self):
        self._reset_idx(None)
        self.obs = self._get_observations()
        return self.obs, self.extras

    def step(self, actions):
        self._pre_physics_step(actions)
        self.episode_length_buf += 1
        term, trunc = self.dones(self)
        self.reset_buf = (term["Yaw"] | trunc["Yaw"]) if self.multi else term | trunc
        reward = self.rewards(self)
        if self.reset_buf.any():
            self._reset_idx(self.reset_buf.nonzero().flatten())
        self.obs = self._get_observations()
        return self.obs, reward, term, trunc, self.extras


def setup(multi, *, stagger=False, diagnostics=True):
    task = "MARL" if multi else "SARL"
    tree = ast.parse((TASK_DIR / f"quadcopter_{task}.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QuadcopterEnv" + task)
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and
                n.name in ("_reset_idx", "_pre_physics_step", "_get_observations", "_get_states")]
    namespace = dict(globals(), subtract_frame_transforms=lambda p, q, goal: (quat_apply_inverse(q, goal - p), None))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), "<native task>", "exec"), namespace)
    native = namespace[cls.name](multi, stagger)
    adapter = (IsaacLabMARLAdapter if multi else IsaacLabSARLAdapter)(native)
    if diagnostics:
        adapter.enable_physical_diagnostics()
    return native, adapter


def commands(multi, thrust=0., roll=0.):
    a = torch.tensor([[thrust, roll, 0., 0.]] * 2)
    return {"Translation": a, "Yaw": torch.zeros(2, 1)} if multi else a


@pytest.mark.parametrize("multi", [False, True])
def test_spawn_current_orientation_partial_reset_and_timeout(multi):
    task, adapter = setup(multi)
    adapter.reset()
    origins = task.scene.env_origins
    d = task.data
    assert torch.equal(d.root_link_pos_w - origins, torch.tensor([[0., 0., 1.]] * 2))
    assert torch.equal(task._desired_pos_w - origins, torch.tensor([[1., 0., 1.]] * 2))
    assert task.episode_length_buf.tolist() == [0, 0]
    assert adapter.physical_diagnostics.drain() == {}
    task.episode_length_buf[0] = task.max_episode_length - 2
    d.root_link_quat_w[:] = torch.tensor([.5**.5, 0., 0., .5**.5])
    adapter.step(commands(multi))
    assert not task.reset_buf.any()
    if multi:
        assert task.state().shape == (2, 41)
        torch.testing.assert_close(task.obs["Translation"][0, 12:18], torch.tensor([0., 1., 0., -1., 0., 0.]))
    d.root_com_ang_vel_b[0] = 2.
    task._desired_pos_w[1, 0] += 1.
    adapter.step(commands(multi))
    assert task.reset_buf.tolist() == [True, False]
    assert task.episode_length_buf.tolist() == [0, 2]
    assert task._desired_pos_w[1, 0] == origins[1, 0] + 2.
    assert task.actuators.first.tolist() == [True, False]
    assert task._thrust[0].count_nonzero() == task.external_forces[0].count_nonzero() == 0
    assert task._thrust[1].count_nonzero() == 1
    obs = task.obs["Translation" if multi else "policy"]
    assert obs[0, :6].count_nonzero() == 0
    torch.testing.assert_close(obs[0, 6:12], torch.tensor([0., 0., -1., 1., 0., 0.]))
    if multi:
        torch.testing.assert_close(obs[0, 12:18], torch.tensor([1., 0., 0., 0., 1., 0.]))
        torch.testing.assert_close(obs[1, 12:18], torch.tensor([0., 1., 0., -1., 0., 0.]))
        torch.testing.assert_close(obs[:, 18:21], task.obs["Yaw"][:, 7:10])
    diag = adapter.physical_diagnostics.drain()
    assert diag["physical/completed_episodes"] == diag["physical/termination/timeout/count"] == 1
    assert diag["physical/navigation/initial_distance_mean"] == 1.


@pytest.mark.parametrize("multi", [False, True])
def test_first_and_second_command_references_and_partial_history(multi):
    task, adapter = setup(multi)
    adapter.reset()
    diag = adapter.physical_diagnostics
    agent = "Yaw" if multi else "policy"
    prefix = f"reward_components/{agent}/"
    adapter.step(commands(multi, .1, .1))
    d = diag.drain()
    assert d[prefix + "thrust_smoothing/mean"] == d[prefix + "moment_smoothing/mean"] == 0
    assert d["physical/termination/motor_force_change/count"] == 0
    assert "physical/control/requested_motor_change_abs_mean" not in d
    prev = [x.clone() for x in (task._thrust, task._moment, task.Forces)]
    task._reset_idx(torch.tensor([0]))
    for value, old in zip((task._thrust, task._moment, task.Forces), prev):
        assert value[0].count_nonzero() == 0
        assert torch.equal(value[1], old[1])
    adapter.step(commands(multi, .8, -.1))
    d = diag.drain()
    assert not task.reset_buf.any()
    for name, value, old in zip(("thrust", "moment"), (task._thrust, task._moment), prev):
        expected = -1.5 * task.step_dt * (value[1] - old[1]).square().sum().item() / 2
        assert expected < 0
        assert d[prefix + name + "_smoothing/mean"] == pytest.approx(expected)
    assert d["physical/control/requested_motor_change_abs_mean"] == pytest.approx(
        (task.Forces[1] - prev[2][1]).abs().mean())
    assert d["physical/navigation/starts"] == 1
    assert d[prefix + "reconstruction_error_max"] < 1e-6
    if multi:
        assert not any("Translation" in k and "smoothing" in k for k in d)
    task._reset_idx(torch.tensor([0]))
    adapter.step(commands(multi, -.8))
    assert task.reset_buf.tolist() == [False, True]
    assert diag.drain()["physical/termination/motor_force_change/count"] == 1


@pytest.mark.parametrize("multi", [False, True])
def test_initial_training_age_consumed_once_and_no_goal_draws(multi):
    task, adapter = setup(multi, stagger=True)
    torch.manual_seed(13)
    expected = torch.randint_like(task.episode_length_buf, high=task.max_episode_length)
    torch.empty(2, 3).normal_(0., .003)
    rng = torch.get_rng_state()
    torch.manual_seed(13)
    adapter.reset()
    assert torch.equal(task.episode_length_buf, expected) and expected.any()
    assert torch.equal(torch.get_rng_state(), rng)
    task._reset_idx(torch.tensor([0]))
    assert task.episode_length_buf.tolist() == [0, expected[1].item()]
    adapter.reset()
    assert not task.episode_length_buf.any()


@pytest.mark.parametrize("multi", [False, True])
def test_still_air_drag_force_noise_and_partial_reset(multi):
    task, adapter = setup(multi)
    adapter.reset()
    assert not task.wind_vel.any()
    data = task.data
    torch.testing.assert_close(data.root_link_quat_w, torch.tensor([[1., 0., 0., 0.]] * 2))
    assert not data.root_com_lin_vel_b.any() and not data.root_com_ang_vel_b.any()
    data.root_com_lin_vel_b[:] = torch.tensor([2., -1., .5])
    for seed in range(4):
        torch.manual_seed(seed)
        expected = torch.empty(2, 3).normal_(0., .003)
        torch.manual_seed(seed)
        obs, *_ = task.step(commands(multi))
        assert not task.wind_vel.any()
        torch.testing.assert_close(task.external_forces, -.01 * data.root_com_lin_vel_b)
        for agent, value in obs.items():
            force_slice = slice(7, 10) if agent == "Yaw" else slice(-7, -4)
            torch.testing.assert_close(value[:, force_slice], task.external_forces + expected)
    task._reset_idx(torch.tensor([0]))
    assert not task.wind_vel.any() and not task.external_forces[0].any()
    torch.testing.assert_close(task.external_forces[1], torch.tensor([-.02, .01, -.005]))
    assert adapter.physical_diagnostics.drain()["physical/disturbance/wind_speed_mean"] == 0


def test_age_option_is_only_effective_for_fresh_training():
    assert not resolve("SARL")["runtime"]["randomize_initial_age"]
    with pytest.raises(ValueError, match="randomize_initial_age"):
        resolve("SARL", {"runtime": {"randomize_initial_age": 1}})
    parser = launcher.build_parser(FakeAppLauncher)
    for mode, checkpoint, expected in (("train", [], True), ("train", ["--checkpoint", "x"], False),
                                       ("evaluate", ["--checkpoint", "x"], False)):
        args = parser.parse_args(["--task", "MARL", "--mode", mode, "--randomize-initial-age", *checkpoint])
        assert launcher.prepare_experiment(args)["runtime"]["randomize_initial_age"] is expected
        assert args.randomize_initial_age is expected


@pytest.mark.parametrize("multi", [False, True])
def test_corrected_task_diagnostics_preserve_training_and_rng(multi):
    runs = []
    for enabled in (False, True):
        learner = make_learner(multi, shuffle=True)
        _, adapter = setup(multi, diagnostics=enabled)
        with Trainer(learner, adapter) as trainer:
            records = trainer.run(2)
        if enabled:
            for record in records:
                d = record.pop("diagnostics")
                for agent, stats in record["rollout"].items():
                    assert stats["episodes"] == d["physical/completed_episodes"]
                    if stats["episodes"]:
                        total = sum(v for k, v in d.items() if k.startswith(f"reward_components/{agent}/")
                                    and k.endswith("/episode_return_mean"))
                        assert total == pytest.approx(stats["mean_reward"], abs=1e-6)
        runs.append((records, clone_tree(learning_state(learner)), torch.get_rng_state(), random.getstate()))
    assert_tree_equal(*runs)
