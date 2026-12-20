"""Exercise the actual native done/reward methods with controlled tensor states."""

import ast
from collections import defaultdict
import json
import math
import random
from types import SimpleNamespace

import pytest
import torch

from test_isaaclab_adapters import NativeStandIn
from test_motor_forces import TASK_DIR, native_motor_math
from test_native_launcher import FakeAppLauncher
from test_workflow import assert_tree_equal, clone_tree, learning_state, make_env, make_learner
from uav_control import launcher
from uav_control.evaluation import evaluate
from uav_control.experiment import resolve
from uav_control.isaaclab_adapters import IsaacLabMARLAdapter, IsaacLabSARLAdapter
from uav_control.run_outputs import RunOutputs
from uav_control.training import Trainer
from uav_control.tasks._actuation import Actuators, ControlLimits
from uav_control.tasks import _comparison, _navigation


def test_entropy_is_per_coordinate_even_when_regularization_is_off():
    learner = make_learner()
    log_std = torch.tensor([-1., 0., .25, .5])
    with torch.no_grad():
        learner.model.log_std.copy_(log_std)
    learner.model.log_std.requires_grad_(False)
    with Trainer(learner, make_env(False)) as trainer:
        metrics = trainer.run(1)[0]["optimization"]["policy"]
    expected = .5 * math.log(2 * math.pi * math.e) + sum(log_std.tolist()) / 4
    assert metrics["policy_entropy"] == pytest.approx(expected, abs=1e-6)
    assert metrics["entropy_loss"] == 0


def test_switch_default_json_override_and_type(tmp_path):
    assert resolve("SARL")["runtime"]["physical_diagnostics"] is False
    with pytest.raises(ValueError, match="physical_diagnostics"):
        resolve("SARL", {"runtime": {"physical_diagnostics": 1}})
    path = tmp_path / "on.json"
    path.write_text('{"runtime":{"physical_diagnostics":true}}')
    parser = launcher.build_parser(FakeAppLauncher)
    for extra, enabled in (([], True), (["--no-physical-diagnostics"], False)):
        args = parser.parse_args(["--task", "SARL", "--config", str(path), *extra])
        assert launcher.prepare_experiment(args)["runtime"]["physical_diagnostics"] is enabled


class ScriptedTask(NativeStandIn):
    """Two rows. Invoke original task methods before overwriting finished rows."""

    def __init__(self, multi):
        super().__init__(multi)
        task = "MARL" if multi else "SARL"
        mixer, _, self.dones = native_motor_math(task, "cpu")
        self.M = mixer.M
        tree = ast.parse((TASK_DIR / f"quadcopter_{task}.py").read_text(encoding="utf-8"))
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_get_rewards")
        namespace = {"torch": torch, "_navigation": _navigation, "_comparison": _comparison}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "<native rewards>", "exec"), namespace)
        self.rewards = namespace["_get_rewards"]
        self.cfg = SimpleNamespace(state_space=-1, possible_agents=self.possible_agents,
                                   goal=_navigation.GoalConfig(), rewards=_navigation.RewardConfig())
        self.step_dt = .02
        self.hover_steps = self.cfg.goal.required_steps(self.step_dt)
        self._episode_sums = defaultdict(lambda: torch.zeros(2))
        self.data = SimpleNamespace(root_link_pos_w=torch.tensor([[0., 0., 1.]] * 2),
                                    root_com_lin_vel_b=torch.ones(2, 3),
                                    root_com_ang_vel_b=torch.ones(2, 3),
                                    projected_gravity_b=torch.tensor([[0., 0., -1.]] * 2))
        self._robot = SimpleNamespace(data=self.data)
        self._desired_pos_w = torch.tensor([[4., 0., 1.], [6., 0., 1.]])
        self.last_pos = self.data.root_link_pos_w.clone()
        self.Forces = torch.full((2, 4), .07)
        self.last_forces = self.Forces.clone()
        self.cfg.control = ControlLimits()
        self.actuators = Actuators(self.Forces, self.cfg.control, self.step_dt)
        self.episode_length_buf = torch.zeros(2, dtype=torch.long)
        self.max_episode_length = 100
        self.check_count = torch.zeros(2, dtype=torch.long)
        self._thrust = torch.tensor([[[0., 0., .28]]] * 2)
        self._moment = torch.zeros(2, 1, 3)
        self.last_thrust, self.last_moment = torch.zeros(2), torch.zeros(2, 3)
        self.wind_vel = torch.tensor([[3., 4., 0.]] * 2)
        self.wind_state = SimpleNamespace(mean=self.wind_vel, delta=torch.zeros_like(self.wind_vel))
        self.external_forces = torch.tensor([[0., .01, 0.]] * 2)

    def reset_rows(self, ids):
        self.data.root_link_pos_w[ids] = torch.tensor([0., 0., 1.])
        self.check_count[ids] = 0
        self.actuators.reset(ids)
        self.episode_length_buf[ids] = 0
        if getattr(self, "_physical_diagnostics", None) is not None:
            self._physical_diagnostics.reset(ids, self._desired_pos_w[ids], self.data.root_link_pos_w[ids])

    def reset(self):
        self.reset_rows(torch.arange(2))
        return super().reset()

    def step(self, actions):
        self.steps += 1
        self.last_pos = self.data.root_link_pos_w.clone()
        self.data.root_link_pos_w[:, 0] = self.steps
        if self.steps == 2:
            self.episode_length_buf[0] = self.max_episode_length
        if self.steps == 5:
            self.episode_length_buf[:] = self.max_episode_length
        self.actuators.constrain(self.Forces, self.M)
        terminated, truncated = self.dones(self)
        self.reset_buf = ((terminated["Yaw"] | truncated["Yaw"]) if self.multi else terminated | truncated)
        rewards = self.rewards(self)
        self.reset_rows(self.reset_buf.nonzero().flatten())
        for obs in self.obs.values():
            obs[:, :3] = self.data.root_link_pos_w
        return self.obs, rewards, terminated, truncated, {"log": {"stale": 999}}


def setup_task(multi, enabled=True):
    task = ScriptedTask(multi)
    adapter = (IsaacLabMARLAdapter if multi else IsaacLabSARLAdapter)(task)
    if enabled:
        adapter.enable_physical_diagnostics()
    return task, adapter


@pytest.mark.parametrize("multi", [False, True])
def test_return_sums_before_reset_across_drains(multi):
    task, adapter = setup_task(multi)
    adapter.reset()
    diag = adapter.physical_diagnostics
    task.actuators.limits = ControlLimits(request_violation_mode="recovery")
    task.Forces[0, 0] = -.02
    task.step(None)
    first = diag.system_return.clone()
    assert diag.drain()["physical/system_reward/episode_return_sum"] == 0
    task.Forces[0, 0] = .07
    task.check_count[:] = task.hover_steps - 1
    task._desired_pos_w[:, 0] = 2.
    task.step(None)  # Success also overlaps timeout on row 0.
    d = diag.drain()
    assert d["physical/success/with_correction_count"] == d["physical/success/violation_free_count"] == 1
    assert d["physical/outcome/timeout_only/return_sum"] == 0
    total = d["physical/outcome/success/return_sum"]
    assert total == pytest.approx(first.sum().item() + 2 * d["physical/system_reward/mean"])
    assert total == pytest.approx(d["physical/success/violation_free_return_sum"] +
                                  d["physical/success/with_correction_return_sum"])
    task.data.root_link_pos_w[0, 2] = .01
    task.episode_length_buf[:] = task.max_episode_length
    task.step(None)
    d = diag.drain()
    assert d["physical/outcome/physical_failure/count"] == d["physical/outcome/timeout_only/count"] == 1
    assert d["physical/system_reward/episode_return_sum"] == pytest.approx(
        d["physical/outcome/physical_failure/return_sum"] + d["physical/outcome/timeout_only/return_sum"])


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("reason", ["minimum_altitude", "maximum_altitude", "negative_motor_force",
                                    "excessive_motor_force", "motor_force_change", "goal_occupancy", "timeout"])
def test_individual_reasons_and_overlaps(multi, reason):
    task, adapter = setup_task(multi)
    adapter.reset()
    if reason == "minimum_altitude":
        task.data.root_link_pos_w[0, 2] = .04
    elif reason == "maximum_altitude":
        task.data.root_link_pos_w[0, 2] = 3.51
    elif reason == "negative_motor_force":
        task.Forces[0, 0] = -.01
    elif reason == "excessive_motor_force":
        task.Forces[0, 0] = .17
    elif reason == "motor_force_change":
        task.Forces[:, 0] = .13
        task.actuators.first[0] = False  # Row 1 still has the first-step guard.
    elif reason == "goal_occupancy":
        task.check_count[0] = task.hover_steps - 1
        task._desired_pos_w[0, 0] = 1.  # Match the scripted first step.
    else:
        task.episode_length_buf[0] = task.max_episode_length
    task.step(None)
    d = adapter.physical_diagnostics.drain()
    assert task.reset_buf.tolist() == [True, False]
    assert d["physical/completed_episodes"] == 1
    assert d[f"physical/termination/{reason}/fraction"] == 1
    assert d["physical/termination/simultaneous/count"] == 0

    task.data.root_link_pos_w[0, 2] = 3.6
    task.Forces[0, 0] = -.01
    task.step(None)  # Row 0 also times out.
    d = adapter.physical_diagnostics.drain()
    assert d["physical/completed_episodes"] == sum(task.reset_buf.tolist())
    for name in ("negative_motor_force", "maximum_altitude", "timeout", "both", "simultaneous"):
        assert d[f"physical/termination/{name}/count"] == 1


@pytest.mark.parametrize("multi", [False, True])
def test_terminal_values_and_partial_returns_across_drains(multi):
    task, adapter = setup_task(multi)
    adapter.reset()
    diag = adapter.physical_diagnostics
    assert diag.drain() == {}
    rewards = []
    for step in range(1, 6):
        raw = task.step(None)[1]
        rewards.append(raw if multi else {"policy": raw})
        d = diag.drain()
        assert diag.drain() == {}
        assert d["physical/disturbance/wind_speed_mean"] == 5
        assert d["physical/flight/tilt_mean"] == 0
        if step == 1:
            assert d["physical/navigation/initial_distance_mean"] == 5
            assert "physical/control/requested_motor_change_abs_mean" not in d
        if step in (1, 3, 4):
            assert d["physical/completed_episodes"] == 0
            assert "physical/navigation/final_distance_mean" not in d
            assert not any(k.endswith("/episode_return_mean") or
                           (k.startswith("physical/termination/") and k.endswith("/fraction")) for k in d)
        if step == 2:
            assert d["physical/navigation/final_distance_mean"] == 2
            assert task.data.root_link_pos_w[0, 0] == 0
        if step == 5:
            assert d["physical/completed_episodes"] == 2
            assert d["physical/navigation/final_distance_mean"] == 1
            assert d["physical/navigation/minimum_distance_mean"] == .5
            for agent in rewards[0]:
                expected = (sum(r[agent][0] for r in rewards[2:]) + sum(r[agent][1] for r in rewards)) / 2
                actual = sum(v for k, v in d.items() if k.startswith(f"reward_components/{agent}/")
                             and k.endswith("/episode_return_mean"))
                assert actual == pytest.approx(expected.item(), abs=1e-6)
                assert d[f"reward_components/{agent}/reconstruction_error_max"] < 1e-6
    task.step(None)
    assert diag.drain()["physical/navigation/starts"] == 2


@pytest.mark.parametrize("multi", [False, True])
def test_native_storage_reuse_cannot_change_pending_measurements(multi):
    task, adapter = setup_task(multi)
    adapter.reset()
    task.episode_length_buf[:] = task.max_episode_length
    _, raw, _, _, extras = task.step(None)
    rewards = raw if multi else {"policy": raw}
    expected = {agent: reward.double().mean().item() for agent, reward in rewards.items()}
    for tensor in (*rewards.values(), *task._episode_sums.values(), task.Forces,
                   task.wind_vel, task.data.root_link_pos_w, task._desired_pos_w):
        tensor.fill_(999.)
    task.reset_buf.zero_()
    extras["log"].clear()
    d = adapter.physical_diagnostics.drain()
    assert d["physical/completed_episodes"] == 2
    assert d["physical/navigation/final_distance_mean"] == 4
    assert d["physical/control/requested_motor_force_max"] == pytest.approx(.07)
    assert d["physical/disturbance/wind_speed_mean"] == 5
    for agent, reward in expected.items():
        total = sum(v for k, v in d.items() if k.startswith(f"reward_components/{agent}/")
                    and k.endswith("/episode_return_mean"))
        assert total == pytest.approx(reward, abs=1e-6)
    assert adapter.physical_diagnostics.drain() == {}
    adapter.close()
    assert task._physical_diagnostics is None


@pytest.mark.parametrize("multi", [False, True])
def test_training_equivalence_and_evaluation(multi):
    results = []
    for enabled in (False, True):
        learner = make_learner(multi, shuffle=True)
        task, adapter = setup_task(multi, enabled)
        with Trainer(learner, adapter) as trainer:
            reports = trainer.run(2)
        assert task.steps == 8 and task.reset_calls == task.close_calls == 1
        if enabled:
            assert reports[0]["diagnostics"]["physical/completed_episodes"] == 1
            assert reports[1]["diagnostics"]["physical/completed_episodes"] == 2
            for report in reports:
                diag = report.pop("diagnostics")
                for agent, stats in report["rollout"].items():
                    ret = sum(v for k, v in diag.items() if k.startswith(f"reward_components/{agent}/")
                              and k.endswith("/episode_return_mean"))
                    assert ret == pytest.approx(stats["mean_reward"], abs=1e-6)
        results.append((reports, clone_tree(learning_state(learner)), torch.get_rng_state(), random.getstate()))
    assert_tree_equal(*results)
    _, adapter = setup_task(multi)
    result = evaluate(learner, adapter, max_steps=5)
    assert result["diagnostics"]["physical/transitions"] == 10
    assert result["diagnostics"]["physical/completed_episodes"] == 3
    assert result["diagnostics"]["physical/outcome/timeout_only/count"] == 3
    assert result["diagnostics"]["physical/system_reward/reconstruction_error_max"] < 1e-6
    assert "physical/system_reward/episode_return_mean" in result["diagnostics"]
    assert all(stats["episodes"] == 3 for stats in result["agents"].values())


def test_jsonl_and_tensorboard_with_optional_outputs(tmp_path):
    _, adapter = setup_task(True)
    with Trainer(make_learner(True), adapter) as trainer:
        report, = trainer.run(1)
    cfg = resolve("MARL", runtime_overrides=dict(output_dir=str(tmp_path), physical_diagnostics=True,
                                                 managed_outputs=False))
    with RunOutputs(cfg, {}) as disabled:
        disabled.record(report)
    assert not list(tmp_path.iterdir())
    cfg["runtime"].update(managed_outputs=True, tensorboard=False)
    with RunOutputs(cfg, {}) as outputs:
        outputs.record(report)
    assert json.loads((outputs.path / "metrics.jsonl").read_text()) == report
    assert not list((outputs.path / "tensorboard").iterdir())
    pytest.importorskip("tensorboard")
    cfg["runtime"]["tensorboard"] = True
    with RunOutputs(cfg, {}) as outputs:
        outputs.record(report)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(outputs.path / "tensorboard")).Reload()
    saved = json.loads((outputs.path / "metrics.jsonl").read_text())
    assert saved == report
    for name, value in saved["diagnostics"].items():
        point, = events.Scalars(name)
        assert point.step == 8 and point.value == pytest.approx(value)
