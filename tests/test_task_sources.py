"""Static preservation checks; these never instantiate a simulator task."""

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from phase4a_source import restore_phase3
from comparison_source import restore_comparison
from phase4b_source import restore_phase4a
from phase4c_source import restore_actuation, restore_phase4b

from uav_control.tasks import TASKS
from uav_control.tasks._compat import quat_apply_inverse
from uav_control.tasks.telemetry import write_legacy_csv


ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "uav_control/tasks"


class WithoutTelemetry(ast.NodeTransformer):
    """Exclude only the documented optional CSV reset block and new gates/config."""
    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name) and node.target.id == "legacy_telemetry_dir":
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        condition = ast.unparse(node.test)
        if condition in ("torch.any(env_ids == 0)",
                         "self.cfg.legacy_telemetry_dir is not None and torch.any(env_ids == 0)"):
            return None
        if condition == "self.cfg.legacy_telemetry_dir is not None":
            return node.body
        return self.generic_visit(node)


def strip_diagnostic_calls(cls):
    """Permit exactly three guarded calls, each immediately after its native anchor."""
    single = cls.name == "QuadcopterEnvSARL"
    terms = ('{"policy": (rewards, reward)}' if single else
             '{"Translation": (rewards1, reward1), "Yaw": (rewards2, reward2)}')
    hooks = {
        "_get_dones": ("died = torch.logical_or(died, motor_rate > 1.0)",
                       "boundaries(self, died, time_out, motor_rate)"),
        "_get_rewards": ("for key, value in " + ("rewards" if single else "rewards2") +
                         ".items():\n    self._episode_sums[key] += value",
                         f"measure(self, distance_to_goal, {terms})"),
        "_reset_idx": ("self.f_check[env_ids] = 10.0",
                       "reset(env_ids, self._desired_pos_w[env_ids], default_root_state[:, :3])"),
    }
    for method in cls.body:
        if isinstance(method, ast.FunctionDef) and method.name in hooks:
            anchor, call = hooks[method.name]
            guard = 'if getattr(self, "_physical_diagnostics", None) is not None:\n'
            expected = ast.parse(guard + "    self._physical_diagnostics." + call).body[0]
            for i, node in enumerate(method.body):
                if i and ast.dump(node) == ast.dump(expected) and ast.unparse(method.body[i - 1]) == anchor:
                    del method.body[i]
                    break


def restore_phase4c(source):
    """Reverse just the removed fixed-scenario draws and per-task wind means."""
    multi = "class QuadcopterEnvMARL(" in source

    def restore(current, previous):
        nonlocal source
        assert source.count(current) == 1, current
        source = source.replace(current, previous)

    anchor = "        self.external_forces = torch.zeros(self.num_envs, 3, device=self.device)"
    restore(anchor, anchor + "\n        self.gauss_wind_seed = torch.zeros(self.num_envs, 3, device=self.device)")
    restore("        # Still air leaves velocity-dependent body drag active.",
            """        self.wind_vel[:, 0] = torch.normal(self.gauss_wind_seed[:, 0], 0.01)
        self.wind_vel[:, 1] = torch.normal(self.gauss_wind_seed[:, 1], 0.01)"""
            + ("" if multi else "\n        self.wind_vel[:, 2] = 0.0"))
    restore("        # Reset robot state\n        joint_pos =",
            """        # Preserve the historical discarded goal draws and their RNG order.
        torch.empty_like(self._desired_pos_w[env_ids, :2]).uniform_(-5.0, 5.0)
        torch.empty_like(self._desired_pos_w[env_ids, 2]).uniform_(0.5, 1.5)
        joint_pos =""")
    x, y = (0.0, 0.0) if multi else (-1.0, 1.0)
    restore("        # Reset only the selected rows in still air.",
            f"""        self.gauss_wind_seed[env_ids, 0] = {x}
        self.gauss_wind_seed[env_ids, 1] = {y}""")
    return source


def restore_navigation_baseline(source):
    """Reverse only the shared wind hooks before checking the historical task classes."""
    edits = (
        ("    wind: WindConfig = WindConfig()\n", ""),
        ("        self.wind_state = WindState(self.wind_vel, cfg.wind, self.step_dt)\n", ""),
        ("        self.wind_state.advance()", "        # Still air leaves velocity-dependent body drag active."),
        ("normal_(0.0, self.cfg.wind.force_observation_std)", "normal_(0.0, 0.003)"),
        ("        reset_wind(self, env_ids, default_root_state)",
         """        # Reset only the selected rows in still air.
        self.wind_vel[env_ids] = 0.0
        self.external_forces[env_ids, :] = 0.0"""),
    )
    for current, previous in edits:
        assert source.count(current) == 1, current
        source = source.replace(current, previous)
    return source


def class_fingerprints(source):
    source = restore_comparison(source, "SARL" if "class QuadcopterEnvSARL(" in source else "MARL")
    if "class QuadcopterEnvSARL(" in source:
        source = source.replace("    observation_space = 19\n", "    observation_space = 15\n")
        source = source.replace("                self.actuators.applied / self.cfg.control.max_motor_force,\n", "")
        source = source.replace('''            if cfg.rewards.motor_violation_penalty:
                self._episode_sums["motor_violation"] = torch.zeros(self.num_envs, device=self.device)
''', "")
        logging = '''        if cfg.rewards.profile == "refined":
            del self._episode_sums["ang_vel"]
            for key in ("ang_vel_xy", "ang_vel_z", "time_penalty", "failure_penalty"):
                self._episode_sums[key] = torch.zeros(self.num_envs, device=self.device)
'''
        assert source.count(logging) == 1
        source = source.replace(logging, "")
    else:
        for current, previous in (
            ('observation_spaces = {"Translation": 25, "Yaw": 16}',
             'observation_spaces = {"Translation": 21, "Yaw": 9}'),
            ("        motors = self.actuators.applied / self.cfg.control.max_motor_force\n", ""),
            ("                self._robot.data.root_com_ang_vel_b[:, :2],\n                motors,\n", ""),
            ("                motors,\n", ""),
            ("                self._robot.data.root_com_ang_vel_b[:, 2:3],",
             "                # T1~T4\n                # self.Forces,"),
        ):
            assert source.count(current) == 1
            source = source.replace(current, previous)
    return baseline_fingerprints(restore_navigation_baseline(source))


def baseline_fingerprints(source):
    # Undo only the scenario field and its pre-construction altitude check.
    for line in ("    scenario: ScenarioConfig = ScenarioConfig()\n",
                 "        cfg.scenario.validate_altitudes(cfg.control)\n"):
        assert source.count(line) == 1
        source = source.replace(line, "")
    source = restore_phase3(restore_phase4a(restore_phase4b(restore_phase4c(source))))
    tree = WithoutTelemetry().visit(ast.parse(source, feature_version=(3, 10)))
    # Normalize only the guarded calls and the exact vectorized statement
    # before checking unchanged upstream fingerprints. All surrounding code,
    # including the matrix and termination conditions, remains protected.
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name in ("QuadcopterEnvSARL", "QuadcopterEnvMARL"):
            strip_diagnostic_calls(cls)
            method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                          and n.name == "_pre_physics_step")
            for index, node in enumerate(method.body):
                if ast.unparse(node) == "self.Forces.copy_(fM @ self.fM_to_forces.T)":
                    method.body[index] = ast.parse(
                        "for env in range(self.num_envs):\n"
                        "    self.Forces[env, :] = torch.matmul(self.fM_to_forces, fM[env, :])"
                    ).body[0]
    # Python 3.12 adds empty type_params fields even with the 3.10 grammar.
    return {node.name: hashlib.sha256(ast.dump(node).replace(", type_params=[]", "").encode()).hexdigest()
            for node in tree.body if isinstance(node, ast.ClassDef)}


@pytest.mark.parametrize("task", ["SARL", "MARL"])
def test_preserved_task_classes_and_configuration(task):
    source = (TASK_DIR / f"quadcopter_{task}.py").read_text(encoding="utf-8")
    provenance = json.loads((TASK_DIR / "provenance.json").read_text())
    assert class_fingerprints(source) == provenance["original_class_fingerprints"][task]
    assert 'CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")' in source
    assert "from isaaclab_assets import CRAZYFLIE_CFG" in source
    assert "from ._compat import quat_apply_inverse" in source
    assert "SPDX-License-Identifier: BSD-3-Clause" in source
    spec = TASKS[task]
    assert spec.id == f"UAV-Control-Quadcopter-{task}-v0"
    assert spec.entry_point.endswith(f":QuadcopterEnv{task}")
    assert spec.config_entry_point.endswith(f":QuadcopterEnvCfg{task}")
    assert not list((ROOT / "uav_control").rglob("*.usd*"))


@pytest.mark.parametrize("task", ["SARL", "MARL"])
@pytest.mark.parametrize("before,after", [
    ("self.d = 0.05", "self.d = 0.06"),
    ("self.Forces.copy_(fM", "self.Forces.zero_()\n        self.Forces.copy_(fM"),
    ("self.c_tf = 0.006", "self.c_tf = 0.005"),
    ("self.w_coefficient = 0.01", "self.w_coefficient = 0.0"),
    ("normal_(0.0, 0.003)", "normal_(0.0, 0.0)"),
    ("self.external_forces + noise", "self.external_forces"),
    ("wind_vec_b = quat_apply_inverse", "self.wind_vel.fill_(1.)\n        wind_vec_b = quat_apply_inverse"),
])
def test_motor_vectorization_exception_keeps_other_source_protections(task, before, after):
    source = (TASK_DIR / f"quadcopter_{task}.py").read_text(encoding="utf-8")
    # Exercise the original literal noise mutation after restoring the exact wind edits.
    source = restore_navigation_baseline(restore_comparison(source, task))
    assert before in source
    assert baseline_fingerprints(source.replace(before, after)) != baseline_fingerprints(source)


@pytest.mark.parametrize("task", ["SARL", "MARL"])
@pytest.mark.parametrize("before,after", [
    ("fM @ self.fM_to_forces.T", "fM @ self.fM_to_forces"),
    ("_episode.clear_history(self, env_ids)", "_episode.clear_history(self, slice(None))"),
    ("_episode.place_scenario(self, env_ids,", "_episode.place_scenario(self, slice(None),"),
    ("cfg.scenario.validate_altitudes(cfg.control)", "cfg.scenario.validate_altitudes(other)"),
    ("normal_(0.0, self.cfg.wind.force_observation_std)", "normal_(0.0, 0.0)"),
    ("reset_wind(self, env_ids,", "reset_wind(self, slice(None),"),
    ("self.wind_state.advance()", "self.wind_state.advance()\n        self.wind_state.advance()"),
    ("self.episode_length_buf >= self.max_episode_length", "self.episode_length_buf > self.max_episode_length"),
    ("_episode.reference_first_command(self)", "_episode.reference_first_command(self.Forces.zero_())"),
    ("self.last_pos.copy_", "self.last_pos.add_"),
    ("_navigation.advance(self, time_out)", "_navigation.advance(self, ~time_out)"),
    ("_navigation.components(self)", "_navigation.components(other)"),
    ("self.check_count[env_ids] = 0", "self.check_count[:] = 0"),
    ("self.actuators.constrain(self.Forces, self.M)", "self.actuators.constrain(self.Forces.zero_(), self.M)"),
    ("self.actuators.write(", "self.actuators.write_invalid("),
])
def test_phase4_rejects_changes_to_exact_exceptions(task, before, after):
    source = (TASK_DIR / f"quadcopter_{task}.py").read_text(encoding="utf-8")
    assert before in source
    with pytest.raises(AssertionError):
        class_fingerprints(source.replace(before, after))


def restore_legacy_navigation(source):
    """Undo only the approved profile changes before checking the original hash."""
    def restore(current, previous=""):
        nonlocal source
        assert source.count(current) == 1, current
        source = source.replace(current, previous)

    restore('''    motor_violation_penalty: float = 0.0
''')
    restore('''        if self.motor_violation_penalty > 0:
            raise ValueError("rewards.motor_violation_penalty must be nonpositive")
        if not refined and self.motor_violation_penalty:
            raise ValueError("Nonzero rewards.motor_violation_penalty requires the refined profile")
''')
    restore('''failure, success, timeout,
                               task.actuators.violations)''', "failure, success, timeout)")
    restore('''        if cfg.motor_violation_penalty:
            correction = (task.Forces - task.actuators.applied) / task.cfg.control.max_motor_force
            terms["motor_violation"] = cfg.motor_violation_penalty * correction.square().sum(dim=1)
''')
    restore('''    if "motor_violation" in terms:
        translation["motor_violation"] = yaw["motor_violation"] = terms["motor_violation"] * 0.5
''')
    restore('''    failure_penalty: float | None = None
    angular_velocity_xy: float | None = None
    angular_velocity_z: float | None = None
''',
            '''    failure_penalty: float | None = None
''')
    restore('''        for name in ("angular_velocity_xy", "angular_velocity_z"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, self.angular_velocity)
        _validate_numbers(self, "rewards")
        if not refined and (self.angular_velocity_xy != self.angular_velocity
                            or self.angular_velocity_z != self.angular_velocity):
            raise ValueError("rewards axis-specific angular penalties require the refined profile")
        if max(self.angular_velocity_xy, self.angular_velocity_z) > 0:
            raise ValueError("rewards angular penalties must be nonpositive")
''',
            '''        _validate_numbers(self, "rewards")
''')
    restore('''    terms = {"lin_vel": data.root_com_lin_vel_b.square().sum(dim=1) * cfg.linear_velocity * dt}
    omega_sq = data.root_com_ang_vel_b.square()
    if refined:
        terms["ang_vel_xy"] = omega_sq[:, :2].sum(dim=1) * cfg.angular_velocity_xy * dt
        terms["ang_vel_z"] = omega_sq[:, 2] * cfg.angular_velocity_z * dt
    else:
        terms["ang_vel"] = omega_sq.sum(dim=1) * cfg.angular_velocity * dt
    terms.update({
''',
            '''    terms = {
        "lin_vel": data.root_com_lin_vel_b.square().sum(dim=1) * cfg.linear_velocity * dt,
        "ang_vel": data.root_com_ang_vel_b.square().sum(dim=1) * cfg.angular_velocity * dt,
''')
    restore('''        "goal": task.bonus,
    })
''',
            '''        "goal": task.bonus,
    }
''')
    restore('''    translation = {"lin_vel": terms["lin_vel"]}
    angular = "ang_vel_xy" if "ang_vel_xy" in terms else "ang_vel"
    translation[angular] = terms[angular]
    translation.update(shared, goal=half)
''',
            '''    translation = dict(lin_vel=terms["lin_vel"], ang_vel=terms["ang_vel"], **shared, goal=half)
''')
    restore('''        yaw["ang_vel_z"] = terms["ang_vel_z"]
        translation["time_penalty"] = yaw["time_penalty"] = terms["time_penalty"]
''',
            '''        translation["time_penalty"] = yaw["time_penalty"] = terms["time_penalty"]
''')
    restore('''        if field.type in (bool, str):
''',
            '''        if field.type is bool:
''')
    restore('''    distance_offset: float | None = None
    progress: float | None = None
''',
            '''    distance_offset: float = 2.0
    progress: float = 0.8
''')
    restore('''    profile: str = "legacy"
    time_penalty: float | None = None
    failure_penalty: float | None = None
''')
    restore('''        if self.profile not in ("legacy", "refined"):
            raise ValueError("rewards.profile must be legacy or refined")
        refined = self.profile == "refined"
        defaults = dict(distance_offset=0.0 if refined else 2.0, progress=10.0 if refined else 0.8,
                        time_penalty=-1.0 if refined else 0.0, failure_penalty=-100.0 if refined else 0.0)
        for name, value in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
''')
    restore('''        if not refined and (self.time_penalty or self.failure_penalty):
            raise ValueError("nonzero rewards.time_penalty and failure_penalty require the refined profile")
        if self.time_penalty > 0 or self.failure_penalty > 0:
            raise ValueError("rewards time and failure penalties must be nonpositive")
''')
    restore('''    task.physical_failure = failure
''')
    restore('''    refined = cfg.profile == "refined"
    if refined:
        # Evaluate the origin with the same dtype and device arithmetic as the distance.
        offset = cfg.distance_offset
        origin = torch.tanh(cfg.distance_factor * torch.full_like(distance, -offset)) if offset else 0.0
        mapped = origin - torch.tanh(cfg.distance_factor * (distance - offset))
    else:
        mapped = 1 - torch.tanh(cfg.distance_factor * (distance - cfg.distance_offset))
    terms = {
''',
            '''    mapped = 1 - torch.tanh(cfg.distance_factor * (distance - cfg.distance_offset))
    return {
''')
    restore('''        "encouraging": cfg.progress * (previous - distance) if refined else cfg.progress * (previous - distance) * dt,
''',
            '''        "encouraging": cfg.progress * (previous - distance) * dt,
''')
    restore('''    if refined:
        terms["time_penalty"] = torch.full_like(distance, cfg.time_penalty * dt)
        terms["failure_penalty"] = task.physical_failure * cfg.failure_penalty
    return terms
''')
    restore('''    if "time_penalty" in terms:
        translation["time_penalty"] = yaw["time_penalty"] = terms["time_penalty"]
        translation["failure_penalty"] = yaw["failure_penalty"] = terms["failure_penalty"] * 0.5
''')
    return source


def test_phase4_shared_episode_code_is_pinned():
    source = (TASK_DIR / "_episode.py").read_text(encoding="utf-8")
    configurable = '''    """Assign only the resetting clones, leaving orientation and velocity intact."""
    origins = task.scene.env_origins[ids]
    task._desired_pos_w[ids] = task.cfg.scenario.place(origins, root[:, :3])'''
    assert source.count(configurable) == 1
    baseline = """    # Fixed goal one metre along local +x, at the launch altitude.
    task._desired_pos_w[ids] = root[:, :3]
    task._desired_pos_w[ids, 0] += 1.0"""
    source = source.replace(configurable, '''    """Translate the fixed local scenario into each clone's world frame."""
    origins = task.scene.env_origins[ids]
    root[:, :3] = origins
    root[:, 2] += 1.0
''' + baseline)
    assert source.count(baseline) == 1
    source = source.replace(baseline, """    goal = origins.clone()
    goal[:, :2] -= 2.5
    goal[:, 2] += 1.5
    task._desired_pos_w[ids] = goal""")
    original = source.replace("task.actuators.first", "task.f_check != 0").replace(
        "The actuator mask", "The native motor guard").replace(
        "Establish the smoothing reference before the first allocation is applied.",
        "Establish the reference before _get_dones consumes the first-step guard.")
    assert hashlib.sha256(original.encode()).hexdigest() == "b4363b2d9bc30f14ebda40041fe2e250d630a3f60d0ebd29c2a1fafeeffe15ee"
    actuation = (TASK_DIR / "_actuation.py").read_text(encoding="utf-8")
    original = restore_actuation(restore_comparison(actuation, "actuation"))
    assert hashlib.sha256(original.encode()).hexdigest() == "7a36de30f4436db14eaecbe8754d0c4138a67d4addae1fec8089c04ff37ac14f"
    navigation = (TASK_DIR / "_navigation.py").read_text(encoding="utf-8")
    # Reverse only the exact opt-in Stage 2B change before checking the original fingerprint.
    precision = """    amount = getattr(task.cfg, "outer_bonus", 0)
    task.bonus = success * task.cfg.goal.bonus
    if amount:
        task.bonus = _comparison.split_payment(task, success, failure, timeout, amount)"""
    assert navigation.count(precision) == 1
    navigation = navigation.replace(precision, "    task.bonus = success * task.cfg.goal.bonus")
    navigation = restore_legacy_navigation(restore_comparison(navigation, "navigation"))
    assert hashlib.sha256(navigation.encode()).hexdigest() == "c402e594d9311ac5e1212c4f44be4fe6481a462e6cc98f39e7cd7e651aaf5476"


@pytest.mark.parametrize("shape", [(1,), (8,), (2, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quaternion_rotation_matches_unit_rotation_matrix(shape, dtype):
    generator = torch.Generator().manual_seed(91)
    q = torch.randn(*shape, 4, generator=generator, dtype=dtype)
    q = q / q.norm(dim=-1, keepdim=True)
    v = torch.randn(*shape, 3, generator=generator, dtype=dtype)
    w, x, y, z = q.unbind(-1)
    # Standard active rotation matrix; inverse is its transpose.
    matrix = torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                          2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                          2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*shape, 3, 3)
    expected = (matrix.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(quat_apply_inverse(q, v), expected)
    # Official 2.1.0 formula is equivalent for unit q, but differs otherwise.
    for scale in (1.0, 1.7):
        scaled = q * scale
        xyz, qw = scaled[..., 1:], scaled[..., :1]
        official = v*(2*qw.square()-1) - 2*qw*torch.cross(xyz, v, dim=-1) + 2*xyz*(xyz*v).sum(-1, keepdim=True)
        difference = 2*(1-scaled.square().sum(-1, keepdim=True))*v
        torch.testing.assert_close(quat_apply_inverse(scaled, v), official+difference)


def test_telemetry_safe_opt_in_and_ragged_columns(tmp_path):
    write_legacy_csv(None, "unused.csv", {"a": [1]})
    assert not list(tmp_path.iterdir())
    write_legacy_csv(tmp_path, "Total thrust:00001.csv", {"force": [2], "time": [0, 1]})
    assert (tmp_path / "Total thrust_00001.csv").read_text().splitlines() == ["force,time", "2,0", ",1"]
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    with pytest.warns(RuntimeWarning, match="optional telemetry"):
        write_legacy_csv(blocker, "data.csv", {"a": []})


def test_base_registration_and_launcher_imports_are_simulator_free():
    code = ("import sys; import uav_control, uav_control.tasks, uav_control.launcher; "
            "assert not any(n.split('.')[0] in ('isaaclab','isaacsim','omni','gymnasium','torch') "
            "for n in sys.modules)")
    subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)
