"""Standalone revised A preflight and native-interface contracts, without Kit."""
from dataclasses import asdict
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from test_native_launcher import FakeAppLauncher
from test_revised_a import commands, stand_in
from uav_control import curriculum, launcher
from uav_control.checkpoints import load_checkpoint
from uav_control.controllers import DEEP_A, PRESET, REVISED_A
from uav_control.tasks import TASKS


def plan(mode):
    stage = dict(id="stage1", block_transitions=16384, max_transitions=16384)
    if mode == "hybrid":
        stage.update(evaluation=dict(every_blocks=1, num_envs=64, steps=1000, seed=0),
                     gate=dict(min_success_rate=.85, max_failure_rate=.15, min_episodes=64, consecutive=1))
    return dict(name="preflight", task="MARL", mode=mode, stages=[stage],
                common=dict(runtime=dict(num_envs=1024, device="cpu")))


@pytest.mark.parametrize("mode", ["fixed", "hybrid", "strict_pair"])
def test_reject_before_child(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(curriculum, "child", lambda *_: pytest.fail("child dispatch"))
    document = plan(mode)
    if mode != "strict_pair":
        for preset in ({}, {"preset": PRESET}):
            common = dict(document["common"], **preset)
            assert curriculum.resolve_curriculum(dict(document, common=common))["mode"] == mode
    document["common"]["preset"] = REVISED_A
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="marl-a-v2.*standalone"):
        curriculum.run(path, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_independent_command_history_and_terminal_evidence():
    t, env = stand_in()
    assert env.controller is None
    obs = env.reset()
    assert torch.equal(obs.states, torch.cat(list(obs.observations.values()), dim=1))
    t._desired_pos_w.copy_(t.data.root_link_pos_w)
    t.check_count[0] = 149
    action = commands(True, .5, .5)
    action["Translation"][1, 0] = -1
    result = env.step(action)
    obs = result.observations
    assert obs.states.shape == (2, 41)
    assert [v.shape[1] for v in obs.observations.values()] == [25, 16]
    assert torch.equal(obs.states, torch.cat([obs.observations[a] for a in ("Translation", "Yaw")], 1))
    assert not t.command[0].any() and t.command[1].any()
    d = env.physical_diagnostics.drain()
    assert d["physical/request/any/count"] == d["physical/control/correction_count"] == 1
    assert type(d["physical/control/applied_violations"]) is int
    assert d["physical/control/applied_violations"] == 0
    assert d["approach/all/success"] == d["physical/outcome/success/count"] == 1
    assert d["approach/all/correction_steps"] == 0
    assert d["physical/system_reward/episode_return_sum"] == pytest.approx(
        sum(v for k, v in d.items() if k.startswith("reward_components/system/") and k.endswith("/episode_return_mean")))
    assert d["reward_components/system/goal/episode_return_mean"] == 200
    t.episode_length_buf[1] = 999
    env.step(commands(True))
    d = env.physical_diagnostics.drain()
    assert d["approach/all/timeout"] == d["approach/all/corrected_episodes"] == 1
    assert d["physical/control/applied_violations"] == 0


@pytest.mark.parametrize("value,expected", [(.16, 0), (.17, 2), (-.01, 2), (float("nan"), 2), (float("inf"), 2)])
def test_applied_faults_and_reset_exemption(value, expected, monkeypatch):
    t, env = stand_in()
    env.reset()
    original = t.actuators.constrain

    def inject(requests, mixer):
        original(requests, mixer)
        # A synthetic downstream fault leaves the actuator's own delta field unchanged.
        t.actuators.applied.fill_(value)

    monkeypatch.setattr(t.actuators, "constrain", inject)
    t.episode_length_buf[0] = 999
    env.step(commands(True))
    d = env.physical_diagnostics.drain()
    assert d["physical/control/applied_violations"] == expected
    if value == .16:
        value = 0.
        env.step(commands(True, 1.))
        # Only the continuing row moved by 0.16 N with a valid preceding sample.
        assert env.physical_diagnostics.drain()["physical/control/applied_violations"] == 1


def test_measurement_is_passive():
    def rollout(enabled):
        torch.manual_seed(18)
        task, env = stand_in()
        if not enabled:
            env.physical_diagnostics = task._physical_diagnostics = None
        out = [env.reset().states.clone()]
        task.episode_length_buf[1] = 999
        for sign in [1., -1., .5]:
            step = env.step(commands(True, sign, .25))
            out.extend([step.observations.states.clone(), *step.rewards.values()])
            if enabled:
                env.physical_diagnostics.drain()
        return [*out, task.episode_length_buf, task.command, torch.get_rng_state()]
    torch.testing.assert_close(rollout(True), rollout(False), rtol=0, atol=0)


@pytest.mark.parametrize("preset,version", [(REVISED_A, 4), (DEEP_A, 5)])
def test_standalone_lifecycle(tmp_path, monkeypatch, preset, version):
    gym = ModuleType("gymnasium")
    gym.registry = {}
    gym.register = lambda **kw: gym.registry.update({kw["id"]: SimpleNamespace(**kw)})
    modes = []

    def make(identifier, *, cfg):
        assert cfg.revised_a and not getattr(cfg, "comparison_controller", None)
        task, _ = stand_in()
        task.cfg.control = task.actuators.limits = cfg.control
        modes.append(cfg.control.request_violation_mode)
        return task

    gym.make = make
    monkeypatch.setitem(sys.modules, "gymnasium", gym)
    name, cls = TASKS["MARL"].config_entry_point.split(":")
    module = ModuleType(name)
    setattr(module, cls, lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(dt=.01), decimation=2))
    monkeypatch.setitem(sys.modules, name, module)
    parser = launcher.build_parser(FakeAppLauncher)

    def run(label, mode, request, parent=None):
        out = tmp_path / label
        path = tmp_path / (label + ".json")
        doc = dict(preset=preset, control=dict(request_violation_mode=request),
                   runtime=dict(num_envs=2, updates=int(mode == "train"), eval_steps=5, headless=True,
                                physical_diagnostics=True, output_dir=str(out), device="cpu"))
        if preset == DEEP_A and parent:
            doc["scenario"] = dict(horizontal_distance_range=[1., 2.], goal_z_range=[.5, 1.5])
        path.write_text(json.dumps(doc))
        argv = ["--task", "MARL", "--config", str(path), "--mode", mode]
        if parent:
            argv.extend(["--checkpoint", str(parent)])
        launcher._run(parser.parse_args(argv))
        folder, = (out / "MARL").iterdir()
        meta = json.loads((folder / "metadata.json").read_text())
        assert meta["contract"]["state_dim"] == 41 and meta["contract"]["preset"] == preset
        if preset == DEEP_A and parent:
            assert meta["scenario"]["goal_z_range"] == [.5, 1.5]
        if mode == "train":
            d = json.loads((folder / "metrics.jsonl").read_text())["diagnostics"]
        else:
            d = json.loads((folder / "evaluation/results.json").read_text())["result"]["diagnostics"]
        assert d["physical/control/applied_violations"] == 0
        return folder / "checkpoints/final.pt"

    cp = run("fresh", "train", "recovery")
    assert torch.load(cp, weights_only=True)["format_version"] == version
    for mode in ["fixed", "hybrid", "strict_pair"]:
        with pytest.raises(ValueError, match=preset + ".*standalone"):
            curriculum.resolve_curriculum(plan(mode), cp)
    continued = run("resumed", "train", "recovery", cp)
    assert asdict(load_checkpoint(continued).progress) == dict(updates=2, vector_steps=32, transitions=64)
    run("frozen", "evaluate", "strict", continued)
    for mode, wrong in [("train", "strict"), ("evaluate", "recovery")]:
        with pytest.raises(ValueError, match="requires"):
            run("wrong", mode, wrong, continued)
    if preset == DEEP_A:
        with pytest.raises(ValueError, match="match checkpoint stage"):
            run("cross-stage", "evaluate", "strict", cp)
    assert modes == ["recovery", "recovery", "strict"]
