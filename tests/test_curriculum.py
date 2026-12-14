"""Exercise progression without Isaac Lab, using the real learner and managed outputs."""

import csv
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from test_native_launcher import FakeAppLauncher
from test_physical_diagnostics import ScriptedTask
from uav_control import _curriculum_runs as runs, curriculum as cur, launcher
from uav_control.tasks import TASKS


def plan(task="SARL", mode="fixed"):
    agents = ("policy",) if task == "SARL" else ("Translation", "Yaw")
    common = dict(runtime=dict(num_envs=2, device="cpu", seed=7), rewards=dict(profile="refined"),
                  learners={a: dict(horizon=2, learning_epochs=1, mini_batches=1) for a in agents},
                  networks={a: dict(hidden_sizes=[8]) for a in agents})
    stages = []
    for i in range(2):
        stage = dict(id=f"s{i}", scenario=dict(goal_position=[i, 0, 1]),
                     block_transitions=4, max_transitions=4,
                     evaluation=dict(every_blocks=1, steps=2, num_envs=2, seed=9))
        if mode == "hybrid":
            stage["gate"] = dict(min_success_rate=.9, max_failure_rate=.1, min_episodes=10, consecutive=2)
        stages.append(stage)
    return dict(task=task, name="test", mode=mode, common=common, stages=stages)


@pytest.mark.parametrize("task,stride,updates", [("SARL", 12288, 20), ("MARL", 8192, 30)])
def test_budgets_and_stage_replacement(task, stride, updates):
    doc = plan(task)
    doc["common"] = dict(runtime=dict(num_envs=512), rewards=dict(profile="refined"),
                         wind=dict(mode="constant", assignment="fixed_vector", vector=[1, 0, 0]))
    for stage in doc["stages"]:
        stage.update(block_transitions=245760, min_transitions=491520, max_transitions=983040)
    doc["stages"][1]["wind"] = dict(mode="zero")
    resolved = cur.resolve_curriculum(doc)
    assert resolved["transitions_per_update"] == stride
    a, b = resolved["stages"]
    assert [a["id"], b["id"]] == ["s0", "s1"]
    assert a["train"]["runtime"]["updates"] == updates
    assert a["train"]["wind"]["mode"] == "constant"
    assert b["evaluate"]["wind"]["mode"] == "zero"
    assert b["evaluate"]["runtime"]["seed"] == 9
    assert b["train"]["scenario"]["goal_position"] == [1., 0., 1.]
    for key in ("networks", "learners", "rewards", "control", "goal"):
        assert a["train"][key] == b["evaluate"][key]


@pytest.mark.parametrize("override", [
    {"id": "s0"}, {"id": ""}, {"min_transitions": 1}, {"min_transitions": 8}, {"block_transitions": 3},
    {"block_transitions": True}, {"max_transitions": 0}, {"max_transitions": 5}, {"pause_after": 1},
    {"networks": {}}, {"rewards": {}}, {"learners": {}}, {"control": {}}, {"goal": {}}, {"unknown": 1},
    {"evaluation": None}, {"scenario": {"goal_position": [0, 0, -1]}}, {"wind": {"mode": "gaussian"}},
    {"wind": {"force_observation_std": 0}}, {"gate": {}},
])
def test_invalid_later_stage_rejected_before_execution(override):
    doc = plan()
    doc["stages"][1].update(override)
    with pytest.raises(ValueError):
        cur.resolve_curriculum(doc)


@pytest.mark.parametrize("part,key,value", [
    ("gate", "min_success_rate", 1.1), ("gate", "max_failure_rate", -1),
    ("gate", "consecutive", False), ("gate", "min_episodes", 0), ("gate", "extra", 1),
    ("evaluation", "every_blocks", 2), ("evaluation", "seed", -1), ("evaluation", "steps", 0),
    ("evaluation", "num_envs", 0), ("evaluation", "deterministic", False),
])
def test_invalid_hybrid_settings(part, key, value):
    doc = plan(mode="hybrid")
    doc["stages"][0][part][key] = value
    with pytest.raises(ValueError):
        cur.resolve_curriculum(doc)


def test_duplicate_fields_and_conflicting_runtime(tmp_path):
    config = tmp_path / "bad.json"
    config.write_text('{"common":{"runtime":{"seed":0,"seed":1}}}')
    with pytest.raises(ValueError, match="Duplicate"):
        cur.run(config, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    doc = plan()
    doc["common"]["runtime"]["updates"] = 2
    with pytest.raises(ValueError, match="updates"):
        cur.resolve_curriculum(doc)


@pytest.mark.parametrize("field", ["managed_outputs", "headless", "physical_diagnostics"])
def test_mandatory_runtime_fields(field):
    doc = plan()
    doc["common"]["runtime"][field] = False
    with pytest.raises(ValueError, match=field):
        cur.resolve_curriculum(doc)


def test_consecutive_gate_checks_and_inclusive_thresholds():
    stage = plan(mode="hybrid")["stages"][0]
    stage["min_transitions"] = 8
    good = dict(episodes=10, success_rate=.9, failure_rate=.1)
    assert cur.decision(stage, 4, 24, 0, good)[2] == 0
    assert cur.decision(stage, 8, 24, 0, good)[2] == 1
    assert cur.decision(stage, 12, 24, 1, None)[2] == 1
    for change in (dict(episodes=9), dict(episodes=0, success_rate=None, failure_rate=None), dict(success_rate=.8)):
        assert cur.decision(stage, 16, 24, 1, good | change)[2] == 0
    stage["gate"]["min_success_rate"] = .7
    assert cur.decision(stage, 16, 24, 1, dict(episodes=10, success_rate=.8, failure_rate=.2))[2] == 0
    assert cur.decision(stage, 24, 24, 0, good)[0] == "budget_exhausted"
    assert cur.decision(stage, 24, 24, 1, good)[0] == "advance"


@pytest.fixture
def children(monkeypatch):
    """Run the launcher on CPU stand-ins in place of the simulator subprocess."""
    gym = ModuleType("gymnasium")
    gym.registry = {}
    gym.register = lambda **kw: gym.registry.update({kw["id"]: SimpleNamespace(**kw)})

    def make(identifier, *, cfg):
        env = ScriptedTask(identifier == TASKS["MARL"].id)
        env.cfg.rewards = cfg.rewards
        env.cfg.control = env.actuators.limits = cfg.control
        return env

    gym.make = make
    monkeypatch.setitem(sys.modules, "gymnasium", gym)
    for spec in TASKS.values():
        module, cls = spec.config_entry_point.split(":")
        fake = ModuleType(module)
        setattr(fake, cls, lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(dt=.01), decimation=2))
        monkeypatch.setitem(sys.modules, module, fake)
    calls = []

    def execute(command, **kwargs):
        assert command[:5] == [sys.executable, "-B", "-u", "-m", "uav_control.launcher"]
        args = launcher.build_parser(FakeAppLauncher).parse_args(command[5:])
        calls.append(args.mode)
        launcher._run(args)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runs, "subprocess", SimpleNamespace(run=execute))
    return calls


@pytest.mark.parametrize("task", ["SARL", "MARL"])
def test_fixed_continuation_and_review(tmp_path, children, task):
    path, root = tmp_path / "plan.json", tmp_path / "c"
    doc = plan(task)
    doc["stages"][0]["pause_after"] = True
    cur.atomic_json(path, doc)
    paused = cur.run(path, root)
    assert paused["status"] == "paused" and paused["stage_index"] == 1
    original = runs.digest(paused["checkpoint"])
    summary = cur.run(path, root, resume=True)
    assert summary["status"] == "completed" and summary["evaluation_transitions"] == 8
    assert summary["progress"] == dict(updates=2, vector_steps=4, transitions=8)
    assert cur.run(path, root, resume=True) == summary
    assert children == ["train", "evaluate"] * 2
    assert original == runs.digest(paused["checkpoint"])
    a, b = cur.read(root / "state.json")["blocks"]
    assert a["train"]["checkpoint"] == a["evaluation"]["parent"] == b["train"]["parent"]
    assert a["evaluation"]["episodes"] == a["evaluation"]["timeouts"] == 1
    assert a["evaluation"]["success_rate"] == 0
    assert a["stage_transitions"] == b["stage_transitions"] == 4
    for i, entry in enumerate((a, b), 1):
        payload = torch.load(entry["train"]["checkpoint"], weights_only=True)
        for group in payload["agents"].values():
            assert {x["step"].item() for x in group["optimizer"]["state"].values()} == {i}
    if task == "SARL":
        assert cur.run(path, tmp_path / "new", starting=paused["checkpoint"])["progress"]["updates"] == 2
        cur.atomic_json(path, plan("MARL"))
        with pytest.raises(ValueError, match="selected task"):
            cur.run(path, tmp_path / "wrong", starting=paused["checkpoint"])


@pytest.mark.parametrize("task", ["SARL", "MARL"])
def test_recovery_checkpoint_strict_evaluation(tmp_path, children, task):
    path, root = tmp_path / "plan.json", tmp_path / "c"
    doc = plan(task)
    doc["stages"].pop()
    doc["common"]["control"] = {"request_violation_mode": "recovery"}
    doc["common"]["rewards"]["motor_violation_penalty"] = -10.
    cur.atomic_json(path, doc)
    summary = cur.run(path, root)
    stage = cur.resolve_curriculum(doc)["stages"][0]
    strict = stage["evaluate"]
    strict["control"]["request_violation_mode"] = "strict"
    result = cur.child(tmp_path / "strict", 1, "evaluate", strict, summary)
    assert children == ["train", "evaluate", "evaluate"]
    assert result["parent"] == summary["checkpoint"]
    assert runs.digest(result["parent"]) == summary["sha256"]
    assert cur.read(Path(result["run"]) / "config.json")["control"]["request_violation_mode"] == "strict"


def test_budget_stop_extension_and_configuration_identity(tmp_path, children):
    path, root = tmp_path / "plan.json", tmp_path / "c"
    doc = plan(mode="hybrid")
    cur.atomic_json(path, doc)
    stopped = cur.run(path, root)
    assert stopped["status"] == "budget_exhausted" and stopped["stage_index"] == 0
    assert "insufficient" in stopped["last_decision"]
    assert cur.run(path, root, resume=True) == stopped
    with pytest.raises(ValueError, match="limit"):
        cur.run(path, root, resume=True, extend_to=7)
    cur.atomic_json(path, dict(doc, mode="fixed"))
    with pytest.raises(ValueError, match="changed"):
        cur.run(path, root, resume=True)
    cur.atomic_json(path, doc)
    extended = cur.run(path, root, resume=True, extend_to=8)
    assert extended["status"] == "budget_exhausted" and extended["stage_transitions"] == 8
    assert extended["extensions"] == [dict(stage_index=0, previous=4, limit=8)]
    assert children == ["train", "evaluate"] * 2


def test_hybrid_advances_only_after_two_eligible_evaluations(tmp_path, children, monkeypatch):
    path, root = tmp_path / "plan.json", tmp_path / "c"
    doc = plan("MARL", "hybrid")
    stage = doc["stages"][0]
    stage.update(min_transitions=8, max_transitions=24, pause_after=True)
    stage["evaluation"]["every_blocks"] = 2
    cur.atomic_json(path, doc)
    execute = cur.child

    def scripted(folder, number, mode, config, state):
        result = execute(folder, number, mode, config, state)
        if mode == "evaluate":
            result.update(episodes=10, successes=9, failures=1, timeouts=0, success_rate=.9, failure_rate=.1)
        return result

    monkeypatch.setattr(cur, "child", scripted)
    summary = cur.run(path, root)
    assert summary["status"] == "paused" and summary["stage_totals"] == {"s0": 16}
    assert summary["evaluation_transitions"] == 8 and summary["progress"]["transitions"] == 16
    blocks = cur.read(root / "state.json")["blocks"]
    assert [b["streak"] for b in blocks] == [0, 1, 1, 2]
    assert blocks[-1]["decision"] == "advance"
    cur.main([str(path), "--run-dir", str(root), "--curves-only"])
    assert (root / "curves.csv").read_bytes() == (root / "snapshot.csv").read_bytes()
    assert children == ["train", "train", "evaluate"] * 2


def test_fixed_can_skip_evaluation(tmp_path, children):
    path, root = tmp_path / "plan.json", tmp_path / "c"
    doc = plan()
    doc["stages"].pop()
    del doc["stages"][0]["evaluation"]
    cur.atomic_json(path, doc)
    summary = cur.run(path, root)
    assert summary["status"] == "completed" and summary["evaluation_transitions"] == 0
    assert children == ["train"]


@pytest.mark.parametrize("interrupt", ["before_evaluation", "after_evaluation", "after_training"])
def test_atomic_recovery_does_not_repeat_completed_work(tmp_path, children, monkeypatch, interrupt):
    path, root = tmp_path / "plan.json", tmp_path / "c"
    doc = plan()
    doc["stages"].pop()
    cur.atomic_json(path, doc)
    child = cur.child

    def interrupted(folder, number, mode, config, state):
        if mode == "evaluate" and interrupt == "before_evaluation":
            raise KeyboardInterrupt
        result = child(folder, number, mode, config, state)
        if interrupt == ("after_training" if mode == "train" else "after_evaluation"):
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(cur, "child", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cur.run(path, root)
    state = cur.read(root / "state.json")
    assert state["status"] == "interrupted" and state["evaluation_transitions"] == 0
    monkeypatch.setattr(cur, "child", child)
    result = cur.run(path, root, resume=True)
    assert result["blocks"] == 1 and result["evaluation_transitions"] == 4
    assert children == ["train", "evaluate"]


@pytest.mark.parametrize("failure", ["exit", "missing", "status", "evaluation", "counter", "tamper"])
def test_failure_evidence_and_retry(tmp_path, children, monkeypatch, failure):
    path, root = tmp_path / "plan.json", tmp_path / "c"
    doc = plan()
    doc["stages"].pop()
    cur.atomic_json(path, doc)
    execute = runs.subprocess.run

    def broken(command, **kwargs):
        if failure == "exit":
            return SimpleNamespace(returncode=2)
        if failure == "missing":
            return SimpleNamespace(returncode=0)
        result = execute(command, **kwargs)
        folder = Path(command[command.index("--config") + 1]).parent
        run, = (folder / "SARL").iterdir()
        if failure == "status":
            cur.atomic_json(run / "status.json", {"state": "running"})
        if failure == "counter":
            status = cur.read(run / "status.json")
            status["progress"]["updates"] += 1
            cur.atomic_json(run / "status.json", status)
        if children[-1] == "evaluate":
            if failure == "evaluation":
                cur.atomic_json(run / "evaluation/results.json", {"result": {}})
            if failure == "tamper":
                Path(command[-1]).write_bytes(b"modified")
        return result

    monkeypatch.setattr(runs.subprocess, "run", broken)
    with pytest.raises((ValueError, RuntimeError, KeyError, FileNotFoundError)):
        cur.run(path, root)
    failed = cur.read(root / "state.json")
    assert failed["status"] == "failed" and failed["evaluation_transitions"] == 0
    monkeypatch.setattr(runs.subprocess, "run", execute)
    if failure == "tamper":
        with pytest.raises(ValueError, match="checkpoint changed"):
            cur.run(path, root, resume=True)
        return
    assert cur.run(path, root, resume=True)["progress"]["updates"] == 1
    phase = "e" if failure == "evaluation" else "t"
    attempts = root / "children" / ("000001-" + phase)
    assert all((attempts / str(i) / "exit.json").exists() for i in (1, 2))
    if failure == "evaluation":
        assert children == ["train", "evaluate", "evaluate"]


def test_stage_weighted_curves_skip_empty_and_reset(tmp_path):
    blocks = []
    for i, (stage, n, reward) in enumerate([("a", 1, 4), ("a", 0, None), ("a", 3, 8), ("b", 0, None)], 1):
        run = tmp_path / str(i)
        run.mkdir()
        progress = dict(transitions=i * 10, updates=i, vector_steps=i)
        d = {"physical/completed_episodes": n, "physical/navigation/distance_mean": 1.,
             "physical/navigation/occupancy_fraction": 0.}
        if n:
            d["physical/system_reward/episode_return_mean"] = reward
        row = dict(diagnostics=d, progress=progress, rollout={"policy": {"mean_reward": reward}})
        (run / "metrics.jsonl").write_text(json.dumps(row))
        blocks.append(dict(stage=stage, stage_transitions=i * 10 if stage == "a" else 10,
                           train=dict(run=run, progress=progress)))
    cur.curves(tmp_path, {"blocks": blocks}, 3)
    with (tmp_path / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["system_moving"] for r in rows] == ["4.0", "4.0", "7.0", ""]
    assert rows[-1]["stage_transitions"] == "10"
    assert rows[1]["policy_return"] == ""
