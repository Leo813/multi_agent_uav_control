"""Checked-in comparisons, paired strict receipts and managed CPU stand-ins."""

from copy import deepcopy
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from test_comparison import EXAMPLES
from test_comparison_task import fixture
from test_native_launcher import FakeAppLauncher
from uav_control import _curriculum_runs as runs, curriculum, launcher
from uav_control.checkpoints import configuration, load_checkpoint
from uav_control.controllers import CONTROLLERS, PRESET, TEAM, physical_task
from uav_control.experiment import read_config, resolve
from uav_control.tasks import TASKS


def document(task):
    return runs.read(EXAMPLES / f"{task}.json")


def receipt(config, sha, successes=100, failures=0, n=100):
    return dict(sha256=sha, seed=config["runtime"]["seed"], configuration=runs.evaluation_id(config),
                deterministic=True, applied_violations=0, transitions=64000, episodes=n,
                successes=successes, failures=failures, timeouts=n-successes-failures,
                success_rate=successes/n, failure_rate=failures/n, seconds=1., system=1., raw_fraction=0., angular=.2)


@pytest.mark.parametrize("task", CONTROLLERS)
def test_examples_and_pair_criteria(task):
    plan = curriculum.resolve_curriculum(document(task))
    assert plan["initial"] == dict(updates=0, vector_steps=0, transitions=0)
    assert sum(s["max_transitions"] for s in plan["stages"]) == 39321600
    assert curriculum.resolve_curriculum(runs.read(EXAMPLES.parent / "curriculum-smoke.json"))["mode"] == "fixed"
    precision = resolve(task, read_config(EXAMPLES / "precision.json"))
    assert precision["goal"]["radius"] == .25
    for i, stage in enumerate(plan["stages"]):
        cfg = stage["train"]
        assert cfg["task"] == task and cfg["preset"] == PRESET
        assert cfg["runtime"]["num_envs"] == 512 and cfg["runtime"]["seed"] == 0
        assert cfg["runtime"]["updates"] == (40 if task == "SARL" else 60)
        assert cfg["runtime"]["updates"] * plan["transitions_per_update"] == stage["block_transitions"] == 491520
        assert stage["max_transitions"] == 491520 * [16, 16, 16, 32][i]
        assert cfg["scenario"]["horizontal_distance_range"] == [[0, 1], [1, 2], [1, 2], [0, 3]][i]
        assert cfg["scenario"]["goal_z_range"] == [[1, 1], [.5, 1.5], [.5, 1.5], [.5, 2]][i]
        assert cfg["scenario"]["start_position"] == [0, 0, 1]
        assert cfg["wind"]["force_observation_std"] == 0
        assert cfg["wind"]["mode"] == ("zero" if i < 2 else "constant")
        if i >= 2:
            assert cfg["wind"]["speed_range"] == [0, .5 if i == 2 else 1.5]
            assert cfg["wind"]["assignment"] == "random_direction"
        assert cfg["goal"]["radius"] == .4 and cfg["control"]["request_violation_mode"] == "recovery"
        for c in cfg["learners"].values():
            assert c["gamma"] == .995 and c["max_lr"] == .001 and c["kl_early_stopping"]
        a, b = stage["evaluate"]
        for seed, ev in enumerate((a, b)):
            assert ev["runtime"]["seed"] == seed and ev["runtime"]["updates"] == 0
            assert ev["runtime"]["num_envs"] == 64 and ev["runtime"]["eval_steps"] == 1000
            assert ev["control"]["request_violation_mode"] == "strict"
            assert all(cfg[k] == ev[k] for k in ("wind", "scenario", "goal", "rewards", "learners", "networks"))
        limit = stage["max_transitions"]
        required = 95 if i == 3 else 85
        good = [receipt(c, "one", required, 100-required) for c in (a, b)]

        def decide(results, local=limit):
            return curriculum.paired_decision(stage, local, limit, "one", results)[0]

        assert decide(good) == "advance"
        # Pooled success exceeds threshold, but seed 1 individually misses it.
        mixed = [receipt(a, "one"), receipt(b, "one", required-1)]
        assert decide(mixed, 491520) == "continue"
        assert decide(mixed) == "budget_exhausted"
        assert decide([good[0], receipt(b, "one", 63, n=63)]) == "budget_exhausted"
        for invalid in [good[:1], good[::-1], [good[0], receipt(b, "stale")],
                        [good[0], receipt(precision, "one")]]:
            with pytest.raises(ValueError):
                decide(invalid)
        for key, value in [("applied_violations", 1), ("deterministic", False), ("transitions", 63999),
                           ("configuration", "stale"), ("timeouts", 5)]:
            with pytest.raises(ValueError):
                decide([dict(good[0], **{key: value}), good[1]])


@pytest.mark.parametrize("task", CONTROLLERS)
@pytest.mark.parametrize("success", [False, True])
def test_synthetic_scheduler_interruption(tmp_path, task, monkeypatch, success):
    doc = document(task)
    for stage in doc["stages"]:
        stage["max_transitions"] = 2 * stage["block_transitions"]
    cfg = tmp_path / "example.json"
    cfg.write_text(json.dumps(doc))
    root = tmp_path / "run"
    cache = {}
    interrupted = False

    def fake(root, block, mode, experiment, state):
        nonlocal interrupted
        seed = experiment["runtime"]["seed"]
        key = block, mode, seed
        if key in cache:
            assert mode == "evaluate" and seed == 0
            return cache[key]
        path = root / f"{block}{mode}{seed}"
        path.mkdir()
        if mode == "train":
            cp = path / "fake"
            cp.write_text(str(block))
            assert state["progress"]["transitions"] == (block-1)*491520
            progress = dict(transitions=block*491520, vector_steps=block*960,
                            updates=block*experiment["runtime"]["updates"])
            result = dict(checkpoint=str(cp), sha256=runs.digest(cp), progress=progress)
        else:
            if seed == 1 and not interrupted:
                interrupted = True
                path.rmdir()
                raise KeyboardInterrupt
            assert runs.digest(state["checkpoint"]) == state["sha256"]
            result = receipt(experiment, state["sha256"], 100 if success and block % 2 == 0 else 80)
        cache[key] = dict(result, seconds=1., run=str(path))
        return cache[key]

    monkeypatch.setattr(curriculum, "child", fake)
    monkeypatch.setattr(curriculum, "curves", lambda *_: None)
    with pytest.raises(KeyboardInterrupt):
        curriculum.run(cfg, root)
    prior = runs.read(root / "state.json")
    assert prior["evaluation_transitions"] == 64000 and len(prior["blocks"][0]["seeds"]) == 1
    changed = deepcopy(prior)
    changed["blocks"][0]["seeds"][0]["sha256"] = "changed"
    runs.atomic_json(root / "state.json", changed)
    with pytest.raises(ValueError, match="stale"):
        curriculum.run(cfg, root, resume=True)
    runs.atomic_json(root / "state.json", prior)
    summary = curriculum.run(cfg, root, resume=True)
    n = 8 if success else 2
    assert summary["status"] == ("completed" if success else "budget_exhausted")
    assert summary["evaluation_transitions"] == n*128000 and len(cache) == n*3
    assert summary["progress"]["transitions"] == n*491520
    assert len(summary["best"]) == len(summary["last"]) == (4 if success else 1)
    assert curriculum.run(cfg, root, resume=True) == summary


@pytest.mark.parametrize("task", CONTROLLERS)
def test_managed_controller_round_trip(task, tmp_path, monkeypatch):
    gym = ModuleType("gymnasium")
    gym.registry = {}
    gym.register = lambda **kw: gym.registry.update({kw["id"]: SimpleNamespace(**kw)})
    spec = TASKS[physical_task(task)]
    module_name, cfg_name = spec.config_entry_point.split(":")
    module = ModuleType(module_name)
    setattr(module, cfg_name, lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(dt=.01), decimation=2))
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setitem(sys.modules, "gymnasium", gym)

    def make(identifier, *, cfg):
        assert identifier == spec.id and cfg.comparison_controller == task
        native, _ = fixture(task, cfg.goal.radius)
        native.cfg = cfg
        native.cfg.possible_agents = native.possible_agents
        native.actuators.limits = cfg.control
        native.cfg.state_space = cfg.state_space
        if task == "SARL":
            assert cfg.observation_space == 21
        else:
            assert cfg.observation_spaces == {"Translation": 27, "Yaw": 17}
        return native

    gym.make = make
    parser = launcher.build_parser(FakeAppLauncher)
    args = ["--task", task, "--preset", PRESET, "--device", "cpu", "--num_envs", "2",
            "--updates", "1", "--physical-diagnostics", "--headless", "--output-dir", str(tmp_path)]
    launcher._run(parser.parse_args(args))
    run, = (tmp_path / task).iterdir()
    cfg = runs.read(run / "config.json")
    base = dict(updates=0, vector_steps=0, transitions=0)
    result = runs._verify(tmp_path, "train", cfg, None, base)
    cp = load_checkpoint(result["checkpoint"])
    assert configuration(cp.learner)["task"] == task
    args += ["--checkpoint", result["checkpoint"], "--config", str(EXAMPLES / "precision.json")]
    with pytest.raises(ValueError, match="Precision"):
        launcher.prepare_experiment(parser.parse_args(args), cp)
    args += ["--mode", "evaluate", "--eval-steps", "2", "--output-dir", str(tmp_path / "precision")]
    launcher._run(parser.parse_args(args))
    ev, = (tmp_path / "precision" / task).iterdir()
    assert runs.read(ev / "config.json")["goal"]["radius"] == .25
    assert runs.read(ev / "metadata.json")["comparison"]["hold_radius"] == .4
    assert runs.read(ev / "evaluation/results.json")["result"]["transitions"] == 4
    verified = runs._verify(tmp_path / "precision", "evaluate", runs.read(ev / "config.json"),
                            result["checkpoint"], result["progress"])
    assert verified["sha256"] == result["sha256"] and verified["applied_violations"] == 0
    assert verified["configuration"] != runs.evaluation_id(
        curriculum.resolve_curriculum(document(task))["stages"][0]["evaluate"][0])


@pytest.mark.parametrize("change", [
    {"preset": "wrong"}, {"wind": {"force_observation_std": .003}},
    {"networks": {"Yaw": {"observation_dim": 16}}}, {"learners": {"Yaw": {"kl_early_stopping": False}}},
    {"networks": {"Translation": {"shared": True}}}, {"learners": {"Yaw": {"bootstrap_truncations": True}}},
    {"task": "SARL"}, {"learners": {"Translation": {"learning_epochs": 2}}},
])
def test_invalid_selections(change):
    with pytest.raises(ValueError):
        resolve(TEAM, change)
