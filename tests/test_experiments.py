"""Configuration and managed workflow tests; no simulator initialization."""

from dataclasses import asdict
import json
import random
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from test_native_launcher import FakeAppLauncher
from test_workflow import assert_tree_equal, clone_tree, learning_state, make_env, make_learner
from uav_control import launcher, run_outputs
from uav_control.checkpoints import configuration, load_checkpoint, resume_training, save_checkpoint
from uav_control.experiment import defaults, read_config, resolve
from uav_control.run_outputs import RunOutputs, scalar_metrics
from uav_control.training import Trainer


def write_config(tmp_path, value):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def experiment(tmp_path, multi=False, **runtime):
    task = "MARL" if multi else "SARL"
    return resolve(task, runtime_overrides=dict(output_dir=str(tmp_path), device="cpu", **runtime))


class Writer:
    def __init__(self, **kwargs):
        self.scalars, self.flushes, self.closed = [], 0, False

    def add_scalar(self, name, value, step):
        self.scalars.append((name, value, step))

    def flush(self):
        self.flushes += 1

    def close(self):
        self.closed = True


@pytest.mark.parametrize("task", ["SARL", "MARL"])
def test_default_configuration_preserved(task):
    networks, learners = defaults(task)
    result = resolve(task)
    assert result["networks"] == {a: asdict(c) for a, c in networks.items()}
    assert result["learners"] == {a: asdict(c) for a, c in learners.items()}
    assert result["runtime"]["rendering_mode"] is None
    learner = launcher.make_learner(task, "cpu", result)
    assert configuration(learner)["networks"] == result["networks"]
    assert configuration(learner)["learners"] == result["learners"]
    if task == "SARL":
        assert result["networks"]["policy"]["hidden_sizes"] == (64, 64)
        assert result["learners"]["policy"]["horizon"] == 24
    else:
        assert all(c["hidden_sizes"] == (32, 32) and not c["shared"] for c in result["networks"].values())
        assert all(c["horizon"] == 16 for c in result["learners"].values())


def test_json_and_explicit_cli_precedence(tmp_path):
    path = write_config(tmp_path, {"runtime": {"updates": 23, "seed": 8, "headless": True,
                                               "tensorboard": True, "device": "cpu"}})
    parser = launcher.build_parser(FakeAppLauncher)
    args = parser.parse_args(["--task", "SARL", "--config", str(path)])
    launcher.prepare_experiment(args)
    assert (args.updates, args.seed, args.headless, args.tensorboard, args.device) == (23, 8, True, True, "cpu")
    assert args.device_explicit
    args = parser.parse_args(["--task", "SARL", "--config", str(path), "--updates=10", "--seed", "0",
                              "--no-headless", "--no-tensorboard"])
    launcher.prepare_experiment(args)
    assert (args.updates, args.seed, args.headless, args.tensorboard) == (10, 0, False, False)


def test_independent_marl_settings_and_config_roundtrip(tmp_path):
    document = {"networks": {"Translation": {"hidden_sizes": [16, 8], "critic_hidden_sizes": [12],
                                               "activation": "tanh", "initial_log_std": -1,
                                               "trainable_log_std": False},
                             "Yaw": {"hidden_sizes": [4], "activation": "relu"}},
                "learners": {"Translation": {"learning_rate": 0.001, "entropy_coefficient": 0.01},
                             "Yaw": {"learning_epochs": 3}}}
    result = resolve("MARL", read_config(write_config(tmp_path, document)))
    learner = launcher.make_learner("MARL", "cpu", result)
    assert learner.models["Translation"].config.critic_hidden_sizes == (12,)
    assert not learner.models["Translation"].log_std.requires_grad
    assert learner.models["Yaw"].config.hidden_sizes == (4,)
    assert learner.configs["Translation"].learning_rate == .001
    assert learner.configs["Yaw"].learning_epochs == 3
    assert resolve("MARL", read_config(write_config(tmp_path, result))) == result


@pytest.mark.parametrize("document, match", [
    ({"unknown": 1}, "Unknown experiment"),
    ({"runtime": {"upates": 1}}, "Unknown runtime"),
    ({"runtime": {"seed": True}}, "seed"),
    ({"runtime": {"num_envs": 0}}, "num_envs"),
    ({"runtime": {"updates": -1}}, "updates"),
    ({"runtime": {"device": "mps"}}, "device"),
    ({"runtime": {"rendering_mode": "bad"}}, "rendering_mode"),
    ({"runtime": {"tensorboard": True, "managed_outputs": False}}, "requires managed"),
    ({"networks": {"policy": {"observation_dim": 12}}}, "fixed"),
    ({"networks": {"policy": {"hidden_sizes": None}}}, "Invalid networks"),
    ({"networks": {"policy": {"hidden_sizes": [True]}}}, "Invalid networks"),
    ({"networks": {"policy": {"critic_hidden_sizes": [12]}}}, "separate"),
    ({"learners": {"policy": {"bootstrap_truncations": True}}}, "final pre-reset"),
    ({"learners": {"policy": {"mini_batches": 1000000}}}, "sample count"),
    ({"runtime": {"num_envs": 1}, "learners": {"policy": {"mini_batches": 5}}}, "must divide"),
    ({"task": "MARL"}, "does not match"),
])
def test_invalid_experiment(document, match):
    with pytest.raises(ValueError, match=match):
        resolve("SARL", document)


@pytest.mark.parametrize("text", ['[]', '{"runtime": null}', '{"runtime": {"seed": NaN}}',
                                  '{"task":"SARL","task":"MARL"}', '{'])
def test_invalid_json_has_clear_error(tmp_path, text):
    path = tmp_path / "invalid.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="Cannot read experiment"):
        read_config(path)


@pytest.mark.parametrize("document, match", [
    ({"networks": {"Yaw": {"shared": True}}}, "separate"),
    ({"learners": {"Yaw": {"horizon": 8}}}, "share one rollout"),
    ({"networks": {"policy": {}}}, "Unknown networks"),
])
def test_invalid_marl(document, match):
    with pytest.raises(ValueError, match=match):
        resolve("MARL", document)


@pytest.mark.parametrize("multi", [False, True])
def test_resume_uses_checkpoint_and_rejects_conflicts(tmp_path, multi):
    learner = make_learner(multi)
    task = "MARL" if multi else "SARL"
    source = tmp_path / "old-v1.pt"
    with Trainer(learner, make_env(multi)) as trainer:
        trainer.run(2)
        save_checkpoint(source, trainer)
    loaded = load_checkpoint(source)
    saved = configuration(loaded.learner)
    result = resolve(task, runtime_overrides={"num_envs": 5, "updates": 1}, checkpoint_configuration=saved)
    assert result["networks"] == saved["networks"]
    assert result["learners"] == saved["learners"]
    agent = "Translation" if multi else "policy"
    for section, override in (("networks", {"hidden_sizes": [9]}), ("learners", {"horizon": 7})):
        with pytest.raises(ValueError, match="Checkpoint conflict"):
            resolve(task, {section: {agent: override}}, checkpoint_configuration=saved)
    resolve(task, {"networks": {agent: {"hidden_sizes": [8]}}}, checkpoint_configuration=saved)
    with resume_training(loaded, make_env(multi, n=5), exact=False) as trainer:
        record = trainer.run(1)[0]
    assert record["progress"] == {"updates": 3, "vector_steps": 12, "transitions": 44}


def test_unique_runs_metrics_tensorboard_and_status(tmp_path):
    cfg = experiment(tmp_path, tensorboard=True)
    record = dict(progress=dict(updates=1, vector_steps=4, transitions=12),
                  optimization={"policy": {"policy_loss": 1., "entropy_loss": 0.}},
                  rollout={"policy": {"episodes": 0, "mean_reward": None, "mean_length": None}},
                  timing={"update_seconds": .5, "transitions_per_second": 24.})
    with RunOutputs(cfg, {}, writer_factory=Writer) as first:
        assert json.loads((first.path / "status.json").read_text())["state"] == "running"
        first.record(record)
        first.evaluation({"transitions": 12})
    with RunOutputs(cfg, {}, writer_factory=Writer) as second:
        pass
    assert first.path != second.path
    assert first.writer.closed and first.writer.flushes >= 2
    lines = (first.path / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [record]
    assert first.writer.scalars == [(k, v, 12) for k, v in scalar_metrics(record).items()]
    assert not any("entropy" in k and "entropy_loss" not in k for k, _, _ in first.writer.scalars)
    assert json.loads((first.path / "status.json").read_text())["state"] == "completed"
    evaluation = json.loads((first.path / "evaluation" / "results.json").read_text())
    assert evaluation["deterministic"] and evaluation["requested_steps"] == 1000
    assert first.metrics.closed and first.log.closed


@pytest.mark.parametrize("error,state", [(RuntimeError("bad update"), "failed"),
                                         (KeyboardInterrupt(), "interrupted")])
def test_failure_status_and_resource_cleanup(tmp_path, error, state):
    outputs = RunOutputs(experiment(tmp_path, tensorboard=True), {}, writer_factory=Writer)
    with pytest.raises(type(error)):
        with outputs:
            raise error
    assert json.loads((outputs.path / "status.json").read_text())["state"] == state
    assert outputs.writer.closed and outputs.metrics.closed and outputs.log.closed
    assert not list((outputs.path / "checkpoints").iterdir())


def test_writer_initialization_and_flush_failures_cleanup(tmp_path):
    def fail(**kwargs):
        raise RuntimeError("writer failure")
    for factory in (fail, type("FailFlush", (Writer,), {"flush": lambda self: fail()})):
        outputs = RunOutputs(experiment(tmp_path, tensorboard=True), {}, writer_factory=factory)
        with pytest.raises(RuntimeError, match="writer failure"):
            with outputs:
                pass
        assert outputs.metrics.closed and outputs.log.closed
        assert json.loads((outputs.path / "status.json").read_text())["state"] == "failed"
        if outputs.writer:
            assert outputs.writer.closed


def test_disabled_and_missing_tensorboard(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    with RunOutputs(experiment(tmp_path, managed_outputs=False), {}) as disabled:
        assert disabled.path is None
    assert not list(tmp_path.iterdir())
    with RunOutputs(experiment(tmp_path), {}) as enabled:
        assert enabled.writer is None
    with pytest.raises(ValueError, match="TensorBoard requested but unavailable"):
        with RunOutputs(experiment(tmp_path, tensorboard=True), {}):
            pass


@pytest.mark.parametrize("multi", [False, True])
def test_sinks_leave_learning_and_rng_exactly_unchanged(tmp_path, multi, capsys):
    snapshots, records = [], []
    for enabled in (False, True):
        learner = make_learner(multi, shuffle=True)
        cfg = experiment(tmp_path, multi, managed_outputs=enabled, tensorboard=enabled, checkpoint_interval=1)
        with RunOutputs(cfg, {}, writer_factory=Writer) as outputs:
            with Trainer(learner, make_env(multi)) as trainer:
                launcher.train_updates(trainer, SimpleNamespace(updates=2, checkpoint_out=None), outputs)
                snapshots.append((clone_tree(learning_state(learner)), random.getstate(), torch.get_rng_state().clone()))
        records.append([json.loads(line) for line in capsys.readouterr().out.splitlines()])
        if enabled:
            assert [json.loads(line) for line in (outputs.path / "metrics.jsonl").read_text().splitlines()] == records[-1]
    assert_tree_equal(snapshots[0], snapshots[1])
    for batch in records:
        for record in batch:
            assert record.pop("timing")["transitions_per_second"] > 0
    assert records[0] == records[1]
    assert records[1][-1]["progress"]["transitions"] == 24


@pytest.mark.parametrize("multi", [False, True])
def test_real_tensorboard_matches_jsonl_without_rng_or_learning_changes(tmp_path, multi, capsys):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    states = []
    for enabled in (False, True):
        learner = make_learner(multi, shuffle=True)
        with RunOutputs(experiment(tmp_path, multi, tensorboard=enabled), {}) as outputs:
            with Trainer(learner, make_env(multi)) as trainer:
                launcher.train_updates(trainer, SimpleNamespace(updates=1, checkpoint_out=None), outputs)
                states.append((clone_tree(learning_state(learner)), random.getstate(), torch.get_rng_state().clone()))
        capsys.readouterr()
    assert_tree_equal(states[0], states[1])
    record = json.loads((outputs.path / "metrics.jsonl").read_text())
    events = EventAccumulator(str(outputs.path / "tensorboard")).Reload()
    expected = scalar_metrics(record)
    assert set(events.Tags()["scalars"]) == set(expected)
    for name, value in expected.items():
        scalar, = events.Scalars(name)
        assert scalar.step == record["progress"]["transitions"]
        assert scalar.value == pytest.approx(value, rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("multi", [False, True])
def test_policy_entropy_reports_pre_step_distributions_independently_of_loss(monkeypatch, multi):
    learner = make_learner(multi)
    models = learner.models if multi else {"policy": learner.model}
    entropies = {agent: [] for agent in models}
    for agent, model in models.items():
        original = model.evaluate_actions
        def observe(*args, _agent=agent, _original=original, **kwargs):
            result = _original(*args, **kwargs)
            entropies[_agent].append(result.entropy.detach().mean().item())
            return result
        monkeypatch.setattr(model, "evaluate_actions", observe)
    with Trainer(learner, make_env(multi)) as trainer:
        record = trainer.run(1)[0]
    for agent, metrics in record["optimization"].items():
        assert metrics["entropy_loss"] == 0  # Existing default coefficient remains zero.
        assert metrics["policy_entropy"] > 0
        assert metrics["policy_entropy"] == pytest.approx(sum(entropies[agent]) / len(entropies[agent]), abs=1e-7)


def test_global_checkpoint_schedule_final_and_resume(tmp_path):
    with Trainer(make_learner(), make_env(False)) as trainer:
        trainer.run(1)
        save_checkpoint(tmp_path / "source.pt", trainer)
    loaded = load_checkpoint(tmp_path / "source.pt")
    with RunOutputs(experiment(tmp_path, checkpoint_interval=2), {}) as outputs:
        with resume_training(loaded, make_env(False)) as trainer:
            launcher.train_updates(trainer, SimpleNamespace(updates=3, checkpoint_out=tmp_path / "explicit.pt"), outputs)
    directory = outputs.path / "checkpoints"
    assert {p.name for p in directory.iterdir()} == {"update_000002.pt", "update_000004.pt", "final.pt", "latest.json"}
    assert load_checkpoint(directory / "update_000002.pt").progress.updates == 2
    assert load_checkpoint(directory / "final.pt").progress.updates == 4
    assert load_checkpoint(tmp_path / "explicit.pt").progress.updates == 4
    assert json.loads((directory / "latest.json").read_text()) == {"path": "final.pt", "updates": 4}


@pytest.mark.parametrize("failure", ["serialize", "checkpoint_replace", "pointer_replace", "interrupt"])
def test_failed_save_or_partial_update_keeps_latest_valid(tmp_path, monkeypatch, failure):
    outputs = RunOutputs(experiment(tmp_path, checkpoint_interval=1), {})
    with outputs, Trainer(make_learner(), make_env(False)) as trainer:
        trainer.run(1)
        outputs.checkpoint(trainer)
        directory = outputs.path / "checkpoints"
        original = (directory / "update_000001.pt").read_bytes()
        if failure == "interrupt":
            def interrupted(*args):
                trainer.at_boundary = False
                raise KeyboardInterrupt()
            monkeypatch.setattr(trainer, "run", interrupted)
            with pytest.raises(KeyboardInterrupt):
                launcher.train_updates(trainer, SimpleNamespace(updates=1, checkpoint_out=None), outputs)
        else:
            trainer.run(1)
            def fail(*args, **kwargs):
                raise OSError("injected save failure")
            if failure == "serialize":
                monkeypatch.setattr(torch, "save", fail)
            else:
                replace = run_outputs.os.replace
                def replace_or_fail(src, dest):
                    if str(dest).endswith("latest.json" if failure == "pointer_replace" else ".pt"):
                        fail()
                    return replace(src, dest)
                monkeypatch.setattr(run_outputs.os, "replace", replace_or_fail)
            with pytest.raises(OSError, match="injected"):
                outputs.checkpoint(trainer)
        assert (directory / "update_000001.pt").read_bytes() == original
        assert load_checkpoint(directory / "update_000001.pt").progress.updates == 1
        assert json.loads((directory / "latest.json").read_text())["updates"] == 1
        assert not list(directory.glob("*.tmp"))
        assert not (directory / "final.pt").exists()


def test_help_and_programmatic_arguments_ignore_process_argv(monkeypatch, capsys):
    events = []
    class ProbingApp(FakeAppLauncher):
        @staticmethod
        def add_app_launcher_args(parser):
            assert parser.parse_known_args()[1] == []
            FakeAppLauncher.add_app_launcher_args(parser)
        def __init__(self, args):
            events.append("started")
            self.app = SimpleNamespace(close=lambda: events.append("closed"))
    module = ModuleType("isaaclab.app")
    module.AppLauncher = ProbingApp
    monkeypatch.setitem(sys.modules, "isaaclab.app", module)
    monkeypatch.setattr(sys, "argv", ["caller", "--unrelated-host-option"])
    with pytest.raises(SystemExit) as caught:
        launcher.main(["--help"])
    assert caught.value.code == 0 and "--config" in capsys.readouterr().out
    assert not events
    monkeypatch.setattr(launcher, "_run", lambda args: events.append(args.task))
    launcher.main(["--task", "MARL", "--device", "cpu"])
    assert events == ["started", "MARL", "closed"]
    assert sys.argv == ["caller", "--unrelated-host-option"]


def test_bad_config_rejected_before_app_start(tmp_path, monkeypatch):
    module = ModuleType("isaaclab.app")
    module.AppLauncher = FakeAppLauncher  # Cannot be constructed with args.
    monkeypatch.setitem(sys.modules, "isaaclab.app", module)
    path = write_config(tmp_path, {"learners": {"policy": {"gamma": 2}}})
    with pytest.raises(SystemExit) as caught:
        launcher.main(["--task", "SARL", "--config", str(path)])
    assert caught.value.code == 2


def test_mid_collection_interrupt_retains_last_checkpoint_and_closes(tmp_path, monkeypatch):
    env = make_env(False)
    step = env.step
    def interrupt(actions):
        if env.steps == 5:
            raise KeyboardInterrupt()
        return step(actions)
    monkeypatch.setattr(env, "step", interrupt)
    outputs = RunOutputs(experiment(tmp_path, checkpoint_interval=1), {})
    with pytest.raises(KeyboardInterrupt):
        with outputs, Trainer(make_learner(), env) as trainer:
            launcher.train_updates(trainer, SimpleNamespace(updates=3, checkpoint_out=None), outputs)
    assert env.closed and outputs.metrics.closed
    status = json.loads((outputs.path / "status.json").read_text())
    assert status["state"] == "interrupted" and status["progress"]["updates"] == 1
    assert len((outputs.path / "metrics.jsonl").read_text().splitlines()) == 1
    directory = outputs.path / "checkpoints"
    assert {p.name for p in directory.iterdir()} == {"update_000001.pt", "latest.json"}
    assert load_checkpoint(directory / "update_000001.pt").progress.updates == 1


@pytest.mark.parametrize("task", ["SARL", "MARL"])
def test_managed_launcher_configuration_resume_and_evaluation(tmp_path, monkeypatch, task):
    from test_isaaclab_adapters import NativeStandIn
    from uav_control.tasks import TASKS

    scenario = dict(mode="radial", start_position=[.5, -.25, 1.], horizontal_distance_range=[1., 2.],
                    goal_z_range=[1.5, 1.5])
    wind = dict(mode="gaussian", assignment="eight_directions", speed_range=[1., 2.],
                sigma=[.2, .2, 0.], correlation_time=.5, force_observation_std=.001)
    rewards = dict(profile="refined", progress=7., failure_penalty=-83.)
    effective = resolve(task, {"rewards": rewards})["rewards"]
    gym = ModuleType("gymnasium")
    gym.registry = {}
    gym.register = lambda **kw: gym.registry.update({kw["id"]: SimpleNamespace(**kw)})
    natives = []
    def make(identifier, *, cfg):
        assert cfg.scene.num_envs == 2 and cfg.sim.device == "cpu" and cfg.seed == 7
        assert json.loads(json.dumps(cfg.scenario.to_dict())) == scenario
        assert json.loads(json.dumps(cfg.wind.to_dict())) == wind
        assert asdict(cfg.rewards) == effective
        native = NativeStandIn(task == "MARL")
        natives.append(native)
        return native
    gym.make = make
    monkeypatch.setitem(sys.modules, "gymnasium", gym)
    name, config_name = TASKS[task].config_entry_point.split(":")
    module = ModuleType(name)
    setattr(module, config_name, lambda: SimpleNamespace(scene=SimpleNamespace(num_envs=4096),
                                                        sim=SimpleNamespace(dt=.01), decimation=2))
    monkeypatch.setitem(sys.modules, name, module)
    app_events = []
    class App(FakeAppLauncher):
        def __init__(self, args):
            # Simulate the official helper resolving an environment setting.
            args.headless = True
            app_events.append("opened")
            self.app = SimpleNamespace(close=lambda: app_events.append("closed"))
    module = ModuleType("isaaclab.app")
    module.AppLauncher = App
    monkeypatch.setitem(sys.modules, "isaaclab.app", module)
    agents = ("policy",) if task == "SARL" else ("Translation", "Yaw")
    path = write_config(tmp_path, dict(runtime=dict(device="cpu", num_envs=2, updates=1, seed=7,
                                                    output_dir=str(tmp_path / "runs"), checkpoint_interval=1,
                                                    headless=False),
                                      scenario=scenario, wind=wind, rewards=rewards,
                                      networks={a: {"hidden_sizes": [8]} for a in agents},
                                      learners={a: {"horizon": 2, "mini_batches": 1, "learning_epochs": 1}
                                                for a in agents}))
    command = ["--task", task, "--config", str(path)]
    launcher.main(command)
    first, = (tmp_path / "runs" / task).iterdir()
    saved = first / "checkpoints" / "final.pt"
    original_learner = load_checkpoint(saved).learner
    original_state = clone_tree(learning_state(original_learner))
    reuse = ["--task", task, "--config", str(first / "config.json"), "--checkpoint", str(saved)]
    launcher.main(reuse)
    launcher.main([*reuse, "--mode", "evaluate", "--eval-steps", "4"])
    runs = sorted((tmp_path / "runs" / task).iterdir())
    assert len(runs) == 3
    assert app_events == ["opened", "closed"] * 3
    for run in runs:
        assert json.loads((run / "status.json").read_text())["state"] == "completed"
        config = json.loads((run / "config.json").read_text())
        metadata = json.loads((run / "metadata.json").read_text())
        assert metadata["scenario"] == config["scenario"] == scenario
        assert metadata["wind"] == config["wind"] == wind
        assert metadata["rewards"] == config["rewards"] == effective
        assert config["runtime"]["headless"] is True
        assert config["runtime"]["num_envs"] == 2
        assert metadata["headless"] is True and metadata["physics_dt"] == .01 and metadata["decimation"] == 2
        assert metadata["task_semantics"]["files"] and len(metadata["task_semantics"]["source_sha256"]) == 64
        assert metadata["versions"]["python"] and "revision" in metadata["git"]
    second = load_checkpoint(runs[1] / "checkpoints" / "final.pt")
    assert asdict(second.progress) == dict(updates=2, vector_steps=4, transitions=8)
    assert configuration(second.learner) == configuration(original_learner)
    evaluation = json.loads((runs[2] / "evaluation" / "results.json").read_text())
    assert evaluation["configuration"]["scenario"] == scenario
    assert evaluation["configuration"]["wind"] == wind
    assert evaluation["configuration"]["rewards"] == effective
    assert evaluation["result"]["transitions"] == 8
    assert evaluation["seed"] == 7 and evaluation["requested_steps"] == 4
    assert evaluation["source_checkpoint"] == str(saved.resolve())
    assert not list((runs[2] / "checkpoints").iterdir())
    assert_tree_equal(original_state, learning_state(load_checkpoint(saved).learner))
    assert all(native.close_calls == 1 for native in natives)
    # Reject a conflicting learner override before creating another application.
    document = read_config(path)
    document["learners"][agents[0]]["learning_rate"] = .001
    write_config(tmp_path, document)
    with pytest.raises(SystemExit) as caught:
        launcher.main([*command, "--checkpoint", str(saved)])
    assert caught.value.code == 2 and len(app_events) == 6
