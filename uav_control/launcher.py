"""Unified native launcher. Simulator/task imports stay inside the startup path."""

import argparse
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter

from .controllers import A_PRESETS, CONTROLLERS, DEEP_A, PRESET, PRECISION_RADIUS, physical_task


class ExperimentParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        tokens = list(sys.argv[1:] if args is None else args)
        result = super().parse_args(tokens, namespace)
        result._explicit = {self._option_string_actions[t.split("=", 1)[0]].dest
                            for t in tokens if t.split("=", 1)[0] in self._option_string_actions}
        return result


def build_parser(app_launcher):
    parser = ExperimentParser(description="Independent UAV PPO/MAPPO with Isaac Lab 2.2.1", allow_abbrev=False)
    parser.add_argument("--task", choices=CONTROLLERS)
    parser.add_argument("--preset", choices=(PRESET, *A_PRESETS))
    parser.add_argument("--mode", choices=("train", "evaluate"), default="train")
    parser.add_argument("--num_envs", type=int, default=None, help="Override original task environment count")
    parser.add_argument("--updates", type=int, default=10, help="Additional complete learner updates")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, help="Trusted checkpoint for resume or evaluation")
    parser.add_argument("--checkpoint-out", type=Path)
    parser.add_argument("--enable-legacy-kl", action="store_true",
                        help="Enable KL stopping for all policies on a managed version-1 training import")
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument("--legacy-telemetry-dir", type=Path, help="Opt in to synchronous legacy CSV output")
    parser.add_argument("--config", type=Path, help="JSON experiment configuration")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--managed-outputs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint-interval", type=int, default=100, help="Global updates; 0 disables periodic saves")
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--physical-diagnostics", action=argparse.BooleanOptionalAction, default=False,
                        help="Report physical measurements and raw reward components")
    parser.add_argument("--randomize-initial-age", action=argparse.BooleanOptionalAction, default=False,
                        help="Stagger timeouts only on the first reset of fresh training")
    # Isaac Lab's argument helper parses the process argv while registering its
    # options. Isolate that probe from caller arguments (including bare --help).
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0]]
        app_launcher.add_app_launcher_args(parser)
    finally:
        sys.argv = original_argv
    parser.add_argument("--no-headless", dest="headless", action="store_false", default=argparse.SUPPRESS)
    return parser


def _validate_args(parser, args):
    if args.task is None:
        parser.error("--task is required")
    if args.num_envs is not None and args.num_envs <= 0:
        parser.error("--num_envs must be positive")
    if args.updates < 0 or args.eval_steps <= 0 or not 0 <= args.seed < 2**32:
        parser.error("Require updates >= 0, eval-steps > 0, and 0 <= seed < 2**32")
    if args.mode == "evaluate" and args.checkpoint is None:
        parser.error("Evaluation requires --checkpoint")
    if args.mode == "evaluate" and args.checkpoint_out is not None:
        parser.error("--checkpoint-out is only supported for training")


def make_learner(task, device, experiment=None):
    """Use existing research defaults; move models before constructing optimizers."""
    from .mappo import MAPPOConfig, MAPPOLearner
    from .networks import ActorCritic, NetworkConfig
    from .ppo import PPOConfig, PPOLearner
    from .experiment import resolve

    experiment = experiment or resolve(task)
    if experiment["task"] != task:
        raise ValueError("Experiment controller mismatch")
    if experiment.get("preset") == PRESET:
        from .comparison import ComparisonLearner
        return ComparisonLearner(resolve(task, experiment), device)
    if experiment.get("preset") in A_PRESETS:
        from .mappo import RevisedALearner
        return RevisedALearner(experiment, device)
    models = {a: ActorCritic(NetworkConfig(**c)).to(device) for a, c in experiment["networks"].items()}

    if task == "SARL":
        return PPOLearner(models["policy"], PPOConfig(**experiment["learners"]["policy"]))
    if task == "MARL":
        return MAPPOLearner(models, {a: MAPPOConfig(**c) for a, c in experiment["learners"].items()})
    raise ValueError(f"Unknown task: {task}")


def validate_learner(task, learner):
    """Reject incompatible checkpoints before constructing the native environment."""
    import torch
    from .mappo import MAPPOLearner
    from .ppo import PPOLearner

    from .comparison import ComparisonLearner
    if isinstance(learner, ComparisonLearner):
        if learner.task != task or learner.dtype != torch.float32:
            raise ValueError("Comparison checkpoint does not match selected task or native dtype")
        return
    if task == "SARL" and isinstance(learner, PPOLearner):
        models = [(learner.model, learner.config, 19, 4, None)]
    elif task == "MARL" and isinstance(learner, MAPPOLearner):
        yaw = learner.models["Yaw"].config.observation_dim
        if yaw != 16:
            raise ValueError(f"Incompatible MARL checkpoint with {yaw} Yaw inputs. Expected 25 Translation "
                             "and 16 Yaw inputs with a 41-dimensional critic. Use the originating revision or train fresh.")
        models = [(learner.models[a], learner.configs[a], obs, act, 41)
                  for a, obs, act in (("Translation", 25, 4), ("Yaw", 16, 1))]
    else:
        raise ValueError("Checkpoint learner does not match the selected task")
    for model, config, obs, act, state in models:
        c = model.config
        if (c.observation_dim, c.action_dim, c.critic_observation_dim) != (obs, act, state):
            raise ValueError(f"Checkpoint network dimensions do not match {task}. Expected {obs} inputs, "
                             f"{act} actions and critic_observation_dim={state}. "
                             "Use the originating revision for historical checkpoints or train fresh.")
        if config.bootstrap_truncations:
            raise ValueError("Native timeout bootstrapping requires unavailable final pre-reset inputs")
    if learner.dtype != torch.float32:
        raise ValueError("Native UAV tasks require float32 learner tensors")


def prepare_experiment(args, loaded=None):
    from .checkpoints import configuration
    from .experiment import RUNTIME_DEFAULTS, read_config, resolve

    document = read_config(args.config)
    if getattr(args, "preset", None):
        if document.get("preset", args.preset) != args.preset:
            raise ValueError("Preset mismatch")
        document["preset"] = args.preset
    # Parser defaults are fallback values only, never overrides of JSON fields.
    explicit = getattr(args, "_explicit", set())
    overrides = {k: getattr(args, k) for k in RUNTIME_DEFAULTS
                 if hasattr(args, k) and (k in explicit or k not in document.get("runtime", {}))}
    if loaded is not None:
        validate_learner(args.task, loaded.learner)
    experiment = resolve(args.task, document, overrides,
                         configuration(loaded.learner) if loaded else None)
    if "wind_stage" in experiment:
        from .wind_curriculum import validate_parent
        validate_parent(args, loaded, experiment)
    if "precision" in experiment:
        from .precision import validate_parent
        validate_parent(args, loaded, experiment)
    if experiment.get("preset") in A_PRESETS:
        if (experiment["preset"] == DEEP_A and loaded and args.mode == "evaluate"
                and experiment["scenario"] != loaded.learner.scenario):
            raise ValueError("D+ evaluation must match checkpoint stage")
        mode = "strict" if args.mode == "evaluate" else "recovery"
        if document.get("control", {}).get("request_violation_mode", mode) != mode:
            raise ValueError(f"{experiment['preset']} requires {mode} mode for {args.mode}")
        experiment["control"]["request_violation_mode"] = mode
    if experiment.get("preset"):
        if args.mode == "train" and experiment["goal"]["radius"] == PRECISION_RADIUS:
            raise ValueError("Precision scoring is evaluation-only")
        if args.checkpoint_out and args.checkpoint_out.exists():
            raise ValueError("Comparison checkpoints require a new destination")
    if args.mode != "train" or args.checkpoint is not None:
        experiment["runtime"]["randomize_initial_age"] = False
    for key, value in experiment["runtime"].items():
        setattr(args, key, value)
    if "device" in document.get("runtime", {}):
        args.device_explicit = True  # Honor JSON device selection with AppLauncher XR too.
    return experiment


def train_updates(trainer, args, outputs, *, review=None):
    """Measure complete collection + optimization; sinks/saves are outside timing."""
    from dataclasses import asdict
    from .checkpoints import save_checkpoint
    import torch

    outputs.progress = asdict(trainer.progress)
    for _ in range(args.updates):
        before = trainer.progress.transitions
        if trainer.learner.device.type == "cuda":
            torch.cuda.synchronize(trainer.learner.device)
        start = perf_counter()
        record = trainer.run(1)[0]
        if trainer.learner.device.type == "cuda":
            torch.cuda.synchronize(trainer.learner.device)
        duration = perf_counter() - start
        record["timing"] = {"update_seconds": duration,
                            "transitions_per_second": (trainer.progress.transitions - before) / duration}
        print(json.dumps(record, allow_nan=False))
        outputs.record(record)
        outputs.checkpoint(trainer)
        if review is not None and review(trainer, outputs):
            break
    if args.checkpoint_out is not None:
        save_checkpoint(args.checkpoint_out, trainer, include_environment=False)
    outputs.checkpoint(trainer, final=True)


def _load_parent(args, device):
    from .checkpoints import load_checkpoint
    enable = getattr(args, "enable_legacy_kl", False)
    if enable and (args.mode != "train" or not args.checkpoint):
        raise ValueError("--enable-legacy-kl requires training with a checkpoint")
    if args.checkpoint:
        return load_checkpoint(args.checkpoint, device=device, enable_legacy_kl=enable)


def _run(args):
    # Called only after AppLauncher has initialized Isaac Sim.
    import gymnasium as gym
    from .checkpoints import resume_training
    from .evaluation import evaluate
    from .isaaclab_adapters import IsaacLabMARLAdapter, IsaacLabSARLAdapter
    from .tasks import TASKS, register_tasks
    from .tasks._actuation import ControlLimits
    from .tasks._navigation import GoalConfig, RewardConfig
    from .tasks._scenario import ScenarioConfig
    from .tasks._wind import WindConfig
    from .training import Trainer, seed_everything
    from .run_outputs import RunOutputs, run_metadata

    # Direct callers get the same preflight validation as main(). After native
    # startup, preserve AppLauncher's effective device/headless settings rather
    # than reapplying JSON requests over its environment-variable resolution.
    if hasattr(args, "_experiment"):
        from .checkpoints import configuration
        from .experiment import RUNTIME_DEFAULTS, resolve
        loaded = _load_parent(args, args.device)
        if loaded:
            validate_learner(args.task, loaded.learner)
        experiment = resolve(args.task, args._experiment,
                             {k: getattr(args, k) for k in RUNTIME_DEFAULTS},
                             configuration(loaded.learner) if loaded else None)
    else:
        loaded = _load_parent(args, "cpu")
        experiment = prepare_experiment(args, loaded)
        if loaded and args.device != "cpu":
            loaded = _load_parent(args, args.device)
    if "wind_stage" in experiment:
        from .wind_curriculum import validate_parent
        validate_parent(args, loaded, experiment)
    if "precision" in experiment:
        from .precision import validate_parent
        validate_parent(args, loaded, experiment)
    seed_everything(args.seed)
    register_tasks()
    spec = TASKS[physical_task(args.task)]
    module, name = spec.config_entry_point.split(":")
    cfg = getattr(importlib.import_module(module), name)()
    if args.num_envs is not None:
        cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.control = ControlLimits(**experiment["control"])
    cfg.scenario = ScenarioConfig(**experiment["scenario"])
    cfg.wind = WindConfig(**experiment["wind"])
    cfg.goal = GoalConfig(**experiment["goal"])
    cfg.rewards = RewardConfig(**experiment["rewards"])
    if experiment.get("preset") in A_PRESETS:
        cfg.revised_a = True
        if "precision" in experiment:
            cfg.outer_bonus = experiment["precision"]["outer_bonus"]
    elif experiment.get("preset") == PRESET:
        cfg.comparison_controller = args.task
        if args.task == "SARL":
            cfg.observation_space = 21
            cfg.state_space = 22
        else:
            cfg.observation_spaces = {"Translation": 27, "Yaw": 17}
            cfg.state_space = 45
    cfg.randomize_initial_age = args.randomize_initial_age
    cfg.legacy_telemetry_dir = (str(args.legacy_telemetry_dir.expanduser().resolve())
                                if args.legacy_telemetry_dir is not None else None)
    learner = loaded.learner if loaded else make_learner(args.task, args.device, experiment)
    if experiment.get("preset") == DEEP_A:
        learner.scenario = experiment["scenario"]
    validate_learner(args.task, learner)
    experiment["runtime"]["num_envs"] = getattr(cfg.scene, "num_envs", args.num_envs)
    metadata_record = run_metadata(args, cfg, learner) if args.managed_outputs else {}
    if experiment.get("preset") == PRESET:
        metadata_record["comparison"] = learner.contract
    elif experiment.get("preset") in A_PRESETS:
        metadata_record["contract"] = learner.contract
    if "wind_stage" in experiment:
        from .wind_curriculum import bind
        if args.mode == "train":
            bind(learner, experiment["wind_stage"])
        metadata_record["wind_stage"] = experiment["wind_stage"]
    if "precision" in experiment:
        from .precision import bind
        if args.mode == "train":
            bind(learner, experiment["precision"])
        metadata_record["contract"] = experiment["contract"]
        metadata_record["precision"] = experiment["precision"]
    if loaded and loaded.legacy_import:
        metadata_record["legacy_kl_import"] = loaded.legacy_import
    with RunOutputs(experiment, metadata_record) as outputs:
        native = gym.make(spec.id, cfg=cfg).unwrapped
        adapter = None
        try:
            adapter = (IsaacLabSARLAdapter if args.task == "SARL" else IsaacLabMARLAdapter)(native)
            if args.physical_diagnostics:
                adapter.enable_physical_diagnostics()
            if args.mode == "evaluate":
                result = evaluate(learner, adapter, max_steps=args.eval_steps)
                print(json.dumps(result, allow_nan=False))
                outputs.evaluation(result)
            else:
                trainer = resume_training(loaded, adapter, exact=False) if loaded else Trainer(learner, adapter)
                with trainer:
                    train_updates(trainer, args, outputs)
        finally:
            if adapter is not None:
                adapter.close()
            else:
                native.close()


def main(argv=None, *, precision_driver=False, wind_driver=False):
    try:
        from isaaclab.app import AppLauncher
    except ModuleNotFoundError as error:
        raise SystemExit("Use a prepared Isaac Lab 2.2.1 / Isaac Sim 5.0.0 Python 3.11 environment; "
                         "the CPU test .venv cannot launch the simulator.") from error
    parser = build_parser(AppLauncher)
    args = parser.parse_args(argv)
    if args.task is None:
        parser.error("--task is required")
    try:
        loaded = _load_parent(args, "cpu")
        args._experiment = prepare_experiment(args, loaded)
        if "wind_stage" in args._experiment and not wind_driver:
            raise ValueError("Use the bounded wind driver")
        if "precision" in args._experiment and not precision_driver:
            raise ValueError("Use the bounded precision driver")
        if args.enable_legacy_kl and not args.managed_outputs:
            raise ValueError("--enable-legacy-kl requires managed outputs for provenance")
        del loaded
        if args.tensorboard:
            from .run_outputs import tensorboard_writer
            tensorboard_writer()
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    _validate_args(parser, args)
    application = AppLauncher(args).app
    try:
        _run(args)
    finally:
        application.close()


if __name__ == "__main__":
    main()
