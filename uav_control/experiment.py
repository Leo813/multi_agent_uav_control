"""Validated JSON experiments around the existing network/learner dataclasses.

No models are constructed here; configuration resolution consumes no learning RNG.
Import lazily from the launcher so ordinary package imports stay torch-free.
"""

from dataclasses import asdict, fields
import json
from pathlib import Path

from .mappo import MAPPOConfig
from .controllers import (A_PRESETS, DEEP_A, PRESET, TEAM, DUAL, comparison_defaults, revised_contract,
                          revised_defaults, validate_comparison)
from .networks import NetworkConfig
from .ppo import PPOConfig
from .tasks._actuation import ControlLimits
from .tasks._navigation import GoalConfig, RewardConfig
from .tasks._scenario import ScenarioConfig
from .tasks._wind import WindConfig


SECTIONS = ("wind_stage", "precision", "task", "preset", "contract", "runtime", "networks", "learners", "control", "scenario", "wind", "goal", "rewards")


RUNTIME_DEFAULTS = dict(num_envs=None, updates=10, seed=0, device="cuda:0",
                        headless=False, rendering_mode=None, output_dir="outputs",
                        managed_outputs=True, checkpoint_interval=100, tensorboard=False,
                        physical_diagnostics=False, randomize_initial_age=False, eval_steps=1000)


def _object(value, allowed, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {label} fields: {', '.join(sorted(unknown))}")
    return value


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def read_config(path):
    if path is None:
        return {}
    try:
        def invalid_number(value):
            raise ValueError(f"Invalid JSON number: {value}")
        document = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_pairs,
                              parse_constant=invalid_number)
        _object(document, SECTIONS, "experiment")
        _object(document.get("runtime", {}), RUNTIME_DEFAULTS, "runtime")
        return document
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read experiment configuration {path}: {error}") from error


def defaults(task):
    if task == "SARL":
        return {"policy": NetworkConfig(initial_log_std=-1.0)}, {"policy": PPOConfig()}
    if task == "MARL":
        networks = {a: NetworkConfig(obs, act, (32, 32), shared=False, critic_observation_dim=41, initial_log_std=-1.0)
                    for a, obs, act in (("Translation", 25, 4), ("Yaw", 16, 1))}
        return networks, {a: MAPPOConfig() for a in networks}
    raise ValueError("task must be SARL or MARL")


def validate_runtime(runtime):
    for key in ("updates", "seed", "checkpoint_interval", "eval_steps", "num_envs"):
        value = runtime[key]
        if key == "num_envs" and value is None:
            continue
        minimum = 1 if key in ("num_envs", "eval_steps") else 0
        if type(value) is not int or value < minimum:
            raise ValueError(f"runtime.{key} must be an integer >= {minimum}")
    if runtime["seed"] >= 2**32:
        raise ValueError("runtime.seed must be < 2**32")
    for key in ("headless", "managed_outputs", "tensorboard", "physical_diagnostics", "randomize_initial_age"):
        if type(runtime[key]) is not bool:
            raise ValueError(f"runtime.{key} must be bool")
    for key in ("device", "output_dir"):
        if not isinstance(runtime[key], str) or not runtime[key].strip():
            raise ValueError(f"runtime.{key} must be a nonempty string")
    import torch
    try:
        device = torch.device(runtime["device"])
    except (RuntimeError, ValueError) as error:
        raise ValueError("runtime.device must be a torch device") from error
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Native runtime.device must be cpu or cuda")
    if runtime["rendering_mode"] not in (None, "balanced", "performance", "quality"):
        raise ValueError("runtime.rendering_mode must be null, balanced, performance, or quality")
    if runtime["tensorboard"] and not runtime["managed_outputs"]:
        raise ValueError("TensorBoard requires managed outputs")


def resolve(task, document=None, runtime_overrides=None, checkpoint_configuration=None):
    """Defaults -> JSON -> explicit runtime CLI; checkpoint learning config wins.

    Checkpoint conflicts compare only fields actually supplied by the user, not
    fresh-run defaults. Dimensions may be repeated but cannot be changed.
    """
    document = _object(document if document is not None else {}, SECTIONS, "experiment")
    if document.get("task", task) != task:
        raise ValueError("JSON task does not match --task")
    runtime = dict(RUNTIME_DEFAULTS)
    runtime.update(_object(document.get("runtime", {}), runtime, "runtime"))
    runtime.update(_object(runtime_overrides or {}, runtime, "runtime overrides"))
    validate_runtime(runtime)
    saved = checkpoint_configuration or {}
    if "wind_stage" in document:
        from .wind_curriculum import validate_experiment
        return validate_experiment(task, document, runtime, saved)
    if "wind_stage" in saved:
        raise ValueError("Wind checkpoint requires an explicit wind experiment")
    if "precision" in document:
        from .precision import validate_experiment
        return validate_experiment(task, document, runtime, saved)
    if "precision" in saved:
        raise ValueError("Precision checkpoint requires an explicit precision experiment")
    preset = document.get("preset", saved.get("preset", PRESET if task in (TEAM, DUAL) else None))
    revised = preset in A_PRESETS
    if revised and task != "MARL":
        raise ValueError(f"{preset} requires MARL")
    if revised and checkpoint_configuration is not None and saved.get("contract") != revised_contract(preset):
        raise ValueError("Checkpoint contract mismatch")
    if "contract" in document and (not revised or document["contract"] != revised_contract(preset)):
        raise ValueError("Incompatible controller contract")
    if ("preset" in document or preset is not None or task in (TEAM, DUAL)) and preset not in (PRESET, *A_PRESETS):
        raise ValueError("Unknown controller preset")
    if checkpoint_configuration is not None and (preset != saved.get("preset") or task != saved.get("task", task)):
        raise ValueError("Checkpoint controller or preset mismatch")
    if revised:
        network_defaults, learner_defaults = revised_defaults(preset)
    else:
        network_defaults, learner_defaults = comparison_defaults(task) if preset else defaults(task)
    resolved = {"task": task, "runtime": runtime}
    if preset:
        resolved["preset"] = preset
        document = dict(document)
        sections = dict(goal=dict(radius=.4), wind=dict(force_observation_std=0.),
                        control=dict(request_violation_mode="recovery"),
                        rewards=dict(profile="refined", time_penalty=0., motor_violation_penalty=-10.,
                                     moment_smoothing=-.005 if revised else -.1))
        if revised:
            resolved["contract"] = revised_contract(preset)
            stage_one = dict(mode="radial", horizontal_distance_range=[0., 1.], goal_z_range=[1., 1.])
            sections["scenario"] = stage_one.copy()
            sections["wind"]["mode"] = "zero"
        for key, settings in sections.items():
            if key in saved:
                settings.update(saved[key])
            supplied = document.get(key, {})
            if not isinstance(supplied, dict):
                raise ValueError(f"{key} must be an object")
            document[key] = dict(settings, **supplied)
    for section, schema in (("control", ControlLimits), ("goal", GoalConfig), ("rewards", RewardConfig)):
        supplied = _object(document.get(section, {}), (f.name for f in fields(schema)), section)
        if section == "rewards" and any(value is None for value in supplied.values()):
            raise ValueError("rewards fields cannot be null")
        resolved[section] = asdict(schema(**supplied))
    supplied = _object(document.get("scenario", {}), (f.name for f in fields(ScenarioConfig)), "scenario")
    if any(value is None for value in supplied.values()):
        raise ValueError("scenario fields cannot be null")
    scenario = ScenarioConfig(**supplied)
    scenario.validate_altitudes(ControlLimits(**resolved["control"]))
    resolved["scenario"] = scenario.to_dict()
    supplied = _object(document.get("wind", {}), (f.name for f in fields(WindConfig)), "wind")
    if any(value is None for value in supplied.values()):
        raise ValueError("wind fields cannot be null")
    resolved["wind"] = WindConfig(**supplied).to_dict()
    for section, base in (("networks", network_defaults), ("learners", learner_defaults)):
        supplied = _object(document.get(section, {}), base, section)
        resolved[section] = {}
        for agent, default in base.items():
            label = f"{section}.{agent}"
            values = asdict(default)
            if checkpoint_configuration is not None:
                values = dict(checkpoint_configuration[section][agent])
            overrides = dict(_object(supplied.get(agent, {}), (f.name for f in fields(default)), label))
            for key in ("hidden_sizes", "critic_hidden_sizes"):
                if key in overrides and overrides[key] is not None:
                    if not isinstance(overrides[key], (list, tuple)):
                        raise ValueError(f"{label}.{key} must be an array")
                    overrides[key] = tuple(overrides[key])
            if checkpoint_configuration is not None:
                for key, value in overrides.items():
                    if value != values[key]:
                        raise ValueError(f"Checkpoint conflict: {label}.{key}")
            values.update(overrides)
            try:
                config = type(default)(**values)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid {label}: {error}") from error
            if section == "networks":
                for key in ("observation_dim", "action_dim", "critic_observation_dim"):
                    if getattr(config, key) != getattr(default, key):
                        raise ValueError(f"{label}.{key} is fixed by the native task")
            elif config.bootstrap_truncations:
                raise ValueError("Native timeout bootstrapping requires unavailable final pre-reset inputs")
            resolved[section][agent] = asdict(config)
    if len({c["horizon"] for c in resolved["learners"].values()}) != 1:
        raise ValueError("MARL agents must share one rollout horizon")
    count = runtime["num_envs"] or 4096
    for agent, config in resolved["learners"].items():
        samples = config["horizon"] * count
        if samples % config["mini_batches"]:
            raise ValueError(f"learners.{agent}.mini_batches must divide the rollout sample count ({samples})")
    if preset:
        if revised:
            expected = dict(networks={a: asdict(c) for a, c in network_defaults.items()},
                            learners={a: asdict(c) for a, c in learner_defaults.items()},
                            goal=asdict(GoalConfig(radius=.4)),
                            control=asdict(ControlLimits(request_violation_mode=resolved["control"]["request_violation_mode"])),
                            rewards=asdict(RewardConfig(profile="refined", time_penalty=0.,
                                                        motor_violation_penalty=-10., moment_smoothing=-.005)),
                            wind=WindConfig(mode="zero", force_observation_std=0.).to_dict(),
                            scenario=ScenarioConfig(**sections["scenario"]).to_dict())
            if preset == DEEP_A:
                stage_two = ScenarioConfig(mode="radial", horizontal_distance_range=[1., 2.],
                                           goal_z_range=[.5, 1.5]).to_dict()
                expected["scenario"] = (stage_two if resolved["scenario"] == stage_two
                                        else ScenarioConfig(**stage_one).to_dict())
                if "scenario" in saved and saved["scenario"] != resolved["scenario"] and saved["scenario"] == stage_two:
                    raise ValueError("Cannot resume Stage 2 into Stage 1")
            for key, value in expected.items():
                if resolved[key] != value:
                    raise ValueError(f"Incompatible {preset} {key}")
            if runtime["randomize_initial_age"]:
                raise ValueError(f"{preset} requires zero initial age")
        else:
            validate_comparison(resolved)
        for key in ("control", "rewards"):
            if key in saved and any(resolved[key][k] != v for k, v in saved[key].items()):
                raise ValueError(f"Checkpoint conflict: {key}")
    return resolved
