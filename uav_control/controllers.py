"""Versioned controller contracts, independent of simulator imports."""

PRESET = "comparison-v1"
REVISED_A = "marl-a-v2"
DEEP_A = "marl-a-v3"
A_PRESETS = (REVISED_A, DEEP_A)
CONTROLLERS = ("SARL", "MARL", "MARL_1C1H", "MARL_1C2H")
TEAM = "MARL_1C1H"
DUAL = "MARL_1C2H"
HOLD_RADIUS = 0.40
PRECISION_RADIUS = 0.25


def physical_task(controller):
    if controller not in CONTROLLERS:
        raise ValueError("Unknown UAV controller")
    return "SARL" if controller == "SARL" else "MARL"


def contract(controller):
    prefix = ["linear_b:3", "rates_b:3", "gravity_b:3", "goal_b:3"]
    end = ["drag_b:3", "applied_motors:4", "altitude", "hold"]
    if physical_task(controller) == "SARL":
        features = {"policy": prefix + end}
    else:
        features = {"Translation": prefix + ["b1:3", "b2:3"] + end,
                    "Yaw": ["gravity_b:3", "goal_b:3", "wz", "drag_b:3", "wx", "wy", "applied_motors:4", "hold"]}
    return dict(controller=controller, physical_task=physical_task(controller), preset=PRESET,
                features=features, state=[*features, "remaining_time"], hold_radius=HOLD_RADIUS,
                hold_seconds=3, episode_steps=1000, control_dt=0.02,
                reward="team" if controller == TEAM else "system" if controller == "SARL" else "individual",
                critics={TEAM: {"shared": ["team"]}, DUAL: {"shared": list(features)}}.get(
                    controller, {a: [a] for a in features}))


def revised_contract(preset=REVISED_A):
    """Original local inputs and untimed centralized state, with distinct A semantics."""
    spec = contract("MARL")
    features = spec["features"]
    features["Translation"] = features["Translation"][:-2]
    features["Yaw"] = features["Yaw"][:-1]
    spec.update(preset=preset, state=list(features), state_dim=41,
                optimizer="joint-adam-per-agent", moment_reference="projected-before-gyro",
                allocation={"Translation": ["navigation", "half_shared", "linear", "xy", "thrust", "moment_xy"],
                            "Yaw": ["navigation", "half_shared", "z", "moment_z"]})
    if preset == DEEP_A:
        spec["critic_hidden_sizes"] = [48, 48, 32]
    return spec


def revised_defaults(preset=REVISED_A):
    from .mappo import MAPPOConfig
    from .networks import NetworkConfig

    widths = (48, 48, 32) if preset == DEEP_A else (40, 24)
    networks = {a: NetworkConfig(obs, act, (width, width), shared=False, initial_log_std=-1.,
                                 critic_observation_dim=41, critic_hidden_sizes=widths)
                for a, obs, act, width in (("Translation", 25, 4, 44), ("Yaw", 16, 1, 36))}
    return networks, {a: MAPPOConfig(gamma=.99, max_lr=.008, kl_early_stopping=True) for a in networks}


def comparison_defaults(controller):
    from .networks import NetworkConfig
    from .ppo import PPOConfig
    from .mappo import MAPPOConfig

    single = physical_task(controller) == "SARL"
    actors = {"policy": (21, 4, (32, 128))} if single else {
        "Translation": (27, 4, (44, 44)), "Yaw": (17, 1, (36, 36))}
    widths = (64, 64) if single else (40, 24) if controller == "MARL" else (42, 86)
    networks = {a: NetworkConfig(obs, act, hidden, shared=False, initial_log_std=-1.,
                                 critic_observation_dim=22 if single else 45, critic_hidden_sizes=widths)
                for a, (obs, act, hidden) in actors.items()}
    schema = PPOConfig if single else MAPPOConfig
    return networks, {a: schema(gamma=.995, max_lr=.001, kl_early_stopping=True) for a in actors}


def validate_comparison(config):
    if config.get("preset") != PRESET:
        raise ValueError("Comparison learner requires comparison-v1")
    task = config["task"]
    networks, learners = comparison_defaults(task)
    for a, c in config["networks"].items():
        if any(c[k] != v for k, v in vars(networks[a]).items() if k not in ("hidden_sizes", "critic_hidden_sizes")):
            raise ValueError("Comparison actors require separate ELU networks and the specified Gaussian policy")
        if len(c["hidden_sizes"]) != 2 or not c["critic_hidden_sizes"] or len(c["critic_hidden_sizes"]) != 2:
            raise ValueError("Comparison networks require two hidden layers")
    if task in (TEAM, DUAL) and len({tuple(c["critic_hidden_sizes"]) for c in config["networks"].values()}) != 1:
        raise ValueError("Shared critic widths must agree")
    schedule = next(iter(config["learners"].values()))
    for a, c in config["learners"].items():
        if any(c[k] != v for k, v in vars(learners[a]).items()
               if k not in ("horizon", "learning_epochs", "mini_batches", "shuffle_minibatches")):
            raise ValueError("Incompatible comparison learner settings")
        if c != schedule:
            raise ValueError("Comparison minibatch schedules must align")
    if config["wind"]["force_observation_std"] != 0 or config["wind"]["mode"] not in ("zero", "constant"):
        raise ValueError("Comparison requires zero observation noise and still or constant wind")
    goal = config["goal"]
    if goal["radius"] not in (HOLD_RADIUS, PRECISION_RADIUS) or goal["hover_seconds"] != 3 or goal["bonus"] != 200:
        raise ValueError("Incompatible comparison goal")
    r = config["rewards"]
    if r["profile"] != "refined" or r["time_penalty"] or r["distance_offset"]:
        raise ValueError("Incompatible comparison reward profile")
