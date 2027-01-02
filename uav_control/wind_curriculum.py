"""Opt-in MARL A D+ wind curriculum. All decisions use verified per-seed receipts."""

from dataclasses import asdict
import hashlib
from pathlib import Path

from . import deep_a, precision
from .precision import _canonical, _digest, _require

SOURCE = "2a89a2999e21b5b3c14440f6ed11b45efc8df290c1873e504ea9d8d3bcc05113"
START = 420
PROBES = ("W", "N", "WN")
CAPS = {"3": 600, "3B": 360, "4": 1200}
STAGES = tuple(CAPS)


def mission(name, train, parent, update, local):
    """Bind block input progress or a periodic evaluation to a single mission."""
    _require(_digest(parent) and type(update) is int and type(local) is int
             and update % 30 == local % 30 == 0 and (parent == SOURCE) == (update == START),
             "Invalid wind lineage")
    if name in PROBES:
        _require(not train and parent == SOURCE and local == 0, "Wind probes require update 420")
    else:
        _require(name in CAPS, "Unknown wind stage")
        prior = STAGES[:STAGES.index(name)]
        offset = update - START - local
        _require(30 * len(prior) <= offset <= sum(CAPS[k] - 30 for k in prior)
                 and (0 <= local < CAPS[name] and local % 120 == 0 if train else 0 < local <= CAPS[name]),
                 "Inconsistent wind stage progress")
    wind = dict(mode="zero", force_observation_std=0. if name in ("W", "3") else .003)
    if name != "N":
        wind.update(mode="constant", assignment="random_direction", speed_range=[0., 1.5 if name == "4" else .5])
    scenario = dict(mode="radial", start_position=[0., 0., 1.],
                    horizontal_distance_range=[0., 3.] if name == "4" else [1., 2.],
                    goal_z_range=[.5, 2.] if name == "4" else [.5, 1.5])
    return dict(name=name, mode="train" if train else "evaluate", source_sha256=SOURCE,
                parent_sha256=parent, parent_update=update, local=local, scenario=scenario, wind=wind,
                radius=.30, hold_steps=150, outer_bonus=0, total=200, objective="terminal-only")


def plan(name, output, parent=SOURCE, update=START, local=0, *, seed=None):
    from .experiment import resolve
    from .tasks._scenario import ScenarioConfig

    rule = mission(name, seed is None, parent, update, local)
    cfg = resolve("MARL", deep_a.experiment(2, output, seed=seed))
    cfg["wind_stage"] = rule
    cfg["scenario"] = ScenarioConfig(**rule["scenario"]).to_dict()
    cfg["wind"] = rule["wind"].copy()
    cfg["contract"]["hold_radius"] = cfg["goal"]["radius"] = .30
    return cfg


def training_plan(rule):
    _require(isinstance(rule, dict) and rule.get("name") in CAPS, "Expected wind training contract")
    cfg = plan(rule["name"], ".", rule.get("parent_sha256"), rule.get("parent_update"), rule.get("local"))
    _require(_canonical(rule) == _canonical(cfg["wind_stage"]), "Altered wind training contract")
    return cfg


def bind(learner, rule):
    cfg = training_plan(rule)
    _require(learner.contract in (cfg["contract"], dict(cfg["contract"], hold_radius=.40)), "Wrong D+ contract")
    learner.contract = cfg["contract"]
    if hasattr(learner, "precision"):
        del learner.precision
    learner.scenario = cfg["scenario"]
    learner.wind_stage = cfg["wind_stage"]


def validate_progress(rule, progress):
    delta = progress.updates - rule["parent_update"]
    _require(0 < delta <= 120 and delta % 30 == 0 and rule["local"] + delta <= CAPS[rule["name"]]
             and progress.vector_steps == 16 * progress.updates
             and progress.transitions == deep_a.STRIDE * progress.updates, "Inconsistent wind checkpoint progress")


def validate_experiment(task, document, runtime, saved):
    rule = document["wind_stage"]
    _require(task == "MARL" and saved.get("preset") == deep_a.DEEP_A and isinstance(rule, dict),
             "Expected D+ wind parent")
    train = rule.get("mode") == "train"
    name, local = rule.get("name"), rule.get("local")
    parent, update = rule.get("parent_sha256"), rule.get("parent_update")
    cfg = plan(name, runtime["output_dir"], parent, update, local, seed=None if train else runtime["seed"])
    _require(_canonical(document) == _canonical(cfg) and runtime == cfg["runtime"], "Unauthorized wind override")
    for key in ("contract", "networks", "learners", "rewards"):
        _require(_canonical(saved[key]) == _canonical(cfg[key]), f"Incompatible wind {key}")
    control = cfg["control"].copy()
    control.pop("request_violation_mode")
    _require(saved["control"] == control, "Incompatible wind motor settings")
    if parent == SOURCE:
        _require(saved.get("precision") == precision.mission("final", True, precision.SOURCE, 360)
                 and "wind_stage" not in saved and _canonical(saved["scenario"]) == _canonical(cfg["scenario"]),
                 "Expected original precision Final")
    else:
        old = saved.get("wind_stage")
        previous = training_plan(old)
        _require("precision" not in saved and _canonical(saved["scenario"]) == _canonical(previous["scenario"]),
                 "Inconsistent prior wind geometry")
        delta = update - old["parent_update"]
        _require(0 < delta <= 120 and (old["name"] == name and old["local"] + delta == local
                 or train and local == 0 and STAGES.index(name) == STAGES.index(old["name"]) + 1),
                 "Invalid wind transition")
    return cfg


def validate_parent(args, loaded, cfg):
    rule = cfg["wind_stage"]
    u = rule["parent_update"]
    _require(loaded is not None and args.mode == rule["mode"] and not args.checkpoint_out
             and not args.enable_legacy_kl and not args.legacy_telemetry_dir and not getattr(args, "enable_cameras", False)
             and loaded.interaction is None and loaded.original_device == "cuda:0" and len(loaded.rng["cuda"] or []) == 1
             and asdict(loaded.progress) == dict(updates=u, vector_steps=16*u, transitions=u*deep_a.STRIDE)
             and hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest() == rule["parent_sha256"],
             "Incompatible wind launch or parent")


def first_outcomes(rows):
    """Classify the initial episode per environment, irrespective of completion order."""
    seen = set()
    counts = [0, 0, 0]
    for env, start, success, failure, timeout in rows:
        if start != 0:
            continue
        _require(env in range(64) and env not in seen and success + failure + timeout == 1
                 and all(v in (0, 1) for v in (success, failure, timeout)), "Invalid first flight identity")
        seen.add(env)
        for i, v in enumerate((success, failure, timeout)):
            counts[i] += int(v)
    _require(len(seen) == 64, "Missing first flights")
    return dict(zip(("first_success", "first_failure", "first_timeout"), counts))


def passes(name, row):
    deep_a.passes(row)
    n, w, f = row["episodes"], row["successes"], row["failures"]
    first = [row["trace"][k] for k in ("first_success", "first_failure", "first_timeout")]
    _require(n >= 64 and all(type(v) is int and 0 <= v <= total
                            for v, total in zip(first, (w, f, row["timeouts"])))
             and sum(first) == 64 and row["timeouts"] == first[2], "Invalid first flights")
    if name == "4":
        return 100*w >= 95*n and 100*f <= 5*n
    return name in ("3", "3B") and 100*w >= 85*n and 100*f <= 15*n and first[0] >= 55


def validate_pair(item, name, local, update):
    rows, digest = item["seeds"], item["sha256"]
    rule = mission(name, False, digest, update, local)
    _require(item["name"] == name and item["local"] == local and item["update"] == update
             and item["checkpoint"] and len(rows) == len(item["configs"]) == 2 and _digest(item["source"]),
             "Stale wind pair")
    votes = []
    for seed, row in enumerate(rows):
        _require(row["seed"] == seed and row["parent"] == item["checkpoint"] and row["sha256"] == digest
                 and row["configuration"] == item["configs"][seed] and _digest(row["configuration"])
                 and row["source"] == item["source"] and row["wind_stage"] == rule,
                 "Mismatched wind evaluation")
        votes.append(passes(name, row))
    return all(votes)


def replay(probes, pairs):
    _require(len(probes) == 3, "Complete all three frozen probes")
    source = probes[0]["source"]
    for name, pair in zip(PROBES, probes):
        validate_pair(pair, name, 0, START)
        _require(pair["source"] == source and pair["checkpoint"] == probes[0]["checkpoint"],
                 "Changed probe parent")
    stages, seen, decisions = {}, set(), []
    parent = probes[0]
    phase, state = "3", "continue"
    for pair in pairs:
        _require(state == "continue" and pair["source"] == source and pair["sha256"] not in seen,
                 "Unexpected, duplicate or stale checkpoint")
        stage = stages.setdefault(phase, dict(parent=parent["sha256"], start=parent["update"], streak=0,
                                              state="continue", best_observed=None, best=None, last=None,
                                              selected=None, local=0))
        local = stage["local"] + 30
        if local % 120 == 30:
            block_parent = (stage["last"] or parent)["sha256"]
        _require(pair["block_parent"] == block_parent, "Wrong block parent")
        passed = validate_pair(pair, phase, local, stage["start"] + local)
        seen.add(pair["sha256"])
        streak = stage["streak"] + 1 if passed else 0
        d = dict(pair, passed=passed, streak=streak, rank=deep_a._rank(pair["seeds"]), spent=30*(len(decisions)+1))
        decisions.append(d)
        stage.update(local=local, last=d, streak=streak)
        # Missing metrics on misses remain null. They sort below measured values.
        rank = lambda x: tuple(float("-inf") if v is None else v for v in x["rank"])
        if stage["best_observed"] is None or rank(d) > rank(stage["best_observed"]):
            stage["best_observed"] = d
        if passed and (stage["best"] is None or rank(d) > rank(stage["best"])):
            stage["best"] = d
        if streak == 2:
            parent = stage["best"]
            stage.update(state="qualified", selected=parent)
            if phase == "4":
                state = "qualified"
            else:
                phase = STAGES[STAGES.index(phase) + 1]
        elif local == CAPS[phase]:
            state = stage["state"] = "blocked"
    return dict(phase=phase, state=state, stages=stages, decisions=decisions,
                last=decisions[-1] if decisions else None, continuation=parent if state == "qualified" else None,
                train=len(pairs)*30*deep_a.STRIDE, evaluate=(3+len(pairs))*2*deep_a.EVALUATION)


def run(probe, block):
    probes = []
    for name in PROBES:
        pair = probe(name)
        validate_pair(pair, name, 0, START)
        probes.append(pair)
    pairs = []
    result = replay(probes, pairs)
    while result["state"] == "continue":
        phase = result["phase"]
        prior = result["last"] or probes[0]
        local = prior["local"] if prior["name"] == phase else 0
        parent = prior if local or not pairs else result["stages"][prior["name"]]["selected"]
        stopped = False

        def review(pair):
            nonlocal result, stopped
            _require(not stopped, "Unexpected extra interval")
            result = replay(probes, [*pairs, pair])
            pairs.append(pair)
            stopped = (result["state"] != "continue" or result["phase"] != phase
                       or pair["local"] == local + 120)
            return result, stopped

        block(phase, local, 120, parent, review)
        _require(stopped, "Incomplete wind block")
    return dict(result, probes=probes)
