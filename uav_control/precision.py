"""D+ Stage 2B mission allowlist and synchronous pair decisions. No simulator imports."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

from . import deep_a

SOURCE = "4157a906c2f8382f2e031ea2adcd1e495e736db6f4fa2e8ef572567f3c06050f"
START = 360
CAP = 180
PROBES = {"A": (.30, False, 0.), "B": (.25, False, 0.), "C": (.40, True, 0.),
          "D": (.40, False, .003), "E": (.30, True, .003)}
# Training radius, temporary outer credit, clearance percent
PHASES = {"radius35": (.35, 0, 85), "outer100": (.30, 100, 60),
          "outer50": (.30, 50, 85), "final": (.30, 0, 85)}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def mission(name, train, parent, update):
    _require(_digest(parent) and type(update) is int and START <= update <= START + CAP
             and update % 30 == 0 and (parent == SOURCE) == (update == START), "Invalid precision lineage")
    if name in PROBES:
        _require(not train and parent == SOURCE, "Probes require original Stage 2")
        radius, windy, noise = PROBES[name]
        credit = 0
    else:
        _require(name in PHASES and (update < START + CAP if train else update > START),
                 "Invalid precision phase or budget")
        radius, amount, _ = PHASES[name]
        credit = amount if train else 0
        windy, noise = False, 0.
    wind = dict(mode="zero", force_observation_std=noise)
    if windy:
        wind.update(mode="constant", assignment="random_direction", speed_range=[0., .5])
    return dict(name=name, mode="train" if train else "evaluate", source_sha256=SOURCE,
                parent_sha256=parent, parent_update=update, radius=radius, wind=wind,
                outer_radius=.40 if credit else None, outer_bonus=credit,
                objective="once-then-balance" if credit else "terminal-only", total=200, hold_steps=150)


def plan(name, output, parent=SOURCE, update=START, *, seed=None):
    """Return the full effective configuration. Only the designated mission fields vary."""
    from .experiment import resolve

    rule = mission(name, seed is None, parent, update)
    cfg = resolve("MARL", deep_a.experiment(2, output, seed=seed))
    cfg["precision"] = rule
    cfg["wind"] = rule["wind"].copy()
    cfg["contract"]["hold_radius"] = cfg["goal"]["radius"] = rule["radius"]
    if seed is None:
        cfg["runtime"]["updates"] = min(120, START + CAP - update)
    return cfg


def bind(learner, rule):
    """Bind a validated training objective only, leaving all learned state intact."""
    from .controllers import DEEP_A, revised_contract
    from .tasks._scenario import ScenarioConfig

    _require(isinstance(rule, dict) and rule.get("name") in PHASES, "Invalid precision contract")
    expected = mission(rule["name"], True, rule.get("parent_sha256"), rule.get("parent_update"))
    scenario = ScenarioConfig(**deep_a.experiment(2, ".")["scenario"]).to_dict()
    _require(_canonical(rule) == _canonical(expected) and learner.contract["preset"] == DEEP_A
             and learner.scenario == scenario, "Precision requires Stage 2 D+")
    learner.precision = expected
    learner.contract = dict(revised_contract(DEEP_A), hold_radius=expected["radius"])


def validate_progress(rule, progress):
    u = progress.updates
    _require(rule["parent_update"] < u <= min(rule["parent_update"] + 120, START + CAP)
             and u % 30 == 0 and progress.transitions == u * deep_a.STRIDE and progress.vector_steps == u * 16,
             "Inconsistent precision progress")


def validate_experiment(task, document, runtime, saved):
    from .controllers import DEEP_A, revised_contract

    rule = document["precision"]
    _require(task == "MARL" and isinstance(rule, dict) and saved.get("preset") == DEEP_A,
             "Precision requires a D+ checkpoint")
    training = rule.get("mode") == "train"
    cfg = plan(rule.get("name"), runtime["output_dir"], rule.get("parent_sha256"), rule.get("parent_update"),
               seed=None if training else runtime["seed"])
    _require(_canonical(document) == _canonical(cfg) and runtime == cfg["runtime"],
             "Precision settings differ from the allowlist")
    for key in ("networks", "learners", "scenario", "rewards"):
        _require(_canonical(cfg[key]) == _canonical(saved[key]), f"Incompatible precision {key}")
    control = dict(cfg["control"])
    control.pop("request_violation_mode")
    prior = saved.get("precision")
    radius = prior["radius"] if prior else .40
    _require(saved["control"] == control and saved["contract"] == dict(revised_contract(DEEP_A), hold_radius=radius),
             "Incompatible source contract")
    if prior:
        old = list(PHASES).index(prior["name"])
        _require(rule["parent_sha256"] != SOURCE and rule["name"] in list(PHASES)[old:old + (2 if training else 1)],
                 "Incompatible precision phase change")
    else:
        _require(rule["parent_sha256"] == SOURCE, "Expected original format 5 parent")
    return cfg


def validate_parent(args, loaded, cfg):
    rule = cfg["precision"]
    _require(args.mode == rule["mode"] and not args.checkpoint_out and not args.enable_legacy_kl
             and not args.legacy_telemetry_dir and not getattr(args, "enable_cameras", False)
             and loaded is not None and loaded.interaction is None and loaded.original_device == "cuda:0"
             and len(loaded.rng["cuda"] or []) == 1, "Incompatible precision launch")
    u = rule["parent_update"]
    _require(asdict(loaded.progress) == dict(updates=u, vector_steps=u*16, transitions=u*deep_a.STRIDE)
             and hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest() == rule["parent_sha256"],
             "Precision checkpoint identity mismatch")


def validate_pair(item, name, spent):
    rows = item["seeds"]
    digest = item["sha256"]
    _require(item["name"] == name and item["spent"] == spent and item["update"] == START + spent
             and _digest(digest) and (digest == SOURCE) == (spent == 0) and item["checkpoint"]
             and len(rows) == 2 and len(item["configs"]) == 2 and _digest(item["source"]),
             "Missing or stale precision pair")
    for seed, row in enumerate(rows):
        deep_a.passes(row)  # Reuse the strict safety, counters and measurement validator.
        _require(row["episodes"] >= 64 and row["seed"] == seed and row["parent"] == item["checkpoint"]
                 and row["sha256"] == digest and row["source"] == item["source"]
                 and row["configuration"] == item["configs"][seed] and _digest(row["configuration"])
                 and row["precision"] == mission(name, False, digest, START + spent),
                 "Inconsistent strict precision evidence")


def reaches(rows, threshold):
    return all(100 * r["successes"] >= threshold * r["episodes"] for r in rows)


def route(probes):
    _require(len(probes) == len(PROBES), "Complete all five probes before training")
    for item, name in zip(probes, PROBES):
        validate_pair(item, name, 0)
        _require(item["checkpoint"] == probes[0]["checkpoint"] and item["source"] == probes[0]["source"],
                 "Different probe source")
    return next(name for threshold, name in [(85, "final"), (60, "outer50"), (30, "outer100"), (0, "radius35")]
                if reaches(probes[0]["seeds"], threshold))


def replay(probes, pairs):
    phase = start = route(probes)
    decisions, winners, seen = [], [], set()
    state, streak, local = "continue", 0, 0
    for index, item in enumerate(pairs, 1):
        spent = index * 30
        local += 30
        _require(state == "continue" and spent <= CAP and item["sha256"] not in seen
                 and item["source"] == probes[0]["source"], "Duplicate or out-of-budget precision pair")
        validate_pair(item, phase, spent)
        seen.add(item["sha256"])
        rows = item["seeds"]
        passed = reaches(rows, PHASES[phase][2]) and all(100*r["failures"] <= 15*r["episodes"] for r in rows)
        streak = streak + 1 if passed and phase == "final" else 0
        record = dict(item, local=local, passed=passed, streak=streak, rank=deep_a._rank(rows))
        decisions.append(record)
        if passed and phase != "final":
            phase = list(PHASES)[list(PHASES).index(phase) + 1]
            local = 0
        elif passed:
            winners.append(record)
        if streak == 2:
            state = "qualified"
        elif spent == CAP:
            state = "blocked"
    best = max(winners, key=lambda d: (d["rank"], -d["spent"]), default=None)
    return dict(start=start, phase=phase, state=state, decisions=decisions,
                last=decisions[-1] if decisions else None, best=best, selected=best if state == "qualified" else None,
                train=len(pairs)*30*deep_a.STRIDE, evaluate=(len(PROBES)+len(pairs))*2*deep_a.EVALUATION)


def run(probe, block):
    """Drive verified child callbacks. A block must review before its next rollout."""
    probes = []
    for name in PROBES:
        pair = probe(name)
        validate_pair(pair, name, 0)
        probes.append(pair)
    pairs = []
    result = replay(probes, pairs)
    while result["state"] == "continue":
        phase, start = result["phase"], len(pairs)*30
        limit = min(120, CAP-start)
        stopped = False

        def review(pair):
            nonlocal result, stopped
            _require(not stopped, "Unexpected extra rollout")
            result = replay(probes, [*pairs, pair])
            pairs.append(pair)
            stopped = result["state"] != "continue" or result["phase"] != phase or len(pairs)*30 == start+limit
            return result, stopped

        block(phase, start, limit, result["last"], review)
        _require(stopped, "Incomplete precision block")
    return dict(result, probes=probes)
