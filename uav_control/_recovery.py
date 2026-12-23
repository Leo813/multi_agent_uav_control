"""Opt-in retrospective strict-pair decisions, driven only by verified child artifacts."""

import csv
from fractions import Fraction
import json
import math
from pathlib import Path

from . import _curriculum_runs as runs
from .controllers import PRESET
from .experiment import resolve


def settings(plan):
    """V1 fixes the experiment, including the update cadence of the global periodic writer."""
    single = plan["task"] == "SARL"
    interval, window = (16, 20) if single else (24, 30)
    rows = plan["stages"][0]["train"]["runtime"]["num_envs"]
    stride = plan["transitions_per_update"]
    if rows not in (512, 1024) or stride != rows * (24 if single else 16):
        raise ValueError("Retrospective v1 requires 512 or 1024 rows and the preset horizon")
    quarter = stride * interval
    block = quarter * 4
    baseline = resolve(plan["task"], {"preset": PRESET})
    distributions = [((0, 1), (1, 1), 0), ((1, 2), (.5, 1.5), 0),
                     ((1, 2), (.5, 1.5), .5), ((0, 3), (.5, 2), 1.5)]
    for i, (stage, (radius, height, wind)) in enumerate(zip(plan["stages"], distributions)):
        cfg = stage["train"]
        rt = cfg["runtime"]
        if (rt["seed"] != 0 or rt["num_envs"] != rows or rt["randomize_initial_age"]
                or rt["checkpoint_interval"] != interval or rt["updates"] != interval * 4
                or stage["block_transitions"] != block or stage["max_transitions"] != block * (20 if i == 3 else 10)
                or plan["moving_window"] != window
                or any(cfg[k] != baseline[k] for k in ("networks", "learners", "goal", "rewards", "control"))):
            raise ValueError("Incompatible retrospective v1 schedule or learning settings")
        scenario = dict(mode="radial", start_position=(0, 0, 1), horizontal_distance_range=radius, goal_z_range=height)
        air = dict(mode="zero", force_observation_std=0.)
        if wind:
            air.update(mode="constant", assignment="random_direction", speed_range=(0, wind))
        if cfg["scenario"] != scenario or cfg["wind"] != air:
            raise ValueError("Incompatible retrospective v1 stage distribution")
    return dict(version="v1", window_updates=window, window_transitions=window * stride,
                offsets=[quarter * i for i in (1, 2, 3)], minimum_episodes=256, minimum_per_half=128,
                minimum_mean=170, maximum_half_gap=10, success_percent=90, alternative_percent=95,
                ranking=["success_fraction", "system_mean", "update"], max_fallbacks=1)


def _totals(rows):
    episodes = sum(r[0] for r in rows)
    successes = sum(r[1] for r in rows)
    total = math.fsum(r[2] for r in rows)
    return dict(updates=len(rows), episodes=episodes, successes=successes, return_sum=total,
                mean=total / episodes if episodes else None, success=successes / episodes if episodes else None)


def score(rows, rule):
    """rows are (completions, successes, system return sum), including empty updates."""
    size = rule["window_updates"]
    data = _totals(rows)
    n, wins = data["episodes"], data["successes"]
    if len(rows) != size:
        return dict(data, eligible=False, reason="incomplete window")
    halves = [_totals(rows[:size // 2]), _totals(rows[size // 2:])]
    gap = abs(halves[0]["mean"] - halves[1]["mean"]) if all(h["episodes"] for h in halves) else None
    data.update(halves=halves, half_gap=gap)
    if n < rule["minimum_episodes"]:
        return dict(data, eligible=False, reason="insufficient completions")
    if wins * 100 < rule["success_percent"] * n:
        return dict(data, eligible=False, reason="low success")
    if data["mean"] < rule["minimum_mean"]:
        reason = "low return"
    elif min(h["episodes"] for h in halves) < rule["minimum_per_half"]:
        reason = "insufficient half coverage"
    elif gap > rule["maximum_half_gap"]:
        reason = "unstable return"
    else:
        return dict(data, eligible=True, reason="A")
    if wins * 100 >= rule["alternative_percent"] * n:
        return dict(data, eligible=True, reason="B")
    return dict(data, eligible=False, reason=reason)


def _rows(train):
    path = Path(train["run"]) / "metrics.jsonl"
    if runs.digest(path) != train["metrics_sha256"]:
        raise ValueError("Changed selection metrics")
    with path.open(encoding="utf8") as stream:
        for line in stream:
            d = json.loads(line)["diagnostics"]
            yield (d["physical/completed_episodes"], d["physical/outcome/success/count"],
                   d["physical/system_reward/episode_return_sum"])


def select(blocks, rule):
    block = blocks[-1]
    train = block["train"]
    size = rule["window_updates"]
    history = []
    sources = [train["metrics_sha256"]]
    # A recovered checkpoint always leaves the stage. Only a retained final can precede this block.
    if len(blocks) > 1 and blocks[-2]["stage"] == block["stage"]:
        previous = blocks[-2]
        if previous["selected"] != block["parent"] or previous["selected"]["role"] != "final":
            raise ValueError("Invalid same-stage lineage")
        history = list(_rows(previous["train"]))[-size:]
        sources.insert(0, previous["train"]["metrics_sha256"])
    current = list(_rows(train))
    evidence = []
    for save in train["saves"]:
        end = save["progress"]["updates"] - block["parent"]["progress"]["updates"]
        rows = (history + current[:end])[-size:]
        evidence.append(dict(policy=save, previous_updates=max(0, len(rows) - end), **score(rows, rule)))
    ranked = sorted((r for r in evidence if r["eligible"]),
                    key=lambda r: (Fraction(r["successes"], r["episodes"]), r["mean"],
                                   r["policy"]["progress"]["updates"]), reverse=True)
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    return dict(metrics=sources, candidates=evidence, selected=ranked[0]["policy"] if ranked else None)


def initialize(state, plan):
    state.update(phase="train", events=0, spent_transitions=0, discarded_transitions=0,
                 last={}, best={}, selected={}, interruptions=[],
                 by_role={k: dict(seconds=0., transitions=0) for k in ("final", "fallback")},
                 policy=dict(checkpoint=None, sha256=None, progress=plan["initial"], role="initial", block=0))


def _policy(block, role):
    source = block["train"] if role == "final" else block["selection"]["selected"]
    return dict(block=block["number"], stage=block["stage"], role=role,
                **{k: source[k] for k in ("checkpoint", "sha256", "progress")})


def _check_files(block):
    """Detect changes during a live pair, including to the first seed while the second runs."""
    for child in [block["train"], *(r for pair in block["pairs"].values() for r in pair)]:
        folder = Path(child["run"]).parents[1]
        receipt = folder / "exit.json"
        if (runs.digest(receipt) != child["receipt_sha256"] or (folder / "rejected.json").exists()
                or list(folder.parent.iterdir()) != [folder]):
            raise ValueError("Changed child receipt or ambiguous attempt")
        for path, expected in runs.read(receipt)["artifacts"].items():
            if runs.digest(folder / path) != expected:
                raise ValueError(f"Changed recovery artifact: {path}")


def _evaluate(root, state, stage, block, role, gate, rank_pair, verify_only):
    policy = _policy(block, role)
    pair = block["pairs"].setdefault(role, [])
    config = stage["evaluate"][len(pair)]
    result = runs.child(root, block["number"], "evaluate", config, policy, role=role, verify_only=verify_only)
    pair.append(result)
    state["evaluation_seconds"] += result["seconds"]
    state["evaluation_transitions"] += result["transitions"]
    state["by_role"][role]["seconds"] += result["seconds"]
    state["by_role"][role]["transitions"] += result["transitions"]
    if len(pair) == 2:
        verdict = gate(stage, block["stage_transitions"], stage["max_transitions"], policy["sha256"], pair)
        block["verdicts"][role] = verdict[0]
        rank = rank_pair(pair)
        key = stage["id"]
        if rank and (key not in state["best"] or rank > state["best"][key]["rank"]):
            state["best"][key] = dict(policy, rank=rank, transitions=policy["progress"]["transitions"])
        state["phase"] = "select" if role == "final" and verdict[0] != "advance" else "decide"


def _decide(state, plan, block, stage):
    role = "fallback" if "fallback" in block["verdicts"] else "final"
    action = block["verdicts"][role]
    selected = _policy(block, role if action == "advance" else "final")
    tail = block["train"]["progress"]["transitions"] - selected["progress"]["transitions"]
    block.update(decision=action, selected=selected, discarded_transitions=tail,
                 reason=f"{role} pair {action}, retained {selected['role']}")
    state["discarded_transitions"] += tail
    state["selected"][stage["id"]] = selected
    state.update(policy=selected, phase="train", streak=int(action == "advance"),
                 **{k: selected[k] for k in ("checkpoint", "sha256", "progress")})
    if action == "advance":
        state["stage_index"] += 1
        state["stage_transitions"] = 0
        if state["stage_index"] == len(plan["stages"]):
            state["status"] = "completed"
        elif stage.get("pause_after"):
            state["status"] = "paused"
    elif action == "budget_exhausted":
        state["status"] = action


def advance(root, plan, state, gate, rank_pair, *, verify_only=False):
    """Perform one durable phase. Replay uses the identical path with dispatch prohibited."""
    stage = plan["stages"][state["stage_index"]]
    blocks = state["blocks"]
    phase = state["phase"]
    if phase == "train":
        number = len(blocks) + 1
        train = runs.child(root, number, "train", stage["train"], state["policy"],
                           role="train", verify_only=verify_only)
        state["training_seconds"] += train["seconds"]
        state["spent_transitions"] += stage["block_transitions"]
        state["stage_transitions"] += stage["block_transitions"]
        block = dict(number=number, stage=stage["id"], parent=state["policy"], train=train,
                     spent_transitions=state["spent_transitions"], stage_transitions=state["stage_transitions"],
                     decision="pending", pairs={}, verdicts={})
        blocks.append(block)
        state["last"][stage["id"]] = _policy(block, "final")
        state.update(phase="final", **{k: train[k] for k in ("checkpoint", "sha256", "progress")})
    else:
        block = blocks[-1]
        if not verify_only:
            _check_files(block)
        if phase in ("final", "fallback"):
            _evaluate(root, state, stage, block, phase, gate, rank_pair, verify_only)
        elif phase == "select":
            block["selection"] = select(blocks, plan["retrospective"])
            state["phase"] = "fallback" if block["selection"]["selected"] else "decide"
        elif phase == "decide":
            _decide(state, plan, block, stage)
        else:
            raise ValueError("Invalid retrospective phase")
    state["events"] += 1


def revalidate(root, plan, state, replay, gate, rank_pair):
    """Rebuild every committed phase from the immutable children, including pending seed receipts."""
    initialize(replay, plan)
    for _ in range(state["events"]):
        if replay["status"] == "paused":
            replay["status"] = "running"
        if replay["status"] != "running":
            raise ValueError("Events beyond curriculum stop")
        advance(root, plan, replay, gate, rank_pair, verify_only=True)
    # The outer runner can resume a pause and be interrupted before the next child commits.
    if replay["status"] == "paused" and state["status"] != "paused":
        replay["status"] = "running"
    if state["status"] in ("failed", "interrupted") and replay["status"] == "running":
        replay.update(status=state["status"], error=state["error"])
    replay["interruptions"] = state["interruptions"]
    if replay != state:
        raise ValueError("Changed retrospective evidence, counters or decision")


def evaluations(root, state, filename):
    fields = ("block", "stage", "role", "checkpoint", "sha256", "policy_spent", "decision_spent",
              "updates", "vector_steps", "transitions", "verdict", "decision", "retained")
    metrics = ("seed", "configuration", "starts", "episodes", "unfinished", "successes", "failures",
               "timeouts", "success_rate", "failure_rate", "system", "raw_count", "raw_fraction",
               "correction_fraction", "applied_violations", "linear", "angular", "yaw", "seconds")
    with (root / filename).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + metrics + ("evaluation_transitions",))
        writer.writeheader()
        for block in state["blocks"]:
            for role, pair in block["pairs"].items():
                policy = _policy(block, role)
                progress = policy.pop("progress")
                tail = block["train"]["progress"]["transitions"] - progress["transitions"]
                for receipt in pair:
                    writer.writerow(dict(policy, **progress, policy_spent=block["spent_transitions"] - tail,
                                         decision_spent=block["spent_transitions"], decision=block["decision"],
                                         verdict=block["verdicts"].get(role),
                                         retained=block.get("selected", {}).get("role") == role,
                                         evaluation_transitions=receipt["transitions"],
                                         **{k: receipt[k] for k in metrics}))
