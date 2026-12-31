"""Optional, checkpoint-based native curriculum. Run with python -m uav_control.curriculum."""

import argparse
from collections import deque
from contextlib import contextmanager
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path

from . import _recovery
from ._curriculum_runs import checkpoint, child, digest, evaluation_id, read
from .controllers import A_PRESETS, HOLD_RADIUS, PRESET
from .experiment import _object, resolve
from .run_outputs import atomic_json
from .training import Progress


def _fields(obj, label, required, optional=""):
    _object(obj, (required + " " + optional).split(), label)
    missing = set(required.split()) - obj.keys()
    if missing:
        raise ValueError(f"Missing {label} fields: {sorted(missing)}")


def _integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Curriculum name and stage ids must be nonempty strings")
    return value


def _gate(gate):
    _fields(gate, "gate", "min_success_rate max_failure_rate min_episodes consecutive")
    for key in ("min_success_rate", "max_failure_rate"):
        if type(gate[key]) not in (int, float) or not 0 <= gate[key] <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
    for key in ("min_episodes", "consecutive"):
        _integer(gate[key], key)


def resolve_curriculum(document, starting=None):
    """Validate every training and evaluation configuration before starting Kit."""
    _fields(document, "curriculum", "name task mode common stages", "moving_window retrospective")
    name = _name(document["name"])
    task, mode = document["task"], document["mode"]
    paired = mode == "strict_pair"
    if "retrospective" in document and (document["retrospective"] != "v1" or not paired):
        raise ValueError("retrospective v1 requires strict_pair")
    if mode not in ("fixed", "hybrid", "strict_pair"):
        raise ValueError("mode must be fixed, hybrid or strict_pair")
    if not isinstance(document["stages"], list) or not document["stages"]:
        raise ValueError("stages must be a nonempty array")
    common = document["common"]
    _fields(common, "common", "runtime", "preset scenario wind control goal rewards networks learners")
    standalone = "{} requires the standalone launcher and cannot run in a curriculum"
    if common.get("preset") in A_PRESETS:
        raise ValueError(standalone.format(common["preset"]))
    overrides = dict(headless=True, physical_diagnostics=True, managed_outputs=True)
    _fields(common["runtime"], "common.runtime", "num_envs",
            "device seed rendering_mode checkpoint_interval tensorboard randomize_initial_age "
            "headless physical_diagnostics managed_outputs")
    _integer(common["runtime"]["num_envs"], "num_envs")
    for field in overrides:
        if common["runtime"].get(field, True) is not True:
            raise ValueError(f"Curricula require runtime.{field} = true")
    initial, learning = asdict(Progress()), None
    if starting:
        initial, learning = checkpoint(task, starting, common["runtime"].get("device", "cuda:0"))
        if learning.get("preset") in A_PRESETS:
            raise ValueError(standalone.format(learning["preset"]))
    if paired and (common.get("preset") != PRESET or starting or len(document["stages"]) != 4):
        raise ValueError("strict_pair requires four fresh comparison stages")
    base = resolve(task, common, overrides, learning)
    if base.get("preset") in A_PRESETS:
        raise ValueError(standalone.format(base["preset"]))
    if base.get("preset") and (starting or base["goal"]["radius"] != HOLD_RADIUS):
        raise ValueError("Comparison curricula start fresh and use the training hold")
    horizon = next(iter(base["learners"].values()))["horizon"]
    stride = base["runtime"]["num_envs"] * horizon
    stages = []
    ids = set()
    for stage in document["stages"]:
        _fields(stage, "stage", "id block_transitions max_transitions",
                "scenario wind min_transitions evaluation gate pause_after")
        key = _name(stage["id"])
        if key in ids:
            raise ValueError(f"Duplicate stage id: {key}")
        ids.add(key)
        block = _integer(stage["block_transitions"], "block_transitions")
        limit = _integer(stage["max_transitions"], "max_transitions")
        minimum = _integer(stage.get("min_transitions", 0), "min_transitions", 0)
        if block % stride or minimum % block or limit % block or minimum > limit:
            raise ValueError(f"{key}: budgets must be ordered whole blocks of complete {stride}-transition updates")
        if type(stage.get("pause_after", False)) is not bool:
            raise ValueError("pause_after must be boolean")
        if paired:
            if "gate" in stage or minimum or "evaluation" not in stage:
                raise ValueError("strict_pair uses both seeds at every block without a legacy gate")
        elif mode == "hybrid":
            _gate(stage.get("gate"))
            if "evaluation" not in stage:
                raise ValueError("Hybrid stages require evaluation")
        elif "gate" in stage:
            raise ValueError("Fixed stages cannot specify a mastery gate")
        settings = dict(common)
        if "scenario" in stage:
            settings["scenario"] = stage["scenario"]
        if "wind" in stage:
            if not isinstance(stage["wind"], dict):
                raise ValueError("stage.wind must be an object")
            settings["wind"] = {"force_observation_std": base["wind"]["force_observation_std"], **stage["wind"]}
        train = resolve(task, settings, dict(overrides, updates=block // stride), learning)
        if train["wind"]["force_observation_std"] != base["wind"]["force_observation_std"]:
            raise ValueError("Observation noise must stay constant across stages")
        evaluation, interval = None, None
        if paired:
            ev = stage["evaluation"]
            if (ev != dict(seeds=[0, 1], num_envs=64, steps=1000)
                    or any(type(v) is not int for v in [*ev["seeds"], ev["num_envs"], ev["steps"]])):
                raise ValueError("strict_pair requires seeds 0 and 1 at 64 x 1000")
            if train["control"]["request_violation_mode"] != "recovery":
                raise ValueError("Comparison training requires recovery mode")
            interval = block
            settings["control"] = dict(train["control"], request_violation_mode="strict")
            evaluation = [resolve(task, settings, dict(overrides, updates=0, num_envs=64, seed=seed,
                                                       eval_steps=1000, randomize_initial_age=False, tensorboard=False))
                          for seed in ev["seeds"]]
            stage = dict(stage, success_percent=95 if len(stages) == 3 else 85)
        elif "evaluation" in stage:
            ev = stage["evaluation"]
            _fields(ev, "evaluation", "every_blocks num_envs steps seed")
            interval = block * _integer(ev["every_blocks"], "every_blocks")
            if limit % interval:
                raise ValueError("Maximum budget must end on an evaluation interval")
            runtime = dict(overrides, updates=0, num_envs=_integer(ev["num_envs"], "evaluation.num_envs"),
                           seed=ev["seed"], eval_steps=ev["steps"], randomize_initial_age=False, tensorboard=False)
            evaluation = resolve(task, settings, runtime, learning)
        stages.append(dict(stage, min_transitions=minimum, train=train, evaluate=evaluation, interval=interval))
    plan = dict(name=name, task=task, mode=mode, stages=stages, initial=initial, transitions_per_update=stride,
                moving_window=_integer(document.get("moving_window", 10), "moving_window"))
    if "retrospective" in document:
        plan["retrospective"] = _recovery.settings(plan)
    return json.loads(json.dumps(plan, allow_nan=False))


def decision(stage, local, limit, streak, evaluation):
    """Return action, reason and streak. Only eligible evaluations count toward mastery."""
    if "gate" not in stage:
        return ("advance", "scheduled budget completed", 0) if local == limit else ("continue", "scheduled", 0)
    if evaluation is None:
        return "continue", "between evaluations", streak
    gate = stage["gate"]
    if local < stage["min_transitions"]:
        reason = "below minimum budget"
    elif evaluation["episodes"] < gate["min_episodes"]:
        reason = "insufficient completed episodes"
    elif evaluation["success_rate"] < gate["min_success_rate"]:
        reason = "success rate below minimum"
    elif evaluation["failure_rate"] > gate["max_failure_rate"]:
        reason = "physical failure rate above maximum"
    else:
        streak += 1
        if streak >= gate["consecutive"]:
            return "advance", "hybrid criteria satisfied", streak
        return ("budget_exhausted" if local == limit else "continue"), "satisfactory, streak incomplete", streak
    return ("budget_exhausted" if local == limit else "continue"), reason, 0


def paired_decision(stage, local, limit, checkpoint_hash, results):
    """A single frozen checkpoint must qualify separately on both seeds."""
    threshold = stage["success_percent"]
    if not checkpoint_hash or len(results) != 2 or len(stage["evaluate"]) != 2:
        raise ValueError("Missing strict pair")
    qualifies = True
    for seed, (cfg, r) in enumerate(zip(stage["evaluate"], results)):
        if (cfg["control"]["request_violation_mode"] != "strict" or cfg["goal"]["radius"] != HOLD_RADIUS
                or cfg["runtime"]["seed"] != seed or r["seed"] != seed or r["sha256"] != checkpoint_hash
                or r["configuration"] != evaluation_id(cfg) or r["deterministic"] is not True
                or r["transitions"] != 64000 or r["applied_violations"] != 0):
            raise ValueError("Stale, unsafe or incompatible strict evaluation")
        n = r["episodes"]
        counts = [r[k] for k in ("successes", "failures", "timeouts")]
        if any(type(v) is not int or v < 0 for v in [n, *counts]) or sum(counts) != n or n > 64000:
            raise ValueError("Invalid strict episode counts")
        qualifies &= n >= 64 and 100 * counts[0] >= threshold * n and 100 * counts[1] <= (100 - threshold) * n
    if qualifies:
        return "advance", "both strict seeds qualified", 1
    return ("budget_exhausted" if local == limit else "continue"), "strict pair missed", 0


def _pair_rank(results):
    if all(r["episodes"] >= 64 for r in results):
        return [min(r["successes"] / r["episodes"] for r in results), -max(r["raw_fraction"] for r in results),
                -max(r["angular"] if r["angular"] is not None else 1e30 for r in results),
                min(r["system"] for r in results)]


def _strict_pair(root, state, current, stage, limit):
    results = current.setdefault("seeds", [])
    parent = current["train"]
    if (state["sha256"] != parent["sha256"] or state["checkpoint"] != parent["checkpoint"]
            or state["progress"] != parent["progress"] or len(results) > 2):
        raise ValueError("Inconsistent pending comparison block")
    for seed, config in enumerate(stage["evaluate"]):
        # Existing requests are reverified by child() without dispatching a process.
        if seed < len(results):
            receipt = results[seed]
            if (not Path(receipt["run"]).is_dir() or receipt["configuration"] != evaluation_id(config)
                    or receipt["sha256"] != state["sha256"]):
                raise ValueError("Missing or stale committed seed")
        result = child(root, len(state["blocks"]), "evaluate", config, state)
        if seed < len(results):
            if results[seed] != result:
                raise ValueError("Changed strict receipt")
            continue
        results.append(result)
        state["evaluation_transitions"] += result["transitions"]
        state["evaluation_seconds"] += result["seconds"]
        atomic_json(root / "state.json", state)
    outcome = paired_decision(stage, state["stage_transitions"], limit, state["sha256"], results)
    rank = _pair_rank(results)
    if rank:
        best = state.setdefault("best", {})
        if stage["id"] not in best or rank > best[stage["id"]]["rank"]:
            best[stage["id"]] = dict(rank=rank, checkpoint=parent["checkpoint"], sha256=parent["sha256"],
                                     transitions=parent["progress"]["transitions"])
    state.setdefault("last", {})[stage["id"]] = dict(checkpoint=parent["checkpoint"], sha256=parent["sha256"])
    return outcome


def _block(root, plan, state):
    if "retrospective" in plan:
        _recovery.advance(root, plan, state, paired_decision, _pair_rank)
        atomic_json(root / "state.json", state)
        return
    index = state["stage_index"]
    stage = plan["stages"][index]
    blocks = state["blocks"]
    if not blocks or blocks[-1]["decision"] != "pending":
        train = child(root, len(blocks) + 1, "train", stage["train"], state)
        state.update(progress=train["progress"], checkpoint=train["checkpoint"], sha256=train["sha256"])
        state["training_seconds"] += train["seconds"]
        state["stage_transitions"] += stage["block_transitions"]
        blocks.append(dict(stage=stage["id"], stage_transitions=state["stage_transitions"],
                           train=train, decision="pending"))
        # Commit learning independently of the evaluation and the gate.
        atomic_json(root / "state.json", state)

    current = blocks[-1]
    local = state["stage_transitions"]
    evaluation = None
    if plan["mode"] == "strict_pair":
        action, reason, streak = _strict_pair(root, state, current, stage, state["limits"][index])
    else:
        if stage["interval"] and local % stage["interval"] == 0:
            evaluation = child(root, len(blocks), "evaluate", stage["evaluate"], state)
            state["evaluation_transitions"] += evaluation["transitions"]
            state["evaluation_seconds"] += evaluation["seconds"]
        action, reason, streak = decision(stage, local, state["limits"][index], state["streak"], evaluation)
    current.update(decision=action, reason=reason, evaluation=evaluation, streak=streak)
    state["streak"] = streak
    if action == "budget_exhausted":
        state["status"] = action
        current["reason"] = "stage not mastered: " + reason
    elif action == "advance":
        state.update(stage_index=index + 1, stage_transitions=0, streak=0)
        if index + 1 == len(plan["stages"]):
            state["status"] = "completed"
        elif stage.get("pause_after"):
            state["status"] = "paused"
    atomic_json(root / "state.json", state)
    print(f"{stage['id']} at {local}: {action} ({reason})", flush=True)


def curves(root, state, window, *, filename="curves.csv"):
    """Regenerate a derived CSV from immutable child JSONL, never from simulator data."""
    recovery = "spent_transitions" in state
    if recovery:
        _recovery.evaluations(root, state, "evaluations.csv" if filename == "curves.csv" else "snapshot-evaluations.csv")
    previous = None
    with (root / filename).open("w", newline="", encoding="utf-8") as stream:
        for block in state["blocks"]:
            stage_start = block["stage"] != previous
            if stage_start:
                recent = deque(maxlen=window)
                previous = block["stage"]
            training = block["train"]
            if recovery and digest(Path(training["run"]) / "metrics.jsonl") != training["metrics_sha256"]:
                raise ValueError("Changed curve metrics")
            offset = training["progress"]["transitions"] - block["stage_transitions"]
            with (Path(training["run"]) / "metrics.jsonl").open(encoding="utf-8") as metrics:
                for line in metrics:
                    row = json.loads(line)
                    d, progress = row["diagnostics"], row["progress"]
                    values = dict(system=d.get("physical/system_reward/episode_return_mean"))
                    values.update({a: m["mean_reward"] for a, m in row["rollout"].items()})
                    count = d["physical/completed_episodes"]
                    if recovery and count:
                        values["system"] = d["physical/system_reward/episode_return_sum"] / count
                    recent.append((count, values))
                    total = sum(n for n, _ in recent)
                    result = dict(stage=previous, **progress, stage_transitions=progress["transitions"] - offset,
                                  episodes=count, window_episodes=total, occupancy=d["physical/navigation/occupancy_fraction"],
                                  distance=d["physical/navigation/distance_mean"])
                    if recovery:
                        selected = block.get("selected")
                        result.update(block=block["number"], stage_start=stage_start,
                                      spent_transitions=block["spent_transitions"] - training["progress"]["transitions"]
                                      + progress["transitions"],
                                      discarded=progress["transitions"] > selected["progress"]["transitions"]
                                      if selected else None)
                        stage_start = False
                    for key, value in values.items():
                        result[key + "_return"] = value
                        result[key + "_moving"] = sum(n * v[key] for n, v in recent if n) / total if total else None
                    evaluation = block.get("evaluation") if progress == training["progress"] else None
                    for key in ("episodes", "success_rate", "failure_rate"):
                        result["eval_" + key] = evaluation[key] if evaluation else None
                        if "seeds" in block:
                            for seed in (0, 1):
                                receipts = block["seeds"]
                                result[f"seed{seed}_{key}"] = (receipts[seed][key] if seed < len(receipts)
                                                              and progress == training["progress"] else None)
                    if stream.tell() == 0:
                        writer = csv.DictWriter(stream, fieldnames=list(result))
                        writer.writeheader()
                    writer.writerow(result)


@contextmanager
def _exclusive(root):
    """Process-scoped single-writer lock, released by the OS on exit."""
    with (root / "run.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _initial(plan, starting=None):
    sha = digest(starting) if starting else None
    return dict(status="running", starting=starting, starting_sha256=sha,
                checkpoint=starting, sha256=sha,
                stage_index=0, stage_transitions=0, streak=0, progress=plan["initial"], blocks=[],
                limits=[s["max_transitions"] for s in plan["stages"]], extensions=[],
                evaluation_transitions=0, training_seconds=0., evaluation_seconds=0.)


def _resume(root, document, extend_to):
    if read(root / "curriculum.json") != document:
        raise ValueError("Curriculum configuration changed")
    state = read(root / "state.json")
    if state["starting"] and digest(state["starting"]) != state["starting_sha256"]:
        raise ValueError("Starting checkpoint changed")
    plan = resolve_curriculum(document, state["starting"])
    if plan != read(root / "resolved.json"):
        raise ValueError("Resolved curriculum changed")
    if state["checkpoint"] and digest(state["checkpoint"]) != state["sha256"]:
        raise ValueError("Recorded checkpoint changed")
    if "retrospective" in plan:
        if extend_to is not None:
            raise ValueError("Retrospective v1 uses fixed stage ceilings")
        _recovery.revalidate(root, plan, state, _initial(plan), paired_decision, _pair_rank)
    if extend_to is not None:
        index = state["stage_index"]
        if state["status"] != "budget_exhausted":
            raise ValueError("Only a budget_exhausted stage can be extended")
        old = state["limits"][index]
        if _integer(extend_to, "extend_to") <= old or extend_to % plan["stages"][index]["interval"]:
            raise ValueError("New stage limit must be larger and end on an evaluation interval")
        state["extensions"].append(dict(stage_index=index, previous=old, limit=extend_to))
        state["limits"][index] = extend_to
        state["status"] = "running"
    return plan, state


def run(config, root, *, resume=False, starting=None, extend_to=None):
    """Run to completion, a requested review boundary, or hybrid budget exhaustion."""
    document = read(Path(config))
    root = Path(root).resolve()
    if resume:
        if starting is not None:
            raise ValueError("Recovery uses the recorded checkpoint")
    else:
        if extend_to is not None:
            raise ValueError("Budget extension requires --resume")
        if starting is not None:
            starting = str(Path(starting).expanduser().resolve())
        plan = resolve_curriculum(document, starting)
        state = _initial(plan, starting)
        if "retrospective" in plan:
            _recovery.initialize(state, plan)
        root.mkdir(parents=True)
    with _exclusive(root):
        if resume:
            plan, state = _resume(root, document, extend_to)
        else:
            atomic_json(root / "curriculum.json", document)
            atomic_json(root / "resolved.json", plan)
        if state["status"] not in ("completed", "budget_exhausted"):
            state["status"] = "running"
            state.pop("error", None)
            atomic_json(root / "state.json", state)
            try:
                while state["status"] == "running":
                    _block(root, plan, state)
            except BaseException as error:
                # Never save partially mutated counters from an uncommitted operation.
                state = read(root / "state.json")
                if state["status"] == "running":
                    state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                 error=f"{type(error).__name__}: {error}")
                    if "retrospective" in plan:
                        state["interruptions"].append(dict(event=state["events"], phase=state["phase"],
                                                           error=state["error"]))
                    atomic_json(root / "state.json", state)
                raise
        curves(root, state, plan["moving_window"])
        summary = {k: v for k, v in state.items() if k != "blocks"}
        summary.update(name=plan["name"], task=plan["task"], mode=plan["mode"], blocks=len(state["blocks"]),
                       stage_totals={b["stage"]: b["stage_transitions"] for b in state["blocks"]},
                       last_decision=state["blocks"][-1]["reason"])
        if "retrospective" in plan:
            summary["flights"] = [dict(block=b["number"], stage=b["stage"], discarded=b["discarded_transitions"],
                                       **{k: b["train"][k] for k in ("starts", "completed", "unfinished")})
                                  for b in state["blocks"]]
        atomic_json(root / "summary.json", summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True, help="New directory, or previous run with --resume")
    parser.add_argument("--checkpoint", type=Path, help="Trusted starting learner for a new curriculum")
    parser.add_argument("--resume", action="store_true", help="Resume the saved curriculum at a block boundary")
    parser.add_argument("--extend-to", type=int, help="Explicit new total stage budget after hybrid exhaustion")
    parser.add_argument("--curves-only", action="store_true", help="Export a read-only snapshot to snapshot.csv")
    args = parser.parse_args(argv)
    try:
        if args.curves_only:
            if args.resume or args.checkpoint or args.extend_to is not None:
                parser.error("--curves-only cannot launch or resume training")
            if read(args.config) != read(args.run_dir / "curriculum.json"):
                parser.error("Curriculum configuration changed")
            state = read(args.run_dir / "state.json")
            plan = read(args.run_dir / "resolved.json")
            if "retrospective" in plan or "retrospective" in read(args.config):
                if plan != resolve_curriculum(read(args.config)):
                    raise ValueError("Resolved curriculum changed")
                _recovery.revalidate(args.run_dir.resolve(), plan, state, _initial(plan), paired_decision, _pair_rank)
            curves(args.run_dir, state, plan["moving_window"], filename="snapshot.csv")
            return
        result = run(args.config, args.run_dir, resume=args.resume, starting=args.checkpoint, extend_to=args.extend_to)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
