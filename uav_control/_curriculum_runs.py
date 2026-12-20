"""Run one managed native child at a time and verify its artifacts."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .checkpoints import configuration, load_checkpoint
from .controllers import contract
from .experiment import _pairs
from .launcher import validate_learner
from .run_outputs import atomic_json


def read(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_pairs)
    # Also reject exponent overflow and nonstandard NaN/Infinity tokens.
    json.dumps(data, allow_nan=False)
    return data


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluation_id(config):
    """Bind a receipt to every resolved setting except the per-attempt destination."""
    settings = dict(config, runtime=dict(config["runtime"], output_dir=""))
    return hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checkpoint(task, path, device):
    if not isinstance(device, str):
        raise ValueError("runtime.device must be a string")
    loaded = load_checkpoint(path, device="cpu")
    validate_learner(task, loaded.learner)
    if device.startswith("cuda"):
        import torch
        if not loaded.rng["cuda"] or len(loaded.rng["cuda"]) != torch.cuda.device_count():
            raise ValueError("Checkpoint lacks matching CUDA RNG states for native resume")
    return asdict(loaded.progress), configuration(loaded.learner)


def _require(ok, reason):
    if not ok:
        raise ValueError(f"Invalid curriculum child: {reason}")


def _physical(record, expected, config, meta):
    d = record["diagnostics"]
    n = d["physical/completed_episodes"]
    counts = [d[f"physical/outcome/{key}/count"] for key in ("success", "physical_failure", "timeout_only")]
    _require(d["physical/transitions"] == expected and type(n) is int and n <= expected
             and 0 <= d["physical/navigation/occupancy_fraction"] <= 1
             and all(type(c) is int and c >= 0 for c in counts) and sum(counts) == n, "physical counts")
    c = config["control"]
    if config.get("preset"):
        _require(d["physical/control/applied_violations"] == 0, "applied motor violation")
    low, high = (d["physical/control/applied_motor_force_" + k] for k in ("min", "max"))
    _require(c["min_motor_force"] - 1e-7 <= low <= high <= c["max_motor_force"] + 1e-7, "applied force")
    if expected > d["physical/navigation/starts"]:
        _require(0 <= d["physical/control/applied_motor_change_abs_max"] <= meta["max_motor_change"] + 1e-7,
                 "applied force change")
    required = ["navigation/distance_mean", "navigation/hover_seconds_max", "flight/angular_speed_mean",
                "flight/angular_speed_rms", "flight/yaw_rate_abs_mean", "system_reward/mean",
                "system_reward/reconstruction_error_max", "termination/excessive_motor_force/count",
                "termination/motor_force_change/count", "termination/" +
                ("negative_motor_force" if c["min_motor_force"] == 0 else "below_min_motor_force") + "/count"]
    if n:
        required.append("system_reward/episode_return_mean")
    if d["physical/navigation/occupancy_fraction"]:
        required.extend(("flight/in_goal/linear_speed_mean", "flight/in_goal/angular_speed_mean"))
    _require(all(math.isfinite(d["physical/" + key]) for key in required), "missing physical diagnostics")
    return dict(episodes=n, successes=counts[0], failures=counts[1], timeouts=counts[2],
                success_rate=counts[0] / n if n else None, failure_rate=counts[1] / n if n else None)


def _saved_policy(path, config, expected):
    actual, learning = checkpoint(config["task"], path, config["runtime"]["device"])
    _require(actual == expected, "checkpoint counters")
    _require(learning.get("preset") == config.get("preset"), "checkpoint preset")
    _require(all(json.loads(json.dumps(learning[k])) == config[k] for k in ("networks", "learners")),
             "checkpoint learning configuration")
    return dict(progress=actual, checkpoint=str(path), sha256=digest(path)), learning


def _recovery_policy(run, config, expected, *, final=False):
    name = "final.pt" if final else f"update_{expected['updates']:06d}.pt"
    path = run / "checkpoints" / name
    _require(path.resolve() == path, "checkpoint outside producing run")
    policy, learning = _saved_policy(path, config, expected)
    control = {k: v for k, v in config["control"].items() if k != "request_violation_mode"}
    _require(learning["task"] == config["task"] and learning["rewards"] == config["rewards"]
             and learning["control"] == control, "checkpoint controller, reward or control")
    return policy


def _flight_counts(d, count, limit):
    starts = d["physical/navigation/starts"]
    total = d["physical/system_reward/episode_return_sum"]
    _require(type(d["physical/control/applied_violations"]) is int, "invalid applied motor evidence")
    _require(type(starts) is int and 0 <= starts <= limit and type(total) in (int, float)
             and math.isfinite(total) and (math.isclose(total / count, d["physical/system_reward/episode_return_mean"])
                                           if count else total == 0), "starts or system episode returns")
    return starts


def _verify(folder, mode, config, parent, progress, *, recovery=False):
    task, rt = config["task"], config["runtime"]
    run, = (folder / task).iterdir()
    status, meta = read(run / "status.json"), read(run / "metadata.json")
    _require(status["state"] == "completed" and meta["mode"] == mode, "status or mode")
    _require(read(run / "config.json") == config and meta["parent_checkpoint"] == parent,
             "configuration or checkpoint lineage")
    _require(meta["headless"] and meta["num_envs"] == rt["num_envs"] and meta["seed"] == rt["seed"]
             and all(meta[k] == config[k] for k in ("scenario", "wind", "goal", "rewards", "control")), "metadata")
    result = dict(run=str(run), parent=parent)
    if recovery:
        _require(run.resolve() == run and meta["randomize_initial_age"] is False
                 and meta["control_dt"] == .02 and meta["physics_dt"] == .01
                 and meta["hover_steps"] == 150 and meta["max_motor_change"] == .1, "mission settings")
        result["configuration"] = evaluation_id(config)
    if config.get("preset"):
        _require(meta["comparison"] == contract(task), "comparison features or reward routing")
    if mode == "evaluate":
        data = read(run / "evaluation" / "results.json")
        metrics = data["result"]
        steps = rt["eval_steps"]
        _require(data["configuration"] == config and data["source_checkpoint"] == parent
                 and data["deterministic"] is True and data["seed"] == rt["seed"]
                 and data["requested_steps"] == metrics["vector_steps"] == steps
                 and metrics["transitions"] == steps * rt["num_envs"], "evaluation provenance or counters")
        if config.get("preset"):
            d = metrics["diagnostics"]
            result.update(sha256=digest(parent), configuration=evaluation_id(config), deterministic=True,
                          applied_violations=d["physical/control/applied_violations"],
                          unfinished=d["physical/navigation/starts"] - d["physical/completed_episodes"],
                          raw_fraction=d["physical/request/any/fraction"],
                          angular=d.get("physical/flight/in_goal/angular_speed_mean"),
                          system=d.get("physical/system_reward/episode_return_mean"))
            if recovery:
                starts = _flight_counts(d, d["physical/completed_episodes"], metrics["transitions"])
                raw = d["physical/request/any/count"]
                _require(starts >= rt["num_envs"] and 0 <= result["unfinished"] <= rt["num_envs"]
                         and type(raw) is int and 0 <= raw <= metrics["transitions"]
                         and result["raw_fraction"] == raw / metrics["transitions"]
                         and 0 <= d["physical/control/bounded_fraction"] <= 1, "evaluation flights or interventions")
                result.update(starts=starts, raw_count=raw, correction_fraction=d["physical/control/bounded_fraction"],
                              linear=d.get("physical/flight/in_goal/linear_speed_mean"),
                              yaw=d.get("physical/flight/in_goal/yaw_rate_abs_mean"))
        return dict(result, transitions=metrics["transitions"], seed=rt["seed"],
                    **_physical(metrics, metrics["transitions"], config, meta))

    horizon = next(iter(config["learners"].values()))["horizon"]
    stride = horizon * rt["num_envs"]
    expected = progress.copy()
    starts = completed = 0
    saves = []
    with (run / "metrics.jsonl").open(encoding="utf-8") as stream:
        for update in range(1, rt["updates"] + 1):
            row = json.loads(stream.readline(), object_pairs_hook=_pairs if recovery else None)
            json.dumps(row, allow_nan=False)
            expected["updates"] += 1
            expected["vector_steps"] += horizon
            expected["transitions"] += stride
            _require(row["progress"] == expected, "update counters")
            counts = _physical(row, stride, config, meta)
            if recovery:
                starts += _flight_counts(row["diagnostics"], counts["episodes"], stride)
                completed += counts["episodes"]
                _require(starts >= rt["num_envs"] and 0 <= starts - completed <= rt["num_envs"],
                         "inconsistent cumulative flight counts")
                if update < rt["updates"] and update % rt["checkpoint_interval"] == 0:
                    saves.append(_recovery_policy(run, config, expected.copy()))
            if config.get("preset"):
                c = next(iter(config["learners"].values()))
                for key in contract(task)["critics"]:
                    report = row["optimization"]["critic_" + key]
                    _require(report["optimizer_steps"] == c["learning_epochs"] * c["mini_batches"]
                             and report["learning_rate"] == c["learning_rate"], "critic schedule")
            for agent in config["learners"]:
                stats = row["rollout"][agent]
                _require(math.isfinite(row["optimization"][agent]["total_loss"])
                         and stats["episodes"] == counts["episodes"]
                         and (not stats["episodes"] or math.isfinite(stats["mean_reward"])), "training metrics")
        _require(not stream.read().strip(), "extra updates")
    _require(expected == status["progress"], "final checkpoint counters")
    if recovery:
        _require(len(saves) == 3, "expected three periodic candidates")
        final = _recovery_policy(run, config, expected, final=True)
        return dict(result, **final, saves=saves, metrics_sha256=digest(run / "metrics.jsonl"),
                    starts=starts, completed=completed, unfinished=starts - completed)
    final, _ = _saved_policy(run / "checkpoints" / "final.pt", config, expected)
    return dict(result, **final)


def _artifacts(folder, config, mode, parent, progress):
    """Seal the files of a successful process before publishing its exit receipt."""
    run, = (folder / config["task"]).iterdir()
    paths = [folder / name for name in ("input.json", "command.json")]
    if parent:
        paths.append(folder / "source.json")
    paths.extend(run / name for name in ("metadata.json", "config.json", "status.json"))
    if mode == "train":
        paths.extend([run / "metrics.jsonl", run / "checkpoints/final.pt"])
        interval = config["runtime"]["checkpoint_interval"]
        for quarter in (1, 2, 3):
            update = progress["updates"] + quarter * interval
            paths.append(run / "checkpoints" / f"update_{update:06d}.pt")
    else:
        paths.append(run / "evaluation/results.json")
    _require(all(p.resolve() == p for p in paths), "redirected child evidence")
    return {p.relative_to(folder).as_posix(): digest(p) for p in paths}


def child(root, block, mode, experiment, state, *, role=None, verify_only=False):
    """Unique attempts preserve failures. Reuse a successful receipt after a parent interruption."""
    parent = state["checkpoint"]
    if parent:
        _require(digest(parent) == state["sha256"], "source checkpoint changed")
    suffix = str(experiment["runtime"]["seed"]) if mode == "evaluate" and experiment.get("preset") else ""
    kind = "f" if role == "fallback" else mode[0]
    base = root / "children" / f"{block:06d}-{kind}{suffix}"
    if not verify_only:
        base.mkdir(parents=True, exist_ok=True)
    attempts = sorted(base.iterdir(), key=lambda path: int(path.name))
    if role:
        _require(not attempts or attempts == [base / "1"], "ambiguous recovery attempts")
    last = attempts[-1] if attempts else None
    reuse = last and (last / "exit.json").exists() and not (last / "rejected.json").exists()
    if reuse:
        receipt = read(last / "exit.json")
        reuse = receipt["code"] == 0
    folder = last if reuse else base / str(len(attempts) + 1)
    runtime = dict(experiment["runtime"], output_dir=str(folder))
    if parent:
        runtime["randomize_initial_age"] = False
    config = dict(experiment, runtime=runtime)
    if verify_only:
        _require(reuse, "missing committed receipt")
    if experiment.get("preset") and last:
        _require(reuse, "ambiguous comparison attempt, inspect artifacts before resuming")
        _require(read(folder / "input.json") == config, "stale comparison request")
        if parent:
            _require(read(folder / "source.json") == {"sha256": state["sha256"]}, "stale checkpoint receipt")
    source = folder / "input.json"
    command = [sys.executable, "-B", "-u", "-m", "uav_control.launcher", "--headless",
               "--task", config["task"], "--mode", mode, "--config", str(source)]
    if parent:
        command.extend(["--checkpoint", parent])
    if not reuse:
        folder.mkdir()
        atomic_json(source, config)
        if parent and experiment.get("preset"):
            atomic_json(folder / "source.json", {"sha256": state["sha256"]})
        atomic_json(folder / "command.json", command)
        print(f"{mode} block {block} in {folder}", flush=True)
        start = time.monotonic()
        with (folder / "stdout.log").open("wb") as out, (folder / "stderr.log").open("wb") as err:
            proc = subprocess.run(command, stdout=out, stderr=err)
        receipt = dict(code=proc.returncode, seconds=time.monotonic() - start)
        if role and proc.returncode == 0:
            receipt.update(role=role, artifacts=_artifacts(folder, config, mode, parent, state["progress"]))
        atomic_json(folder / "exit.json", receipt)
        if proc.returncode:
            raise RuntimeError(f"{mode} exited {proc.returncode}, see {folder}")
    if parent:
        _require(digest(parent) == state["sha256"], "child modified its source checkpoint")
    try:
        if role:
            _require(type(receipt["code"]) is int and receipt["role"] == role and type(receipt["seconds"]) in (int, float)
                     and math.isfinite(receipt["seconds"]) and receipt["seconds"] >= 0
                     and read(source) == config and read(folder / "command.json") == command
                     and (not parent or read(folder / "source.json") == {"sha256": state["sha256"]})
                     and receipt["artifacts"] == _artifacts(folder, config, mode, parent, state["progress"]),
                     "changed recovery evidence or role")
            result = _verify(folder, mode, config, parent, state["progress"], recovery=True)
            result.update(role=role, receipt_sha256=digest(folder / "exit.json"))
        else:
            result = _verify(folder, mode, config, parent, state["progress"])
    except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
        if not verify_only:
            atomic_json(folder / "rejected.json", {"error": str(error)})
        raise
    return dict(result, seconds=receipt["seconds"])
