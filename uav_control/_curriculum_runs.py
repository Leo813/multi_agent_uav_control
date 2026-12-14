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


def _verify(folder, mode, config, parent, progress):
    task, rt = config["task"], config["runtime"]
    run, = (folder / task).iterdir()
    status, meta = read(run / "status.json"), read(run / "metadata.json")
    _require(status["state"] == "completed" and meta["mode"] == mode, "status or mode")
    _require(read(run / "config.json") == config and meta["parent_checkpoint"] == parent,
             "configuration or checkpoint lineage")
    _require(meta["headless"] and meta["num_envs"] == rt["num_envs"] and meta["seed"] == rt["seed"]
             and all(meta[k] == config[k] for k in ("scenario", "wind", "goal", "rewards", "control")), "metadata")
    result = dict(run=str(run), parent=parent)
    if mode == "evaluate":
        data = read(run / "evaluation" / "results.json")
        metrics = data["result"]
        steps = rt["eval_steps"]
        _require(data["configuration"] == config and data["source_checkpoint"] == parent
                 and data["deterministic"] is True and data["seed"] == rt["seed"]
                 and data["requested_steps"] == metrics["vector_steps"] == steps
                 and metrics["transitions"] == steps * rt["num_envs"], "evaluation provenance or counters")
        return dict(result, transitions=metrics["transitions"], seed=rt["seed"],
                    **_physical(metrics, metrics["transitions"], config, meta))

    horizon = next(iter(config["learners"].values()))["horizon"]
    stride = horizon * rt["num_envs"]
    expected = progress.copy()
    with (run / "metrics.jsonl").open(encoding="utf-8") as stream:
        for _ in range(rt["updates"]):
            row = json.loads(stream.readline())
            json.dumps(row, allow_nan=False)
            expected["updates"] += 1
            expected["vector_steps"] += horizon
            expected["transitions"] += stride
            _require(row["progress"] == expected, "update counters")
            counts = _physical(row, stride, config, meta)
            for agent in config["learners"]:
                stats = row["rollout"][agent]
                _require(math.isfinite(row["optimization"][agent]["total_loss"])
                         and stats["episodes"] == counts["episodes"]
                         and (not stats["episodes"] or math.isfinite(stats["mean_reward"])), "training metrics")
        _require(not stream.read().strip(), "extra updates")
    path = run / "checkpoints" / "final.pt"
    actual, learning = checkpoint(task, path, rt["device"])
    _require(actual == expected == status["progress"], "final checkpoint counters")
    _require(all(json.loads(json.dumps(learning[k])) == config[k] for k in ("networks", "learners")),
             "checkpoint learning configuration")
    return dict(result, progress=actual, checkpoint=str(path), sha256=digest(path))


def child(root, block, mode, experiment, state):
    """Unique attempts preserve failures. Reuse a successful receipt after a parent interruption."""
    parent = state["checkpoint"]
    if parent:
        _require(digest(parent) == state["sha256"], "source checkpoint changed")
    base = root / "children" / f"{block:06d}-{mode[0]}"
    base.mkdir(parents=True, exist_ok=True)
    attempts = sorted(base.iterdir(), key=lambda path: int(path.name))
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
    if not reuse:
        folder.mkdir()
        source = folder / "input.json"
        atomic_json(source, config)
        command = [sys.executable, "-B", "-u", "-m", "uav_control.launcher", "--headless",
                   "--task", config["task"], "--mode", mode, "--config", str(source)]
        if parent:
            command.extend(["--checkpoint", parent])
        atomic_json(folder / "command.json", command)
        print(f"{mode} block {block} in {folder}", flush=True)
        start = time.monotonic()
        with (folder / "stdout.log").open("wb") as out, (folder / "stderr.log").open("wb") as err:
            proc = subprocess.run(command, stdout=out, stderr=err)
        receipt = dict(code=proc.returncode, seconds=time.monotonic() - start)
        atomic_json(folder / "exit.json", receipt)
        if proc.returncode:
            raise RuntimeError(f"{mode} exited {proc.returncode}, see {folder}")
    if parent:
        _require(digest(parent) == state["sha256"], "child modified its source checkpoint")
    try:
        result = _verify(folder, mode, config, parent, state["progress"])
    except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
        atomic_json(folder / "rejected.json", {"error": str(error)})
        raise
    return dict(result, seconds=receipt["seconds"])
