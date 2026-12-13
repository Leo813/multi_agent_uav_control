"""Managed artifacts and optional scalar sinks; no learning-state mutations."""

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import uuid


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def tensorboard_writer():
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise ValueError("TensorBoard requested but unavailable; use a prepared environment "
                         "with the optional 'tensorboard' project dependency, or --no-tensorboard") from error
    return SummaryWriter


def scalar_metrics(record):
    """One physical transition counter; episodes remain per agent (never summed)."""
    progress_names = {"updates": "updates", "vector_steps": "vector_steps",
                      "transitions": "system_transitions"}
    result = {f"progress/{progress_names[k]}": v for k, v in record["progress"].items()}
    for agent, metrics in record["optimization"].items():
        result.update({f"optimizer/{agent}/{k}": v for k, v in metrics.items()})
    names = {"episodes": "completed", "mean_reward": "return_mean", "mean_length": "length_mean"}
    for agent, metrics in record["rollout"].items():
        result.update({f"episode/{agent}/{names[k]}": v for k, v in metrics.items() if v is not None})
    result.update({f"timing/{k}": v for k, v in record.get("timing", {}).items()})
    result.update(record.get("diagnostics", {}))
    return result


def run_metadata(args, cfg, learner):
    from dataclasses import asdict
    from .tasks._actuation import YAW_INERTIA
    import torch
    root = Path(__file__).resolve().parent.parent
    git = {"revision": None, "dirty": None}
    try:
        def command(*parts):
            return subprocess.check_output(["git", "-C", str(root), *parts], text=True,
                                           stderr=subprocess.DEVNULL, timeout=5).strip()
        git = {"revision": command("rev-parse", "HEAD"),
               "dirty": bool(command("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        pass
    versions = {}
    versions["python"] = platform.python_version()
    for name in ("multi-agent-uav-control", "torch", "isaaclab", "isaacsim", "gymnasium", "tensorboard"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    source_paths = sorted((root / "uav_control" / "tasks").glob("*.py"))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    semantics = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    gpu = None
    if learner.device.type == "cuda":
        props = torch.cuda.get_device_properties(learner.device)
        gpu = {"name": props.name, "total_memory_bytes": props.total_memory}
    dt = getattr(cfg.sim, "dt", None)
    step_dt = dt * cfg.decimation if dt is not None and hasattr(cfg, "decimation") else None
    return dict(git=git, versions=versions, device=str(learner.device), gpu=gpu,
                control=asdict(cfg.control), control_dt=step_dt, yaw_inertia=YAW_INERTIA,
                scenario=cfg.scenario.to_dict(), wind=cfg.wind.to_dict(),
                goal=asdict(cfg.goal), rewards=asdict(cfg.rewards),
                hover_steps=cfg.goal.required_steps(step_dt) if step_dt is not None else None,
                max_motor_change=cfg.control.motor_force_rate * step_dt if step_dt is not None else None,
                cuda_build=torch.version.cuda, num_envs=getattr(cfg.scene, "num_envs", None),
                physics_dt=getattr(cfg.sim, "dt", None), decimation=getattr(cfg, "decimation", None),
                randomize_initial_age=cfg.randomize_initial_age,
                seed=args.seed, rendering_mode=getattr(args, "rendering_mode", None),
                headless=args.headless, enable_cameras=getattr(args, "enable_cameras", False), mode=args.mode,
                parent_checkpoint=str(args.checkpoint.expanduser().resolve()) if args.checkpoint else None,
                task_semantics={"source_sha256": semantics, "files": hashes},
                log_scope="Project-level update/status records only; simulator stdout/stderr is not captured.")


class RunOutputs:
    def __init__(self, experiment, metadata_record, *, writer_factory=None):
        self.experiment, self.metadata = experiment, metadata_record
        self.runtime = experiment["runtime"]
        self.path = None
        self.writer = None
        self.metrics = self.log = None
        self.resources = ExitStack()
        self.writer_factory = writer_factory
        self.progress = None

    def __enter__(self):
        if not self.runtime["managed_outputs"]:
            return self
        factory = (self.writer_factory or tensorboard_writer()) if self.runtime["tensorboard"] else None
        base = Path(self.runtime["output_dir"]).expanduser() / self.experiment["task"]
        base.mkdir(parents=True, exist_ok=True)
        # UUID uses OS entropy, never Python/torch's learning RNG streams.
        while True:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            candidate = base / f"{self.experiment['task']}-{stamp}-seed{self.runtime['seed']}-{uuid.uuid4().hex[:12]}"
            try:
                candidate.mkdir()
                self.path = candidate
                break
            except FileExistsError:
                continue
        try:
            for name in ("checkpoints", "evaluation", "tensorboard"):
                (self.path / name).mkdir()
            atomic_json(self.path / "config.json", self.experiment)
            atomic_json(self.path / "metadata.json", self.metadata)
            self.metrics = self.resources.enter_context((self.path / "metrics.jsonl").open("x", encoding="utf-8"))
            self.log = self.resources.enter_context((self.path / "training.log").open("x", encoding="utf-8"))
            self.status("running")
            if factory:
                self.writer = factory(log_dir=str(self.path / "tensorboard"))
                self.resources.callback(self.writer.close)
                self.resources.callback(self.writer.flush)
            return self
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def status(self, state, error=None):
        if self.path is not None:
            value = dict(state=state, progress=self.progress, timestamp=datetime.now(timezone.utc).isoformat())
            if error is not None:
                value["error_type"] = type(error).__name__
                value["error"] = str(error)
            atomic_json(self.path / "status.json", value)
            if self.log is not None and not self.log.closed:
                self.log.write(json.dumps(value, allow_nan=False) + "\n")
                self.log.flush()

    def record(self, record):
        self.progress = dict(record["progress"])
        if self.path is None:
            return
        line = json.dumps(record, allow_nan=False) + "\n"
        self.metrics.write(line)
        self.metrics.flush()
        self.log.write(line)
        self.log.flush()
        if self.writer is not None:
            step = record["progress"]["transitions"]
            for name, value in scalar_metrics(record).items():
                self.writer.add_scalar(name, value, step)
            self.writer.flush()

    def checkpoint(self, trainer, *, final=False):
        if self.path is None:
            return
        update = trainer.progress.updates
        interval = self.runtime["checkpoint_interval"]
        if not final and (not interval or update % interval):
            return
        from .checkpoints import save_checkpoint
        name = "final.pt" if final else f"update_{update:06d}.pt"
        save_checkpoint(self.path / "checkpoints" / name, trainer, include_environment=False)
        atomic_json(self.path / "checkpoints" / "latest.json", {"path": name, "updates": update})

    def evaluation(self, result):
        if self.path is not None:
            atomic_json(self.path / "evaluation" / "results.json",
                        dict(result=result, source_checkpoint=self.metadata.get("parent_checkpoint"),
                             seed=self.runtime["seed"], requested_steps=self.runtime["eval_steps"],
                             deterministic=True, configuration=self.experiment))

    def __exit__(self, exc_type, error, traceback):
        try:
            self.status("completed" if error is None else
                        "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed", error)
        finally:
            try:
                self.resources.close()
            except BaseException as cleanup_error:
                self.status("failed", cleanup_error)
                raise
