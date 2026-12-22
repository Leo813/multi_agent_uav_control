"""No simulator. Exercise real plan parsing, phase commits, artifact checks and resume."""

import csv
import json
from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch

from dev.comparison_mock import ComparisonMock
from dev.recovery_plans import plan
from test_workflow import assert_tree_equal
from uav_control import _curriculum_runs as runs, _recovery as recovery, curriculum
from uav_control.checkpoints import load_checkpoint, resume_training
from uav_control.controllers import CONTROLLERS, contract
from uav_control.experiment import resolve
from uav_control.launcher import make_learner
from uav_control.run_outputs import RunOutputs, atomic_json
from uav_control.training import Trainer, seed_everything


@pytest.mark.parametrize("task", CONTROLLERS)
def test_real_plans(task):
    doc = plan(task)
    full = curriculum.resolve_curriculum(doc)
    rule = full["retrospective"]
    stride = full["transitions_per_update"]
    assert rule["window_updates"] * stride == rule["window_transitions"] == 245760
    assert rule["offsets"] == [196608, 393216, 589824]
    assert rule["version"] == "v1" and rule["max_fallbacks"] == 1
    for i, stage in enumerate(full["stages"]):
        rt = stage["train"]["runtime"]
        assert rt["updates"] == 4 * rt["checkpoint_interval"] == (64 if task == "SARL" else 96)
        assert rt["updates"] * stride == stage["block_transitions"] == 786432 == 512 * 1536
        assert stage["max_transitions"] == 786432 * (20 if i == 3 else 10)
        assert stage["success_percent"] == (95 if i == 3 else 85)
        assert rt["headless"] and rt["managed_outputs"] and rt["physical_diagnostics"]
        assert [e["runtime"]["seed"] for e in stage["evaluate"]] == [0, 1]
    assert sum(s["max_transitions"] for s in full["stages"]) == 39321600
    doc.pop("retrospective")
    assert "retrospective" not in curriculum.resolve_curriculum(doc)


@pytest.mark.parametrize("section,key,value", [
    ("", "mode", "fixed"), ("", "retrospective", True), ("", "retrospective", "v2"),
    ("", "retrospective", {"v1": 1}), ("", "moving_window", 22),
    ("common", "preset", "v2"), ("runtime", "checkpoint_interval", 8), ("runtime", "seed", 1),
    ("runtime", "num_envs", 256), ("runtime", "randomize_initial_age", True),
    ("stage", "block_transitions", 491520), ("stage", "max_transitions", 786432),
    ("stage", "wind", {"mode": "zero"}), ("stage", "scenario", {"mode": "fixed"})])
def test_bad_plans(section, key, value):
    doc = plan("SARL")
    {"": doc, "common": doc["common"], "runtime": doc["common"]["runtime"],
     "stage": doc["stages"][-1]}[section][key] = value
    with pytest.raises(ValueError):
        curriculum.resolve_curriculum(doc)


@pytest.mark.parametrize("left,right,reason", [
    ((150, 135, 165), (150, 135, 175), "A"),
    ((150, 134, 165), (150, 135, 175), "low success"),
    ((128, 116, 170), (128, 115, 170), "A"),
    ((127, 115, 170), (129, 116, 170), "insufficient half coverage"),
    ((150, 135, 164.999), (150, 135, 175.001), "unstable return"),
    ((150, 135, 170), (150, 135, 169.99), "low return"),
    ((0, 0, 0), (300, 285, -120), "B"),
    ((0, 0, 0), (300, 284, -120), "low return"),
    ((0, 0, 0), (255, 255, 199), "insufficient completions"),
    ((200, 180, 166), (300, 270, 173), "A"),
])
def test_exact_rules(left, right, reason):
    rule = curriculum.resolve_curriculum(plan("SARL"))["retrospective"]
    rows = [(0, 0, 0)] * 20
    for i, (n, s, mean) in zip((0, 19), (left, right)):
        rows[i] = (n, s, mean * n)
    result = recovery.score(rows, rule)
    assert result["reason"] == reason and result["eligible"] == (reason in ("A", "B"))
    assert result["mean"] == (left[0] * left[2] + right[0] * right[2]) / (left[0] + right[0])
    assert recovery.score(rows[:-1], rule)["reason"] == "incomplete window"


def diagnostics(transitions, starts, n, wins, total):
    values = {"transitions": transitions, "completed_episodes": n, "navigation/starts": starts,
              "navigation/occupancy_fraction": .5, "outcome/success/count": wins,
              "outcome/physical_failure/count": 0, "outcome/timeout_only/count": n - wins,
              "control/applied_motor_force_min": .01, "control/applied_motor_force_max": .15,
              "control/applied_motor_change_abs_max": .05, "control/applied_violations": 0,
              "navigation/distance_mean": .3, "navigation/hover_seconds_max": 3,
              "flight/angular_speed_mean": 2., "flight/angular_speed_rms": 3.,
              "flight/yaw_rate_abs_mean": 1., "system_reward/mean": total / transitions,
              "system_reward/reconstruction_error_max": 0., "termination/excessive_motor_force/count": 0,
              "termination/motor_force_change/count": 0, "termination/negative_motor_force/count": 0,
              "flight/in_goal/linear_speed_mean": .1, "flight/in_goal/angular_speed_mean": 1.,
              "flight/in_goal/yaw_rate_abs_mean": .4, "system_reward/episode_return_sum": total,
              "request/any/fraction": .125, "request/any/count": transitions // 8,
              "control/bounded_fraction": .125}
    if n:
        values["system_reward/episode_return_mean"] = total / n
    return {"physical/" + k: v for k, v in values.items()}


class Flights:
    """Stand in only for the child process. The scheduler reads real files."""
    def __init__(self, monkeypatch, tmp_path, task="SARL", real=False):
        self.config = tmp_path / "plan.json"
        self.root = tmp_path / "r"
        self.task = task
        self.doc = plan(task)
        self.doc["common"]["runtime"].update(device="cpu", tensorboard=False)
        self.doc["stages"][0]["pause_after"] = True
        self.calls = []
        self.pass_final = lambda block: block > 1
        self.pass_candidate = lambda block: True
        self.stats = lambda block, update: (100, 96, 180.)
        self.real = real
        self.saved = {}
        self.corrupt = lambda folder, run: None
        monkeypatch.setattr(runs, "subprocess", SimpleNamespace(run=self.launch))
        if real:
            # Shrink only the software fixture. Production resolution and validation stay in force.
            original = curriculum.resolve_curriculum

            def tiny(doc, starting=None):
                p = original(doc, starting)
                p.update(transitions_per_update=12, moving_window=2)
                p["retrospective"].update(window_updates=2, minimum_episodes=2)
                for s in p["stages"]:
                    train = s["train"]
                    train["runtime"].update(num_envs=4, updates=4, checkpoint_interval=1)
                    for c in train["learners"].values():
                        c.update(horizon=3, mini_batches=1, learning_epochs=1)
                    s.update(block_transitions=48, max_transitions=96)
                return p
            monkeypatch.setattr(curriculum, "resolve_curriculum", tiny)
        else:
            monkeypatch.setattr(runs, "checkpoint", lambda task, path, device: runs.read(path))

    def run(self, resume=False):
        if not resume:
            atomic_json(self.config, self.doc)
        return curriculum.run(self.config, self.root, resume=resume)

    def state(self):
        return runs.read(self.root / "state.json")

    def launch(self, command, **streams):
        config = runs.read(Path(command[command.index("--config") + 1]))
        rt = config["runtime"]
        folder = Path(rt["output_dir"])
        index, kind = folder.parent.name.split("-")
        block = int(index)
        parent = command[command.index("--checkpoint") + 1] if "--checkpoint" in command else None
        self.calls.append((block, kind, parent))
        mode = command[command.index("--mode") + 1]
        meta = dict(mode=mode, parent_checkpoint=parent, headless=True, num_envs=rt["num_envs"], seed=rt["seed"],
                    max_motor_change=.1, control_dt=.02, physics_dt=.01, hover_steps=150,
                    randomize_initial_age=False, comparison=contract(self.task),
                    **{k: config[k] for k in ("scenario", "wind", "control", "rewards", "goal")})
        with RunOutputs(config, meta) as output:
            if mode == "evaluate":
                good = self.pass_candidate(block) if kind.startswith("f") else self.pass_final(block)
                wins = 100 if good or rt["seed"] == 0 else 69
                d = diagnostics(64000, 112, 100, wins, 16000.)
                output.evaluation(dict(transitions=64000, vector_steps=1000, diagnostics=d))
            elif self.real:
                self.synthetic(parent, config, output)
            else:
                self.scripted(block, parent, config, output)
        self.corrupt(folder, output.path)
        return SimpleNamespace(returncode=0)

    def scripted(self, block, parent, config, output):
        rt = config["runtime"]
        progress = runs.read(Path(parent))[0] if parent else dict(updates=0, vector_steps=0, transitions=0)
        horizon = next(iter(config["learners"].values()))["horizon"]
        stride = horizon * rt["num_envs"]
        learning = dict(config, control={k: v for k, v in config["control"].items() if k != "request_violation_mode"})
        for i in range(1, rt["updates"] + 1):
            progress["updates"] += 1
            progress["vector_steps"] += horizon
            progress["transitions"] += stride
            n, wins, mean = self.stats(block, i)
            starts = rt["num_envs"] if i == 1 else last
            last = n
            d = diagnostics(stride, starts, n, wins, n * mean)
            opt = {k: dict(total_loss=0.) for k in config["learners"]}
            c = next(iter(config["learners"].values()))
            for key in contract(self.task)["critics"]:
                opt["critic_" + key] = dict(optimizer_steps=c["learning_epochs"] * c["mini_batches"],
                                             learning_rate=c["learning_rate"])
            rollout = {k: dict(episodes=n, mean_reward=-999. if n else None) for k in config["learners"]}
            output.record(dict(progress=progress, diagnostics=d, optimization=opt, rollout=rollout))
            if i % rt["checkpoint_interval"] == 0:
                path = output.path / "checkpoints" / f"update_{progress['updates']:06d}.pt"
                atomic_json(path, [progress, learning])
        atomic_json(output.path / "checkpoints/final.pt", [progress, learning])

    def synthetic(self, parent, config, output):
        mock = ComparisonMock(self.task)
        if parent:
            loaded = load_checkpoint(parent)
            assert_tree_equal(self.saved[parent], torch.load(parent, weights_only=True))
            job = resume_training(loaded, mock, exact=False)
            assert job.progress == loaded.progress
            assert torch.equal(torch.get_rng_state(), loaded.rng["torch"])
            assert random.getstate() == loaded.rng["python"]
            for owner, (model, optimizer, _, scales) in job.learner.parts():
                expected = self.saved[parent]["agents"][owner]
                assert_tree_equal(dict(model.state_dict()), expected["model"])
                assert_tree_equal(optimizer.state_dict(), expected["optimizer"])
                assert_tree_equal({k: dict(v.state_dict()) for k, v in scales.items()}, expected["normalizers"])
                assert all(s.count.item() == job.progress.transitions + 1 for s in scales.values())
        else:
            seed_everything(0)
            job = Trainer(make_learner(self.task, "cpu", resolve(self.task, config)), mock)
        with job:
            previous_unfinished = 0
            for _ in range(4):
                row, = job.run(1)
                n = next(iter(row["rollout"].values()))["episodes"]
                unfinished = int((mock.age > 0).sum())
                starts = n + unfinished - previous_unfinished
                row["diagnostics"].update(diagnostics(12, starts, n, n, 180 * n))
                previous_unfinished = unfinished
                output.record(row)
                output.checkpoint(job)
            output.checkpoint(job, final=True)
        for path in (output.path / "checkpoints").glob("*.pt"):
            self.saved[str(path)] = torch.load(path, weights_only=True)


@pytest.mark.parametrize("task", CONTROLLERS)
def test_spent_lineage_and_curves(monkeypatch, tmp_path, task):
    sim = Flights(monkeypatch, tmp_path, task)
    sim.doc["stages"][0]["pause_after"] = False
    sim.doc["stages"][1]["pause_after"] = True
    result = sim.run()
    a, b = sim.state()["blocks"]
    assert len(sim.calls) == 8 and result["status"] == "paused"
    assert a["spent_transitions"] == 786432 and a["selected"]["progress"]["transitions"] == 589824
    assert result["spent_transitions"] == 1572864 and result["progress"]["transitions"] == 1376256
    assert result["by_role"]["final"]["transitions"] == 256000
    assert result["by_role"]["fallback"]["transitions"] == 128000
    assert b["parent"] == a["selected"] and b["train"]["parent"] == a["selected"]["checkpoint"]
    assert "selection" not in b and a["selection"]["candidates"][0]["reason"] == "incomplete window"
    assert [r.get("rank") for r in a["selection"]["candidates"]] == [None, 2, 1]
    assert [k for _, k, _ in sim.calls] == ["t", "e0", "e1", "f0", "f1", "t", "e0", "e1"]
    assert a["train"]["progress"] == b["train"]["saves"][0]["progress"]
    assert a["train"]["checkpoint"] != b["train"]["saves"][0]["checkpoint"]
    assert result["flights"][0]["unfinished"] == 412
    curriculum.main([str(sim.config), "--run-dir", str(sim.root), "--curves-only"])
    assert len(sim.calls) == 8
    for f, g in [("curves", "snapshot"), ("evaluations", "snapshot-evaluations")]:
        assert (sim.root / (f + ".csv")).read_bytes() == (sim.root / (g + ".csv")).read_bytes()
    with (sim.root / "curves.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["spent_transitions"]) for row in rows] == sorted({int(r["spent_transitions"]) for r in rows})
    assert sum(r["stage_start"] == "True" for r in rows) == 2
    assert all(float(r["system_moving"]) == 180 for r in rows)
    assert sum(r["discarded"] == "True" for r in rows) == len(rows) // 8
    with (sim.root / "evaluations.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6 and rows[2]["policy_spent"] == "589824" and rows[2]["decision_spent"] == "786432"
    assert rows[2]["linear"] and rows[2]["raw_count"] and rows[2]["applied_violations"] == "0"
    assert result["last"][a["stage"]]["role"] == "final"
    assert result["best"][a["stage"]]["role"] == "fallback"
    assert result["selected"][a["stage"]] == a["selected"]


@pytest.mark.parametrize("task", CONTROLLERS)
@pytest.mark.parametrize("passes", [True, False])
def test_real_v3_continuation(monkeypatch, tmp_path, task, passes):
    sim = Flights(monkeypatch, tmp_path, task, real=True)
    sim.doc["stages"][0]["pause_after"] = False
    sim.doc["stages"][1]["pause_after"] = True
    sim.pass_candidate = lambda block: passes
    sim.run()
    first, second = sim.state()["blocks"][:2]
    saved = first["train"]["saves"][-1] if passes else first["train"]
    assert second["train"]["parent"] == saved["checkpoint"]
    assert second["train"]["progress"]["updates"] == (7 if passes else 8)
    assert first["selected"]["role"] == ("fallback" if passes else "final")
    assert first["discarded_transitions"] == (12 if passes else 0)
    assert len(first["pairs"]) == 2
    assert sim.saved[saved["checkpoint"]]["format_version"] == 3
    assert first["selection"]["candidates"][1]["eligible"]
    assert len([x for x in sim.calls if x[0] == 1]) == 5


def test_same_stage_carry_and_cutoff(monkeypatch, tmp_path):
    sim = Flights(monkeypatch, tmp_path)
    sim.pass_final = lambda _: False
    # First block misses with another eligible save. The second quarter of block 2
    # cannot borrow its predecessor's successes or future data to qualify.
    sim.pass_candidate = lambda b: b == 2
    sim.stats = lambda b, i: (100, 100, 180.) if b == 1 or i <= 16 else (100, 0, -5.)
    result = sim.run()
    first, second = sim.state()["blocks"]
    assert result["status"] == "paused" and result["evaluation_transitions"] == 512000
    assert first["selected"]["role"] == "final"
    assert first["selection"]["candidates"][1]["eligible"]
    assert second["selection"]["selected"] == second["train"]["saves"][0]
    a, b, c = second["selection"]["candidates"]
    assert a["previous_updates"] == 4 and a["success"] == 1 and a["mean"] == 180
    assert not b["eligible"] and not c["eligible"]
    assert second["discarded_transitions"] == 589824
    # A better evaluated pair may be kept as best even when a later policy advances.
    assert result["last"][first["stage"]]["checkpoint"] == second["train"]["checkpoint"]


def test_weighting_and_rank(monkeypatch, tmp_path):
    sim = Flights(monkeypatch, tmp_path)
    sim.stats = lambda _, i: ((0, 0, 0.) if i == 1 else (10, 10, 100.) if i == 2
                              else (100, 100, 190.) if i <= 32 else (100, 100, 120.))
    sim.run()
    block, = sim.state()["blocks"]
    assert block["selection"]["selected"] == block["train"]["saves"][1]
    with (sim.root / "curves.csv").open() as stream:
        a, b, c = list(csv.DictReader(stream))[:3]
    assert not a["system_moving"] and not a["system_return"]
    assert float(b["system_moving"]) == 100 and float(c["system_moving"]) == pytest.approx(20000 / 110)


def test_multiple_recoveries_stage_four_and_idempotence(monkeypatch, tmp_path):
    sim = Flights(monkeypatch, tmp_path)
    sim.doc["stages"][0]["pause_after"] = False
    sim.pass_final = lambda b: False
    sim.stats = lambda b, i: (100, 96, 200.) if i <= 32 else (100, 97, 90.)
    result = sim.run()
    assert result == sim.run(resume=True)
    assert result["status"] == "completed" and len(sim.calls) == 20
    assert result["spent_transitions"] == 4 * 786432 and result["progress"]["transitions"] == 4 * 589824
    assert result["discarded_transitions"] == 4 * 196608
    assert result["evaluation_transitions"] == 4 * 256000
    assert sum(k["seconds"] for k in result["by_role"].values()) == pytest.approx(result["evaluation_seconds"])
    for block in sim.state()["blocks"]:
        assert block["selection"]["candidates"][0]["reason"] == "incomplete window"
        assert block["selection"]["candidates"][2]["reason"] == "B"
        assert block["selection"]["selected"] == block["train"]["saves"][2]
        assert block["selected"]["role"] == "fallback"
    assert result["checkpoint"] == result["selected"]["random-wind"]["checkpoint"]
    assert result["last"]["random-wind"]["checkpoint"] != result["checkpoint"]


@pytest.mark.parametrize("pass_cap", [True, False])
def test_stage_cap(monkeypatch, tmp_path, pass_cap):
    sim = Flights(monkeypatch, tmp_path)
    sim.pass_final = lambda _: False
    sim.stats = lambda b, i: (100, 95 if b == 10 else 70, 90.)
    sim.pass_candidate = lambda _: pass_cap
    result = sim.run()
    assert len(sim.calls) == 32 and result["evaluation_transitions"] == 11 * 128000
    assert result["spent_transitions"] == 7864320
    assert result["status"] == ("paused" if pass_cap else "budget_exhausted")
    blocks = sim.state()["blocks"]
    assert all(b["selection"]["selected"] is None and "fallback" not in b["pairs"] for b in blocks[:-1])
    assert blocks[-1]["selected"]["role"] == ("fallback" if pass_cap else "final")
    if not pass_cap:
        assert sim.run(resume=True) == result
        with pytest.raises(ValueError):
            curriculum.run(sim.config, sim.root, resume=True, extend_to=11 * 786432)


def interrupt(monkeypatch, sim, event, before=False):
    write = curriculum.atomic_json

    def stop(path, state):
        if path.name == "state.json" and state["status"] == "running" and state["events"] == event:
            if not before:
                write(path, state)
            raise KeyboardInterrupt
        write(path, state)

    with monkeypatch.context() as scoped:
        scoped.setattr(curriculum, "atomic_json", stop)
        with pytest.raises(KeyboardInterrupt):
            sim.run()
    assert sim.state()["status"] == "interrupted"


@pytest.mark.parametrize("event,before", [(1, True), (1, False), (2, False), (3, False), (4, False),
                                          (5, True), (5, False), (6, False)])
def test_interruption_at_commit_boundaries(monkeypatch, tmp_path, event, before):
    sim = Flights(monkeypatch, tmp_path)
    interrupt(monkeypatch, sim, event, before)
    if event == 4:
        assert sim.state()["blocks"][0]["selection"]["selected"]
        assert len(sim.calls) == 3
    result = sim.run(resume=True)
    assert len(sim.calls) == 5 and result["spent_transitions"] == 786432
    assert result["progress"]["transitions"] == 589824 and result["evaluation_transitions"] == 256000
    assert result["status"] == "paused" and len(result["interruptions"]) == 1
    block, = sim.state()["blocks"]
    assert result["training_seconds"] == block["train"]["seconds"]
    assert result["evaluation_seconds"] == sum(r["seconds"] for pair in block["pairs"].values() for r in pair)


@pytest.mark.parametrize("fault", ["metrics", "save", "final", "exit", "seed", "config", "parent", "ambiguous",
                                   "hash", "state", "choice", "applied", "mixed", "deleted_run", "elapsed"])
def test_reject_changed_evidence_without_dispatch(monkeypatch, tmp_path, fault):
    sim = Flights(monkeypatch, tmp_path)
    interrupt(monkeypatch, sim, 5)
    state = sim.state()
    block, = state["blocks"]
    train = block["train"]
    attempt = sim.root / "children/000001-e0/1"
    run = Path(block["pairs"]["final"][0]["run"])
    if fault == "metrics":
        with (Path(train["run"]) / "metrics.jsonl").open("a") as out:
            out.write("\n")
    elif fault in ("save", "final"):
        Path((train if fault == "final" else train["saves"][0])["checkpoint"]).write_bytes(b"changed")
    elif fault == "exit":
        (attempt / "exit.json").unlink()
    elif fault == "deleted_run":
        (attempt.parent).rename(attempt.parent.with_name("missing"))
    elif fault == "ambiguous":
        (attempt.parent / "2").mkdir()
    elif fault == "config":
        atomic_json(attempt / "input.json", {})
    elif fault == "parent":
        atomic_json(attempt / "source.json", {"sha256": "stale"})
    elif fault in ("seed", "applied"):
        path = run / "evaluation/results.json"
        data = runs.read(path)
        if fault == "seed":
            data["seed"] = 1
        else:
            data["result"]["diagnostics"]["physical/control/applied_violations"] = 1
        atomic_json(path, data)
    else:
        if fault == "hash":
            train["saves"][0]["sha256"] = "changed"
        elif fault == "mixed":
            block["pairs"]["final"][0] = block["pairs"]["fallback"][0]
        elif fault == "choice":
            block["selection"]["selected"] = train["saves"][1]
        elif fault == "elapsed":
            state["evaluation_seconds"] = 0
        else:
            state["spent_transitions"] -= 196608
        atomic_json(sim.root / "state.json", state)
    with pytest.raises((ValueError, FileNotFoundError)):
        sim.run(resume=True)
    assert len(sim.calls) == 4 and sim.state()["status"] == "interrupted"


@pytest.mark.parametrize("fault", ["absent", "wrong_progress", "wrong_network", "wrong_task", "reward",
                                   "nonfinite", "impossible_counts", "return", "applied", "seed", "stale"])
def test_bad_first_receipt_stops_before_fallback(monkeypatch, tmp_path, fault):
    sim = Flights(monkeypatch, tmp_path)

    def damage(folder, run):
        if folder.parent.name.endswith("t"):
            if fault in ("absent", "wrong_progress", "wrong_network", "wrong_task", "reward"):
                path = run / "checkpoints/update_000016.pt"
                p, c = runs.read(path)
                if fault == "absent":
                    path.unlink()
                    return
                if fault == "wrong_progress":
                    p["updates"] += 1
                elif fault == "wrong_task":
                    c["task"] = "MARL"
                elif fault == "reward":
                    c["rewards"] = {}
                else:
                    c["networks"] = {}
                atomic_json(path, [p, c])
            elif fault in ("nonfinite", "impossible_counts", "return"):
                path = run / "metrics.jsonl"
                rows = path.read_text().splitlines()
                row = json.loads(rows[0])
                d = row["diagnostics"]
                if fault == "nonfinite":
                    d["physical/system_reward/episode_return_sum"] = float("nan")
                elif fault == "return":
                    d["physical/system_reward/episode_return_sum"] += 1
                else:
                    d["physical/outcome/success/count"] = 101
                rows[0] = json.dumps(row)
                path.write_text("\n".join(rows))
        elif fault in ("applied", "seed", "stale"):
            path = run / "evaluation/results.json"
            data = runs.read(path)
            if fault == "applied":
                data["result"]["diagnostics"]["physical/control/applied_violations"] = 1
            elif fault == "seed":
                data["seed"] = 1
            else:
                data["source_checkpoint"] = "old"
            atomic_json(path, data)

    sim.corrupt = damage
    with pytest.raises((ValueError, FileNotFoundError)):
        sim.run()
    assert sim.state()["status"] == "failed"
    assert len(sim.calls) == (2 if fault in ("applied", "seed", "stale") else 1)


def test_live_change_before_decision(monkeypatch, tmp_path):
    sim = Flights(monkeypatch, tmp_path)
    sim.pass_final = lambda _: True

    def change(folder, run):
        if folder.parent.name.endswith("e1"):
            first = sim.state()["blocks"][0]["pairs"]["final"][0]
            path = Path(first["run"]) / "evaluation/results.json"
            atomic_json(path, {})

    sim.corrupt = change
    with pytest.raises(ValueError, match="Changed recovery artifact"):
        sim.run()
    assert sim.state()["status"] == "failed" and len(sim.calls) == 3


def test_final_pass_interrupt_before_advance(monkeypatch, tmp_path):
    sim = Flights(monkeypatch, tmp_path)
    sim.pass_final = lambda _: True
    interrupt(monkeypatch, sim, 3)
    assert sim.state()["phase"] == "decide"
    summary = sim.run(resume=True)
    assert len(sim.calls) == 3 and summary["evaluation_transitions"] == 128000
    assert summary["discarded_transitions"] == 0 and summary["by_role"]["fallback"]["seconds"] == 0


def test_best_pair_can_differ_from_retained_final(monkeypatch, tmp_path):
    sim = Flights(monkeypatch, tmp_path)
    sim.pass_final = sim.pass_candidate = lambda _: False
    sim.stats = lambda b, i: (100, 96 if b == 1 else 70, 180.)
    launch = sim.launch

    def stronger_miss(command, **streams):
        result = launch(command, **streams)
        if sim.calls[-1][1] == "f1":
            root = sim.root / "children/000001-f1/1"
            run, = (root / sim.task).iterdir()
            path = run / "evaluation/results.json"
            data = runs.read(path)
            data["result"]["diagnostics"] = diagnostics(64000, 112, 100, 84, 16100.)
            atomic_json(path, data)
        return result

    monkeypatch.setattr(runs.subprocess, "run", stronger_miss)
    result = sim.run()
    assert result["status"] == "budget_exhausted"
    assert result["best"]["fundamental"]["role"] == "fallback"
    assert result["selected"]["fundamental"]["role"] == "final"
    assert result["last"]["fundamental"]["block"] == 10
    assert result["checkpoint"] != result["best"]["fundamental"]["checkpoint"]
    assert len(sim.calls) == 32
