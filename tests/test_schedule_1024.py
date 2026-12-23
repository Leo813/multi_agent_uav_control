"""Offline schedule checks using the retrospective child fixtures."""

import csv
import json

import pytest

from dev.recovery_plans import plan
from test_recovery import Flights, interrupt
from uav_control import curriculum
from uav_control.controllers import CONTROLLERS


@pytest.mark.parametrize("task", CONTROLLERS)
@pytest.mark.parametrize("rows", [512, 1024])
def test_schedules(task, rows):
    assert plan(task) == plan(task, 512)
    assert plan(task)["name"] != plan(task, 1024)["name"]
    p = curriculum.resolve_curriculum(plan(task, rows, pause_after_first=True))
    rule = p["retrospective"]
    stride = (24 if task == "SARL" else 16) * rows
    assert p["transitions_per_update"] == stride
    assert rule["offsets"] == [rows * step for step in (384, 768, 1152)]
    assert rule["window_transitions"] == stride * p["moving_window"] == rows * 480
    for i, stage in enumerate(p["stages"]):
        rt = stage["train"]["runtime"]
        assert rt["num_envs"] == rows and rt["seed"] == 0 and not rt["randomize_initial_age"]
        assert rt["headless"] and rt["physical_diagnostics"] and rt["managed_outputs"]
        assert stage.get("pause_after", False) == (i == 0)
        assert rt["updates"] == 4 * rt["checkpoint_interval"] == (64 if task == "SARL" else 96)
        assert stage["block_transitions"] == rt["updates"] * stride == rows * 1536
        assert stage["max_transitions"] == rows * 1536 * (10 if i < 3 else 20)
        for seed, ev in enumerate(stage["evaluate"]):
            e = ev["runtime"]
            assert e["seed"] == seed and e["num_envs"] == 64 and e["eval_steps"] == 1000
            assert e["headless"] and ev["control"]["request_violation_mode"] == "strict"
            assert ev["wind"]["force_observation_std"] == stage["train"]["wind"]["force_observation_std"] == 0


@pytest.mark.parametrize("field,value", [("block_transitions", 786432), ("max_transitions", 7864320),
                                         ("evaluation", dict(seeds=[0, 1], num_envs=128, steps=1000)),
                                         ("checkpoint_interval", 32), ("num_envs", 512), ("num_envs", 2048)])
def test_mixed_schedule(field, value):
    doc = plan("SARL", 1024)
    target = doc["common"]["runtime"] if field in ("checkpoint_interval", "num_envs") else doc["stages"][2]
    target[field] = value
    with pytest.raises(ValueError):
        curriculum.resolve_curriculum(doc)
    with pytest.raises(ValueError):
        plan("SARL", 2048)


@pytest.mark.parametrize("task", CONTROLLERS)
def test_recovery_and_resume(monkeypatch, tmp_path, task):
    sim = Flights(monkeypatch, tmp_path, task)
    sim.doc = plan(task, 1024)
    sim.doc["common"]["runtime"].update(device="cpu", tensorboard=False)
    sim.doc["stages"][1]["pause_after"] = True
    interrupt(monkeypatch, sim, 5)
    saved = sim.config.read_bytes()
    sim.config.write_text(json.dumps(plan(task, 512)))
    with pytest.raises(ValueError, match="configuration changed"):
        sim.run(resume=True)
    sim.config.write_bytes(saved)
    first = sim.state()["blocks"][0]
    path = sim.root / "children/000001-f0/1/exit.json"
    receipt = path.read_bytes()
    path.write_bytes(receipt + b" ")
    with pytest.raises(ValueError, match="Changed"):
        sim.run(resume=True)
    assert len(sim.calls) == 4
    path.write_bytes(receipt)
    result = sim.run(resume=True)
    assert first["selection"]["selected"]["progress"]["transitions"] == 1179648
    assert result["status"] == "paused" and len(sim.calls) == 8
    assert result["spent_transitions"] == 3145728 and result["progress"]["transitions"] == 2752512
    assert result["discarded_transitions"] == 393216 and result["evaluation_transitions"] == 384000
    with (sim.root / "curves.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    spent = [int(r["spent_transitions"]) for r in rows]
    assert spent == sorted(set(spent)) and spent[-1] == result["spent_transitions"]
    assert sum(r["discarded"] == "True" for r in rows) == len(rows) // 8


def test_repeated_recovery_and_last_cap(monkeypatch, tmp_path):
    sim = Flights(monkeypatch, tmp_path)
    sim.doc = plan("SARL", 1024)
    sim.doc["common"]["runtime"].update(device="cpu", tensorboard=False)
    sim.pass_final = lambda b: b == 3
    sim.pass_candidate = lambda b: b in (1, 2, 23)
    sim.stats = lambda b, i: (100, 96 if b in (1, 2, 4, 23) else 60, 180.)
    result = sim.run()
    blocks = sim.state()["blocks"]
    assert result["status"] == "completed" and len(blocks) == 23
    assert blocks[3]["verdicts"]["fallback"] == "continue" and blocks[3]["selected"]["role"] == "final"
    assert blocks[4]["selection"]["selected"] is None and "fallback" not in blocks[4]["pairs"]
    assert blocks[-1]["selected"]["role"] == "fallback" and blocks[-1]["stage_transitions"] == 31457280
    assert result["discarded_transitions"] == 3 * 393216
    assert result["evaluation_transitions"] == 27 * 128000
