"""D+ progression, evidence, and passive measurement without a simulator."""

import copy
from types import SimpleNamespace

import pytest
import torch

from dev.mock_environments import MultiAgentMock
from test_workflow import assert_tree_equal, learning_state
from uav_control import deep_a as d
from uav_control.checkpoints import configuration, load_checkpoint, save_checkpoint
from uav_control.controllers import DEEP_A, REVISED_A
from uav_control.experiment import resolve
from uav_control.launcher import make_learner
from uav_control.training import Trainer, seed_everything


def learner():
    return make_learner("MARL", "cpu", resolve("MARL", {"preset": DEEP_A}))


def record(i, ok=True, stage=1, offset=0):
    common = dict(stage=stage, local=30*i, sha256=str(i), source="revision")
    row = dict(common, deterministic=True, mode="strict", parent=str(i), episodes=100,
               starts=111, unfinished=11, successes=85, failures=15, timeouts=0, applied_violations=0,
               cost=64000, arrivals=90, raw_steps=1, raw_fraction=1/64000, corrected_steps=1,
               rms=.2, angular=.1, linear=.3, system=125., occupancy=.5)
    pair = [dict(row, seed=s, configuration=str(s)) for s in (0, 1)]
    if not ok:
        pair[1].update(successes=84, timeouts=1)
    return dict(common, update=offset+30*i, seeds=pair, configs=["0", "1"], checkpoint=str(i))


@pytest.mark.parametrize("stage,parent", [(1, 0), (2, 90)])
@pytest.mark.parametrize("win", [False, True])
def test_caps(stage, parent, win):
    n = d.CAPS[stage] // 30
    history = [record(i, i == n or (i == n-1 and win), stage, parent) for i in range(1, n+1)]
    result = d.replay(stage, parent, history)
    assert result["train"] == d.CAPS[stage]*16384 and result["evaluate"] == n*128000
    assert result["state"] == ("qualified" if win else "blocked")
    assert bool(result["selected"]) == win and result["best_qualifying"]
    with pytest.raises(ValueError):
        d.replay(stage, parent, history + [record(n+1, True, stage, parent)])


def test_replay_and_rollback():
    rows = [record(i, i != 2) for i in range(1, 5)]
    assert d.replay(1, 0, rows[:3])["state"] == "continue"
    assert d.replay(1, 0, rows)["selected"]["local"] == 30
    rows[0] = record(1, False)
    one = d.replay(1, 0, rows)
    parent = one["selected"]["update"]
    assert parent == 90
    two = d.replay(2, parent, [record(i, True, 2, parent) for i in (1, 2)])
    spent = one["train"] + two["train"]
    retained = two["last"]["update"] * 16384
    assert (spent, retained, spent-retained) == (2949120, 2457600, 491520)
    with pytest.raises(ValueError):
        d.replay(1, 0, [rows[0], rows[0]])


@pytest.mark.parametrize("field", ["successes", "raw_steps", "rms", "angular", "linear", "system", "tie"])
def test_priorities(field):
    a, b = record(1), record(2)
    keys = ["successes", "raw_steps", "rms", "angular", "linear", "system", "tie"]
    for name in keys[keys.index(field):-1]:
        row = a["seeds"][1] if field == name else b["seeds"][0]
        if name == "successes":
            for x in b["seeds"]:
                x.update(successes=86, failures=14)
        elif name == "raw_steps":
            row.update(raw_steps=3, raw_fraction=3/64000)
        else:
            row[name] += -1 if name == "system" else 1
    assert d.replay(1, 0, [a, b])["selected"]["local"] == (30 if field == "tie" else 60)


@pytest.mark.parametrize("key,value", [("rms", None), ("angular", float("nan")), ("source", None),
                                      ("configuration", "bad"), ("parent", "stale"), ("applied_violations", 1),
                                      ("episodes", 101), ("cost", 63999), ("deterministic", False)])
def test_invalid(key, value):
    r = record(1)
    r["seeds"][0][key] = value
    with pytest.raises(ValueError):
        d.replay(1, 0, [r])


def test_fit_and_passivity(tmp_path):
    observer = d.FitObserver()
    observer.begin(torch.tensor([1., 2.]), torch.tensor([2., 2.]))
    assert observer.fit["ev"] is None and observer.fit["mse"] == .5
    observer.begin(torch.tensor([1., 2.]), torch.tensor([2., 4.]))
    assert observer.fit["ev"] == .75 and observer.fit["mse"] == 2.5

    def run(enabled):
        seed_everything(27)
        model = learner()
        env = MultiAgentMock()
        if enabled:
            model.fit_observers = {a: d.FitObserver() for a in model.models}
        with Trainer(model, env) as trainer:
            output = trainer.run(2)
            for a, obs in model.fit_observers.items():
                report = obs.report()
                assert len(report["steps"]) == output[-1]["optimization"][a]["optimizer_steps"]
                assert report["joint_norm"] == pytest.approx(output[-1]["optimization"][a]["grad_norm"])
            if enabled:
                save_checkpoint(tmp_path / "once", trainer)
            return (output, env.last_actions, learning_state(model), torch.get_rng_state(),
                    [p.grad.clone() for m in model.models.values() for p in m.parameters()])

    assert_tree_equal(run(False), run(True))
    path = tmp_path / "once"
    cp = load_checkpoint(path, expected_learner=learner())
    cfg = configuration(cp.learner)
    for override in ({"preset": REVISED_A}, {"networks": {"Yaw": {"critic_hidden_sizes": [40, 24]}}}):
        with pytest.raises(ValueError):
            resolve("MARL", override, checkpoint_configuration=cfg)
    with pytest.raises(ValueError):
        resolve("MARL", dict(d.experiment(2, "out"), preset=REVISED_A))
    payload = torch.load(path, weights_only=True)
    for key, value in (("preset", REVISED_A), ("scenario", {}), ("contract", {})):
        bad = copy.deepcopy(payload)
        bad["configuration"][key] = value
        torch.save(bad, tmp_path / "bad")
        with pytest.raises(ValueError):
            load_checkpoint(tmp_path / "bad")


def test_pause_crosses_timeout_and_stops(tmp_path):
    # Exercise the real collector, with one unchanged policy so a 1000-step mock flight stays finite.
    seed_everything(19)
    env = MultiAgentMock()
    for limit in env.limits.values():
        limit.fill_(1000)
    model = learner()
    model.update = lambda buffer: {}
    seen = []
    args = SimpleNamespace(updates=120, checkpoint_interval=30, checkpoint_out=None)
    out = SimpleNamespace(path=tmp_path, record=lambda row: None, checkpoint=lambda *a, **kw: None)

    def pause(local, path):
        seen.append((env.steps, int(env.ages["Yaw"][1])))
        return "qualified" if local == 90 else "continue"

    with Trainer(model, env) as trainer:
        d.train_block(trainer, args, out, pause)
    assert seen == [(480, 480), (960, 960), (1440, 440)]
    assert env.reset_calls == 1 and env.steps == 1440
