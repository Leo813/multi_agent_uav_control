"""Synthetic receipts, stage gates and real task helpers. No simulator imports."""

from copy import deepcopy
from hashlib import sha256

import pytest
import torch

from test_motor_forces import DEVICES
from test_revised_a import stand_in, commands
from uav_control import wind_curriculum as w
from uav_control.tasks._navigation import GoalConfig
from uav_control.tasks._wind import WindConfig, WindState


def digest(value):
    return sha256(str(value).encode()).hexdigest()


def pair(name, local=0, base=420, parent=w.SOURCE, wins=95, first=60):
    h = digest((name, local)) if local else w.SOURCE
    rule = w.mission(name, False, h, base+local, local)
    configs = [digest((name, local, k)) for k in range(2)]
    rows = [dict(episodes=100, successes=wins, failures=100-wins, timeouts=0, starts=164, unfinished=64,
                 raw_steps=0, raw_fraction=0., corrected_steps=0, applied_violations=0, cost=64000,
                 mode="strict", deterministic=True, occupancy=.4, arrivals=100, system=123., rms=.2,
                 angular=.4, linear=.1, seed=k, parent=h, sha256=h, configuration=configs[k],
                 source=digest("source"), wind_stage=rule,
                 trace=dict(first_success=first, first_failure=64-first, first_timeout=0)) for k in range(2)]
    return dict(name=name, local=local, update=base+local, seeds=rows, source=digest("source"),
                sha256=h, checkpoint=h, configs=configs, block_parent=parent)


@pytest.mark.parametrize("name", ["3", "3B"])
def test_first_flights_veto_at_85(name):
    b = 420 if name == "3" else 450
    item = pair(name, 30, b, wins=85, first=55)
    assert w.validate_pair(item, name, 30, b+30)
    row = item["seeds"][1]
    row["trace"].update(first_success=54, first_failure=10)
    assert not w.validate_pair(item, name, 30, b+30)
    row.update(failures=0, timeouts=16, successes=84)
    row["trace"].update(first_success=48, first_failure=0, first_timeout=16)
    assert not w.passes(name, row)


def test_stage_four_first_is_descriptive():
    item = pair("4", 30, 480)
    assert w.validate_pair(item, "4", 30, 510)
    item["seeds"][1]["trace"].update(first_success=59, first_failure=5)
    assert w.validate_pair(item, "4", 30, 510)
    item["seeds"][0].update(failures=6, successes=94)
    assert not w.validate_pair(item, "4", 30, 510)
    item["seeds"][1]["trace"]["first_success"] = 60
    with pytest.raises(ValueError):
        w.validate_pair(item, "4", 30, 510)


def simulation(score):
    def block(name, start, limit, parent, review):
        for local in range(start+30, start+limit+1, 30):
            wins = score(name, local)
            _, stop = review(pair(name, local, parent["update"]-start, parent["sha256"], wins, min(64, wins)))
            if stop:
                return
    return w.run(pair, block)


def test_rollback_repeated_numbers_and_streak():
    result = simulation(lambda name, k: {30: 100, 60: 80}.get(k, 95))
    assert result["state"] == "qualified"
    assert result["train"] == 360*16384
    assert [s["selected"]["local"] for s in result["stages"].values()] == [30]*3
    assert result["decisions"][1]["update"] == result["decisions"][4]["update"] == 480
    with pytest.raises(ValueError):
        w.replay(result["probes"], [*result["decisions"], result["last"]])


@pytest.mark.parametrize("blocked", [None, "3", "3B", "4"])
def test_caps_and_last_adjacent_pass(blocked):
    result = simulation(lambda n, k: 95 if n != blocked and k > w.CAPS[n]-60 else 80)
    assert (result["state"] == "qualified") == (blocked is None)
    if blocked:
        assert result["phase"] == blocked and result["continuation"] is None
    else:
        assert result["train"]+result["evaluate"] == 44989440
        assert result["continuation"]["local"] == 1170


def test_earliest_and_corrupt_receipts():
    r = simulation(lambda n, k: 95)
    assert r["train"]+r["evaluate"] == 4101120 and len(r["decisions"]) == 6
    for field, value in (("seed", 1), ("sha256", w.SOURCE), ("configuration", "stale"),
                         ("applied_violations", 1), ("rms", None), ("linear", float("inf"))):
        items = deepcopy(r["decisions"])
        items[0]["seeds"][0][field] = value
        with pytest.raises(ValueError):
            w.replay(r["probes"], items)
    with pytest.raises(ValueError):
        w.replay(r["probes"], r["decisions"][:1]*2)


@pytest.mark.parametrize("device", DEVICES)
def test_constant_wind_resets_and_azimuth(device):
    x = torch.zeros((8192, 3), device=device)
    state = WindState(x, WindConfig(**w.plan("3", ".")["wind"]), .02)
    ids = torch.arange(len(x), device=device)
    state.reset(ids)
    old = x.clone()
    for _ in range(16):
        state.advance()
    assert torch.equal(old, x)
    assert abs(x.norm(dim=1).mean().item()-.25) < .015 and not x[:, 2].any()
    angles = torch.atan2(x[:, 1], x[:, 0])
    assert (torch.histc(angles, 32, -torch.pi, torch.pi) > 120).all()
    state.reset(ids[::2])
    assert torch.equal(old[1::2], x[1::2]) and (old[::2] != x[::2]).any(dim=1).all()


def test_initial_inside_requires_full_hold():
    task, env = stand_in()
    task.cfg.goal = GoalConfig(radius=.30)
    env.enable_physical_diagnostics()
    env.reset()
    goal = task.data.root_link_pos_w.clone()
    task._desired_pos_w.copy_(goal)
    env.physical_diagnostics.reset(torch.arange(2), goal, goal)
    for _ in range(149):
        assert not env.step(commands(True)).terminated["Yaw"].any()
    assert env.step(commands(True)).terminated["Yaw"].all()
    d = env.physical_diagnostics.drain()
    assert d["approach/all/start_inside"] == 2 and d["approach/all/entry_s_mean"] == 0
    assert d["approach/all/active_hold_s_mean"] == 3


def test_asynchronous_identity():
    flights = [(0, 0, 1, 0, 0), (0, 200, 1, 0, 0)] + [(i, 0, 0, 0, 1) for i in range(1, 64)]
    assert w.first_outcomes(flights) == dict(first_success=1, first_failure=0, first_timeout=63)
    with pytest.raises(ValueError):
        w.first_outcomes(flights[:-1])
    with pytest.raises(ValueError):
        w.first_outcomes(flights + flights[:1])
