"""Precision transition contracts on tensors and mock native callbacks."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from test_motor_forces import DEVICES
from test_revised_a import commands, stand_in
from uav_control import deep_a, precision as p
from uav_control.checkpoints import configuration
from uav_control.experiment import resolve
from uav_control.launcher import make_learner
from uav_control.tasks import _comparison, _navigation


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("credit", [50, 100])
def test_independent_holds_and_priorities(device, credit):
    n = 9
    pos = torch.zeros(n, 3, device=device)
    goal = pos.clone()
    fail = torch.zeros(n, dtype=torch.bool, device=device)
    timeout = fail.clone()
    cfg = SimpleNamespace(revised_a=True, outer_bonus=credit, goal=_navigation.GoalConfig(radius=.3))
    task = SimpleNamespace(cfg=cfg, _robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos)),
                           _desired_pos_w=goal, check_count=fail.long(), hover_steps=150,
                           _moment=pos[:, None], actuators=SimpleNamespace(failure_reasons=lambda z: {"bad": fail}))
    _comparison.reset(task, slice(None))
    goal[:, 0] = torch.tensor([.29, .3, .31, .39, .4, .1, .1, .35, .35], device=device)
    for _ in range(149):
        assert not _navigation.advance(task, timeout).any()
        assert not task.bonus.any()
    assert task.check_count.tolist() == [149, 0, 0, 0, 0, 149, 149, 0, 0]
    fail[5] = fail[7] = True
    timeout[5:7] = timeout[8] = True
    assert _navigation.advance(task, timeout).tolist() == [True, False, False, False, False, True, True, True, False]
    assert task.bonus.tolist() == [200, credit, credit, credit, 0, 0, 200, 0, 0]
    assert task.outer_paid.tolist() == [False, True, True, True, False, False, False, False, False]
    fail.zero_()
    timeout.zero_()
    _comparison.reset(task, [0, 4, 5, 6, 7, 8])
    task.check_count[[0, 4, 5, 6, 7, 8]] = 0
    goal[:, 0] = .4
    _navigation.advance(task, timeout)
    assert not task.training_hold.any() and task.outer_paid[1:4].all()
    goal[:, 0] = .35
    for _ in range(150):
        _navigation.advance(task, timeout)
        assert not task.bonus[1:4].any()
    goal[:, 0] = .2
    for _ in range(149):
        _navigation.advance(task, timeout)
    goal[2, 0] = .3
    fail[3] = timeout[2] = True
    _navigation.advance(task, timeout)
    assert task.bonus[1:4].tolist() == [200-credit, 0, 0]
    assert task.outer_paid[1:4].all()
    _comparison.reset(task, [2])
    assert task.outer_paid[1:4].tolist() == [True, False, True]


def test_real_task_stand_in_and_drain():
    task, adapter = stand_in()
    task.cfg.outer_bonus = 50
    task.cfg.goal = _navigation.GoalConfig(radius=.3)
    adapter.enable_physical_diagnostics()
    obs = adapter.reset()
    assert obs.states.shape == (2, 41)
    task._desired_pos_w.copy_(task.data.root_link_pos_w)
    task._desired_pos_w[:, 0] += .33
    task.training_hold.fill_(149)
    result = adapter.step(commands(True))
    d = adapter.physical_diagnostics.drain()
    assert d["physical/bonus/count"] == 2 and d["physical/completed_episodes"] == 0
    for name in ("Translation", "Yaw"):
        assert d[f"reward_components/{name}/goal/mean"] == 25
    assert task.outer_paid.all() and not result.terminated["Yaw"].any()
    task._desired_pos_w[0].copy_(task.data.root_link_pos_w[0])
    task.check_count[0] = 149
    adapter.step(commands(True))
    d = adapter.physical_diagnostics.drain()
    assert d["approach/all/active_hold_s_mean"] == 3 and "approach/all/hold25_partial_s_mean" in d
    assert d["physical/outcome/success/count"] == 1
    assert d["reward_components/system/goal/episode_return_mean"] == 200
    assert task.outer_paid.tolist() == [False, True]
    task.episode_length_buf[1] = 999
    adapter.step(commands(True))
    d = adapter.physical_diagnostics.drain()
    assert d["physical/outcome/timeout_only/count"] == 1 and d["physical/bonus/count"] == 0
    assert d["reward_components/system/goal/episode_return_mean"] == 50


def pair(name, u, score=85, failures=0):
    digest = f"{u:064x}" if u else p.SOURCE
    rows = [dict(episodes=100, successes=w, failures=failures, timeouts=100-w-failures, cost=64000,
                 starts=130, unfinished=30, arrivals=100, raw_steps=0, raw_fraction=0., corrected_steps=0,
                 applied_violations=0, occupancy=.5, system=10., angular=.1, linear=.2, rms=.28,
                 mode="strict", deterministic=True, parent=digest, seed=k, sha256=digest, source="a"*64,
                 configuration=str(k)*64, precision=p.mission(name, False, digest, 360+u))
            for k, w in enumerate((score, 100-failures))]
    return dict(name=name, spent=u, update=360+u, checkpoint=digest, sha256=digest,
                configs=[r["configuration"] for r in rows], source="a"*64, seeds=rows)


def simulate(a, scores):
    queue = iter(scores)
    log = []

    def block(phase, start, limit, parent, review):
        assert parent is None if not start else parent["spent"] == start
        for i in range(30, limit+1, 30):
            log.append((phase, start+i))
            decision, stop = review(pair(phase, start+i, *next(queue)))
            if stop:
                return

    result = p.run(lambda name: pair(name, 0, a if name == "A" else 0), block)
    assert len(log) == len(result["decisions"])
    return result


@pytest.mark.parametrize("score,phase,updates", [(85, "final", 60), (60, "outer50", 90),
                                                (30, "outer100", 120), (29, "radius35", 150)])
def test_route_and_earliest(score, phase, updates):
    r = simulate(score, [(85, 15)] * (updates//30))
    assert r["state"] == "qualified" and r["start"] == phase
    assert r["last"]["spent"] == updates and r["selected"]["spent"] == updates-30
    assert r["train"] == updates*16384 and r["evaluate"] == 640000 + updates//30*128000


def test_caps_isolated_winner_and_timeout_denominator():
    result = simulate(100, [(99,), (84,), (10,), (40,), (85,), (85,)])
    assert result["state"] == "qualified" and result["selected"]["spent"] == 30
    assert result["last"]["spent"] == 180 and result["train"] + result["evaluate"] == 4357120
    for a in (0, 30, 60, 85):
        result = simulate(a, [(1,)]*5 + [(85,)])
        assert result["selected"] is None and result["state"] == "blocked"
    result = simulate(30, [(60, 16), (60, 15), (85,), (85,), (85,)])
    assert [r["passed"] for r in result["decisions"]] == [False, True, True, True, True]
    assert result["selected"]["spent"] == 120


def test_stale_and_duplicate_evidence():
    probes = [pair(name, 0) for name in p.PROBES]
    item = pair("final", 30)
    for key, value in (("seed", 1), ("precision", {}), ("applied_violations", 1), ("episodes", 1),
                       ("configuration", "x"), ("rms", None), ("sha256", p.SOURCE)):
        bad = deepcopy(item)
        bad["seeds"][0][key] = value
        with pytest.raises(ValueError):
            p.replay(probes, [bad])
    for entries in ([item, item], [pair("outer100", 30)], [pair("final", 60)]):
        with pytest.raises(ValueError):
            p.replay(probes, entries)


@pytest.mark.parametrize("name", [*p.PROBES, *p.PHASES])
def test_explicit_allowlist(name):
    base = resolve("MARL", deep_a.experiment(2, "test"))
    model = make_learner("MARL", "cpu", base)
    saved = configuration(model)
    cfg = p.plan(name, "test", seed=0 if name in p.PROBES else None)
    assert resolve("MARL", cfg, checkpoint_configuration=saved) == cfg
    for section, field, value in [("goal", "radius", .32), ("wind", "force_observation_std", .01),
                                  ("runtime", "num_envs", 256), ("precision", "outer_bonus", 90),
                                  ("rewards", "progress", 5.)]:
        bad = deepcopy(cfg)
        bad[section][field] = value
        with pytest.raises(ValueError):
            resolve("MARL", bad, checkpoint_configuration=saved)
    if name in p.PHASES:
        p.bind(model, cfg["precision"])
        new = configuration(model)
        test = p.plan(name, "test", "b"*64, 390, seed=1)
        assert resolve("MARL", test, checkpoint_configuration=new)["precision"]["outer_bonus"] == 0
        with pytest.raises(ValueError):
            resolve("MARL", checkpoint_configuration=new)
        with pytest.raises(ValueError):
            resolve("MARL", p.plan("B", "test", seed=1), checkpoint_configuration=new)


def test_outer_payment_passive_across_rollout_drains():
    def execute(diag):
        torch.manual_seed(11)
        task, adapter = stand_in()
        task.cfg.outer_bonus = 100
        task.cfg.goal = _navigation.GoalConfig(radius=.3)
        adapter.enable_physical_diagnostics()
        if not diag:
            adapter.physical_diagnostics = task._physical_diagnostics = None
        states = [adapter.reset().states.clone()]
        task._desired_pos_w.copy_(task.data.root_link_pos_w)
        task._desired_pos_w[:, 0] += .31
        task.training_hold.fill_(134)
        for k in range(33):
            step = adapter.step(commands(True))
            states.extend([step.observations.states.clone(), *step.rewards.values()])
            if diag and (k+1) % 16 == 0:
                adapter.physical_diagnostics.drain()
        assert task.outer_paid.all() and not task.check_count.any()
        return [*states, task.outer_paid, task.training_hold, torch.get_rng_state()]

    torch.testing.assert_close(execute(True), execute(False), rtol=0, atol=0)
