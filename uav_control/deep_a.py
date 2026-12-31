"""Bounded D+ progression. Receipts come from isolated, verified evaluation processes."""

import math
from pathlib import Path

from .controllers import DEEP_A


CAPS = {1: 360, 2: 600}
STRIDE = 16384
INTERVAL = 30
BLOCK = 120
EVALUATION = 64000


def experiment(stage, output, *, seed=None):
    """One fresh 120-update block or one frozen test. Stage offsets are always multiples of 30."""
    if stage not in CAPS or seed not in (None, 0, 1):
        raise ValueError("Invalid D+ stage or evaluation seed")
    test = seed is not None
    return dict(task="MARL", preset=DEEP_A,
                scenario=dict(mode="radial", horizontal_distance_range=[stage - 1., float(stage)],
                              goal_z_range=[1., 1.] if stage == 1 else [.5, 1.5]),
                control=dict(request_violation_mode="strict" if test else "recovery"),
                runtime=dict(num_envs=64 if test else 1024, updates=0 if test else BLOCK,
                             seed=seed if test else 0, device="cuda:0", headless=True, output_dir=str(output),
                             managed_outputs=True, checkpoint_interval=0 if test else INTERVAL,
                             tensorboard=not test, physical_diagnostics=True, randomize_initial_age=False,
                             eval_steps=1000))


def train_block(trainer, args, outputs, decide):
    """Block synchronously inside the live trainer until both receipts have been checked."""
    from .launcher import train_updates

    start = trainer.progress.updates
    if start % INTERVAL or args.updates != BLOCK or args.checkpoint_interval != INTERVAL or not outputs.path:
        raise ValueError("Invalid D+ block schedule")

    def review(current, sink):
        update = current.progress.updates
        if update % INTERVAL:
            return False
        path = Path(sink.path) / "checkpoints" / f"update_{update:06d}.pt"
        decision = decide(update - start, path)
        if decision not in ("continue", "qualified", "blocked"):
            raise ValueError("Missing D+ decision")
        return decision != "continue"

    train_updates(trainer, args, outputs, review=review)


def passes(row):
    counts = ("episodes", "successes", "failures", "timeouts", "starts", "unfinished",
              "raw_steps", "corrected_steps", "applied_violations", "arrivals", "cost")
    if any(type(row.get(k)) is not int or not 0 <= row[k] <= EVALUATION for k in counts):
        raise ValueError("Invalid flight counters")
    n, w, f = row["episodes"], row["successes"], row["failures"]
    if (row["deterministic"] is not True or row["mode"] != "strict" or row["cost"] != EVALUATION
            or row["applied_violations"] or n != w + f + row["timeouts"]
            or not 64 <= row["starts"] == n + row["unfinished"] or row["unfinished"] > 64
            or row["raw_steps"] > f or row["raw_fraction"] != row["raw_steps"] / EVALUATION
            or not w <= row["arrivals"] <= n or not 0 <= row["occupancy"] <= 1
            or (w and not row["occupancy"])):
        raise ValueError("Unsafe or inconsistent strict evidence")
    for key, defined in (("system", n), ("rms", row["arrivals"]),
                         ("angular", row["occupancy"]), ("linear", row["occupancy"])):
        value = row.get(key)
        if defined:
            if type(value) not in (int, float) or not math.isfinite(value) or (key != "system" and value < 0):
                raise ValueError(f"Missing or invalid {key}")
        elif value is not None:
            raise ValueError(f"Undefined {key} must be null")
    return n >= 64 and 100 * w >= 85 * n and 100 * f <= 15 * n


def _rank(pair):
    def worst(key, direction):
        values = [r.get(key) for r in pair]
        return None if None in values else min(direction * v for v in values)

    return [min(r["successes"] / r["episodes"] for r in pair) if all(r["episodes"] for r in pair) else None,
            worst("raw_fraction", -1), worst("rms", -1), worst("angular", -1),
            worst("linear", -1), worst("system", 1)]


def replay(stage, parent_update, records):
    """Recompute from ordered evidence, including isolated passes. Reject any work past the stop."""
    if (stage not in CAPS or (stage == 1 and parent_update != 0)
            or (stage == 2 and not (0 < parent_update <= CAPS[1] and parent_update % INTERVAL == 0))):
        raise ValueError("Invalid stage parent")
    streak = 0
    state = "continue"
    seen = set()
    decisions = []
    for index, item in enumerate(records, 1):
        local = index * INTERVAL
        digest = item["sha256"]
        pair = item["seeds"]
        if (state != "continue" or item["stage"] != stage or item["local"] != local
                or item["update"] != parent_update + local or not item["checkpoint"]
                or not digest or digest in seen or len(pair) != 2 or len(item["configs"]) != 2
                or not item["source"] or not all(item["configs"])):
            raise ValueError("Duplicate, stale or out-of-order checkpoint")
        seen.add(digest)
        checks = []
        for seed, row in enumerate(pair):
            if (row["seed"] != seed or row["sha256"] != digest or row["parent"] != item["checkpoint"]
                    or row["configuration"] != item["configs"][seed] or row["source"] != item["source"]
                    or row["stage"] != stage or row["local"] != local):
                raise ValueError("Stale strict evidence")
            checks.append(passes(row))
        eligible = all(checks)
        streak = streak + 1 if eligible else 0
        decisions.append(dict(item, passed=checks, eligible=eligible, streak=streak, rank=_rank(pair)))
        if streak == 2:
            state = "qualified"
        elif local == CAPS[stage]:
            state = "blocked"

    def best(rows):
        # Stable max keeps the earliest tie. Missing diagnostics sort last on observed misses.
        return max(rows, key=lambda d: tuple(-math.inf if v is None else v for v in d["rank"]), default=None)

    wins = [d for d in decisions if d["eligible"]]
    winner = best(wins)
    return dict(stage=stage, parent_update=parent_update, state=state, decisions=decisions,
                first=wins[0]["local"] if wins else None, last=decisions[-1] if decisions else None,
                best_observed=best(decisions), best_qualifying=winner,
                selected=winner if state == "qualified" else None,
                train=len(records) * INTERVAL * STRIDE, evaluate=len(records) * 2 * EVALUATION)


class FitObserver:
    """Detached rollout fit and pre-clip norms for one independent actor/critic."""

    def begin(self, predictions, targets):
        target = targets.reshape(-1).double()
        error = target - predictions.reshape(-1).double()
        variance = target.var(unbiased=False).item()
        self.fit = dict(mse=error.square().mean().item(), target_variance=variance,
                        ev=1 - error.var(unbiased=False).item() / variance if variance > 1e-12 else None)
        self.steps = []

    def before_clip(self, model):
        import torch
        groups = ([], [])
        for name, parameter in model.named_parameters():
            groups[int(name.startswith("value_"))].append(parameter.grad.detach().norm())
        self.norms = [torch.stack(group).norm() for group in groups]

    def after_clip(self, joint):
        self.steps.append((*self.norms, joint.detach()))

    def report(self):
        import torch
        norms = torch.stack([torch.stack(step) for step in self.steps]).double()
        actor, critic, joint = norms.unbind(1)
        torch.testing.assert_close(actor.square() + critic.square(), joint.square(), rtol=1e-5, atol=1e-12)
        return dict(self.fit, actor_norm=actor.mean().item(), critic_norm=critic.mean().item(),
                    joint_norm=joint.mean().item(), clip_count=int((joint > 1).sum()),
                    clip_frequency=(joint > 1).double().mean().item(), steps=norms.tolist())
