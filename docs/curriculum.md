# Checkpoint-based curricula

For the opt-in `strict_pair` mode see the [four comparison plans](four-controllers.md#progression).
It uses two separate strict receipts at every block and preserves best and last
checkpoints by stage. The fixed and hybrid modes below keep their existing gates.

From the repository root, use the [prepared environment](../README.md#prepared-isaac-lab-environment)
and a new, short output path. The [runnable example](../examples/curriculum-smoke.json)
uses 64 environments and one complete SARL update per stage. For MARL, change
`task` to `MARL` and both block and maximum budgets to 1,024 in each stage.

```powershell
python -m uav_control.curriculum examples/curriculum-smoke.json --run-dir outputs/check
```

The example checks configuration, checkpoint handoff and evaluation. Its
32-step evaluations cannot meet the 150-step hold. For actual policy training,
choose longer evaluation horizons and explicitly authorized budgets. Review
returns and motion over time. Neither scheduled advancement nor a hybrid pass
establishes convergence.

## JSON settings

| Field | Meaning |
| --- | --- |
| `name`, `task`, `mode` | Nonempty name, `SARL` or `MARL`, and `fixed` or `hybrid`. |
| `common` | [Experiment sections](training-workflow.md#experiment-configuration) shared across stages. Set `runtime.num_envs` explicitly. Select `"rewards": {"profile": "refined"}` for the refined objective. |
| `moving_window` | Optional number of recent training updates within one stage, default 10. |
| `stages` | Nonempty ordered list of stage objects. |

Common runtime options are `num_envs`, `seed`, `device`, `rendering_mode`,
`checkpoint_interval`, `tensorboard` and `randomize_initial_age`. Headless mode,
managed output and physical diagnostics are always enabled. Initial age
staggering applies only to fresh training. The orchestrator owns update counts,
evaluation lengths and output paths. All stages use the same learners, networks,
control limits, observation noise, rewards and goal criteria.

Each stage has a unique nonempty string `id`, positive `block_transitions` and
`max_transitions`, and optional `min_transitions` (default 0). An optional
`scenario` or `wind` object replaces the corresponding common object in full,
with force observation noise inherited from common. Omitted sections inherit
common settings. Use `pause_after: true` to stop for review before the next
stage. The current checkpoint remains available.

Budgets count **training system transitions**. One update costs training
environments × resolved rollout horizon, including for MAPPO. At 512
environments a 245,760-transition block gives 20 default SARL updates or 30
MARL updates. This is an accounting example only. Blocks must contain whole
updates. Both budget boundaries must be whole blocks with minimum ≤ maximum.
Maximum must also end on an evaluation interval. Evaluation transitions and
wall times are tracked separately.

**Fixed** advances at the maximum. Evaluation is optional. **Hybrid** requires
both `evaluation` and `gate` on every stage. To try hybrid logic, set the
top-level mode to `hybrid` and replace the stages array with a list containing
a stage like this deliberately short software check.

```json
{
  "id": "hold",
  "scenario": {"mode": "fixed", "goal_position": [0, 0, 1]},
  "wind": {"mode": "zero"},
  "block_transitions": 1536,
  "min_transitions": 1536,
  "max_transitions": 3072,
  "evaluation": {"every_blocks": 1, "num_envs": 16, "steps": 32, "seed": 0},
  "gate": {"min_success_rate": 0.9, "max_failure_rate": 0.1, "min_episodes": 16, "consecutive": 2}
}
```

Each scheduled evaluation uses the stage settings, fixed seed, deterministic
actions and a fresh simulator. Both rates divide by **completed UAV episodes**.
Physical failure takes precedence. Timeout-only episodes count in the
denominator. Unfinished episodes do not. An empty denominator gives undefined
rates. Only evaluations at or beyond the minimum budget count toward the
streak. Insufficient episodes or a missed inclusive threshold reset it.
Blocks between evaluations preserve it. A qualifying streak advances the
stage, even at the limit. Otherwise reaching the limit stops the entire
curriculum with `budget_exhausted`. Check the status even on a zero exit.

## Continuation and recovery

Each child runs sequentially in the current interpreter through the native
launcher. A new run optionally accepts `--checkpoint PATH` for a trusted,
compatible learner. Its saved network and learner settings supply defaults,
and conflicting overrides fail. Use the originating physical settings where
needed, since checkpoints omit them. Historical 15-input SARL and 9- or
10-input Yaw checkpoints require the originating revision.
Set `common.control.request_violation_mode` once for the run. The hybrid
gate counts positional successes even when recovery intervenes. Use separate
[strict evaluations](training-workflow.md#control-settings) to assess feasibility.
[Native resume](training-workflow.md#checkpoint-contents-and-resume) retains
weights, Adam state, adaptive rates, normalizers, training RNG and cumulative
progress. Every block starts fresh episodes. The first stage budget counts
only its new training transitions.

To resume an interrupted, failed or paused run, use the **same JSON** and
directory. Keep the run tree and starting checkpoint at their recorded paths.
After a force kill, first ensure the previous simulator process has exited.
Only one orchestrator may own a run directory.

```powershell
python -m uav_control.curriculum examples/curriculum-smoke.json --run-dir outputs/check --resume
```

The atomic state commits training before evaluation. A pending evaluation can
retry without training again. A successful child exit receipt allows recovery
to verify a completed child after an interruption before state commit. Attempts
without a successful receipt or with rejected artifacts remain on disk and may
be repeated. Recovery works at block boundaries. A changed source checkpoint
must be restored from a trusted copy before continuing.

Ordinary resume leaves a completed or exhausted run stopped. With explicit
authorization, raise only the exhausted stage's **total** limit. For the
hybrid example saved as `hold.json`, one extra block raises 3,072 to 4,608.

```powershell
python -m uav_control.curriculum hold.json --run-dir outputs/hold --resume --extend-to 4608
```

The new total must be larger and aligned with evaluation intervals. The
extension is recorded and preserves the checkpoint, counters and eligible
streak. No resource limit increases automatically.

## Inspecting a run

- `curriculum.json` and `resolved.json` preserve input settings and each
  stage's train/evaluate templates. Each attempt records the actual input,
  command, stdout, stderr and exit receipt under `children/`.
- `state.json` is authoritative. It records status, cumulative progress, stage
  position, budgets, checkpoint hashes, child paths, block decisions, reasons,
  physical evaluation rates and timing. `summary.json` summarizes a normal stop.
- Follow each block's `train.run` and `evaluation.run` to the original
  [managed artifacts](training-workflow.md#managed-artifacts-and-metrics).
  Use training JSONL for optimizer statistics and raw returns, evaluation
  results for frozen-policy [physical diagnostics](physical-diagnostics.md),
  and optional TensorBoard events for individual training blocks.
- At a normal stop, open `curves.csv` and plot `system_moving` or the policy
  columns against cumulative `transitions`, grouping by `stage`. Moving means
  weight each update by completed episodes, reset per stage and stay blank
  when the window has no completions. Evaluation columns appear only at
  evaluated block endpoints.

For a snapshot of recorded blocks during a run, add `--curves-only` to the
original command. This writes `snapshot.csv` without starting a simulator.
