# Four-controller comparison

Stage 8F.5 is software-only. The [plans](../examples/comparison/) are inputs
for owner review. No simulator job is scheduled by these files or by merging them.

## Selection and capacity

Both `train_agent.py` and `uav-train` accept `--task` with the names below
and `--preset comparison-v1`. An equivalent experiment fragment is
`{"task":"MARL_1C2H","preset":"comparison-v1"}`. Curriculum JSON puts the
preset under `common`. Use the same controller name for the CLI and JSON.
The two new names imply this preset. Fresh SARL and MARL without it retain
their original observations, rewards, networks and optimizer semantics.

| Controller | Actors | Training critics | Actor params | Critic params | Total |
|---|---|---|---:|---:|---:|
| SARL | 21 → 32 → 128 → 4 | 22 → 64 → 64 → 1 | 5,448 | 5,697 | 11,145 |
| MARL | Translation + Yaw | Two independent 45 → 40 → 24 → 1 | 5,414 | 5,698 | 11,112 |
| MARL_1C1H | Translation + Yaw | 45 → 42 → 86 → team scalar | 5,414 | 5,717 | 11,131 |
| MARL_1C2H | Translation + Yaw | 45 → 42 → 86 → two scalar heads | 5,414 | 5,804 | 11,218 |

Translation uses 27 → 44 → 44 → 4 (3,396 parameters) and Yaw uses
17 → 36 → 36 → 1 (2,018). Each design has 160 actor and 128 critic hidden
units. Counts include biases and trainable state-independent Gaussian log
standard deviations, with shared tensors counted once. Running moments and
Adam buffers are excluded. Each network uses two ELU layers and linear heads.
Change `networks.<actor>.hidden_sizes` or `critic_hidden_sizes` to customize
widths. Both actors must specify matching shared critic widths.

The asymmetric widths match aggregate capacity. Information, action coordinates,
branch counts and computation still differ. SARL directly commands collective and
three moments. The two simultaneous MARL policies control one quadcopter through
a collective, a projected virtual moment and a separate yaw command. Neither
actor receives the partner's current action. Matched seeds create both MARL actors
before any critic. Inference runs only the local actors. Training also computes
values, gradients and optimizer state. Parameter counts alone cannot predict timing.

## Inputs

Order before normalization is fixed by `uav_control.controllers.contract`.

* **SARL** uses body linear velocity, body rates, projected gravity, body goal
  displacement, body drag, four prior applied motor fractions, altitude and hold.
* **Translation** inserts the first two current body-to-world rotation columns
  between goal displacement and drag in that sequence.
* **Yaw** uses projected gravity, body goal displacement, wz, body drag, wx,
  wy, four prior applied motor fractions and hold.
* **Critics** receive SARL or Translation then Yaw, with one final remaining
  time value. Explicit state assembly reads the same post-reset row ages as
  the observations. Time stays out of actor preprocessing and inference.

Altitude is local z relative to the configured minimum divided by the altitude
span, normally `(z_local - 0.05) / 3.45`. Hold is consecutive samples strictly
inside 0.40 m divided by 150. Remaining time is `1 - age / 1000` at 50 Hz.
Clip each fraction to [0, 1]. Reset clears hold, motor history and command
references per row. Zero age gives one unit of time, while staggered initial
ages use the actual age. Leaving the sphere clears hold immediately. The
terminal sample can reach one before automatic reset.

## Mission and reward routing

At 100 Hz physics and 50 Hz control, retain the 20 s deadline, relative-air
drag, zero drag observation noise, 0–0.16 N motor forces and 5 N/s slew.
The first action establishes the smoothing and slew references. Recovery
bounds requests and charges for corrections. Strict mode also terminates on
infeasible requests. Altitude failure applies in both modes and overrides
simultaneous success. The 150th consecutive in-goal sample pays once and
terminates. Timeout alone has no terminal reward. Native timeouts never
bootstrap from a reset observation.

With dt = 0.02 s the preset uses the following raw contributions.

* **D** combines `10 (d_previous - d)` with `-20 tanh(0.75 d) dt`.
* **J** combines +200 success or −100 physical failure with
  `-10 Σ ((requested - applied) / 0.16)²` over the four motors.
* **T** is `-dt (0.05 ||v_body||² + 0.01 (wx² + wy²) + 1.5 Δcollective² + 0.1 ||ΔMxy / 0.002||²)`.
* **Y** is `-dt (0.01 wz² + 0.1 (ΔMz / 0.0005)²)`.

Deltas use consecutive requested commands in SI units. Moment denominators
and maximum motor force come from control settings. MARL uses projected
commands before gyro compensation. SARL uses bounded commands. The 0.1
coefficient is an initial setting. There is no elapsed-time charge.

The system and SARL receive D + J + T + Y. MARL and MARL_1C2H allocate
D + J/2 + T to Translation and D + J/2 + Y to Yaw. Subtract one D from
their sum to reconstruct the system. MARL_1C1H computes the system once and
uses one team target and advantage for both local PPO ratios.

## Optimization and persistence

Compared with 8F.4 the preset adds the matched architectures, altitude,
hold and critic timer. Training radius increases from 0.25 to 0.40 m.
Normalized command deltas replace the original moment smoothing and
the elapsed-time penalty drops to zero. The 8F.4 plans used seed 0 alone
in Stages 1–3. Both seeds now qualify separately in every stage.

Optimizers are separate. Gamma rises from 0.99 to 0.995 and the adaptive
actor LR ceiling falls from 0.01 to 0.001. Lambda stays 0.95, raw reward scales once by
0.01 and initial log standard deviation stays −1. Actor KL stops are
independent at 0.032 for SARL and 0.016 per MARL actor. Each actor uses
its own raw samples and old log probabilities. Execution receives copies.

Critics keep the initial LR fixed at 0.0005 for SARL or 0.0003 for MARL.
All owners reuse one aligned minibatch schedule. Each critic completes
every planned step, even after an actor stops. The two-head critic averages
two losses on aligned samples with separate old values, GAE targets, value
moments and normalized advantages. The team critic has one stream. Each
network owns one optimizer and input normalizer. Statistics freeze during
collection and optimization and update once afterward. A failed update
consumes its batch. Reports separate actor and `critic_*` optimizer steps.

Comparison checkpoints use version 3 with controller, input order, routing,
critic layout, limits, reward settings, weights, moments, optimizer and LR
state, progress and RNG. Each shared critic is saved once. Use a new output
path. Only compatible v3 continuations can resume this lineage. Native resume
restarts interaction in a fresh environment. Exact mock resume includes
interaction state. Existing v1/v2 loading and explicit v1 KL import remain
available for the original configurations. No historical conversion is provided.

## Revised MARL A

The explicit `marl-a-v2` preset uses the original MARL adapter and observation
order. Translation gets the first 25 features above, Yaw the first 16.
Each independent centralized critic sees the concatenation in that order
(41 features). The task tracks hold and time internally. The actors have
44/44 and 36/36 hidden units with 3,308 and 1,982 parameters. Each critic
has 40/24 hidden units and 2,689 parameters. Total capacity is 10,668.

This preset keeps the individual MARL allocation above with zero elapsed-time
charge and changes both normalized moment coefficients to 0.005. The physical
mixer still receives gyro compensation. The smoothing reference is the
projected command before compensation. Each original MAPPO optimizer owns
one policy and its value network. The joint gradient norm limit is 1. Both
follow that actor's adaptive rate (0.0003 initially, ceiling 0.008) and
stop together above mean epoch KL 0.016. Gamma is 0.99. The other agent
continues independently. Only compatible format 4 checkpoints can resume.

The [minimal example](../examples/marl-a-v2.json) resolves to the radial
Stage 1 task with zero wind and observation noise, fresh episode ages and
a strict 0.40 m, 150-step hold. Training bounds requests in recovery mode.
Use the standalone launcher for training, format 4 resume and strict evaluation.
The fixed, hybrid and strict-pair curriculum runners reject this preset and
its checkpoints during preflight. The example enables physical diagnostics
including approach, raw requests, corrections and applied violations without
adding any policy or critic features. From the repository root, a short
training invocation is

```bat
python train_agent.py --task MARL --preset marl-a-v2 --config examples\marl-a-v2.json --headless
```

Supply `--checkpoint PATH` to resume. For deterministic evaluation use
`--mode evaluate --checkpoint PATH` and set `control.request_violation_mode`
to `strict` in the evaluation input. Use a new managed output directory
for every launch. The preset currently supports only the Stage 1 scenario.

## Revised MARL A with deeper critics (D+)

The opt-in `marl-a-v3` preset retains revised A's local actors, untimed
Translation then Yaw state, flight commands, reward allocation and joint
optimization. Each independent critic now has ELU hidden widths 48, 48, 32
and a linear output (5,969 parameters each, 17,228 total including both
actors). The changed parameter shapes can shift initialization draws even
at seed 0. Format 5 persists the preset, contract and mission. It accepts
the Stage 1 distribution above and Stage 2 with radial range 1–2 m and
independent altitude 0.5–1.5 m. Evaluation must match the saved stage.
Training may move forward from Stage 1. No older weights are converted.

The [minimal example](../examples/marl-a-v3.json) sets the standalone block
defaults. Use the dedicated coordinator for early progression. From the root
with the prepared interpreter, the Stage 8F.10 review package supplies the
following Windows CMD entry point under the ignored validation directory.

```bat
python -B -u outputs\validation\8F10\campaign.py --execute
```

This command requires the verified source manifest, plans and ledger.
It revalidates completed work and refuses ambiguous launches. To reproduce
in a fresh checkout use the setup steps in the review report. A standalone
`train_agent.py` invocation does not run the paired evaluations.

`uav_control.deep_a.experiment` builds each headless input. The coordinator
calls `train_block` with a synchronous review callback. Every 30 updates
it pauses the live 1,024-environment trainer for two separate strict
64 × 1,000 tests (seeds 0 then 1). The periodic file stays canonical.
A full 120-update block ends with a fresh-environment resume if needed.
Each seed must complete at least 64 flights, win at least 85% and fail
physically on at most 15%. Timeout-only completions count. Applied
violations invalidate the evidence. Two consecutive passes stop a stage
immediately, including at the 360 or 600 additional update cap. Replay
ranks all passing pairs by worst-seed success, raw violation fraction,
mean post-entry RMS distance, in-goal angular then linear speed, completed
system return and earlier local update. Stage 2 starts from the Stage 1
winner with its original learner progress. A cap without a streak blocks
handoff. No further stage is scheduled.

Optional `FitObserver` measurements use frozen rollout predictions and GAE
targets in scaled reward units before value normalization. Explained variance
uses population variance and is undefined at target variance ≤ 1e-12.
Actor norms include log standard deviations. Both norms are measured before
the existing joint clip.

## D+ precision transition

Stage 2B is an explicit workflow for the selected format 5 Stage 2 learner.
Format 6 records the training phase, active radius, payment schedule, source
hash, block parent and progress. Strict tests use only a terminal +200. The
source network, optimizer, observation, motor and normalization contracts
stay unchanged. Neither the generic curriculum nor standalone training can
launch a precision campaign.

From the repository root, inspect the dry plan without loading Isaac Sim.

```bat
python -B -m dev.precision_transition
```

For a fresh authorized experiment, use the review package's reproduction
steps to prepare a new ignored validation directory with its native backend,
plans, verification manifest and empty ledger. The following command runs
that backend, including the headless probes, live pauses and bounded training.

```bat
python -B -u -m dev.precision_transition --execute outputs\validation\8F11
```

The driver runs two seeds per probe in A through E order. Only the worse
seed on A selects the first phase. At 85%, 60%, 30% or below 30%, begin
with Final, Outer 50, Outer 100 or Radius 35 respectively. Phases advance
in reverse order of this list. All share 180 additional updates, reviewed
every 30. Each seed must complete 64 flights and fail physically on at most
15%. Clearance requires 85% success except Outer 100 which requires 60%.
Final needs two consecutive passing pairs. Rank all passing Final pairs
using the D+ priorities above. A cap without a streak yields no continuation.

Radius 35 uses a 0.35 m hold. Subsequent phases use 0.30 m. Both split
phases pay a one-time credit after 150 continuous steps inside 0.40 m and
the remaining balance to 200 on full success. The active and outer holds
run concurrently. Failure and timeout-only flights keep past credits and
receive no new award. Final removes the credit. Goals, flag and counters
are episode-local and never enter actor or critic inputs. The active hold
in approach summaries uses the mission radius. Incidental 0.25 m holds
on looser missions are partial and cannot establish success at 0.25 m.

## D+ wind curriculum

The dedicated wind driver accepts the reviewed update 420 Final learner
and follows W, N, WN, Stage 3, Stage 3B and Stage 4. Inspect the plan from
the repository root without starting Isaac Sim.

```bat
python -B -m dev.wind_curriculum
```

Only a prepared validation directory with the reviewed local native backend,
preflight hashes and campaign ledger supports execution. The 8F.12 review
package includes those backend scripts and fresh setup instructions.
For an explicitly authorized run use the prepared directory once.

```bat
python -B -u -m dev.wind_curriculum --execute outputs/validation/8F12
```

Format 7 records the wind objective, geometry, parent hash and stage-local
block offset separately from retained learner progress. All missions use
150 consecutive steps inside 0.30 m and terminal-only +200. Every 30
updates the live trainer pauses for two strict seeds. Stages 3 and 3B
require 85% completed success, at most 15% failures and 55 of the 64
initial rows winning per seed. Stage 4 requires 95% success and at most
5% failures. Initial outcomes there are descriptive only. Two consecutive
passing pairs qualify before the stage cap check (600, 360, 1200 updates).
Use the highest D+ rank across all passing pairs per stage, including
isolated passes. Each fresh block restores the learner and starts new
episodes. Discarded tails remain charged. A blocked stage ends the run.

## Progression

Each `strict_pair` plan starts fresh at seed 0, with 512 environments and
[0, 0, 1] m starts. Sample horizontal radius uniformly, azimuth uniformly
and target altitude independently. Constant horizontal wind has independently
sampled speed and direction per row and lasts for one flight.

| Stage | Radius (m) | Absolute target z (m) | External wind (m/s) | Block cap | Success / failure |
|---|---|---|---|---:|---|
| 1 | 0–1 | 1 | zero | 16 | ≥85% / ≤15% |
| 2 | 1–2 | 0.5–1.5 | zero | 16 | ≥85% / ≤15% |
| 3 | 1–2 | 0.5–1.5 | constant 0–0.5 | 16 | ≥85% / ≤15% |
| 4 | 0–3 | 0.5–2 | constant 0–1.5 | 32 | ≥95% / ≤5% |

Each block is 491,520 training transitions (40 SARL or 60 MARL updates),
half the 8F.4 interval. The configurable caps preserve the previous transition
ceilings. Keep every block checkpoint and continue from the last checkpoint
across stages. The per-stage best ranks eligible pairs by worst-seed success,
then lower raw violation fraction, lower in-goal angular speed and higher
system return. It is recorded separately from the final checkpoint.

Each block requires two frozen deterministic strict evaluations, seeds 0
and 1, each 64 environments × 1,000 steps. Count evaluation separately.
Each seed must independently reach 64 completions and the listed thresholds.
Use integer count comparisons, including timeout-only completions and excluding
unfinished starts. Any applied motor violation invalidates the result.
Checkpoint and configuration hashes bind each receipt. Committed receipts
are rechecked after interruption. Ambiguous child attempts stop for inspection.
A missed pair at the cap stops progression. Compare at equal training experience
and disclose differing stage exposure. Legacy fixed and hybrid gates are unchanged.

The [precision experiment](../examples/comparison/precision.json) is for
evaluation only. It scores 0.25 m for 150 steps and can continue after a
0.40 m hold. The actor still sees the 0.40 m hold fraction. Precision never
controls progression. The example uses Stage 1 conditions.

## Retrospective recovery

Stage 8F.6 adds the optional top-level field `"retrospective": "v1"` to
`strict_pair` with `comparison-v1`. Omission preserves the original plan and
resume identity. V1 fixes the four stage distributions above and requires
the preset learners, fresh seed 0, 512 rows by default and zero initial age. It keeps
zero observation noise and the 0.40 m criterion for both strict pairs.
To generate the four input plans and validated resolved copies in a **new**
directory, use Windows CMD at the repository root. This command only writes JSON.

```bat
set "PY=C:\Users\USER\anaconda3\envs\env_isaaclab23\python.exe"
"%PY%" -B -m dev.recovery_plans outputs\r6plans
```

The `inputs` files are curriculum inputs. The `resolved` files record effective
settings for inspection. By default each training child runs one uninterrupted 786,432
transition block (1,536 control steps per row). SARL runs 64 updates and
saves every 16. Each MARL variant runs 96 updates and saves every 24.
The ordinary periodic writer uses cumulative learner updates. Resolve the
three candidates inside that child at offsets 196,608, 393,216 and 589,824
from its actual parent. Only `final.pt` represents the block endpoint.

1. Verify the training metrics, three candidates and final. Evaluate the
   final on both strict seeds. A pass advances immediately with the final.
2. After a valid miss, consider only those three candidates. Use the last
   245,760 training transitions at 512 rows through each save, inclusive (20 SARL or 30
   MARL updates). The first quarter needs the preceding same-stage block.
   Clear history on stage change. Empty updates occupy a slot. Divide total
   system episode return and successes by all completions, including failures
   and timeouts. Split at the update midpoint for completion-weighted half means.
3. Require at least 256 completions. Rule A requires mean ≥170, success ≥90%,
   ≥128 completions per half and a half-mean gap ≤10. Rule B accepts ≥95%
   success regardless of the mean or half counts. Thresholds are inclusive.
   Rank eligible saves by success fraction, then mean return, then later update.
   Recent rollouts may lag the saved policy. This ranking only selects a test.
4. Persist the evidence and choice. Evaluate at most one candidate, using
   the same two independent strict seed gates as the final, even at a stage
   cap. On a pass, retain that learner for the next stage or as the Stage 4
   result. Otherwise retain the final and continue until the stage cap.
   Reusing seeds for development selection cannot establish independent
   generalization. No precision or historical policy evaluation is involved.

The ceilings are 10/10/10/20 blocks, preserving 7,864,320 training transitions
per initial stage and 15,728,640 for Stage 4. No automatic extension occurs.
Per controller the maxima are 39,321,600 training and 12,800,000 evaluation
transitions in 250 child launches. Across four controllers the ceilings are
157,286,400 and 51,200,000 transitions respectively. These are planning limits.
No native execution is authorized by generating these plans.

### Stage 8F.7 schedule

The optional 1,024-row schedule keeps 1,536 steps per row (30.72 s across
resets), the 20 s timeout, the same update counts, save intervals, moving
window in updates and 10/10/10/20 block caps. Generate both sets with the
first-stage review boundary already included in each resolved plan.

```bat
"%PY%" -B -m dev.recovery_plans outputs\87\p1 --num-envs 1024 --pause-after-first
"%PY%" -B -m dev.recovery_plans outputs\87\p5 --pause-after-first
```

| Training rows | SARL / MARL stride | Block | Candidate offsets | Window | Caps per stage 1–3 / stage 4 |
|---|---|---:|---|---:|---|
| 512 | 12,288 / 8,192 | 786,432 | 196,608 / 393,216 / 589,824 | 245,760 | 7,864,320 / 15,728,640 |
| 1,024 | 24,576 / 16,384 | 1,572,864 | 393,216 / 786,432 / 1,179,648 | 491,520 | 15,728,640 / 31,457,280 |

Rollout and minibatch sizes double. At 1,024 rows the training ceiling is
78,643,200 transitions per controller, 314,572,800 across four. Both strict
seeds still use 64 × 1,000 each. Evaluation and launch ceilings are unchanged.
Use the input JSON and a separate fresh run directory for each controller.
After all four have attempted Stage 1, resume each verified paused run using
its original input and directory. Never change sizes on resume. A diagnosed
capacity fallback requires a fresh 512-row run and separate accounting.

### Accounting and interruption

`spent_transitions` charges every completed block once to its stage and run.
`progress` follows the retained v3 checkpoint with its own optimizer, LR,
normalizer and RNG state. Native continuation starts fresh episodes. A 75%
recovery from zero spends 786,432 and retains 589,824. The next full block
with a passing final reaches 1,572,864 spent and 1,376,256 retained. Evaluation
costs 256,000 then 128,000. Discarded experience is never refunded.

The single-writer scheduler commits each phase atomically. Final and fallback
receipts use separate per-block `e0/e1` and `f0/f1` directories. Resume with
the original plan and directory. A read-only replay rechecks the saved
requests, parent identities, checkpoint counters, hashes, metrics, per-seed
receipts, selection and totals before dispatch. A successful uncommitted
child is verified and reused. Missing committed evidence, ambiguous attempts,
applied motor violations and invalid results stop the run for inspection.
No alternative checkpoint can bypass a verification error.

`state.json` keeps each parent, both roles, selection evidence, decision,
discarded tail and interruption history. `summary.json` distinguishes the
per-stage `best`, `last` and `selected` checkpoints, flight totals and
evaluation time and cost by role. Plot `curves.csv` against `spent_transitions`.
Its `transitions` column is true learner progress, which may repeat. Stage
starts and discarded updates are marked. `evaluations.csv` identifies the
policy and seed, policy position, decision position, outcomes, interventions
and in-goal motion. The existing `--curves-only` option writes `snapshot.csv`
and `snapshot-evaluations.csv` for enabled runs without dispatching children.

## Diagnostics

With physical diagnostics enabled, `approach/` summarizes completed episodes
overall, by initial horizontal distance, by eight 45° azimuth sectors starting
at +x, and by their intersections. It includes initial radius, angle, height
difference, wind components and speed, minimum 3D distance, start-inside and
arrival counts, first-entry time, post-entry duration and RMS distance,
failure before or after entry, and longest holds. Start-inside means entry at
time zero. Post-entry samples include the entry step and any later excursions.
Conditional means use arrivals or occupied samples as appropriate. On 0.40 m
flights `hold25_partial_s_mean` can be censored by early termination.

Raw requests, actual corrections and applied violations have separate counters.
System, agent or team and component returns include success-only and timeout-only
means when defined. Training records bounded `goal_input/` normalized maxima
and clipped fractions. Summaries retain unfinished rows across reporting windows
without accumulating full trajectories.

## Offline verification

Run from the repository root in Windows CMD with the prepared environment.
The commands use tensor fixtures, mocked native interfaces and synthetic receipts.

```bat
set "PY=C:\Users\USER\anaconda3\envs\env_isaaclab23\python.exe"
"%PY%" -B -m pytest -q tests/test_comparison_workflow.py tests/test_curriculum.py tests/test_comparison.py tests/test_comparison_task.py tests/test_recovery.py --tb=short
"%PY%" -B -m pytest -q --tb=short
git diff --check
git status --short --branch -uall
```

The workflow tests parse every example. CPU checks require no simulator.
CUDA cases run when available. These checks establish software behavior only.
Flight performance, simulator compatibility and curriculum outcomes require
separately authorized native work.
