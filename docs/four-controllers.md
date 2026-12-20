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
"%PY%" -B -m pytest -q tests/test_comparison.py tests/test_comparison_task.py tests/test_comparison_workflow.py --tb=short
"%PY%" -B -m pytest -q --tb=short
git diff --check
git status --short --branch -uall
```

The workflow tests parse every example. CPU checks require no simulator.
CUDA cases run when available. These checks establish software behavior only.
Flight performance, simulator compatibility and curriculum outcomes require
separately authorized native work.
