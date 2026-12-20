# PPO/MAPPO training workflow

The workflow composes the learners with tensor environment interfaces,
persistent collectors, bounded training, checkpoint/resume, and evaluation. The
CPU fixtures under `dev/` verify software behavior; they implement no UAV physics.
Core modules import neither Gymnasium nor Isaac Lab/Sim.

## Experiment configuration

The optional top-level `"preset": "comparison-v1"` selects the
[four-controller workflow](four-controllers.md) with separate actor and critic
steps and version 3 checkpoints. The original configuration and v1/v2
compatibility rules below still apply to experiments without a preset.

The native launcher accepts `--config experiment.json`. Fresh-run precedence is
existing defaults, then JSON, then **explicit** CLI runtime options (including
options equal to their defaults). `--task SARL|MARL` remains required. The
optional top-level JSON fields are `task` (must match CLI), `runtime`, `control`,
`scenario`, `wind`, `goal`, `rewards`, `networks`, and `learners`. Unknown/duplicate fields, nonfinite JSON numbers, invalid dataclass
values, and incompatible task configurations are rejected before AppLauncher
starts the simulator. Relative config, output, and checkpoint paths use the
working directory, not the JSON file's directory.

`networks` and `learners` are keyed by `policy` for SARL or `Translation` / `Yaw`
for MARL. Each nested object overrides fields from the existing
[`NetworkConfig`](../uav_control/networks.py), [`PPOConfig`](../uav_control/ppo.py),
or [`MAPPOConfig`](../uav_control/mappo.py). Omitted agents/fields keep their
defaults. Widths use JSON arrays. Network options include `hidden_sizes`,
`critic_hidden_sizes`, `shared`, `activation`, `initial_log_std`,
`trainable_log_std`, `min_log_std`, and `max_log_std`. Every existing learner
dataclass field is supported, subject to native constraints. Native dimensions
are fixed; MARL requires separate actor/critic trunks and equal agent horizons.
Native `bootstrap_truncations` must remain false.

For example, save this as `experiment.json` for independent MARL architectures
and learner settings:

```json
{
  "task": "MARL",
  "runtime": {
    "num_envs": 64, "updates": 10, "seed": 0, "device": "cuda:0",
    "headless": true, "checkpoint_interval": 5, "tensorboard": true
  },
  "networks": {
    "Translation": {"hidden_sizes": [64, 32], "critic_hidden_sizes": [64, 64], "activation": "elu"},
    "Yaw": {"hidden_sizes": [32], "critic_hidden_sizes": [32, 32], "initial_log_std": -0.5}
  },
  "learners": {
    "Translation": {"learning_rate": 0.0002, "learning_epochs": 4},
    "Yaw": {"learning_rate": 0.0003, "entropy_coefficient": 0.001}
  }
}
```

Use `python train_agent.py --task MARL --config experiment.json`. A SARL example
is `{"networks":{"policy":{"hidden_sizes":[128,64],"activation":"tanh"}},
"learners":{"policy":{"learning_rate":0.0003,"learning_epochs":4}}}` with
`--task SARL`. Custom critic widths for SARL also require `"shared": false`.
These examples change supported settings, not the project defaults.

| Runtime JSON field | Default | CLI override |
| --- | --- | --- |
| `num_envs` | `null` (task default 4096) | `--num_envs` |
| `updates`, `seed` | `10`, `0` | `--updates`, `--seed` |
| `device` | `"cuda:0"` | `--device` |
| `headless` | `false` | `--headless`, `--no-headless` |
| `rendering_mode` | `null` (Isaac Lab/Kit default) | `--rendering_mode` (`balanced`, `quality`, `performance`) |
| `output_dir`, `managed_outputs` | `"outputs"`, `true` | `--output-dir`, `--[no-]managed-outputs` |
| `checkpoint_interval` | `100` completed updates | `--checkpoint-interval` (`0` disables periodic saves) |
| `tensorboard` | `false` | `--[no-]tensorboard` |
| `physical_diagnostics` | `false` | `--[no-]physical-diagnostics` |
| `randomize_initial_age` | `false` | `--[no-]randomize-initial-age` |
| `eval_steps` | `1000` | `--eval-steps` |

Fresh training can stagger initial timeouts by sampling integer ages uniformly
from zero through 999 on its first reset only. This shortens the first available
time horizon. Lengths, returns and diagnostics count only actual steps from the
reset pose. All subsequent resets start at zero, including full batches.
Evaluation and native resume force this option off, even with a reused config.
Both `config.json` and `metadata.json` record the effective value.

Other AppLauncher options remain CLI-only. Isaac Lab still resolves its own
environment variables and launch options; metadata records the effective
headless/device settings. Mode, source checkpoint, explicit checkpoint export,
and legacy telemetry retain their existing CLI options.

On resume/evaluation, checkpoint network and learner configurations are
authoritative. Only explicitly supplied JSON learning fields are compared;
matching values are accepted and conflicts rejected. Runtime overrides such as
device, environment count, additional updates, and output directory are allowed.
Saved `config.json` can be reused, with explicit CLI runtime overrides.

### Control settings

Fresh native runs set `networks.<agent>.initial_log_std` to −1.0 for policy,
Translation and Yaw. Each is configurable. Standalone NetworkConfig defaults,
Gaussian sampling and optimizer settings are unchanged. The following optional
top-level object shows the shared defaults for both native tasks.

```json
{
  "control": {
    "min_motor_force": 0.0, "max_motor_force": 0.16, "motor_force_rate": 5.0,
    "min_altitude": 0.05, "max_altitude": 3.5,
    "thrust_to_weight": 1.9, "roll_pitch_moment": 0.002, "yaw_moment": 0.0005,
    "request_violation_mode": "strict"
  }
}
```

Forces use N, rate uses N/s per motor, altitudes use m, and moment budgets
use N·m. Thrust-to-weight is dimensionless. Values must be finite, bounds
ordered, minimum thrust nonnegative, and scales and rate positive. Invalid
settings fail before simulator startup. Config and metadata record effective
limits. Metadata also records control interval, maximum per-step change and
model yaw inertia. Reuse the originating experiment JSON for custom physical
settings on resume or evaluation. The learner checkpoint alone does not store
them. Older checkpoints retain their own learner and network configuration.

The default `strict` mode treats a rotor request outside the force or change
limits as a physical failure, even on the goal threshold. In `recovery` mode
the same request is recorded and bounded. It does not end the episode or
trigger the terminal failure penalty by itself. Altitude failures, timeouts
and the positional success rule remain active. Both modes reconstruct the
applied wrench from the bounded allocation. See [actuator feedback and
checkpoint dimensions](isaaclab-integration.md).

For example, save the following as `recovery.json`. The coefficient −10
is an experimental choice. The default zero disables the term.

```json
{
  "control": {"request_violation_mode": "recovery"},
  "rewards": {"profile": "refined", "motor_violation_penalty": -10}
}
```

Copy this file to `strict.json` and change only `request_violation_mode`
to `strict`. Keep the same scenario, wind, goal and reward sections in both
files when customizing. To compare deterministic policies, set `$checkpoint`
to the training run's `checkpoints/final.pt` after training.

```powershell
python train_agent.py --headless --task MARL --config recovery.json --physical-diagnostics
foreach ($config in 'recovery.json', 'strict.json') {
    python train_agent.py --headless --task MARL --mode evaluate --checkpoint $checkpoint --config $config --physical-diagnostics --num_envs 64 --eval-steps 1000 --seed 0
}
```

Compare the [request and success diagnostics](physical-diagnostics.md#actuator-intervention).
A recovery-mode success can involve actuator corrections. Strict evaluation
can follow different trajectories after the first violation.

### Navigation scenarios

Both tasks accept the same [JSON examples](../README.md#navigation-scenarios).
`scenario` sets the launch and target positions. The separate `goal` section
controls the success criterion and bonus. Each position is a local `[x, y, z]`
in metres. The scene origin is added once to obtain world coordinates.

Every resolved scenario contains `mode` (default `"fixed"`), `start_position`
(default `[0, 0, 1]` in all modes) and only the fields in the corresponding row.

| Mode | Goal fields | Sampling at reset |
| --- | --- | --- |
| `fixed` | `goal_position` defaults to `[1, 0, 1]` | Use this local point even when the launch position changes. No goal RNG draws. |
| `uniform_box` | Require `goal_x_range`, `goal_y_range`, `goal_z_range` | Sample each local coordinate independently and uniformly. |
| `radial` | Require `horizontal_distance_range`, `goal_z_range` | Sample radius, direction and local altitude independently and uniformly. |

Ranges are `[low, high]` with `low <= high`. Equal endpoints fix that value.
Cartesian bounds constrain coordinates, so they do not directly set the
flight distance. Hover targets, including points at the start, are kept.
Radial mode gives equal probability to equal-width radius intervals. This
differs from uniform-area sampling over an annulus, which gives more weight
to larger radii. For a sampled radius `r` and an angle `θ` drawn uniformly
from `[0, 2π)`, the local horizontal goal is
`(start_x + r cos θ, start_y + r sin θ)`. The initial 3D distance is
`sqrt(r² + (goal_z − start_z)²)`.

The launcher rejects unknown or inactive fields, explicit nulls, wrong array
lengths, nonnumeric values, negative radii and reversed ranges. Coordinates
and range spans must be finite in float32. Launch and target altitudes must
fall within the inclusive `control.min_altitude` and `control.max_altitude`
limits, including both endpoints of a sampled range.

Each resetting environment draws its own goal from the experiment's PyTorch
RNG. Continuing rows keep their goals. Repeating draws requires the same
seed, device, RNG use and sequence of reset batches. SARL and MARL can end
episodes at different times and consume different random draws. Use the same
fixed scenario for a paired comparison.

Managed `config.json` and `metadata.json` record the resolved scenario.
Use the originating `--config <run>/config.json` alongside `--checkpoint` for
resume or evaluation. This reuses the distribution, without restoring sampled
goals or a simulator trajectory. Older JSON files without `scenario` use the
fixed defaults. Historical checkpoints alone cannot identify their original
scenario.

### Wind settings

The top-level `wind` object works with either task and every navigation
scenario. See the [JSON examples](../README.md#wind-disturbances). Omit
`wind` or use `{}` for the original still-air baseline. All modes accept
`force_observation_std`, the standard deviation of independent measurement
noise per body axis (default 0.003 N). Use zero for a noiseless reading.

| `mode` | Required settings | Physical wind |
| --- | --- | --- |
| `zero` (default) | None | Exactly zero, with no wind RNG draws. |
| `constant` | `assignment` and its vector or range | One vector held for each episode. |
| `gaussian` | Same assignment fields plus `sigma` and `correlation_time` | Episode mean plus a time-varying Gaussian deviation. |

All velocities are in world axes in m/s. For `constant` and `gaussian`,
choose exactly one assignment for the mean vector.

| `assignment` | Field | How the mean is chosen |
| --- | --- | --- |
| `fixed_vector` | `vector: [vx, vy, vz]` | Same signed components for every environment. |
| `eight_directions` | `speed_range: [low, high]` | Independent uniform choice of 0°, 45°, …, 315°. Diagonal unit components have magnitude 1/√2. Counts can differ by heading. |
| `random_direction` | `speed_range: [low, high]` | Independent uniform angle on [0, 2π). |

The two randomized assignments draw speed uniformly and independently of
angle at each row's reset. Angle runs from +x toward +y and indicates where
the air moves. The mean vector is `speed × [cos θ, sin θ, 0]`. Equal range
endpoints fix the speed. Set `0 ≤ low ≤ high`. Use a fixed vector to repeat
a specific direction across all episodes.

In Gaussian mode, `sigma` is the stationary **standard deviation** in m/s.
A scalar expands to three equal components in saved JSON. A three-element
array sets x, y and z separately. Variance on each axis is its σ². Set the
third component to zero to keep a horizontal mean free of vertical fluctuations.
At reset each component starts with an independent draw from N(0, σ²).
For control interval Δt and positive `correlation_time` τ in seconds, the
discrete Ornstein–Uhlenbeck update is

```text
α = exp(−Δt / τ)
δ_next = α δ + σ sqrt(1 − α²) ε
wind = episode_mean + δ_next
```

Each ε is an independent standard normal draw per row, axis and interval.
After one correlation time the expected correlation of the deviation is 1/e.
Zero correlation time gives α = 0 and independent deviations at every step.
All-zero σ skips fluctuation draws and gives the assigned mean exactly.
The speed range bounds the mean. Gaussian deviations are unbounded and
unclipped, so actual speeds can exceed that range. This simplified disturbance
model has no atmospheric turbulence validation.

All numeric inputs must be finite float32 values. Standard deviations,
correlation time and speeds must be nonnegative. Unknown, inactive, null
or missing required fields fail validation before simulator startup.
`config.json` and `metadata.json` retain the effective active settings.

Only resetting environments receive new assignments and initial deviations.
The experiment's PyTorch RNG also supplies policy, goal and observation draws.
Repeatability depends on device, seed, reset batches, step sequence and other
RNG consumption. SARL and MARL can follow different wind trajectories at the
same seed. Reuse the originating `--config` with `--checkpoint` to retain the
model settings. Native resume starts fresh physical episodes and wind states.
Deterministic evaluation selects deterministic actions while stochastic wind
and measurement noise remain active as configured.

### Goal and reward settings

Both tasks accept the same optional top-level objects. These are the defaults.

```json
{
  "goal": {
    "radius": 0.25, "hover_seconds": 3.0, "bonus": 200.0,
    "terminate_on_success": true
  },
  "rewards": {
    "profile": "legacy", "time_penalty": 0.0, "failure_penalty": 0.0, "motor_violation_penalty": 0.0,
    "distance_reward_scale": 20.0, "distance_factor": 0.75, "distance_offset": 2.0,
    "progress": 0.8, "linear_velocity": -0.05, "angular_velocity": -0.01,
    "thrust_smoothing": -1.5, "moment_smoothing": -1.5
  }
}
```

Omitting `profile` selects `legacy`. Use `{"rewards":{"profile":"refined"}}`
to select the zero-at-goal distance penalty and change four defaults.
The distance offset becomes 0 m and progress pays 10 per metre of approach
without a timestep factor. Legacy progress multiplies the distance change by
0.8 **and** the control interval. Refined adds `time_penalty` (−1 per second)
and `failure_penalty` (−100 once per physical failure). Both must be zero
for legacy. Explicit values override profile defaults, so remove old overrides
when switching profiles. JSON nulls are invalid.

For refined, `angular_velocity_xy` weights squared roll and pitch rates,
and `angular_velocity_z` weights squared yaw rate. Each omitted coefficient
inherits `angular_velocity` (default −0.01). An explicit axis value, including
zero, overrides that fallback. Both effective values are saved. For example,
`{"rewards":{"profile":"refined","angular_velocity_z":-0.005}}` halves the
yaw cost. Legacy uses the single coefficient and rejects differing axis
values. All three coefficients must be nonpositive.

`motor_violation_penalty` is finite and nonpositive. Only `refined` accepts
a nonzero coefficient. On each control transition it multiplies the sum
over four rotors of `((requested - applied) / max_motor_force) ** 2`, with
no time factor. This includes rate corrections after the first command.
SARL receives the full value. Each MARL agent gets half.

Radius (m), dwell time (s) and distance factor (1/m) must be positive.
Distance offset (m), scale, progress weight and total raw bonus are
nonnegative. Penalty weights are nonpositive. Success ends the episode,
so `terminate_on_success` must be true. Metadata records both objects and
the derived `hover_steps`. Reuse the originating config for resume and
evaluation. Checkpoints alone omit these task settings. See
[reward allocation and metrics](physical-diagnostics.md#reward-components).

## Managed artifacts and metrics

Every managed training, resume, or evaluation invocation creates a fresh
`outputs/SARL|MARL/<task>-<UTC timestamp>-seed<N>-<UUID suffix>/` directory:

```text
config.json            # resolved runtime, control, scenario, wind, goal, rewards, networks and learners
metadata.json          # Git revision/dirty flag, versions, device/GPU, task source hashes
status.json            # running -> completed, interrupted, or failed
training.log           # project update/status JSON; no simulator stdout/stderr capture
metrics.jsonl          # one record per completed training update
tensorboard/           # event files when enabled
checkpoints/           # update_000100.pt, final.pt, latest.json
evaluation/results.json
```

Metadata also records physics timestep, decimation, environment count, seed,
rendering settings, mode, and parent checkpoint. Task Python source SHA-256 hashes
identify current semantics alongside Git provenance; they are evidence, not a
proof of behavioral compatibility across future task revisions. Existing
version-1 checkpoints contain no task-source identity. Review their originating
task before reuse; matching dimensions alone do not establish compatibility.

Terminal update JSON includes a `timing` object. JSONL includes the
same progress, per-agent optimization diagnostics, and completed-episode counts,
raw-return means and length means. No episode means are fabricated when none
complete. MARL system transitions are counted once per physical system step;
episode counts remain per agent and are never summed into a physical total.

`timing.update_seconds` measures one `Trainer.run(1)` collection-plus-optimization
call, including its summaries and the first collection's reset. CUDA is
synchronized at update boundaries only. `transitions_per_second` is that update's
system-transition increment divided by this duration. Simulator/application
startup, logging, and checkpoint I/O are excluded. For several updates divide
total transitions by the sum of update durations. For completed returns weight
each mean by its completion count. The [common baseline](isaaclab-integration.md#common-baseline-and-resets)
uses the same default start, goal and zero wind across tasks.

TensorBoard consumes exactly these summaries with cumulative system transitions
as global step. Tags include `progress/system_transitions`,
`episode/policy/return_mean` (or `Translation` / `Yaw`),
`optimizer/<agent>/policy_loss`, and `timing/transitions_per_second`. Writers flush
each update and close on exit. Missing TensorBoard is an error only when requested.

`policy_entropy` reports Gaussian entropy in nats per action coordinate. For each
pre-step distribution, average over action coordinates, then over samples in
that minibatch. The update reports the arithmetic mean of these minibatch means
over optimizer steps across all epochs. Each step has equal weight. This is
reported even when the regularization coefficient and `entropy_loss` are zero.

Optional [physical diagnostics](physical-diagnostics.md) add a flat
`diagnostics` mapping to updates and evaluation results. Each key doubles as a
TensorBoard training tag. Update timing includes any diagnostic work.

Managed checkpoints use the atomic version-2 writer at global update
multiples, plus `final.pt` after successful completion (including zero requested
updates). `latest.json` names a checkpoint relative to `checkpoints/` and records
its global update count; its atomic replacement happens only after serialization
succeeds. If pointer replacement fails, the previous pointer remains valid and
the newly written checkpoint remains usable by its path. All checkpoints are
retained. Resume uses a new directory and retains cumulative progress counters.

Exceptions or interrupts close resources and mark status without saving partial
collection/optimizer state. The latest successful periodic checkpoint survives;
work since it is lost. A forced process kill cannot run cleanup and may leave
status `running`. Preflight, model/task configuration, and AppLauncher startup
failures occur before a managed run is opened. Status covers the managed
environment/workflow lifecycle. `--no-managed-outputs` disables all managed
artifacts but keeps terminal JSON and `--checkpoint-out` exports.

Require a successful exit, `completed` status, expected counters, readable
artifacts and matching log evidence for managed native acceptance. Kit may
exit with code zero after a failed asset load. After an abrupt interruption,
verify the last complete checkpoint before resuming.

Evaluation writes `evaluation/results.json` with frozen deterministic results,
resolved configuration, source checkpoint, seed, and requested step count. It
uses a new run directory, never appends into the training run, and creates no
checkpoint. See the [README](../README.md#native-training-and-evaluation) for
training, periodic saving, resume, TensorBoard, and evaluation commands.

### Offline event visualization

For a training run with both diagnostics and TensorBoard enabled, run this
Python example from its managed run directory. It uses the event reader and
Matplotlib's noninteractive backend. It requires no TensorBoard server.

```python
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

events = EventAccumulator(str(Path("tensorboard")), size_guidance={"scalars": 0}).Reload()
points = events.Scalars("physical/system_reward/mean")
plt.plot([p.step for p in points], [p.value for p in points])
plt.xlabel("System transitions")
plt.ylabel("Mean system reward")
plt.tight_layout()
plt.savefig("system-reward.png")
```

## Environment and collector contract

`environments.py` defines `VectorEnvironment` and `MultiAgentEnvironment` protocols.
Each provides `num_envs`, `device`, `dtype`, `reset()`, `step(actions)`, and
`close()`. All observations/rewards use the learner's float32/float64 dtype and
device; flags and validity masks are boolean. Empty/misaligned data are rejected.

| Interface | Reset / next observations | Actions | Outcomes |
| --- | --- | --- | --- |
| PPO | [N,O] tensor (UAV default O=19) | [N,A] (default A=4) | `StepResult`: observations, rewards, terminated, truncated |
| MAPPO | `MultiObservation(observations, states)` | Translation/Yaw mapping | `MultiStepResult`: next MultiObservation and per-agent rewards/flags |

For MAPPO, local observation/action dimensions default to 25/4 and 16/1, shared
states to [N,41]. States are supplied explicitly; workflow code never reconstructs
arbitrary global state. The native UAV adapter supplies Translation-then-Yaw
state order. Both agents remain present in every row. Rewards and boundaries are
preserved independently, and centralized critics never supply actor inputs.

**Every step returns observations ready for the next action.** An adapter must
perform or reconcile its native partial resets before returning. The workflow
does not call `reset()` on episode boundaries, introduce an extra physics step,
or infer Isaac Lab behavior from Isaac Gym. If a system reset invalidates another
agent's trajectory, its boundary must also be represented by the adapter.

`StepResult.final_observations` and `final_mask` optionally describe final
pre-reset inputs, shaped [N,O] and [N]. MAPPO uses `final_states` and `final_masks`
keyed by agent, shaped [N,S] and [N]. Invalid/unneeded rows may be NaN. For an
enabled nonzero-discount timeout bootstrap, every truncated-but-not-terminated
row must have valid final input. Missing inputs raise an error; post-reset
observations are never substituted. Termination takes precedence, and no final
input is required when timeout bootstrapping is disabled or gamma is zero.

`PPOCollector.collect()` / `MAPPOCollector.collect()` return `(buffer, episodes)`.
They initialize once, keep owned current observations/states across horizons,
sample raw policy actions/log probabilities, and send independent action copies
to the environment. Environment-side action mutation cannot alter stored policy
samples. Only continuing rows receive next-state value estimates; only eligible
timeout rows receive final-state values. All values use scaled-reward units,
while collected rewards remain raw. Existing learners scale rewards once and
freeze normalizers through collection and optimization.

Completed `Episode` records contain agent, environment row, raw reward sum, and
length. Incomplete episode totals persist across rollout boundaries. Tensor data
stay on-device; completed episode summaries and existing learner diagnostics
transfer small scalar data to the host. A step failure marks the session failed:
the environment may already have advanced, so retrying the partial rollout is
not supported.

## Training and evaluation lifecycle

```python
from uav_control.training import Trainer, seed_everything
from uav_control.checkpoints import save_checkpoint

seed_everything(42)  # before constructing learner and environment
# learner and environment are supplied by application code
with Trainer(learner, environment) as trainer:
    reports = trainer.run(updates=2)
    save_checkpoint("outputs/run.pt", trainer, include_environment=False)
```

`run(updates)` adds complete collect/prepare/optimize cycles. Repeated calls
retain the environment and episode meters. Reports contain progress, per-agent
optimization diagnostics, and raw completed-episode mean rewards/lengths for
that update (None if no episode completed). Context exit or training failure
closes the environment; save checkpoints before closing. The caller should use
a separate environment for evaluation.

Counters cover successfully completed updates: `updates`, `vector_steps`, and
`transitions`. A horizon T adds T vector steps and T*N system transitions for
both PPO and MAPPO, with no agent-count multiplier. The CLI uses update counts;
it does not reinterpret the historical `timesteps: 38400` as 38,400 individual
environment transitions. Seeding covers Python and PyTorch; CPU continuation is
tested, universal GPU determinism is not claimed.

`evaluate(learner, environment, max_steps=..., max_episodes=None)` defaults to
deterministic actor-only inference under `torch.no_grad()`. It never calls a
critic, optimizer, or normalizer update. Partial resets use the same contract.
Results contain steps/transitions and per-agent completed-episode count, mean
raw return, and mean length. `max_steps` is always finite; an optional episode
limit counts agent episodes and may be exceeded by simultaneous completions
within one vector step. Incomplete episodes are excluded from means. Evaluation
always closes its environment, including on failure.

## Checkpoint contents and resume

Enable epoch stopping on fresh runs in experiment JSON with
`{"learners":{"policy":{"kl_early_stopping":true}}}` for SARL or, for
example, `{"learners":{"Translation":{"kl_early_stopping":true},"Yaw":{"kl_early_stopping":false}}}`
for MARL. Omitted fresh flags default to false. Ordinary resume inherits
each saved flag and rejects conflicts. The loader accepts the complete
version-1 schema with the flag absent on every agent and defaults it to false.
To enable stopping for all agents **only** on a version-1 import without
interaction state, use a new managed training run, for example

```powershell
python train_agent.py --task MARL --headless --checkpoint $parent --config $config --enable-legacy-kl
```

The config must omit the flags or agree with the import. Other learner and
network conflicts still fail. The loader option is `enable_legacy_kl=True`.
Managed metadata records the original and effective settings and parent
SHA-256 under `legacy_kl_import`. The next checkpoint persists the flags.
Omit the import switch on all subsequent resumes and evaluations.

`save_checkpoint(path, trainer, include_environment=False)` writes format version
2 at a complete update boundary, using a temporary file and atomic replacement.
It stores plain configuration dictionaries, normalization-semantics version,
network/Adam state dictionaries (including current learning rates), all enabled
normalizer moments, training counters, Python/torch CPU RNGs, and initialized
CUDA RNG states. MAPPO stores each agent independently. Tensors are copied to
CPU; no environment object or executable custom class is serialized.

`load_checkpoint(path, device="cpu", expected_learner=None)` creates a new learner
from validated configurations, loads on CPU, then places model/optimizer state
on the requested device. It validates keys, model tensor shapes/dtypes, Adam
moments/settings, normalizers, counters, and RNGs. An optional expected learner
enforces configuration equality. Loading leaves the caller's CPU RNG unchanged;
resumption restores saved RNGs after constructing/restoring interaction.

Load only trusted project checkpoints. The loader explicitly uses
`weights_only=True`, rejects legacy and TorchScript archives, and never falls
back to unrestricted loading. See PyTorch's [serialization guidance](https://docs.pytorch.org/docs/2.7/notes/serialization.html#torch-load-with-weights-only-true).

Checkpoints saved under PyTorch 2.7.0 passed fresh-process loading and resume
in the synthetic CUDA audit. PyTorch 2.5.1 Adam parameter groups lack the
`decoupled_weight_decay` field expected by the current loader on 2.7.0.
This prevents both resume and evaluation of checkpoints with that layout.

`resume_training(loaded, environment, exact=False)` restores learner state,
historical counters, and RNGs, then starts a fresh environment on first collection.
It does not claim trajectory continuation. New environment counts are allowed;
subsequent transitions add the new N at each vector step.

With `include_environment=True`, the environment must implement data-only
`state_dict()` and `load_state_dict(state) -> current_observation`. The checkpoint
also stores current observations/states, partial episode returns/lengths, and
session step count. `resume_training(..., exact=True)` requires a compatible
snapshot/device/environment and restores it without another reset. Restored
observations must equal the saved interaction snapshot. Exact continuation is
verified for CPU mocks at successful update boundaries, with no pending rollout
or batch. There is no mid-update recovery or automatic rollback after failures.
Native Isaac Lab checkpoints omit interaction snapshots and resume into a fresh
environment. Cross-device loading is explicit; exact cross-device continuation is
rejected. CUDA resume requires matching CUDA RNG state/device count; synthetic
and user-reported native checks are recorded in the integration documentation.

## Development mocks and commands

`dev/mock_environments.py` contains CPU fixtures with predictable additive tensor
transitions, raw rewards, staggered per-row terminations/timeouts, partial resets,
and optional final inputs. Step deliberately clips supplied actions in-place to
test ownership. MAPPO has one two-component system coupled to both agents'
actions, separate local views/rewards, and component-specific episode boundaries.
It is not a pair of unrelated environments and does not approximate UAV physics.
Snapshots restore its state, ages, and counters. `dev/` is excluded from package
discovery; production collectors do not import it.

Run `python -m dev.mock_workflow --help` from the repository root. Options select
PPO/MAPPO, environment count, seed, additional updates, checkpoint output,
resume/exact resume, or finite evaluation. See the [README commands](../README.md#mock-workflow-verification).
CLI output is JSON tagged `mock_only`; generated checkpoints belong under the
ignored `outputs/` directory. The CLI uses the existing CPU environment and
does not install packages or initialize a simulator.

## Verification boundary

Run `python -m pytest -q` in the prepared CPU test environment, or
`.venv\Scripts\python.exe -B -m pytest -q` on Windows. Tests cover action/input ownership,
persistent collection, individual boundaries/rewards, required final states,
analytic timeout values, normalization, successive updates, checkpoint round
trips/rejection, exact resume, frozen deterministic evaluation, and both CLI
workflows. Resume checks compare actual model parameters, Adam moments/LRs,
normalizers, counters, episode meters, subsequent observations, reports, and RNGs.
Infrastructure regressions additionally cover configuration/precedence,
checkpoint conflicts and failure recovery, sink cleanup, JSONL/TensorBoard
agreement, and exact CPU learning-state/RNG equality with sinks enabled/disabled.
Run the full suite with the prepared target interpreter before native review.
See [Isaac Lab integration](isaaclab-integration.md) for the separate CPU,
synthetic CUDA and native evidence. Bounded native checks cover
managed runs on Windows. Ubuntu and UAV research conclusions remain unvalidated.
