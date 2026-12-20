# Isaac Lab integration

The native tasks target Isaac Lab v2.2.1, Isaac Sim 5.0.0 and Python 3.11.
See the [README](../README.md) for installation and headless commands.

## Sources and compatibility

The original research tasks are
[`quadcopter_SARL.py`](https://github.com/YuHaoTsai/IsaacLab/blob/bdd31df85cc47e07715442cdc3fe0057c798fb35/source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter_MARL/quadcopter_SARL.py)
and
[`quadcopter_MARL.py`](https://github.com/YuHaoTsai/IsaacLab/blob/bdd31df85cc47e07715442cdc3fe0057c798fb35/source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter_MARL/quadcopter_MARL.py)
at revision `bdd31df85cc47e07715442cdc3fe0057c798fb35`.
[provenance.json](../uav_control/tasks/provenance.json) records source URLs, Git
blobs, and original class fingerprints used by the preservation tests. Original
notices and [BSD-3-Clause terms](../uav_control/tasks/LICENSE.isaaclab) are retained;
they do not select a license for the rest of this project.

Source-preservation tests reverse the approved task edits before checking
the original class fingerprints. They also pin the shared reset, actuator
and navigation helpers. The local scalar-first `quat_apply_inverse()` preserves
the fork's formula and agrees with Isaac Lab v2.2.1 on CPU and CUDA.

Both configs retain `CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")`.
The [official asset configuration](https://github.com/isaac-sim/IsaacLab/blob/v2.2.1/source/isaaclab_assets/isaaclab_assets/robots/quadcopter.py)
resolves `{ISAAC_NUCLEUS_DIR}/Robots/Bitcraze/Crazyflie/cf2x.usd`. No USD or framework patch
is bundled. Asset availability and live articulation behavior require native
validation.

## Startup and task registration

Root `train_agent.py` and installed `uav-train` invoke `uav_control.launcher:main`.
The launcher starts Isaac Sim through the official AppLauncher before importing
task implementations and registering environments. Ordinary imports of
`uav_control`, `uav_control.tasks`, and the launcher remain simulator-free.

`register_tasks()` uses lazy Gymnasium entry points, accepts matching existing
registrations, and rejects conflicting IDs. Environment/configuration classes
live in `uav_control.tasks.quadcopter_SARL` and `quadcopter_MARL` respectively.

| Gymnasium ID | Environment / configuration | Learner | Observations / actions |
| --- | --- | --- | --- |
| `UAV-Control-Quadcopter-SARL-v0` | `QuadcopterEnvSARL` / `QuadcopterEnvCfgSARL` | PPO | 19 / 4 |
| `UAV-Control-Quadcopter-MARL-v0` | `QuadcopterEnvMARL` / `QuadcopterEnvCfgMARL` | MAPPO | Translation 25 / 4, Yaw 16 / 1 |

Both MARL critics receive 41 inputs in Translation-then-Yaw order. The Yaw
actor receives projected gravity (3), body-frame goal displacement (3),
signed body z angular velocity (1, rad/s), noisy aerodynamic force (3),
signed body x and y angular velocities (2, rad/s) and motor feedback (4).
SARL and Translation keep their prior 15 and 21 features respectively.
All actors end with T1–T4 from the last physically applied allocation divided
by the configured maximum per motor. These values lie in [0, 1]. Reset rows
read four zeros even after automatic termination. Other rows retain their
own history. Both agents still act simultaneously.
Channel 6 (zero-based) distinguishes opposite spins, even when the goal
and gravity are aligned with the body axis. It uses the current post-physics
state after any resets. There is no heading target. Native
learners must use float32 and matching task dimensions; models move to the
selected device before optimizer construction.

## Adapter and episode-boundary contracts

The original dimensions below apply without a preset. [Comparison inputs](four-controllers.md#inputs)
use an explicit 22-column SARL critic observation or a 45-column MARL
`_get_states()` result with the current row timer. All MARL names resolve to the
same task registration. Reset and timeout semantics remain unchanged.

Adapters preserve native device placement and reject shape/dtype/device
mismatches. They clone execution actions to protect stored Gaussian samples;
they do not clip actions, scale rewards, normalize observations, reset episodes,
or advance physics beyond the native step. Returned tensors may alias native
memory; collectors own copies needed for learning.

| Native API (`N` environments) | Workflow API |
| --- | --- |
| SARL `reset() -> ({"policy": [N,19]}, extras)` | `[N,19]` tensor |
| SARL five-tuple `step([N,4])` | `StepResult`, raw rewards `[N]`, separate boolean termination/truncation `[N]` |
| MARL `reset() -> (agent_observations, extras)` | `MultiObservation`, local `[N,25]` / `[N,16]`, state `[N,41]` |
| MARL five-tuple `step({Translation:[N,4], Yaw:[N,1]})` | `MultiStepResult`, separate raw rewards and flags for each agent |

The version-specific source contracts are:

- [DirectRLEnv](https://github.com/isaac-sim/IsaacLab/blob/v2.2.1/source/isaaclab/isaaclab/envs/direct_rl_env.py)
  computes dones/rewards, resets completed rows, then computes returned observations.
- [DirectMARLEnv](https://github.com/isaac-sim/IsaacLab/blob/v2.2.1/source/isaaclab/isaaclab/envs/direct_marl_env.py)
  resets on `all(terminated) OR all(time_out)`, then computes observations. The UAV
  task gives both agents the same physical boundaries. Rewards remain separate.
- With `state_space=-1`, `state()` concatenates `obs_dict` in `possible_agents`
  order. The adapter requires Translation then Yaw and obtains state after
  reset/step. Both policies share one native step.
- These tasks supply no guaranteed final pre-reset observations/states. Workflow
  final-input fields remain `None`; returned post-reset inputs are for the next
  action, never terminal bootstrap values. Native timeout bootstrapping stays
  disabled, and incompatible requests/checkpoints are rejected.

See [training workflow](training-workflow.md) for collection, reward scaling,
normalization, checkpoint, and evaluation contracts. Native checkpoints exclude
interaction snapshots: resume restores learner state into fresh physical
episodes. CUDA resume requires saved RNG states matching the available device
count; CPU mock checkpoints cannot directly resume CUDA training.

## Common baseline and resets

Both architectures default to the fixed local start (0, 0, 1) m and goal
(1, 0, 1) m, one metre along +x. The shared
[`ScenarioConfig`](../uav_control/tasks/_scenario.py) also supports
[custom starts and fixed, Cartesian or radial targets](training-workflow.md#navigation-scenarios).
At each reset, `_episode.place_scenario` adds the selected scene origins to
the local positions. Only those rows receive new starts and targets. The
goal marker and observations use the assigned world target. Diagnostics use
that target and the reset pose before the first action.

CPU scenes explicitly filter clone collisions with the ground as
a global prim. Replicated GPU scenes use Isaac Lab environment IDs.

Resets restore the asset pose orientation and velocity defaults. Only reset
rows clear their histories. Their first command sets the smoothing reference.
MARL Translation observes the first two columns of the current body-to-world
rotation, including after automatic resets. Control uses the refreshed
center-of-mass velocity buffer. Episodes normally start at zero age and time
out after 1,000 control steps (20 s). See [initial age](training-workflow.md#experiment-configuration).
The fixed scenario consumes no goal draws. With default still air there are
also no wind draws. Random goal and wind sampling share the experiment RNG.

## Wind and force timing

Both tasks use the same [wind model](training-workflow.md#wind-settings).
The reset observation uses the new episode's wind and the asset's reset
orientation and velocity. This gives zero drag at rest in still air. For
nonzero wind, the reset force is computed before any new action is applied.

At the start of each control interval, including the first after reset,
`_pre_physics_step` advances any Gaussian fluctuation once. It rotates the
actual world wind into body coordinates with `quat_apply_inverse` using the
current scalar-first link quaternion. Linear drag acts along all three axes
even in still air. The body force in N is
`−0.01 × (body COM velocity − body-frame wind)`.
The actuator applies this same force alongside the rotor wrench throughout
both 0.01 s physics steps of the 0.02 s interval.

For continuing rows, the last three observation components measure the
drag just applied. The measurement uses the pre-integration force even if
the vehicle has since changed speed or orientation. Automatic resets replace
only the affected rows with reset-state drag. A separate zero-mean Gaussian
draw adds measurement noise (default 0.003 N per component). Both MARL agents
receive the same sample. The observation draw is retained even at zero noise
scale to keep the RNG sequence aligned for identical commands and resets.
Noise never enters the physical wrench. No wind channels are added.

## Controller and actuators

Both tasks clip execution coordinates to [−1, 1]. Collective thrust along
body +z is `weight × 1.9 × (a₀ + 1) / 2`. SARL projects its roll/pitch pair
onto the unit disk and MARL projects Translation's world moment vector onto
the unit ball. Both then scale by 0.002 N·m. Yaw has a separate 0.0005 N·m
budget, controlled by the Yaw agent in MARL.

For MARL, columns b₁ and b₂ of the body-to-world rotation (wxyz quaternion)
project the scaled world moment τ into the body. With body rates Ω in rad/s,
`M₁ = b₁ᵀτ + J₃Ω₂Ω₃` and `M₂ = b₂ᵀτ − J₃Ω₁Ω₃`. Compensation is added in
N·m after scaling. J₃ ≈ 3.54124 × 10⁻⁵ kg·m² includes the Crazyflie body's
yaw inertia and four offset masses. A native torque probe agreed within 0.05%.
The retained plus mixer (0.05 m arm, 0.006 m yaw coefficient) models a net
wrench. The asset's X layout has 0.031 m horizontal offsets on each axis.

Each vectorized request is checked before bounding. In strict mode the episode ends if
any requested rotor force falls outside [0, 0.16] N or differs from its
previous applied force by more than 0.10 N (5 N/s × 20 ms). Only the first
command skips the rate check. Recovery mode records the same violations
and continues unless another boundary is reached. Both modes enforce
the same applied force and rate bounds.
The simulator receives the resulting body wrench plus drag.
Smoothing rewards use requests. Altitude bounds are 0.05 and 3.5 m.
See [control settings](training-workflow.md#control-settings) and
[diagnostics](physical-diagnostics.md).

The vectorized inverse mixer maps rows of `[thrust, Mx, My, Mz]` to T1–T4
via `fM @ inverse(M).T`. The forward mixer reconstructs the applied
wrench via `applied @ M.T`. Compared with a per-environment matrix-vector
loop, float32 rounding can change strict threshold decisions near a boundary.
Regression tests cover ordering, reconstruction and threshold sensitivity.
This discrete approximation does not simulate motor lag or electrical dynamics.

## Goal achievement and rewards

Each UAV counts consecutive post-physics distances strictly inside the goal
radius. A sample on or outside the boundary clears the streak. Resets clear
only the affected rows and contribute no time. The required count rounds
duration / control interval up, allowing for roundoff at integral ratios.
The 3 s default is an engineering choice resolving a historical timestep
ambiguity. It gives 150 control steps at 0.02 s within a 0.25 m radius.
This tests occupancy alone, without velocity or attitude conditions.

At the threshold, a physical failure under the selected mode takes priority and suppresses the
bonus. Otherwise the episode terminates successfully and pays 200 once
(100 to each MARL agent). Timeouts retain their independent truncation flag,
including at success. Both tasks default to the legacy distance curve
centered at 2 m. The refined profile uses the same physical termination
mask to penalize failure once, including when it coincides with timeout
or the goal threshold. A timeout alone incurs no failure penalty.
See [configuration](training-workflow.md#goal-and-reward-settings) and
[system reward](physical-diagnostics.md#reward-components). Native resume
and evaluation reject older dimensions, including 15-input SARL and
9- or 10-input Yaw. Evaluate historical policies with their saved config
and originating revision (for example `75a46f24` for 8F.3A). There is no
weight or normalizer conversion. Legacy retains its reward formula.

## Limitations and validation

- Shared conditions leave intentional differences in controller decomposition,
  observations, policy inputs and per-agent rewards. The [system reward](physical-diagnostics.md#reward-components)
  counts shared navigation once. Compare equal numbers of system transitions.
  A single seed in still air cannot establish generalization or wind robustness.
- Synchronous legacy CSV output can limit throughput. Columns may be padded
  with blanks and lack sample alignment. I/O errors warn without stopping training.
- Windows checks cover native headless simulation, training, deterministic
  evaluation and checkpoint recovery. Ubuntu and other simulator releases
  remain unverified. Changes to reset ordering require a new compatibility review.

### Historical vectorization benchmark

Before the current physical and scenario changes, one seed-0 run per
implementation (`adbce77` and `396c4af`) used 512 environments and 80
updates with matched settings on Isaac Lab 2.2.1 and an RTX 3080 Laptop GPU.
GPU samples were about one second apart.

| Metric | SARL original | SARL vectorized | MARL original | MARL vectorized |
| --- | ---: | ---: | ---: | ---: |
| Completed updates | 80 | 80 | 80 | 80 |
| System transitions | 983040 | 983040 | 655360 | 655360 |
| GPU allocation duration (s) | 158.141 | 81.560 | 130.910 | 94.657 |
| Allocation-based throughput (transitions/s) | 6216 | 12053 | 5006 | 6924 |
| Mean active GPU utilization (%) | 33.85 | 35.95 | 32.84 | 34.71 |
| Peak VRAM (MiB) | 2439 | 2439 | 2445 | 2445 |
| Mean active GPU power (W) | 20.85 | 21.54 | 21.51 | 21.61 |
| Peak GPU temperature (C) | 55 | 53 | 55 | 55 |

Allocation duration spans the first and last nonzero GPU memory samples.
Active means use samples with at least 2,000 MiB allocated. Allocation-based
speedups were 1.94× for SARL and 1.38× for MARL. These timings include work
outside the training loop. Comparable original process wall times were unavailable.
All 80 reported training records per task matched exactly with finite metrics.
The threshold sensitivity above still applies. These single runs cannot
establish universal trajectory equivalence or current training performance.
