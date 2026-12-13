# Isaac Lab integration

The external UAV tasks target **Isaac Lab v2.2.1, Isaac Sim 5.0.0, and Python 3.11**.
The audit checked the tagged framework source, ran the CPU suite, and exercised
PPO/MAPPO updates and checkpoint playback with synthetic CUDA inputs. The user
subsequently reported successful native SARL/MARL training, resume, GUI playback,
and 80 updates with 512 environments. Milestone 8A below records isolated motor-math
validation and the subsequent native performance comparison. See the [README](../README.md) for
prerequisites, installation, and training/evaluation commands.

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

Through Milestone 8B+C Phase 3, task adaptations included local quaternion
compatibility, removal of unused imports, optional CSV telemetry in place of pandas output,
the Milestone 8A motor-force vectorization documented below, and three guarded
[physical diagnostic calls](physical-diagnostics.md) per task in Milestone 8B+C.
The local `quat_apply_inverse()` preserves the fork's scalar-first quaternion
formula. Isaac Lab v2.2.1 provides the same `quat_apply_inverse()` formula.
The two implementations agreed on unit and non-unit inputs on CPU and CUDA.
Class-preservation tests exclude the documented telemetry setting, gates, and
CSV reset block. They strip only the exact diagnostic calls at their approved
done, reward and reset locations and restore the approved vectorized statement to its
original loop before hashing. Original fingerprints remain unchanged; these
tests do not establish simulator-level numerical equivalence.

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
| `UAV-Control-Quadcopter-SARL-v0` | `QuadcopterEnvSARL` / `QuadcopterEnvCfgSARL` | PPO | 15 / 4 |
| `UAV-Control-Quadcopter-MARL-v0` | `QuadcopterEnvMARL` / `QuadcopterEnvCfgMARL` | MAPPO | Translation: 21 / 4; Yaw: 9 / 1 |

Both MARL critics receive a 30-dimensional state: Translation observations then
Yaw observations. Actors use only their assigned local observations. Native
learners must use float32 and matching task dimensions; models move to the
selected device before optimizer construction.

## Adapter and episode-boundary contracts

Adapters preserve native device placement and reject shape/dtype/device
mismatches. They clone execution actions to protect stored Gaussian samples;
they do not clip actions, scale rewards, normalize observations, reset episodes,
or advance physics beyond the native step. Returned tensors may alias native
memory; collectors own copies needed for learning.

| Native API (`N` environments) | Workflow API |
| --- | --- |
| SARL `reset() -> ({"policy": [N,15]}, extras)` | `[N,15]` tensor |
| SARL five-tuple `step([N,4])` | `StepResult`, raw rewards `[N]`, separate boolean termination/truncation `[N]` |
| MARL `reset() -> (agent_observations, extras)` | `MultiObservation`, local `[N,21]` / `[N,9]`, state `[N,30]` |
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

## Phase 4A episode independence

Both native tasks add the scene origin to the fixed local start (0, 0, 1) m
and goal (−2.5, −2.5, 1.5) m. Goal markers use the same world target.
CPU scenes explicitly filter clone collisions with the ground as a global
prim. Replicated GPU scenes use Isaac Lab environment IDs.

MARL Translation observations use columns 1 and 2 of the current body-to-world
rotation, including immediately after automatic resets. Phase 4A moved torque
calculation to the center-of-mass velocity refreshed by the reset writer.
The combined link-state cache can still contain pre-reset angular velocity.
Phase 4B uses the body-frame components of that refreshed velocity.

Each reset clears command history only for the selected rows. Their first
commands become their own smoothing references. MARL uses the separate
optional diagnostic component returns.
Isaac Lab increments age before checking timeout, so the tasks now compare
against the full 1,000 steps (20 s). See [age settings](training-workflow.md#experiment-configuration).
The discarded goal draws remain in order. Removing unconditional age draws
changes RNG sequences relative to Phase 3.

The source tests reverse the specific Phase 4A edits before performing the
existing Phase 3 and upstream checks. They also pin the shared episode helper.
Historical checkpoints still load with matching structure, but evaluation and
resume use the corrected task. Compare task source hashes in run metadata
before interpreting differences.

## Phase 4B controller and actuators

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

Each vectorized request is checked before bounding. The episode ends if
any requested rotor force falls outside [0, 0.16] N or differs from its
previous applied force by more than 0.10 N (5 N/s × 20 ms). Only the first
command skips the rate check. Applied forces satisfy both active limits.
The forward mixer reconstructs the applied wrench, with drag added separately.
Smoothing rewards use requests. Altitude bounds are 0.05 and 3.5 m.
See [control settings](training-workflow.md#control-settings) and
[diagnostics](physical-diagnostics.md).

Source tests reverse the approved Phase 4B changes before checking Phase 4A
and pin the actuator helper. Headless seed-0 checks covered both physics
substeps, partial resets, 24,576 training transitions per task and 100-step
checkpoint evaluation. These short runs establish basic operation only.

## Phase 4C goal achievement and rewards

Each UAV counts consecutive post-physics distances strictly inside the goal
radius. A sample on or outside the boundary clears the streak. Resets clear
only the affected rows and contribute no time. The required count rounds
duration / control interval up, allowing for roundoff at integral ratios.
The 3 s default is an engineering choice resolving a historical timestep
ambiguity. It gives 150 control steps at 0.02 s within a 0.25 m radius.
This tests occupancy alone, without velocity or attitude conditions.

At the threshold, a physical violation takes priority and suppresses the
bonus. Otherwise the episode terminates successfully and pays 200 once
(100 to each MARL agent). Timeouts retain their independent truncation flag,
including at success. Both tasks use the same distance curve centered at 2 m.
See [configuration](training-workflow.md#goal-and-reward-settings) and
[system reward](physical-diagnostics.md#reward-components). Older checkpoints
load under the current semantics. Compare task hashes and saved settings.

## Limitations and validation

Preserved task behavior needs review before research results are interpreted:

- Local scenarios are fixed. SARL and MARL still differ in wind means.
  Short runs under these conditions cannot establish comparative performance.
- Synchronous optional telemetry can limit throughput. Legacy CSV columns may
  differ in length and are padded with blanks;
  this does not establish sample alignment. I/O errors warn rather than stop training.
- The native CLI still requires the prepared simulator environment for help.
  The training infrastructure now isolates the official helper's preliminary
  argument probe, allowing bare `--help` and programmatic `main(argv=...)` without
  changing Isaac Lab sources.

CPU tests cover source preservation, quaternion math, registration, tensor
ownership/shapes, state ordering, individual rewards/boundaries, and launcher
checkpoint/resume/evaluation with stand-ins. They do not execute UAV physics.
Milestone 8B+C Phase 3 headless checks on Windows covered two updates per task at
64 environments and 100 deterministic evaluation steps at one environment.
With and without physical diagnostics, the seed-0 training runs matched exactly
on progress, rollout and optimization records and saved learner and RNG state.
Six-environment probes verified pre-reset measurements, overlapping reasons
and partial and full resets. Phase 4A repeated the training and evaluation
checks on the corrected tasks. On both CPU and GPU, deliberately overlapping
clones followed separated controls during free fall and contacted the ground.
These bounded checks leave broader physical fidelity and general trajectory
equivalence open.
Ubuntu execution and research reproducibility also remain unverified. Later
Isaac Lab versions or patched native reset logic require a new compatibility review.

## Milestone 8A: vectorized motor forces (2026-12-12)

The benchmark and threshold results below describe the original 8A tasks,
before the Phase 4B changes to actuator limits and termination.
Both `_pre_physics_step` methods use
`self.Forces.copy_(fM @ self.fM_to_forces.T)` instead of one matrix-vector
multiplication per environment. With `A = inverse(M)`, each output row is
`fM[row] @ A.T`, equivalent to `A @ fM[row]` in column notation. Inputs are
`[total thrust, Mx, My, Mz]`; outputs retain motor order T1–T4 and shape `[N,4]`.
`copy_` preserves the existing tensor object/storage, dtype, device and aliases.
The matrix, controller, physics, rewards, actions, observations, resets, wind,
termination thresholds and learners are unchanged. This calculation runs once
per environment step; `_apply_action` runs per physics substep (decimation 2).

Verification used the prepared `env_isaaclab23` interpreter: Python 3.11.18,
PyTorch 2.7.0+cu128, RTX 3080 Laptop GPU, Windows 11, eight CPU threads.
Precision settings remained `highest`, CUDA matmul TF32 disabled. Tests extract
the actual constructor matrices, force statements and `_get_dones` methods via
AST without importing Isaac Sim. Both tasks were checked independently on CPU
and CUDA at N = 1, 2, 8, 128, 512, 4096. Their matrices and error results agree.

Ordinary float32 inputs include zero, hover thrust 0.28 N, pure roll/pitch/yaw,
0.64 N total thrust, cancellation, and seeded uniform thrust in [0, 0.64] N with
moments in [-0.01, 0.01] N m (seed `801 + N`). Additional threshold inputs use
seed `1801 + N`, base motor forces in [0.03, 0.10] N, and exact/near-boundary
targets offset by -8 through +8 float32 epsilon units scaled by
`max(abs(threshold), 0.07)`. Target forces are transformed with the actual `M`
in float64 on CPU, then inputs are cast to float32. The +/-5 N change probes
are synthetic stress cases, not representative controller outputs.

Errors below compare the loop and vectorized float32 results. Relative error
means `abs(new-old) / max(abs(old), 1e-6 N)` to avoid division by near-zero
forces. Means aggregate all eight ordinary input families and all environments.
CPU max absolute, mean absolute and relative errors were **zero at every N**.

| N | CUDA max absolute (N) | CUDA mean absolute (N) | CUDA max relative |
| ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 |
| 2 | 3.72529e-9 | 5.82077e-11 | 6.98628e-8 |
| 8 | 2.98023e-8 | 4.22006e-10 | 1.09913e-7 |
| 128 | 5.96046e-8 | 5.66175e-10 | 6.73481e-6 |
| 512 | 5.96046e-8 | 6.06898e-10 | 4.64455e-5 |
| 4096 | 5.96046e-8 | 6.29925e-10 | 8.13072e-4 |

Across ordinary inputs CUDA mean absolute error was 6.24998e-10 N. Across
threshold probes (including current/previous forces), CUDA max absolute error
was 4.76837e-7 N, mean absolute 1.19086e-8 N, and max floored relative error
4.94802e-3. CPU threshold errors were zero. All passed the cancellation-aware
bound `abs(new-old) <= 16*eps*(abs(fM) @ abs(A).T)`, a conservative allowance
for different rounding/reduction orders in two four-term dot products.
Regression coverage also checks float64, an independent float64 reference,
the forward physical relationship `Forces @ M.T ~= fM`, motor order,
unchanged inputs, and destination identity/storage.

**Numerical equivalence is not bitwise trajectory equivalence.** CPU showed no
threshold-decision changes. CUDA strict comparisons can change at roundoff
distance from a boundary. The table counts changed complete native `died`
decisions out of 4,747 deliberately boundary-focused rows **per case per task**
(sum of all six N values), using each implementation's current and previous
forces and neutralizing unrelated altitude/goal/time terminations.

| Boundary targeted | SARL changed dones | MARL changed dones |
| --- | ---: | ---: |
| Force < 0 | 95 | 95 |
| Force > 0.16 N | 51 | 0 (no MARL upper limit) |
| Change near +0.05 N | 66 | 66 |
| Change near -0.05 N | 19 | 19 |
| Change near +5 N | 0 | 23 |
| Change near -5 N | 0 | 0 |

For changed force-bound predicates the loop result lay exactly on the threshold.
Changed change-rate predicates were at most 1.86265e-8 N from 0.05 N or
9.53674e-7 N from 5 N. All predicate changes were confined to measured
arithmetic differences. Negative/upper force terminations can mask changes in
the two-motor rate condition; hence predicate counts differ from final dones.
Repeating with the native `f_check=10` reset guard removed change-rate-induced
done differences, retaining the 95 negative and 51 SARL upper-limit differences.
Tests away from thresholds agreed. These artificial counts do not estimate
their frequency during training. No thresholds or precision settings changed.

The isolated benchmark used identical float32 inputs and preallocated output
buffers, three warm-ups per implementation and nine alternating-order trials.
`time.perf_counter_ns()` measured completed wall time, including Python dispatch,
temporary outputs and destination writes; CUDA synchronized immediately before
and after each timed block, not per environment. Each trial repeated the loop
`max(1, min(100, 4096 // N))` times and the vectorized calculation 200 times.
Reported medians divide block time by repetitions. Input/matrix construction and
numerical validation were outside timing. Since both matrices and statements
are identical, one timing set applies to SARL and MARL.

| N | CPU loop / vectorized (microseconds) | Speedup | CUDA loop / vectorized (microseconds) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 18.183 / 6.186 | 2.94x | 58.924 / 37.748 | 1.56x |
| 2 | 35.724 / 6.490 | 5.50x | 114.425 / 36.990 | 3.09x |
| 8 | 136.043 / 6.348 | 21.43x | 457.577 / 39.877 | 11.47x |
| 128 | 2156.331 / 6.838 | 315.32x | 7093.344 / 38.511 | 184.19x |
| 512 | 8547.962 / 7.519 | 1136.77x | 28455.950 / 37.464 | 759.55x |
| 4096 | 68399.600 / 13.537 | 5052.60x | 250661.600 / 37.282 | 6723.39x |

These are isolated host-inclusive timings on this machine, not GPU kernel-only
latencies or end-to-end training speedups. The native comparison follows below.
The local harness, raw samples and JSON results remain under ignored `tmp/`;
the permanent tests are in `tests/test_motor_forces.py`.

Full regression command:
`C:\Users\USER\anaconda3\envs\env_isaaclab23\python.exe -B -m pytest -q`.
Result: **306 passed in 57.41 seconds**, with no failures or skips: 268 CPU/static
tests and 38 synthetic CUDA tests. The original 224 tests remain included;
82 tests were added for motor math and the narrow source-preservation exception.
These results are separate from native validation.

**Native benchmark.** Following successful native smoke tests, training,
checkpoint loading and GUI playback reported by the user, both the original
(`adbce77`) and vectorized (`396c4af`) implementations completed 80 updates per
task. Both used 512 environments, fresh policy initialization with seed 0,
identical task conditions and learning configurations, and the existing Isaac
Lab 2.2.1 environment on the RTX 3080 Laptop GPU. GPU monitoring sampled at
approximately one-second intervals (observed median: 1.007 s).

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

Allocation duration spans the first through last samples with nonzero GPU
memory allocation; throughput is system transitions divided by that duration.
This window can include non-training work and is **not pure training-loop
throughput**. Active utilization and power average samples with at least
2000 MiB allocated; peaks cover the monitoring samples. These figures were
independently recomputed from the original and vectorized logs in ignored
`outputs/` (`{sarl,marl}-80-*` and `{sarl,marl}-8a-80-*`).

Allocation-based speedup was **1.94x for SARL** (48.43% duration reduction) and
**1.38x for MARL** (27.69% reduction). Separately, the user reported vectorized
full process wall-clock durations of 111.93 s (SARL) and 110.96 s (MARL).
Those process timings are not recorded in the available logs, and equivalent
original wall-clock timestamps are unavailable; no wall-clock speedup is inferred.
These are single-run engineering benchmarks, not repeated statistical experiments.

Independent comparison confirmed that all 80 parsed JSON training-update records
per task agree exactly between implementations, including progress counters,
rollout summaries and optimization diagnostics; all reported numerical metrics
are finite. This establishes agreement of reported training statistics for these
particular runs, not universal bitwise trajectory equivalence. The floating-point
threshold sensitivity qualification above still applies. Raw logs and checkpoints
remain untracked.

Read-only inspection identified further candidates; none were modified or
profiled, so their contribution to low GPU utilization is not established:

| Frequency | Candidate and location |
| --- | --- |
| Physics substep | Both tasks' `_apply_action` allocate a thrust tensor and launch separate slice operations before applying the wrench. |
| Environment step | `_pre_physics_step` rebuilds basis tensors on device and a NumPy inertia matrix; allocates `fM` and many controller/wind intermediates. Observation noise and concatenations allocate again. Optional legacy telemetry performs many synchronous `.item()` calls. Reward bookkeeping loops over reward keys, not environments. |
| Environment step / completed episode | `collection.EnvironmentSession.step` uses `continuing.any()`, dynamic indexing and `done.nonzero()`, then three `.tolist()` transfers per agent and one Python `Episode` object per completed episode. Native `_reset_idx` extracts three scalars and loops over reward keys; optional CSV writes occur during reset. |
| Collection and optimization minibatch | `_validation.finite` uses a device reduction in a Python conditional. Networks, normalizers, distributions, rollout validation and losses repeatedly invoke it; CUDA therefore has synchronization opportunities even without explicit `.cpu()`. Distributions are reconstructed for sampling/log probability/entropy. Collection allocates reference tensors and clones observations/actions at ownership boundaries. |
| Optimization minibatch / epoch | `_optimize_ppo` loops over epochs/minibatches, gathers tensors, validates gradients and accumulates diagnostics. Adaptive learning-rate control extracts KL with `.item()` once per epoch. MAPPO optimizes its two agents sequentially. |
| Training update | GAE loops backward over the horizon (batched over environments). Rollout snapshots and new buffers allocate/copy; normalizers convert to float64. End-of-update parameter validation performs one finite check per parameter; diagnostics use `.tolist()`, and episode summaries iterate over Python records. |
| Checkpoint event | `checkpoints._data_only` recursively validates and copies tensors with `.cpu().clone()` before serialization; this is not a per-step transfer. |

Optimization of these paths must preserve validation, storage ownership and
learning contracts. Profiling the remaining bottlenecks, repeated native timing
experiments and broader trajectory comparisons remain future work.
