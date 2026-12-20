# Physical diagnostics for native SARL and MARL

Enable with `--physical-diagnostics` or `{"runtime":{"physical_diagnostics":true}}`.
The default is off. Use `--no-physical-diagnostics` to override JSON. Training
reports a flat `diagnostics` object per completed update in terminal JSON and
managed `metrics.jsonl`. Its keys are also the optional TensorBoard tags at
cumulative system transitions. Deterministic evaluation reports one window in
terminal JSON and `evaluation/results.json` under `result.diagnostics`. Managed
files and TensorBoard are independent of measurement.

## Sampling and episode boundaries

The [comparison preset](four-controllers.md#diagnostics) adds distance and
direction summaries, arrival and hold measures, outcome-specific component
returns and explicit applied-limit checks. Team reward is counted once.

The adapter attaches a device-side accumulator before the first reset. It
ignores stale native extras and leaves the learning interface unchanged.
Isaac Lab 2.2.1 determines done flags after physics, builds the physical reset
mask, computes rewards, resets affected rows, then returns observations.
Guarded calls in both tasks record reasons at the end of the done calculation,
measure the transition and capture completed returns during reward calculation,
and initialize only reset rows from the assigned world pose and goal. There are
no additional simulation steps, observation calls or noise draws.

One transition is one UAV control step (two 0.01 s physics steps). Unless
specified otherwise, means weight each environment-step equally, including
terminal steps. The accumulator reduces batches on device without autograd,
then transfers summary scalars together once per window. Draining clears window
totals and peaks. Episode minima, longest streaks and returns survive update boundaries.
A native resume starts fresh episodes and discards unfinished diagnostic state.
An initial reset never counts as a completion. Counts can be zero. Means and
fractions with an empty denominator are omitted.

## Physical metrics

All keys below have prefix `physical/`. Norms are Euclidean.

| Key | Unit and definition |
| --- | --- |
| `transitions`, `completed_episodes` | Window counts of system steps and rows ending an episode. MARL counts one UAV for both agents. |
| `navigation/starts`, `navigation/initial_distance_mean` | Count of first steps and mean 3D distance (m) from each reset pose to its assigned goal, including altitude differences in radial scenarios. A reset at the end of a window contributes when the next action occurs. |
| `navigation/distance_mean` | Post-physics world root-link distance to the world goal (m). |
| `navigation/final_distance_mean`, `navigation/minimum_distance_mean` | Means over completed episodes (m). Final uses the last pre-reset position. Minimum includes the reset pose and all sampled positions through termination or timeout. |
| `navigation/occupancy_fraction` | Fraction of transitions strictly inside the configured radius (default 0.25 m). |
| `navigation/hover_seconds_mean`, `navigation/hover_seconds_max` | Mean and maximum current consecutive time inside the region across transitions, including zeros outside. |
| `navigation/episode_max_hover_seconds_mean`, `navigation/episode_max_hover_seconds_max` | Mean and maximum of each completed episode's longest uninterrupted stay (s), including earlier windows. |
| `outcome/<name>/count`, `outcome/<name>/fraction` | Exclusive counts and fractions of completed physical episodes. `physical_failure` takes priority over `success`, then `timeout_only`. Counts sum to completions. |
| `bonus/count`, `bonus/fraction`, `bonus/amount_mean` | Nonzero payouts, fraction of all transitions paid and mean total raw bonus per payout. A configured zero bonus leaves success counts intact. |
| `flight/altitude_mean` | World root-link z (m) after physics. |
| `flight/linear_speed_mean`, `flight/angular_speed_mean` | Body-frame center-of-mass velocity norms after physics (m/s and rad/s). |
| `flight/roll_pitch_speed_mean`, `flight/yaw_rate_abs_mean` | Mean body xy angular speed and mean absolute body z rate (rad/s). |
| `flight/<speed>_rms`, `flight/<speed>_max` | Root mean square and peak over all transitions for `linear_speed`, `angular_speed`, `roll_pitch_speed` and `yaw_rate_abs`. |
| `flight/in_goal/<speed>_mean` | Same four speeds averaged only over transitions strictly inside the goal, including terminal samples. Omitted when none qualify. Positional success alone does not establish a steady hover. |
| `flight/tilt_mean` | Angle between body +z and world up (rad), from acos of the clamped negative body z component of projected unit gravity after physics. |
| `control/<kind>_thrust_mean`, `control/<kind>_moment_mean` | Mean body z thrust (N) before drag and mean torque norm (N·m). Replace `<kind>` with `requested` or `applied` throughout. |
| `control/net_force_mean` | Mean norm of applied thrust plus drag (N). Excludes gravity, contacts and other solver forces. |
| `control/<kind>_motor_force_mean`, `_min`, `_max` | Mean and extrema of signed rotor forces over all four motors and all transitions (N). Requests precede bounding. Applied values generate the simulator wrench. |
| `control/<kind>_motor_change_abs_mean`, `_max` | Absolute change from the previous **applied** force to this request or application (N per control step). Excludes first steps. |
| `control/bounded_fraction` | Fraction of all physical transitions where at least one rotor force was changed by bounding. |
| `control/gyro_roll_mean`, `control/gyro_pitch_mean`, `control/gyro_norm_mean` | Signed mean x and y compensation and mean planar norm in body coordinates (N·m) before bounding. Zero for SARL. |
| `disturbance/wind_speed_mean`, `disturbance/wind_speed_max` | Mean and maximum actual world wind speed (m/s) over all rows and control steps. |
| `disturbance/mean_wind_norm_mean` | Mean magnitude of the assigned episode vectors (m/s). Opposing directions do not cancel. |
| `disturbance/fluctuation_norm_mean` | Mean magnitude of the Gaussian deviation from each assigned vector (m/s). Zero in constant and still air. |
| `disturbance/external_force_norm_mean` | Mean applied body drag norm (N), excluding thrust and force observation noise. |

Disturbance metrics use the [wind and drag held during each control interval](isaaclab-integration.md#wind-and-force-timing).
They include terminal intervals before reset. The new reset reading contributes
no extra transition. Average vector magnitudes generally do not add up to
the average actual wind speed.

### Actuator intervention

The following keys use the `physical/` prefix. Each request count is a count
of UAV transitions, regardless of how many rotors violated the same bound.

| Key | Denominator or unit |
| --- | --- |
| `request/<name>/count`, `request/<name>/fraction` | Raw request flags in either mode. Use the motor reason names below or `any` for their union. Fractions divide by all transitions, including rate-exempt first steps. |
| `control/bounded_fraction` | Fraction of all transitions with any actual correction, counted once even for overlapping flags. |
| `control/correction_l2_mean`, `control/correction_l2_max` | Mean and peak Euclidean norm of the four requested minus applied forces (N), including zero corrections. |
| `success/violation_free_count`, `success/with_violation_count` | Positional successes with zero or at least one request violation over the complete episode. |
| `success/violation_free_fraction` | Violation-free successes divided by all successes. Omitted if there are none. For a rate over all completions divide `violation_free_count` by `completed_episodes`. |
| `success/with_correction_count` | Successful episodes with at least one actual intervention, measured independently of violation flags. |

Episode histories survive reporting windows until the individual row resets.
Recovery leaves the three motor termination masks false. Inspect `request/`
for violations and `termination/` for conditions that actually end episodes.

### Termination reasons

`physical/termination/<name>/count` counts rows matching the condition.
`fraction` divides that count by physical completions in this window. Reasons
can overlap, so percentages can sum to more than 100%. Only the underlying
conditions count toward `simultaneous`. Both tasks pass their actual masks
to diagnostics. The table shows defaults from the [control settings](training-workflow.md#control-settings).

| Name | Existing condition |
| --- | --- |
| `minimum_altitude`, `maximum_altitude` | World z < 0.05 m or z > 3.5 m respectively. |
| `negative_motor_force` | Any request below 0 N. With a positive configured minimum, `below_min_motor_force` reports requests below that minimum instead. |
| `excessive_motor_force` | Any request above 0.16 N. |
| `motor_force_change` | Any requested rotor differs from its last applied force by more than rate × control interval (0.10 N). Exempt only on the first step. |
| `goal_occupancy` | Consecutive occupancy reaches the threshold (default 150 transitions), even if simultaneous physical failure prevents success. |
| `timeout` | Incremented age reaches the configured maximum (1,000 control steps). Only the first reset of fresh training can opt in to [staggered ages](training-workflow.md#experiment-configuration). |
| `simultaneous` | At least two of the above conditions, including timeout, on one transition. |
| `terminated`, `truncated`, `both` | Native termination, timeout, and their intersection. Completions equal terminated plus truncated minus both. MARL resets when all agents terminate or all time out. These tasks share the flags. |

## Reward components

For each of `success`, `physical_failure` and `timeout_only`,
`physical/outcome/<name>/return_sum` sums completed raw system episode
returns including the terminal step. Divide by the corresponding count
only when positive. The three sums reconcile to
`physical/system_reward/episode_return_sum`. The success subsets
`physical/success/violation_free_return_sum` and
`physical/success/with_correction_return_sum` use their respective counts.
An episode may span several drains. Step reward sums include unfinished rows,
while these episode sums exclude them. Earlier logs lack these breakdowns.

`reward_components/<agent>/<term>/mean` averages the actual **weighted** raw
environment contributions per transition before learner reward scaling.
`episode_return_mean` averages undiscounted whole-episode component sums over
episodes ending in the window. Separate accumulators use the original term
dictionaries directly. These are the sole MARL component accumulators. Shared
terms appear once in each agent's own return. Only reset rows are cleared.
All outputs are in reward units.

For the current tasks, h = 0.02 s, D is goal distance (m), Dprev uses the
task's stored previous position. Let S, f and c denote `distance_reward_scale`,
`distance_factor` and `distance_offset`. Legacy uses S h (1 − tanh(f (D − c))).
Refined uses S h (tanh(−f c) − tanh(f (D − c))), zero at the goal and
nonpositive elsewhere. The table uses the [profile defaults](training-workflow.md#goal-and-reward-settings).
SARL's `policy` receives every term. The last column specifies MARL recipients.

| Term | Weighted contribution per step | MARL |
| --- | --- | --- |
| `distance_to_goal` | Legacy `20 h (1 − tanh(0.75 (D − 2)))`, refined `−20 h tanh(0.75 D)` | Both |
| `encouraging` | Legacy `0.8 h (Dprev − D)`, refined `10 (Dprev − D)` | Both |
| `time_penalty` | Refined only, `−1 h` on every step | Both |
| `failure_penalty` | Refined only, once on physical failure, −100 for SARL or −50 per MARL agent | Both |
| `motor_violation` | Enabled for a nonzero refined coefficient. Sum of squared rotor corrections normalized by maximum force, multiplied by the coefficient once per step without a timestep factor. | Half per agent, once in the system return |
| `goal` | Once on successful termination, 200 for SARL or 100 per MARL agent. No h factor. | Both |
| `lin_vel` | `−0.05 h` times squared body linear speed (m²/s²) | Translation |
| `ang_vel` | Legacy only, `angular_velocity × h × (ωx² + ωy² + ωz²)` | Translation |
| `ang_vel_xy` | Refined only, `angular_velocity_xy × h × (ωx² + ωy²)` | Translation |
| `ang_vel_z` | Refined only, `angular_velocity_z × h × ωz²` | Yaw |
| `thrust_smoothing` | `−1.5 h` times squared thrust change (N²) | Yaw |
| `moment_smoothing` | `−1.5 h` times sum of squared moment changes ((N·m)²) | Yaw |

`reward_components/<agent>/reconstruction_error_max` is the maximum absolute
difference between the float64 sum of the recorded terms and the task's raw
reward across all window transitions. Small rounding differences are expected.
Both smoothing terms are zero on the first command after each reset. From
step two they compare consecutive **requested** commands from that episode.
The legacy CSV command traces also represent requests.

`physical/system_reward/mean` averages the raw SARL reward or the sum of
MARL rewards minus one copy of distance, progress and (for refined) time per UAV transition.
Both refined angular costs count once, just as in SARL. Each defaults to
−0.01 times h times the corresponding squared body rate in rad²/s².
`physical/system_reward/episode_return_mean` averages undiscounted totals
over completed UAV episodes. `physical/system_reward/reconstruction_error_max`
checks the largest absolute step difference against all unique weighted
terms, including the full terminal amounts. This reporting metric never enters
optimization. Returns differ in meaning across profiles. Use physical outcomes
and equal transition budgets to compare them.

These summaries cannot establish measured rotor response, continuous-time
extrema, dynamic equilibrium or curriculum performance.
