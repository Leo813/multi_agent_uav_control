# Multi-Agent UAV Control Project

Train one quadcopter with independent PyTorch PPO or MAPPO in Isaac Lab's
GPU-parallel simulator. By default both tasks start at (0, 0, 1) m and target (1, 0, 1) m
relative to each environment. The [common baseline](docs/isaaclab-integration.md#common-baseline-and-resets)
uses still air with velocity-dependent drag and noisy force observations.
Success requires 3 continuous seconds strictly inside a radius of 0.25 m.

## Architecture

- `uav_control/tasks/`: original SARL/MARL task definitions and minimal compatibility helpers.
- `uav_control/isaaclab_adapters.py`: native tensor interfaces and reset semantics.
- `uav_control/`: simulator-independent PPO/MAPPO, collectors, checkpointing, and evaluation.
- `train_agent.py`: unified native launcher; installed equivalent: `uav-train`.
- `dev/`: CPU mock workflow for software verification.

| Selection | Learner | Local observations / actions | Gymnasium ID |
| --- | --- | --- | --- |
| SARL | PPO | 19 / 4 | `UAV-Control-Quadcopter-SARL-v0` |
| MARL | MAPPO | Translation 25 / 4, Yaw 16 / 1 | `UAV-Control-Quadcopter-MARL-v0` |

MARL means two policies controlling **one quadcopter**. Separate critics receive
the 41-dimensional Translation-then-Yaw state. All actors see the four previous
applied motor forces divided by maximum motor force. Yaw sees all three body
rates. Use the originating revision and configuration for older checkpoints.
Start fresh for both updated tasks.
Importing `uav_control` does not load a simulator.

## Four-controller comparison

The table above describes the original defaults. Select `--preset comparison-v1`
with `--task SARL`, `MARL`, `MARL_1C1H` or `MARL_1C2H` on either entry point.
The [four planning examples](examples/comparison/) use the same physical limits,
zero observation noise and a 0.40 m hold. Each plan starts fresh.
See the [architecture and offline checks](docs/four-controllers.md) for Windows
CMD commands that do not launch the simulator. Native validation and training
are separate work after owner review and authorization.

## Prepared Isaac Lab environment

The native target is **Windows 11, Python 3.11, Isaac Lab v2.2.1, and Isaac Sim
5.0.0**. The audit used PyTorch `2.7.0+cu128`, NumPy `1.26.0` (required
`<2`), and Gymnasium `1.2.0`. Ubuntu is a secondary target. Prepare the
simulator separately using NVIDIA's [v2.2.1 installation guide](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/setup/installation/pip_installation.html).

`v2.2.1` is the Isaac Lab Git release. The audited distributions were
`isaaclab==0.45.9`, `isaaclab_assets==0.2.2`, `isaaclab_tasks==0.10.47`,
`isaaclab_rl==0.2.4`, and `isaaclab_mimic==1.0.13`.

Both tasks retain `isaaclab_assets.CRAZYFLIE_CFG.replace(...)`. Isaac Lab resolves
`{ISAAC_NUCLEUS_DIR}/Robots/Bitcraze/Crazyflie/cf2x.usd`; that asset must be accessible
in the prepared environment. No robot USD is bundled. Package availability alone
does not establish that the asset is reachable or cached.

## Install this package

Activate your existing compatible Isaac Lab Conda environment and use its Python
interpreter, not the repository's CPU test `.venv`. From the repository root,
inspect prerequisites before installing:

```console
python -c "import sys, torch, numpy, gymnasium; from importlib.metadata import version; print(sys.executable, sys.version); print('isaaclab distribution', version('isaaclab')); print('torch', torch.__version__, 'CUDA build', torch.version.cuda, 'available', torch.cuda.is_available()); print('NumPy', numpy.__version__, 'Gymnasium', gymnasium.__version__); print('setuptools', version('setuptools'), 'wheel', version('wheel'))"
```

Confirm the versions above, CUDA availability, `setuptools>=64`, and wheel.
Then install the project from the repository root.

```console
python -m pip install --no-deps --no-build-isolation -e .
```

The standalone learner requires `torch==2.7.0`, which accepts
the tested CUDA build. Native tasks use the simulator, NumPy, and Gymnasium
from the prepared environment. `--no-deps` skips dependency installation and
repair. `--no-build-isolation` uses the existing build tools. The audit
verified editable metadata and built archives. Preserve the prepared environment
when installing; do not replace its PyTorch/CUDA build.

For a binary Isaac Lab setup, invoke its Python through the external checkout:
`C:\path\to\IsaacLab\isaaclab.bat -p train_agent.py ...` on Windows, or
`/path/to/IsaacLab/isaaclab.sh -p train_agent.py ...` on Ubuntu. Use that same
`-p -m pip ...` interpreter for installation. In an activated compatible Python
environment, the `python` commands below are sufficient.

## Native training and evaluation

Default learners, with bounded environment/update counts:

```console
python train_agent.py --task SARL --headless --num_envs 64 --updates 10 --checkpoint-interval 5 --checkpoint-out outputs/sarl.pt
python train_agent.py --task MARL --headless --num_envs 64 --updates 10 --checkpoint-interval 5 --checkpoint-out outputs/marl.pt
python train_agent.py --task MARL --headless --num_envs 64 --updates 10 --checkpoint outputs/marl.pt --checkpoint-out outputs/marl-resumed.pt
python train_agent.py --task MARL --mode evaluate --checkpoint outputs/marl.pt --num_envs 64 --eval-steps 1000 --headless
```

`--task` selects the environment, adapter, learner, and existing research defaults.
`--updates` counts additional complete updates. `--seed` defaults to 0.
Omitting `--num_envs` preserves the original task's 4096 environments.
Official AppLauncher options, including `--device cuda:0`, are also available.
Bare `--help` works in the prepared environment. Use `--config experiment.json`
for custom networks, learner hyperparameters, physical limits, scenarios, wind, goals and rewards. See the
[JSON examples and schema](docs/training-workflow.md#experiment-configuration).

### Navigation scenarios

Save one of these examples as `experiment.json` and run
`python train_agent.py --task SARL --config experiment.json --headless --num_envs 64 --updates 2`.
The same file works with `--task MARL`. All positions are local to each
environment, in metres. The launch position stays fixed.

**Fixed** uses these defaults when the scenario is omitted. Change either
position to test a specific direction or altitude without drawing random goals.

```json
{"scenario": {"mode": "fixed", "start_position": [0, 0, 1], "goal_position": [1, 0, 1]}}
```

**Uniform box** samples independent Cartesian coordinates for each new episode.
Equal endpoints fix a coordinate, here the altitude.

```json
{"scenario": {"mode": "uniform_box", "start_position": [0, 0, 1],
              "goal_x_range": [-2, 2], "goal_y_range": [-1, 1], "goal_z_range": [1, 1]}}
```

**Radial** samples horizontal distance from the start, direction and local
altitude independently. A change in altitude increases the 3D goal distance.

```json
{"scenario": {"mode": "radial", "start_position": [-0.5, 0.25, 1],
              "horizontal_distance_range": [0.5, 2], "goal_z_range": [1.25, 2]}}
```

See [sampling, validation and reproducibility](docs/training-workflow.md#navigation-scenarios)
for the exact distributions and required fields.

### Wind disturbances

Choose one `wind` object for either task. Each example is a complete experiment
file that can also be combined with a `scenario` in the same JSON object.
To record speeds and applied drag, run
`python train_agent.py --task MARL --headless --config experiment.json --num_envs 64 --updates 2 --physical-diagnostics`.

**Still air** is the default. Velocity-dependent drag stays active. The
observation noise standard deviation is in newtons.

```json
{"wind": {"mode": "zero", "force_observation_std": 0.003}}
```

**Fixed vector** applies the same world velocity in m/s to all environments.

```json
{"wind": {"mode": "constant", "assignment": "fixed_vector", "vector": [1, -0.5, 0]}}
```

**Eight directions** assigns each new episode one of eight horizontal headings
at 45° intervals. This example uses 0.5 m/s on every heading, including diagonals.

```json
{"wind": {"mode": "constant", "assignment": "eight_directions", "speed_range": [0.5, 0.5]}}
```

**Random direction** draws a continuous horizontal angle and an independent
speed. The assigned wind stays constant until that environment resets.

```json
{"wind": {"mode": "constant", "assignment": "random_direction", "speed_range": [0.5, 2]}}
```

**Gaussian wind** varies around an episode mean selected by any of the three
assignments. This example uses different fluctuation standard deviations on
the world x, y and z axes and a correlation time of 0.1 s.

```json
{"wind": {"mode": "gaussian", "assignment": "random_direction", "speed_range": [0.25, 1.25],
          "sigma": [0.3, 0.2, 0.1], "correlation_time": 0.1, "force_observation_std": 0.002}}
```

Each run uses one configuration. See [wind settings](docs/training-workflow.md#wind-settings)
for the sampling model, reset behavior and reproducibility limits.

### Run outputs and evaluation

Managed outputs are enabled by default under `outputs/<task>/<unique-run-id>/`:
resolved configuration, source/version metadata, status, project logs, JSONL
metrics, periodic/final checkpoints, and evaluation results. Every resume or
evaluation creates a new directory. `--output-dir` changes the root;
`--no-managed-outputs` disables these artifacts and automatic checkpoints while
preserving terminal JSON and explicit `--checkpoint-out`. `--checkpoint-interval 0`
disables periodic saves but retains the managed final checkpoint.

Use `--physical-diagnostics` for [physical measurements, termination reasons
and reward components](docs/physical-diagnostics.md) during training or evaluation.
It defaults to off and works independently of TensorBoard and managed files.
Episodes start at age zero. Fresh training can opt into staggered initial
timeouts with `--randomize-initial-age`. Evaluation and resume always start at
zero. Both tasks apply [bounded rotor commands](docs/isaaclab-integration.md#controller-and-actuators)
and default to strict termination on infeasible requests. Optional
[recovery mode](docs/training-workflow.md#control-settings) allows further
commands after an intervention. Check violation-free success and evaluate
the same policy under strict handling before assessing feasibility.
Fresh native policies start with
Gaussian log standard deviation −1. For equal-transition comparisons use
`physical/system_reward/mean` and `physical/system_reward/episode_return_mean`.
Summing MARL learner returns counts shared terms twice. Rewards default to
`legacy`. To opt in, pass a JSON file containing `{"rewards":{"profile":"refined"}}`
via `--config`. Compare [profiles](docs/training-workflow.md#goal-and-reward-settings)
using success, occupancy, dwell time and distance.
Refined assigns roll/pitch costs to Translation and yaw costs to Yaw.
Positional success can include rapid rotation. Check the
[in-goal speed metrics](docs/physical-diagnostics.md) when assessing stability.
At 512 environments, 80 SARL updates or 120 MARL updates each collect 983,040
system transitions with the default horizons.

The optional TensorBoard writer uses the same training summaries as JSONL.

```console
python train_agent.py --task MARL --headless --num_envs 64 --updates 10 --tensorboard --physical-diagnostics
```

The target's TensorBoard 2.20.0 event writer works. Its server imports
`pkg_resources` from `tensorboard.default` for plugin discovery, but the installed
setuptools 84.2.1 lacks that module. For viewing, use `tensorboard --logdir outputs`
from the repository root in a separate compatible visualization environment
with a working TensorBoard server. The prepared target also supports
[offline plotting from event files](docs/training-workflow.md#offline-event-visualization).
Leave the simulator environment intact.
`--no-tensorboard` overrides JSON enablement. Without a requested TensorBoard sink,
training works without that dependency.

After installation, use `uav-train` with the same arguments from any directory.
It invokes the same implementation as `train_agent.py`; task imports and
registration occur after AppLauncher initializes Isaac Sim. Relative checkpoint
paths resolve from the current directory. Use trusted project checkpoints.
Managed checkpoints can also be passed directly to `--checkpoint`, for example
`outputs/MARL/<run-id>/checkpoints/update_000005.pt` or `final.pt`. Evaluation
commands save frozen deterministic results under the new run's `evaluation/`.
For resume and evaluation, pass the original run's `config.json` with
`--config` to preserve task settings, and set the new runtime limits explicitly.
Checkpoints alone do not identify the original navigation scenario or wind settings.
To evaluate a managed run in PowerShell, replace the example path below.

```powershell
$run = "outputs/MARL/<run-id>"
python train_agent.py --task MARL --mode evaluate --headless --config "$run/config.json" --checkpoint "$run/checkpoints/final.pt" --num_envs 16 --eval-steps 1000 --physical-diagnostics --no-tensorboard
```

Resume restores learner state, counters, and RNGs into a fresh native environment;
it does not restore simulator trajectories. CUDA resume requires saved CUDA RNG
states matching the available device count; CPU mock checkpoints cannot directly
resume CUDA training under the current workflow. Evaluation uses frozen actors.
Time-limit bootstrapping is disabled; incompatible checkpoints are rejected
because native step outputs lack final pre-reset observations/states.

Legacy CSV logging is off by default. To opt in, specify
`--legacy-telemetry-dir outputs/legacy`. It is synchronous diagnostic output,
with Windows-safe filenames; it is not a validated research data export.

### Optional curriculum

Run the [two-stage software check](examples/curriculum-smoke.json) from the
repository root in the prepared environment. Choose a new output directory.

```powershell
python -m uav_control.curriculum examples/curriculum-smoke.json --run-dir outputs/check
```

This starts headless SARL, continues its checkpoint across two one-update
stages and evaluates each checkpoint briefly. It checks execution only.
See [curriculum training](docs/curriculum.md) for MARL, hybrid gates, recovery,
explicit budget extensions and stage-local learning curves.

## Mock workflow verification

These commands use the existing CPU test `.venv` and run no simulator:

```powershell
.venv\Scripts\python.exe -B -m pytest -q
.venv\Scripts\python.exe -m dev.mock_workflow --algorithm ppo --num-envs 4 --updates 2 --checkpoint outputs/mock/ppo.pt
.venv\Scripts\python.exe -m dev.mock_workflow --algorithm ppo --num-envs 4 --updates 1 --resume outputs/mock/ppo.pt --exact-resume
.venv\Scripts\python.exe -m dev.mock_workflow --algorithm mappo --num-envs 4 --updates 2 --checkpoint outputs/mock/mappo.pt
.venv\Scripts\python.exe -m dev.mock_workflow --algorithm mappo --evaluate --resume outputs/mock/mappo.pt --eval-steps 20
```

## Technical documentation and research sources

See [Isaac Lab integration](docs/isaaclab-integration.md),
[training workflow](docs/training-workflow.md), [PPO learner](docs/ppo-learner.md),
[MAPPO learner](docs/mappo-learner.md), and [numerical foundations](docs/ppo-core.md).
The UAV task definitions originate from
[YuHaoTsai/IsaacLab](https://github.com/YuHaoTsai/IsaacLab/tree/bdd31df85cc47e07715442cdc3fe0057c798fb35/source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter_MARL).
[Source provenance](uav_control/tasks/provenance.json) records the revisions and
preservation fingerprints. The draft paper supplies research context; new
performance claims require experiments with this implementation.

Project license selection remains pending. Migrated NVIDIA-derived sources
retain their notices and [upstream BSD-3-Clause terms](uav_control/tasks/LICENSE.isaaclab).
