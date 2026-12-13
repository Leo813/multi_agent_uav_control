"""Execute native motor math extracted from source without starting Isaac Sim."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from uav_control.tasks import _navigation
from uav_control.tasks._actuation import Actuators, ControlLimits


COUNTS = (1, 2, 8, 128, 512, 4096)
TASK_DIR = Path(__file__).resolve().parents[1] / "uav_control/tasks"


def native_motor_math(task, device, dtype=torch.float32):
    """Use the actual constructor matrix, force statement, and done method."""
    tree = ast.parse((TASK_DIR / f"quadcopter_{task}.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == f"QuadcopterEnv{task}")
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    names = ("self.d", "self.c_tf", "self.forces_to_fM", "self.M", "self.fM_to_forces")
    setup = [n for n in methods["__init__"].body if isinstance(n, ast.Assign)
             and ast.unparse(n.targets[0]) in names]
    assert len(setup) == len(names)
    # Explicit dtype here permits an additional float64 regression without
    # changing torch defaults. Native tasks use the default float32.
    tensor_call = setup[-2].value
    tensor_call.keywords.append(ast.keyword(arg="dtype", value=ast.Name(id="dtype", ctx=ast.Load())))
    state = SimpleNamespace(device=device)
    namespace = {"self": state, "torch": torch, "dtype": dtype, "_navigation": _navigation}
    exec(compile(ast.fix_missing_locations(ast.Module(body=setup, type_ignores=[])),
                 "<native motor matrix>", "exec"), namespace)
    force_nodes = [n for n in methods["_pre_physics_step"].body
                   if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                   and ast.unparse(n.value.func) == "self.Forces.copy_"]
    assert len(force_nodes) == 1
    function = ast.parse("def calculate(self, fM):\n    pass").body[0]
    function.body = force_nodes
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 "<native motor calculation>", "exec"), namespace)
    done_method = methods["_get_dones"]
    done_method.returns = None
    exec(compile(ast.Module(body=[done_method], type_ignores=[]), "<native dones>", "exec"), namespace)
    return state, namespace["calculate"], namespace["_get_dones"]


def original_loop(state, fM):
    for env in range(fM.shape[0]):
        state.Forces[env, :] = torch.matmul(state.fM_to_forces, fM[env, :])


def input_cases(state, count):
    """Deterministic, identical CPU/CUDA inputs including cancellation cases."""
    dtype, device = state.M.dtype, state.M.device
    generator = torch.Generator().manual_seed(801 + count)
    random = torch.rand(count, 4, generator=generator, dtype=dtype)
    random[:, 0] *= 0.64
    random[:, 1:] = (random[:, 1:] * 2 - 1) * 0.01
    yield "random", random.to(device)
    yield "zero", torch.zeros_like(random, device=device)
    # Single-axis inputs check orientation and all four motor signs/orderings.
    for name, row in (
        ("hover", [0.28, 0, 0, 0]),
        ("roll", [0, 0.01, 0, 0]),
        ("pitch", [0, 0, 0.01, 0]),
        ("yaw", [0, 0, 0, 0.01]),
        ("upper", [0.64, 0, 0, 0]),
        ("cancellation", [0.28, 0.007, -0.007, 0.00168]),
    ):
        yield name, torch.tensor(row, device=device, dtype=dtype).repeat(count, 1)


def native_dones(state, method, forces, previous, first=False):
    """Neutralize non-motor terminations, retaining the exact native method."""
    count = len(forces)
    state.Forces = forces
    state.last_forces = previous
    state.actuators = Actuators(forces, ControlLimits(), .02)
    state.actuators.applied.copy_(previous)
    state.actuators.first.fill_(first)
    state.actuators.constrain(forces, state.M)
    state.episode_length_buf = torch.zeros(count, device=forces.device, dtype=torch.long)
    state.max_episode_length = 100
    position = forces.new_tensor([0, 0, 1]).repeat(count, 1)
    state._robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=position))
    state._desired_pos_w = position + 1
    state.check_count = torch.zeros_like(state.episode_length_buf)
    state.cfg = SimpleNamespace(possible_agents=("Translation", "Yaw"), goal=_navigation.GoalConfig())
    state.hover_steps = state.cfg.goal.required_steps(.02)
    died, _ = method(state)
    return died["Translation"] if isinstance(died, dict) else died


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]


@pytest.mark.parametrize("task", ["SARL", "MARL"])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("count", COUNTS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_motor_force_equivalence_and_buffer_ownership(task, device, count, dtype):
    state, calculate, _ = native_motor_math(task, device, dtype)
    state.Forces = torch.empty(count, 4, device=device, dtype=dtype)
    owned = state.Forces
    pointer = owned.data_ptr()
    eps = torch.finfo(dtype).eps
    for _, fM in input_cases(state, count):
        inputs, matrix = fM.clone(), state.fM_to_forces.clone()
        original_loop(state, fM)
        expected = state.Forces.clone()
        calculate(state, fM)
        assert state.Forces is owned and state.Forces.data_ptr() == pointer
        assert state.Forces.shape == (count, 4)
        assert state.Forces.dtype == dtype and state.Forces.device == fM.device
        assert torch.equal(inputs, fM) and torch.equal(matrix, state.fM_to_forces)
        # Bound absolute roundoff by the sum of magnitudes in each 4-term dot
        # product. Relative-only tests are unsuitable near cancellation to zero.
        scale = fM.abs() @ state.fM_to_forces.abs().T
        assert torch.all((state.Forces - expected).abs() <= 16 * eps * scale)
        # Independent float64 reference and physical forward transformation.
        reference = fM.double() @ state.fM_to_forces.double().T
        assert torch.all((state.Forces.double() - reference).abs() <= 16 * eps * scale)
        torch.testing.assert_close(state.Forces @ state.M.T, fM, rtol=32 * eps, atol=32 * eps)


@pytest.mark.parametrize("task", ["SARL", "MARL"])
@pytest.mark.parametrize("device", DEVICES)
def test_motor_ordering_and_termination_away_from_roundoff(task, device):
    state, calculate, done = native_motor_math(task, device)
    # Motor identity, common absolute limits and any single motor change.
    desired = torch.tensor([
        [0.07, 0.07, 0.07, 0.07], [-0.001, 0.07, 0.07, 0.07],
        [0.161, 0.07, 0.07, 0.07], [0.001, 0.07, 0.07, 0.07],
        [0.159, 0.07, 0.07, 0.07], [0.07, 0.08, 0.09, 0.10],
    ], device=device)
    fM = desired @ state.M.T
    state.Forces = torch.empty_like(fM)
    original_loop(state, fM)
    old = state.Forces.clone()
    calculate(state, fM)
    new = state.Forces.clone()
    torch.testing.assert_close(new, desired, atol=1e-7, rtol=2e-6)
    expected = torch.tensor([False, True, True, False, False, False], device=device)
    assert torch.equal(native_dones(state, done, new, new), expected)
    for delta in (0, 0.099, 0.101, 4.999, 5.001):
        previous = old.clone()
        previous[:, 0] -= delta
        assert torch.equal(native_dones(state, done, old, previous),
                           native_dones(state, done, new, previous))
        if delta > 0.1:
            assert native_dones(state, done, new, previous).all()
    assert torch.equal(native_dones(state, done, new, new - 0.15, first=True), expected)


@pytest.mark.parametrize("task", ["SARL", "MARL"])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind,threshold", [("force", 0), ("force", 0.16),
                                           ("delta", 0.10), ("delta", -0.10),
                                           ("delta", 5), ("delta", -5)])
def test_near_threshold_decisions_are_confined_to_roundoff(task, device, kind, threshold):
    state, calculate, done = native_motor_math(task, device)
    generator = torch.Generator().manual_seed(1801)
    previous = 0.03 + 0.07 * torch.rand(128, 4, generator=generator, dtype=torch.float64)
    desired = previous.clone()
    offsets = (torch.arange(128) % 17 - 8).double() * torch.finfo(torch.float32).eps
    offsets *= max(abs(threshold), 0.07)
    if kind == "force":
        desired[:, 0] = threshold + offsets
        previous = desired.clone()
    else:
        desired[:, :2] += threshold + offsets[:, None]
    pairs = []
    for values in (desired, previous):
        fM = (values @ state.M.cpu().double().T).to(state.M)
        state.Forces = torch.empty_like(fM)
        original_loop(state, fM)
        old = state.Forces.clone()
        calculate(state, fM)
        pairs.append((old, state.Forces.clone()))
    (old, new), (old_previous, new_previous) = pairs
    old_delta = (old - old_previous).square().sqrt()
    new_delta = (new - new_previous).square().sqrt()
    force_error, delta_error = (new - old).abs(), (new_delta - old_delta).abs()
    # A strict comparison can flip at the boundary; never require bitwise
    # equality there or relax the task's thresholds. Every changed done must
    # instead be explained by a force/delta within its measured roundoff.
    sensitive = (old.abs() <= force_error)
    sensitive |= (old - 0.16).abs() <= force_error
    sensitive |= (old_delta - 0.10).abs() <= delta_error
    changed = native_dones(state, done, old, old_previous) != native_dones(state, done, new, new_previous)
    assert torch.all(~changed | sensitive.any(dim=1))
    for old_values, new_values in pairs:
        torch.testing.assert_close(new_values, old_values, atol=1e-6, rtol=2e-6)
