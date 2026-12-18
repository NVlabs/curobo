# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Unit tests for TrajOptSolverResult dataclass."""

# Third Party
import pytest
import torch
from torch.profiler import ProfilerActivity, profile

# CuRobo
from curobo._src.solver.solver_trajopt_result import TrajOptSolverResult
from curobo._src.state.state_joint import JointState


def test_copy_batch_rows_keeps_spline_controls_and_timing_consistent() -> None:
    """Merging owned results must update spline metadata along with the selected solution."""
    results = []
    for value in (0.0, 1.0):
        controls = torch.full((2, 1, 16, 2), value, dtype=torch.float32)
        state = JointState.from_position(torch.full((2, 1, 81, 2), value))
        state.knot = controls.clone()
        state.knot_dt = torch.full((2, 1), value + 0.1, dtype=torch.float32)
        results.append(
            TrajOptSolverResult(
                success=torch.ones((2, 1), dtype=torch.bool),
                solution=controls,
                js_solution=state,
            )
        )
    results[0].copy_at_batch_indices(results[1], torch.tensor([False, True]))
    torch.testing.assert_close(results[0].js_solution.knot, results[0].solution)
    torch.testing.assert_close(
        results[0].js_solution.knot_dt,
        torch.tensor([[0.1], [1.1]], dtype=torch.float32),
    )


@pytest.fixture
def sample_trajopt_result():
    """Create a sample TrajOptSolverResult for testing."""
    batch_size = 2
    num_seeds = 2
    dof = 7
    horizon = 32

    return TrajOptSolverResult(
        success=torch.tensor([[True, False], [True, True]]),
        solution=torch.randn(batch_size, num_seeds, horizon, dof),
        position_error=torch.rand(batch_size, num_seeds),
        rotation_error=torch.rand(batch_size, num_seeds),
        goalset_index=torch.zeros(batch_size, num_seeds, dtype=torch.long),
        solve_time=0.1,
        total_time=0.2,
        batch_size=batch_size,
        num_seeds=num_seeds,
    )


class TestTrajOptSolverResultDataclass:
    """Test TrajOptSolverResult dataclass attributes."""

    def test_required_success_field(self):
        """Test that success is required."""
        result = TrajOptSolverResult(
            success=torch.tensor([True, False]),
        )
        assert result.success is not None

    def test_default_solution_is_none(self):
        """Test default solution is None."""
        result = TrajOptSolverResult(
            success=torch.tensor([True]),
        )
        assert result.solution is None

    def test_default_js_solution_is_none(self):
        """Test default js_solution is None."""
        result = TrajOptSolverResult(
            success=torch.tensor([True]),
        )
        assert result.js_solution is None

    def test_default_interpolated_trajectory_is_none(self):
        """Test default interpolated_trajectory is None."""
        result = TrajOptSolverResult(
            success=torch.tensor([True]),
        )
        assert result.interpolated_trajectory is None

    def test_default_interpolated_last_tstep_is_none(self):
        """Test default interpolated_last_tstep is None."""
        result = TrajOptSolverResult(
            success=torch.tensor([True]),
        )
        assert result.interpolated_last_tstep is None

    def test_default_interpolated_metrics_is_none(self):
        """Test default interpolated_metrics is None."""
        result = TrajOptSolverResult(
            success=torch.tensor([True]),
        )
        assert result.interpolated_metrics is None

    def test_has_trajectory_dt_bounds(self):
        """Test maximum/minimum trajectory dt fields exist."""
        result = TrajOptSolverResult(
            success=torch.tensor([True]),
        )
        assert hasattr(result, 'maximum_trajectory_dt')
        assert hasattr(result, 'minimum_trajectory_dt')


def test_compute_rank_uses_fixed_shape_failure_penalty() -> None:
    """Ranking penalizes failed seeds without dynamic tensor indexing."""
    trajectory_dt = torch.tensor([0.1, 0.05, 0.2], dtype=torch.float32)
    acceleration = torch.zeros((3, 20, 2), dtype=torch.float32)
    jerk = torch.zeros_like(acceleration)
    rollout_cost = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    success = torch.tensor([[True, False, True]])

    with profile(activities=[ProfilerActivity.CPU], acc_events=True) as rank_profile:
        seed_cost, seed_rank = TrajOptSolverResult._jit_compute_rank(
            trajectory_dt,
            acceleration,
            jerk,
            rollout_cost,
            success,
            batch_size=1,
            num_seeds=3,
        )

    operator_names = {event.key for event in rank_profile.key_averages()}
    assert "aten::where" in operator_names
    assert "aten::index_put_" not in operator_names
    torch.testing.assert_close(
        seed_cost,
        torch.tensor([[101.0, 1.0e16, 203.0]], dtype=torch.float32),
    )
    torch.testing.assert_close(seed_rank, torch.tensor([[0, 2, 1]]))


class TestTrajOptSolverResultClone:
    """Test TrajOptSolverResult.clone method."""

    def test_clone_creates_copy(self, sample_trajopt_result):
        """Test clone creates a new object."""
        cloned = sample_trajopt_result.clone()
        assert cloned is not sample_trajopt_result

    def test_clone_preserves_success(self, sample_trajopt_result):
        """Test clone preserves success tensor."""
        cloned = sample_trajopt_result.clone()
        assert torch.equal(cloned.success, sample_trajopt_result.success)

    def test_clone_preserves_solution(self, sample_trajopt_result):
        """Test clone preserves solution tensor."""
        cloned = sample_trajopt_result.clone()
        assert torch.equal(cloned.solution, sample_trajopt_result.solution)

    def test_clone_is_independent(self, sample_trajopt_result):
        """Test cloned tensors are independent."""
        cloned = sample_trajopt_result.clone()

        # Modify original
        sample_trajopt_result.success[0, 0] = False
        sample_trajopt_result.solution[0, 0, 0, 0] = 999.0

        # Clone should be unaffected
        assert cloned.success[0, 0] == True
        assert cloned.solution[0, 0, 0, 0] != 999.0

    def test_clone_with_interpolated_trajectory(self):
        """Test clone handles interpolated_trajectory correctly."""
        batch_size = 2
        num_seeds = 2
        dof = 7
        interp_horizon = 100

        interp_traj = JointState.from_position(
            torch.randn(batch_size, num_seeds, interp_horizon, dof)
        )

        result = TrajOptSolverResult(
            success=torch.tensor([[True, False], [True, True]]),
            interpolated_trajectory=interp_traj,
        )

        cloned = result.clone()
        assert cloned.interpolated_trajectory is not None

    def test_clone_with_interpolated_last_tstep(self):
        """Test clone handles interpolated_last_tstep correctly."""
        result = TrajOptSolverResult(
            success=torch.tensor([[True, False], [True, True]]),
            interpolated_last_tstep=torch.tensor([50, 60]),
        )

        cloned = result.clone()
        assert cloned.interpolated_last_tstep is not None
        assert torch.equal(cloned.interpolated_last_tstep, result.interpolated_last_tstep)


class TestTrajOptSolverResultInheritsFromBaseSolverResult:
    """Test TrajOptSolverResult inherits from BaseSolverResult."""

    def test_has_position_error(self, sample_trajopt_result):
        """Test has position_error from base class."""
        assert hasattr(sample_trajopt_result, 'position_error')

    def test_has_rotation_error(self, sample_trajopt_result):
        """Test has rotation_error from base class."""
        assert hasattr(sample_trajopt_result, 'rotation_error')

    def test_has_goalset_index(self, sample_trajopt_result):
        """Test has goalset_index from base class."""
        assert hasattr(sample_trajopt_result, 'goalset_index')

    def test_has_solve_time(self, sample_trajopt_result):
        """Test has solve_time from base class."""
        assert hasattr(sample_trajopt_result, 'solve_time')
        assert sample_trajopt_result.solve_time == 0.1

    def test_has_total_time(self, sample_trajopt_result):
        """Test has total_time from base class."""
        assert hasattr(sample_trajopt_result, 'total_time')
        assert sample_trajopt_result.total_time == 0.2

    def test_has_debug_info(self, sample_trajopt_result):
        """Test has debug_info from base class."""
        assert hasattr(sample_trajopt_result, 'debug_info')

    def test_has_optimized_seeds(self, sample_trajopt_result):
        """Test has optimized_seeds from base class."""
        assert hasattr(sample_trajopt_result, 'optimized_seeds')

    def test_has_metrics(self, sample_trajopt_result):
        """Test has metrics from base class."""
        assert hasattr(sample_trajopt_result, 'metrics')

    def test_has_batch_size(self, sample_trajopt_result):
        """Test has batch_size from base class."""
        assert hasattr(sample_trajopt_result, 'batch_size')
        assert sample_trajopt_result.batch_size == 2

    def test_has_num_seeds(self, sample_trajopt_result):
        """Test has num_seeds from base class."""
        assert hasattr(sample_trajopt_result, 'num_seeds')
        assert sample_trajopt_result.num_seeds == 2


class TestTrajOptSolverResultDeviceHandling:
    """Test TrajOptSolverResult device handling."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cuda_tensors(self):
        """Test result with CUDA tensors."""
        result = TrajOptSolverResult(
            success=torch.tensor([True, False], device="cuda:0"),
            solution=torch.randn(2, 1, 32, 7, device="cuda:0"),
        )
        assert result.success.is_cuda
        assert result.solution.is_cuda

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_clone_preserves_device(self):
        """Test clone preserves device."""
        result = TrajOptSolverResult(
            success=torch.tensor([True, False], device="cuda:0"),
            solution=torch.randn(2, 1, 32, 7, device="cuda:0"),
        )
        cloned = result.clone()
        assert cloned.success.is_cuda
        assert cloned.solution.is_cuda


class TestTrajOptSolverResultSolutionShape:
    """Test TrajOptSolverResult solution shapes."""

    def test_solution_shape_batch_seeds_horizon_dof(self):
        """Test solution shape is (batch, seeds, horizon, dof)."""
        batch_size = 4
        num_seeds = 2
        horizon = 32
        dof = 7

        result = TrajOptSolverResult(
            success=torch.ones(batch_size, num_seeds, dtype=torch.bool),
            solution=torch.randn(batch_size, num_seeds, horizon, dof),
        )

        assert result.solution.shape == (batch_size, num_seeds, horizon, dof)

    def test_js_solution_is_joint_state(self):
        """Test js_solution is JointState."""
        js_sol = JointState.from_position(torch.randn(2, 1, 32, 7))

        result = TrajOptSolverResult(
            success=torch.tensor([[True]]),
            js_solution=js_sol,
        )

        assert isinstance(result.js_solution, JointState)


def test_get_topk_seeds_supports_relative_only_result_without_goalset_index():
    """Relative-only convergence has no absolute goal-set index to gather."""
    batch_size = 1
    num_seeds = 2
    horizon = 4
    dof = 2
    solution = torch.arange(
        batch_size * num_seeds * horizon * dof,
        dtype=torch.float32,
    ).reshape(batch_size, num_seeds, horizon, dof)
    result = TrajOptSolverResult(
        success=torch.tensor([[True, True]]),
        solution=solution,
        optimized_seeds=solution.clone(),
        position_error=torch.zeros((batch_size, num_seeds)),
        rotation_error=torch.zeros((batch_size, num_seeds)),
        goalset_index=None,
        seed_cost=torch.tensor([[2.0, 1.0]]),
        seed_rank=torch.tensor([[1, 0]]),
        total_cost_reshaped=torch.tensor([[2.0, 1.0]]),
        batch_size=batch_size,
        num_seeds=num_seeds,
    )

    selected = result.get_topk_seeds(1)

    assert selected.goalset_index is None
    torch.testing.assert_close(selected.solution, solution[:, 1:2])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_topk_keeps_path_errors_and_validity_with_the_selected_seed(device: str) -> None:
    """The two problems pick different seeds. Each should keep its own validation results."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    costs = torch.tensor([[3.0, 1.0, 2.0], [1.0, 3.0, 2.0]], device=device)
    controls = costs[:, :, None, None].expand(2, 3, 4, 2).contiguous()
    valid = costs < 2
    result = TrajOptSolverResult(
        success=valid.clone(),
        solution=controls,
        optimized_seeds=controls.clone(),
        position_error=costs.clone(),
        rotation_error=costs.clone(),
        seed_cost=costs,
        total_cost_reshaped=costs.clone(),
        seed_rank=costs.argsort(dim=1),
        batch_size=2,
        num_seeds=3,
        feasible=valid.clone(),
        debug_info={"validation": {"path": valid.clone()}},
        path_position_error=controls * 0.01,
        path_rotation_error=controls * 0.02,
    )

    best = result.get_topk_seeds(1)

    torch.testing.assert_close(best.path_position_error, best.solution * 0.01)
    torch.testing.assert_close(best.path_rotation_error, best.solution * 0.02)
    torch.testing.assert_close(best.feasible, best.success)
    torch.testing.assert_close(best.debug_info["validation"]["path"], best.success)
    assert result.debug_info["validation"]["path"].shape == (2, 3)
