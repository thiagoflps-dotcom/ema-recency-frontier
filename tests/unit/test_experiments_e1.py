"""Tests for E1 — recovery of T_0 alone (Gate 2, Part 4).

Uses smaller, faster seed lists / replicate counts than the notebook's
official run where that does not affect what is being asserted (this file
still uses the same fixed design constants for dynamics, channel, and
horizon), to keep the suite fast while still exercising the real recovery
behaviour.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynpsy.exceptions import ExperimentDesignError
from dynpsy.experiments.e1_t0_recovery import (
    check_t0_channel_invariance,
    estimate_t0,
    generate_replicated_observations,
    run_e1_for_sample_size,
    true_state_trajectory,
)
from dynpsy.experiments.synthetic_design import E1_T0_TRUE


class TestTrueStateTrajectory:
    def test_first_state_matches_x0(self) -> None:
        states = true_state_trajectory(0.4, other_states=0.3, num_steps=5)
        assert states[0] == pytest.approx((0.4, 0.3, 0.3, 0.3, 0.3))

    def test_t_component_decays_geometrically(self) -> None:
        states = true_state_trajectory(0.4, other_states=0.3, num_steps=5)
        t_values = [s[0] for s in states]
        for t_now, t_next in zip(t_values, t_values[1:], strict=False):
            assert t_next == pytest.approx(0.70 * t_now)

    def test_domain_violation_raises_experiment_design_error(self) -> None:
        # other_states=1.0 combined with num_steps large enough pushes F_t
        # (row-sum 1.24 in SYN-001) outside [0,1]^5 within a few steps —
        # this design assumption violation must fail loudly, not silently.
        with pytest.raises(ExperimentDesignError):
            true_state_trajectory(1.0, other_states=1.0, num_steps=5)


class TestE1GenerousRecovery:
    """Item 16: E1 recovers T_0 in a generous scenario (large N, many seeds)."""

    def test_bias_and_rmse_within_generous_tolerance(self) -> None:
        seeds = (0, 1, 2, 3, 4)
        summary = run_e1_for_sample_size(500, seeds, t0_true=E1_T0_TRUE)
        assert abs(summary.bias) < 0.05
        assert summary.rmse < 0.05

    def test_rmse_decreases_with_sample_size(self) -> None:
        seeds = (0, 1, 2, 3, 4)
        small = run_e1_for_sample_size(50, seeds, t0_true=E1_T0_TRUE)
        large = run_e1_for_sample_size(500, seeds, t0_true=E1_T0_TRUE)
        assert large.rmse < small.rmse

    def test_estimate_is_bounded(self) -> None:
        rng = np.random.default_rng(0)
        categories = generate_replicated_observations(E1_T0_TRUE, 50, rng)
        t0_hat = estimate_t0(categories, 50)
        assert 0.0 <= t0_hat <= 1.0


class TestE1NonObservability:
    """Item 17: E1's T-only channel is invariant to A_0, D_0, V_0, F_0."""

    def test_invariance_within_tight_tolerance(self) -> None:
        max_abs_diff = check_t0_channel_invariance()
        assert max_abs_diff < 1e-12

    def test_invariance_holds_for_alternate_t0(self) -> None:
        max_abs_diff = check_t0_channel_invariance(t0_true=0.1)
        assert max_abs_diff < 1e-12
