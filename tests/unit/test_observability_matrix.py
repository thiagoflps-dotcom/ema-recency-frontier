"""Tests for observability-matrix construction, rank/conditioning, and PBH (audit task).

``M`` below is the SYN-001 candidate dynamics matrix (D20,
docs/candidate_matrices/SYN-001.md), used only as a fixed, already-registered
synthetic exploratory matrix — no new dynamics candidate is introduced here.
``C`` matrices (T-only, F-only, C_full) are synthetic observation-loading
choices for this audit, not a clinical instrument or the D03/D04
multichannel observation architecture.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from dynpsy.exceptions import ObservabilityInputError
from dynpsy.observability import matrix as observability_matrix_module
from dynpsy.observability import observability_matrix, observability_metrics, pbh_observable

M_SYN001 = (
    (0.70, 0.00, 0.00, 0.00, 0.00),
    (0.12, 0.60, 0.00, 0.00, 0.00),
    (0.00, 0.15, 0.65, 0.00, 0.00),
    (0.10, 0.00, 0.00, 0.70, 0.00),
    (0.06, 0.05, 0.10, 0.18, 0.85),
)

C_T = ((1.0, 0.0, 0.0, 0.0, 0.0),)
C_F = ((0.0, 0.0, 0.0, 0.0, 1.0),)
C_FULL = tuple(tuple(1.0 if i == j else 0.0 for j in range(5)) for i in range(5))


class TestObservabilityMatrixShape:
    def test_consecutive_horizon_shape(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_T, horizon=3)
        assert obs_matrix.shape == (3, 5)

    def test_explicit_times_shape(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_FULL, times=(0, 7, 14, 21, 28))
        assert obs_matrix.shape == (25, 5)

    def test_first_block_equals_c(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_F, horizon=3)
        assert np.allclose(obs_matrix[:1, :], np.array(C_F))

    def test_second_block_equals_c_times_m(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_F, horizon=2)
        expected_second_block = np.array(C_F) @ np.array(M_SYN001)
        assert np.allclose(obs_matrix[1:2, :], expected_second_block)


class TestConsecutiveAndExplicitTimes:
    def test_consecutive_horizon_matches_explicit_times(self) -> None:
        via_horizon = observability_matrix(M_SYN001, C_F, horizon=5)
        via_times = observability_matrix(M_SYN001, C_F, times=(0, 1, 2, 3, 4))
        assert np.allclose(via_horizon, via_times)

    def test_non_consecutive_explicit_times(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_F, times=(0, 7, 14, 21, 28))
        assert obs_matrix.shape == (5, 5)


class TestInputErrors:
    def test_both_horizon_and_times_raises(self) -> None:
        with pytest.raises(ObservabilityInputError):
            observability_matrix(M_SYN001, C_T, horizon=3, times=(0, 1, 2))

    def test_neither_horizon_nor_times_raises(self) -> None:
        with pytest.raises(ObservabilityInputError):
            observability_matrix(M_SYN001, C_T)

    def test_zero_horizon_raises(self) -> None:
        with pytest.raises(ObservabilityInputError):
            observability_matrix(M_SYN001, C_T, horizon=0)

    def test_empty_times_raises(self) -> None:
        with pytest.raises(ObservabilityInputError):
            observability_matrix(M_SYN001, C_T, times=())

    def test_negative_time_raises(self) -> None:
        with pytest.raises(ObservabilityInputError):
            observability_matrix(M_SYN001, C_T, times=(-1, 0, 1))

    def test_repeated_time_raises(self) -> None:
        with pytest.raises(ObservabilityInputError):
            observability_matrix(M_SYN001, C_T, times=(0, 1, 1, 2))

    def test_unsorted_times_raises(self) -> None:
        with pytest.raises(ObservabilityInputError):
            observability_matrix(M_SYN001, C_T, times=(2, 1, 0))

    def test_incompatible_dimensions_raises(self) -> None:
        bad_c = ((1.0, 0.0, 0.0),)  # 3 columns, M has 5
        with pytest.raises(ObservabilityInputError):
            observability_matrix(M_SYN001, bad_c, horizon=3)

    def test_non_square_m_raises(self) -> None:
        bad_m = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        with pytest.raises(ObservabilityInputError):
            observability_matrix(bad_m, C_T, horizon=3)


class TestCanonicalCases:
    def test_t_only_rank_is_one(self) -> None:
        for horizon in (1, 2, 3, 5, 7, 28):
            obs_matrix = observability_matrix(M_SYN001, C_T, horizon=horizon)
            metrics = observability_metrics(obs_matrix)
            assert metrics.rank == 1

    def test_t_only_rows_proportional_to_e_t(self) -> None:
        """Every row of obs_matrix = [C_T; C_T M; C_T M^2; ...] is proportional to
        e_T^T = (1,0,0,0,0): row T of M_SYN001 has only the diagonal entry
        M_11 nonzero, so e_T is a left eigenvector of M."""
        obs_matrix = observability_matrix(M_SYN001, C_T, horizon=5)
        assert np.allclose(obs_matrix[:, 1:], 0.0)

    def test_f_only_full_rank_on_syn001(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_F, horizon=5)
        metrics = observability_metrics(obs_matrix)
        assert metrics.rank == 5

    def test_f_only_is_ill_conditioned(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_F, horizon=5)
        metrics = observability_metrics(obs_matrix)
        # F-only is formally full rank on SYN-001 but numerically fragile:
        # the smallest singular value is many orders of magnitude below the
        # largest, giving a very large condition number.
        assert metrics.condition_number > 1e4

    def test_c_full_rank_five(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_FULL, horizon=1)
        metrics = observability_metrics(obs_matrix)
        assert metrics.rank == 5

    def test_c_full_perfectly_conditioned_at_t0(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_FULL, horizon=1)
        metrics = observability_metrics(obs_matrix)
        assert metrics.condition_number == pytest.approx(1.0)


class TestSensitivityToA41:
    """A_41 (D12: T -> V) is M_SYN001[3][0] = 0.10 in row/col index terms."""

    @staticmethod
    def _with_a41(value: float) -> tuple[tuple[float, ...], ...]:
        rows = [list(row) for row in M_SYN001]
        rows[3][0] = value
        return tuple(tuple(row) for row in rows)

    def test_full_rank_preserved_for_small_nonzero_a41(self) -> None:
        for value in (0.10, 0.01):
            M = self._with_a41(value)
            obs_matrix = observability_matrix(M, C_F, horizon=10)
            metrics = observability_metrics(obs_matrix)
            assert metrics.rank == 5

    def test_rank_drops_when_a41_zeroed(self) -> None:
        M = self._with_a41(0.0)
        obs_matrix = observability_matrix(M, C_F, horizon=5)
        metrics = observability_metrics(obs_matrix)
        assert metrics.rank == 4

    def test_min_singular_value_collapses_when_a41_zeroed(self) -> None:
        M_nonzero = self._with_a41(0.10)
        M_zero = self._with_a41(0.0)
        O_nonzero = observability_matrix(M_nonzero, C_F, horizon=5)
        O_zero = observability_matrix(M_zero, C_F, horizon=5)
        metrics_nonzero = observability_metrics(O_nonzero)
        metrics_zero = observability_metrics(O_zero)
        assert metrics_zero.min_singular_value < metrics_nonzero.min_singular_value

    def test_pbh_fails_at_repeated_eigenvalue_when_a41_zeroed(self) -> None:
        """M has a repeated eigenvalue 0.7 (M_11=M_44=0.7); severing the T->V
        structural edge makes (M, C_F) PBH-unobservable at that eigenvalue,
        even though T remains structurally reachable from F via T->A->F."""
        M = self._with_a41(0.0)
        assert pbh_observable(M, C_F) is False

    def test_pbh_holds_for_original_and_small_a41(self) -> None:
        for value in (0.10, 0.01):
            M = self._with_a41(value)
            assert pbh_observable(M, C_F) is True


class TestObservabilityMetrics:
    def test_rank_deficient_matrix_reports_zero_min_singular_value(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_T, horizon=3)
        metrics = observability_metrics(obs_matrix)
        assert metrics.min_singular_value == pytest.approx(0.0, abs=1e-9)

    def test_condition_number_is_inf_for_zero_min_singular_value(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_T, horizon=3)
        metrics = observability_metrics(obs_matrix)
        assert math.isinf(metrics.condition_number)

    def test_singular_values_sorted_descending(self) -> None:
        obs_matrix = observability_matrix(M_SYN001, C_FULL, horizon=3)
        metrics = observability_metrics(obs_matrix)
        assert list(metrics.singular_values) == sorted(metrics.singular_values, reverse=True)


class TestDeterminism:
    def test_repeated_calls_are_identical(self) -> None:
        O1 = observability_matrix(M_SYN001, C_F, horizon=7)
        O2 = observability_matrix(M_SYN001, C_F, horizon=7)
        assert np.array_equal(O1, O2)
        metrics_1 = observability_metrics(O1)
        metrics_2 = observability_metrics(O2)
        assert metrics_1 == metrics_2


class TestNoRNG:
    def test_module_does_not_import_random(self) -> None:
        source = inspect.getsource(observability_matrix_module)
        assert "random" not in source.lower()
        assert "seed" not in source.lower()
