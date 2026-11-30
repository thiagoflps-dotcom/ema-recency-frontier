"""Tests for the M2-core trajectory runner (M2-P4).

Test fixtures below (matrix and vector values) are synthetic values used
solely to verify the trajectory runner's mechanics and the D19 domain-exit
policy at the trajectory level. They are not scientific parameter values for
the model — M, B, E magnitudes remain OPEN (D12, D13, D18), except where
noted as the SYN-001 candidate (a registered synthetic exploratory
candidate, docs/candidate_matrices/SYN-001.md), used here purely as a
technical fixture to reproduce the C4 short trajectory check.
"""

from __future__ import annotations

import copy

import pytest

from dynpsy.exceptions import (
    DimensionError,
    DomainError,
    MatrixCandidateError,
    TrajectoryInputError,
)
from dynpsy.m2.trajectory import TrajectoryResult, run_trajectory
from dynpsy.m2.types import Matrix, Vector
from dynpsy.m2.validated_transition import validated_transition

VALID_M: Matrix = (
    (0.5, 0.0, 0.0, 0.0, 0.0),
    (0.3, 0.5, 0.0, 0.0, 0.0),
    (0.0, 0.3, 0.5, 0.0, 0.0),
    (0.3, 0.0, 0.0, 0.5, 0.0),
    (0.3, 0.3, 0.3, 0.3, 0.5),
)

VALID_B: Matrix = (
    (-0.1, 0.0, -0.1),
    (0.0, 0.0, -0.1),
    (0.0, -0.1, 0.0),
    (-0.1, 0.0, 0.0),
    (0.0, 0.0, 0.0),
)

VALID_E: Matrix = (
    (0.1, -0.2, 0.0),
    (0.3, 0.0, -0.1),
    (0.0, 0.0, 0.0),
    (-0.5, 0.5, 0.2),
    (0.1, 0.1, 0.1),
)

VALID_X0: Vector = (0.5, 0.4, 0.3, 0.2, 0.1)
VALID_U: Vector = (0.5, 0.5, 0.5)
VALID_C: Vector = (0.5, 0.5, 0.5)

# M with an invalid diagonal (|M_00| = 1.0, violates D12 strict inequality).
INVALID_M: Matrix = ((1.0, 0.0, 0.0, 0.0, 0.0),) + VALID_M[1:]

# SYN-001 (docs/candidate_matrices/SYN-001.md) — synthetic exploratory candidate,
# used here only as a technical fixture to reproduce the C4 short trajectory check.
SYN_001_M: Matrix = (
    (0.70, 0.00, 0.00, 0.00, 0.00),
    (0.12, 0.60, 0.00, 0.00, 0.00),
    (0.00, 0.15, 0.65, 0.00, 0.00),
    (0.10, 0.00, 0.00, 0.70, 0.00),
    (0.06, 0.05, 0.10, 0.18, 0.85),
)

SYN_001_B: Matrix = (
    (-0.10, 0.00, -0.08),
    (0.00, 0.00, -0.10),
    (0.00, -0.12, 0.00),
    (-0.08, 0.00, 0.00),
    (0.00, 0.00, 0.00),
)

SYN_001_E: Matrix = (
    (0.10, 0.03, 0.02),
    (0.07, 0.08, 0.03),
    (0.04, 0.06, 0.08),
    (0.05, 0.00, 0.04),
    (0.03, 0.00, 0.03),
)

SYN_001_X0: Vector = (0.50, 0.45, 0.55, 0.40, 0.50)
SYN_001_U: Vector = (0.20, 0.20, 0.20)
SYN_001_C: Vector = (0.30, 0.20, 0.10)

# Expected trajectory from docs/candidate_matrices/SYN-001_SHORT_TRAJECTORY_CHECK.md (C4).
SYN_001_EXPECTED_TRAJECTORY: tuple[Vector, ...] = (
    (0.5000, 0.4500, 0.5500, 0.4000, 0.5000),
    (0.3520, 0.3500, 0.4330, 0.3330, 0.6165),
    (0.2484, 0.2722, 0.3419, 0.2713, 0.6779),
    (0.1759, 0.2132, 0.2711, 0.2177, 0.6997),
    (0.1251, 0.1690, 0.2162, 0.1730, 0.6943),
    (0.0896, 0.1364, 0.1739, 0.1366, 0.6709),
    (0.0647, 0.1126, 0.1415, 0.1076, 0.6364),
    (0.0473, 0.0953, 0.1169, 0.0848, 0.5960),
)


class TestEmptyTrajectory:
    def test_empty_sequences_return_only_x0_admissible(self) -> None:
        result = run_trajectory(VALID_M, VALID_B, VALID_E, VALID_X0, (), ())
        assert result.states == (VALID_X0,)
        assert result.domain_admissible is True
        assert result.violation_step is None
        assert result.violation_state is None


class TestSingleStepMatchesValidatedTransition:
    def test_one_step_equals_validated_transition(self) -> None:
        expected_x1 = validated_transition(VALID_M, VALID_B, VALID_E, VALID_X0, VALID_U, VALID_C)
        result = run_trajectory(VALID_M, VALID_B, VALID_E, VALID_X0, (VALID_U,), (VALID_C,))
        assert result.states == (VALID_X0, expected_x1)
        assert result.domain_admissible is True


class TestSyn001SevenStepTrajectoryReproducesC4:
    def test_seven_step_trajectory_matches_c4_table(self) -> None:
        u_sequence = (SYN_001_U,) * 7
        c_sequence = (SYN_001_C,) * 7
        result = run_trajectory(
            SYN_001_M, SYN_001_B, SYN_001_E, SYN_001_X0, u_sequence, c_sequence
        )
        assert len(result.states) == 8
        for computed, expected in zip(result.states, SYN_001_EXPECTED_TRAJECTORY, strict=True):
            for computed_value, expected_value in zip(computed, expected, strict=True):
                assert computed_value == pytest.approx(expected_value, abs=1e-3)

    def test_seven_step_trajectory_is_domain_admissible(self) -> None:
        u_sequence = (SYN_001_U,) * 7
        c_sequence = (SYN_001_C,) * 7
        result = run_trajectory(
            SYN_001_M, SYN_001_B, SYN_001_E, SYN_001_X0, u_sequence, c_sequence
        )
        assert result.domain_admissible is True
        assert result.violation_step is None
        assert result.violation_state is None


class TestMismatchedSequenceLengths:
    def test_mismatched_lengths_raise_trajectory_input_error(self) -> None:
        with pytest.raises(TrajectoryInputError):
            run_trajectory(VALID_M, VALID_B, VALID_E, VALID_X0, (VALID_U, VALID_U), (VALID_C,))


class TestX0OutOfDomainFailsBeforeRunning:
    def test_out_of_domain_x0_raises_before_any_step(self) -> None:
        out_of_domain_x0 = (1.5, 0.4, 0.3, 0.2, 0.1)
        with pytest.raises(DomainError):
            run_trajectory(VALID_M, VALID_B, VALID_E, out_of_domain_x0, (VALID_U,), (VALID_C,))

    def test_out_of_domain_x0_raises_even_for_empty_sequences(self) -> None:
        out_of_domain_x0 = (1.5, 0.4, 0.3, 0.2, 0.1)
        with pytest.raises(DomainError):
            run_trajectory(VALID_M, VALID_B, VALID_E, out_of_domain_x0, (), ())

    def test_wrong_dimension_x0_raises_dimension_error(self) -> None:
        with pytest.raises(DimensionError):
            run_trajectory(VALID_M, VALID_B, VALID_E, (0.1, 0.2), (VALID_U,), (VALID_C,))


class TestDomainViolationMidTrajectory:
    # M with a large coupling into F, chosen so a single step from a
    # high-T/A/D/V state drives F_next above 1.0 (D19 violation fixture).
    _m_large_coupling: Matrix = (
        (0.5, 0.0, 0.0, 0.0, 0.0),
        (0.3, 0.5, 0.0, 0.0, 0.0),
        (0.0, 0.3, 0.5, 0.0, 0.0),
        (0.3, 0.0, 0.0, 0.5, 0.0),
        (5.0, 0.3, 0.3, 0.3, 0.5),
    )
    _x0_high: Vector = (1.0, 1.0, 1.0, 0.5, 0.5)

    def test_violation_marks_domain_admissible_false(self) -> None:
        result = run_trajectory(
            self._m_large_coupling, VALID_B, VALID_E, self._x0_high, (VALID_U,), (VALID_C,)
        )
        assert result.domain_admissible is False

    def test_violation_step_and_state_are_populated(self) -> None:
        result = run_trajectory(
            self._m_large_coupling, VALID_B, VALID_E, self._x0_high, (VALID_U,), (VALID_C,)
        )
        assert result.violation_step == 1
        assert result.violation_state is not None
        assert result.violation_state[4] > 1.0
        assert result.states[-1] == result.violation_state

    def test_violating_state_is_not_clipped_or_projected(self) -> None:
        expected_x1 = validated_transition(
            self._m_large_coupling, VALID_B, VALID_E, self._x0_high, VALID_U, VALID_C
        )
        result = run_trajectory(
            self._m_large_coupling, VALID_B, VALID_E, self._x0_high, (VALID_U,), (VALID_C,)
        )
        assert result.violation_state == expected_x1
        assert result.states[-1] == expected_x1

    def test_trajectory_halts_after_first_violation(self) -> None:
        u_sequence = (VALID_U, VALID_U, VALID_U)
        c_sequence = (VALID_C, VALID_C, VALID_C)
        result = run_trajectory(
            self._m_large_coupling, VALID_B, VALID_E, self._x0_high, u_sequence, c_sequence
        )
        # Only x0 and the single violating state are recorded — no further steps computed.
        assert len(result.states) == 2
        assert result.violation_step == 1


class TestInvalidMatricesStillFailExistingValidators:
    def test_invalid_m_raises_matrix_candidate_error(self) -> None:
        """With at least one step, M/B/E validation happens via validated_transition.

        With zero steps, validated_transition is never called, so M/B/E are
        not validated — there is no transition to validate.
        """
        with pytest.raises(MatrixCandidateError):
            run_trajectory(INVALID_M, VALID_B, VALID_E, VALID_X0, (VALID_U,), (VALID_C,))


class TestRunTrajectoryDoesNotMutateInputs:
    def test_inputs_unchanged_after_run(self) -> None:
        m_before = copy.deepcopy(VALID_M)
        b_before = copy.deepcopy(VALID_B)
        e_before = copy.deepcopy(VALID_E)
        x0_before = copy.deepcopy(VALID_X0)
        u_sequence = (VALID_U, VALID_U)
        c_sequence = (VALID_C, VALID_C)
        u_sequence_before = copy.deepcopy(u_sequence)
        c_sequence_before = copy.deepcopy(c_sequence)

        run_trajectory(VALID_M, VALID_B, VALID_E, VALID_X0, u_sequence, c_sequence)

        assert VALID_M == m_before
        assert VALID_B == b_before
        assert VALID_E == e_before
        assert VALID_X0 == x0_before
        assert u_sequence == u_sequence_before
        assert c_sequence == c_sequence_before


class TestTrajectoryResultIsFrozen:
    def test_result_fields_are_immutable(self) -> None:
        result = run_trajectory(VALID_M, VALID_B, VALID_E, VALID_X0, (), ())
        assert isinstance(result, TrajectoryResult)
        with pytest.raises(AttributeError):
            result.domain_admissible = False  # type: ignore[misc]
