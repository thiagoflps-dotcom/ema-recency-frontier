"""Tests for the validated M2-core transition (M2-P3) — integrates M2-P2 + transition.

Test fixtures below (matrix and vector values) are synthetic values used
solely to verify integration and validation ordering. They are not
scientific parameter values for the model — M, B, E magnitudes remain OPEN
(D12, D13, D18).
"""

from __future__ import annotations

import copy

import pytest

from dynpsy.exceptions import DimensionError, DomainError, MatrixCandidateError
from dynpsy.m2.transition import transition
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

VALID_X: Vector = (0.5, 0.4, 0.3, 0.2, 0.1)
VALID_U: Vector = (0.5, 0.5, 0.5)
VALID_C: Vector = (0.5, 0.5, 0.5)

# M with an invalid diagonal (|M_00| = 1.0, violates D12 strict inequality).
INVALID_M: Matrix = ((1.0, 0.0, 0.0, 0.0, 0.0),) + VALID_M[1:]

# B with a free entry that is zero instead of strictly negative (D13).
INVALID_B: Matrix = ((0.0, 0.0, -0.1),) + VALID_B[1:]

# E with a non-finite entry (violates finiteness, not sparsity/sign — D18).
INVALID_E: Matrix = ((float("nan"), 0.0, 0.0),) + VALID_E[1:]


class TestValidatedTransitionMatchesTransition:
    def test_valid_inputs_match_transition_output(self) -> None:
        expected = transition(VALID_M, VALID_B, VALID_E, VALID_X, VALID_U, VALID_C)
        actual = validated_transition(VALID_M, VALID_B, VALID_E, VALID_X, VALID_U, VALID_C)
        assert actual == expected


class TestValidatedTransitionMatrixValidation:
    def test_invalid_m_raises_matrix_candidate_error(self) -> None:
        with pytest.raises(MatrixCandidateError):
            validated_transition(INVALID_M, VALID_B, VALID_E, VALID_X, VALID_U, VALID_C)

    def test_invalid_b_raises_matrix_candidate_error(self) -> None:
        with pytest.raises(MatrixCandidateError):
            validated_transition(VALID_M, INVALID_B, VALID_E, VALID_X, VALID_U, VALID_C)

    def test_invalid_e_raises_matrix_candidate_error(self) -> None:
        with pytest.raises(MatrixCandidateError):
            validated_transition(VALID_M, VALID_B, INVALID_E, VALID_X, VALID_U, VALID_C)

    def test_invalid_m_raises_before_transition_runs(self) -> None:
        """Pairing invalid M with an out-of-domain x proves M is checked first.

        If transition() ran first, an out-of-domain x would raise DomainError.
        Getting MatrixCandidateError instead proves M validation happens
        before transition() is ever called.
        """
        out_of_domain_x = (1.5, 0.4, 0.3, 0.2, 0.1)
        with pytest.raises(MatrixCandidateError):
            validated_transition(INVALID_M, VALID_B, VALID_E, out_of_domain_x, VALID_U, VALID_C)

    def test_invalid_b_raises_before_transition_runs(self) -> None:
        out_of_domain_u = (1.5, 0.5, 0.5)
        with pytest.raises(MatrixCandidateError):
            validated_transition(VALID_M, INVALID_B, VALID_E, VALID_X, out_of_domain_u, VALID_C)

    def test_invalid_e_raises_before_transition_runs(self) -> None:
        """Pairing invalid E with a wrong-dimension c proves E is checked first.

        If transition() ran first, a wrong-dimension c would raise
        DimensionError. Getting MatrixCandidateError instead proves E
        validation happens before transition() is ever called.
        """
        wrong_dim_c = (0.5, 0.5)
        with pytest.raises(MatrixCandidateError):
            validated_transition(VALID_M, VALID_B, INVALID_E, VALID_X, VALID_U, wrong_dim_c)


class TestValidatedTransitionVectorValidation:
    def test_invalid_x_dimension_raises(self) -> None:
        with pytest.raises(DimensionError):
            validated_transition(VALID_M, VALID_B, VALID_E, (0.1, 0.2), VALID_U, VALID_C)

    def test_invalid_x_domain_raises(self) -> None:
        with pytest.raises(DomainError):
            validated_transition(
                VALID_M, VALID_B, VALID_E, (1.5, 0.4, 0.3, 0.2, 0.1), VALID_U, VALID_C
            )

    def test_invalid_u_dimension_raises(self) -> None:
        with pytest.raises(DimensionError):
            validated_transition(VALID_M, VALID_B, VALID_E, VALID_X, (0.1, 0.2), VALID_C)

    def test_invalid_u_domain_raises(self) -> None:
        with pytest.raises(DomainError):
            validated_transition(VALID_M, VALID_B, VALID_E, VALID_X, (1.5, 0.5, 0.5), VALID_C)

    def test_invalid_c_dimension_raises(self) -> None:
        with pytest.raises(DimensionError):
            validated_transition(VALID_M, VALID_B, VALID_E, VALID_X, VALID_U, (0.5, 0.5))


class TestValidatedTransitionNoCorrection:
    def test_out_of_domain_x_next_is_not_rejected_or_corrected(self) -> None:
        """x_next may fall outside [0,1]^5: a trajectory-level concern (D07), not enforced here."""
        m_large_coupling: Matrix = (
            (0.5, 0.0, 0.0, 0.0, 0.0),
            (0.3, 0.5, 0.0, 0.0, 0.0),
            (0.0, 0.3, 0.5, 0.0, 0.0),
            (0.3, 0.0, 0.0, 0.5, 0.0),
            (5.0, 0.3, 0.3, 0.3, 0.5),
        )
        x_next = validated_transition(
            m_large_coupling, VALID_B, VALID_E, (1.0, 1.0, 1.0, 0.5, 0.5), VALID_U, VALID_C
        )
        assert x_next[4] > 1.0

    def test_no_clipping_of_returned_state(self) -> None:
        expected = transition(
            VALID_M, VALID_B, VALID_E, (0.0, 0.0, 0.0, 0.0, 1.0), VALID_U, VALID_C
        )
        actual = validated_transition(
            VALID_M, VALID_B, VALID_E, (0.0, 0.0, 0.0, 0.0, 1.0), VALID_U, VALID_C
        )
        assert actual == expected


class TestValidatedTransitionDoesNotMutateInputs:
    def test_matrices_and_vectors_unchanged(self) -> None:
        m_before = copy.deepcopy(VALID_M)
        b_before = copy.deepcopy(VALID_B)
        e_before = copy.deepcopy(VALID_E)
        x_before = copy.deepcopy(VALID_X)
        u_before = copy.deepcopy(VALID_U)
        c_before = copy.deepcopy(VALID_C)

        validated_transition(VALID_M, VALID_B, VALID_E, VALID_X, VALID_U, VALID_C)

        assert VALID_M == m_before
        assert VALID_B == b_before
        assert VALID_E == e_before
        assert VALID_X == x_before
        assert VALID_U == u_before
        assert VALID_C == c_before
