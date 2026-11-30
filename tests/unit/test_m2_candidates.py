"""Tests for M2-core candidate matrix validation (M2-P2) — D12, D13, D18."""

from __future__ import annotations

import copy
import math

import pytest

from dynpsy.exceptions import DimensionError, MatrixCandidateError
from dynpsy.m2.candidates import (
    _validate_sign_code,
    validate_b_candidate,
    validate_e_candidate,
    validate_m_candidate,
    validate_matrix_candidates,
)
from dynpsy.m2.types import ADMISSIBLE_POSITIVE, FROZEN_ZERO, Matrix, SignMask

NAN = math.nan
INF = math.inf

# Minimal fixtures satisfying the D12/D13/D18 structural masks. These are
# arbitrary finite test values, not scientific magnitudes — M, B, E
# magnitudes remain OPEN (D12, D13, D18).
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


class TestValidMCandidate:
    def test_valid_m_passes(self) -> None:
        validate_m_candidate(VALID_M)

    def test_wrong_shape_raises_dimension_error(self) -> None:
        bad = tuple(tuple(0.0 for _ in range(4)) for _ in range(5))
        with pytest.raises(DimensionError):
            validate_m_candidate(bad)

    def test_wrong_row_count_raises_dimension_error(self) -> None:
        bad = tuple(tuple(0.0 for _ in range(5)) for _ in range(4))
        with pytest.raises(DimensionError) as exc_info:
            validate_m_candidate(bad)
        assert exc_info.value.expected_shape == (5, 5)
        assert exc_info.value.actual_shape == (4,)

    def test_nan_raises(self) -> None:
        bad = (
            (NAN, 0.0, 0.0, 0.0, 0.0),
            (0.3, 0.5, 0.0, 0.0, 0.0),
            (0.0, 0.3, 0.5, 0.0, 0.0),
            (0.3, 0.0, 0.0, 0.5, 0.0),
            (0.3, 0.3, 0.3, 0.3, 0.5),
        )
        with pytest.raises(MatrixCandidateError) as exc_info:
            validate_m_candidate(bad)
        assert exc_info.value.row == 0
        assert exc_info.value.col == 0

    def test_infinite_raises(self) -> None:
        bad = (
            (INF, 0.0, 0.0, 0.0, 0.0),
            (0.3, 0.5, 0.0, 0.0, 0.0),
            (0.0, 0.3, 0.5, 0.0, 0.0),
            (0.3, 0.0, 0.0, 0.5, 0.0),
            (0.3, 0.3, 0.3, 0.3, 0.5),
        )
        with pytest.raises(MatrixCandidateError):
            validate_m_candidate(bad)

    def test_frozen_entry_nonzero_raises(self) -> None:
        """M[0][1] is frozen by D12 (T row, only A_11 is free)."""
        bad = (
            (0.5, 0.2, 0.0, 0.0, 0.0),
            (0.3, 0.5, 0.0, 0.0, 0.0),
            (0.0, 0.3, 0.5, 0.0, 0.0),
            (0.3, 0.0, 0.0, 0.5, 0.0),
            (0.3, 0.3, 0.3, 0.3, 0.5),
        )
        with pytest.raises(MatrixCandidateError) as exc_info:
            validate_m_candidate(bad)
        assert exc_info.value.row == 0
        assert exc_info.value.col == 1

    def test_diagonal_abs_greater_equal_one_raises(self) -> None:
        bad = (
            (1.0, 0.0, 0.0, 0.0, 0.0),
            (0.3, 0.5, 0.0, 0.0, 0.0),
            (0.0, 0.3, 0.5, 0.0, 0.0),
            (0.3, 0.0, 0.0, 0.5, 0.0),
            (0.3, 0.3, 0.3, 0.3, 0.5),
        )
        with pytest.raises(MatrixCandidateError) as exc_info:
            validate_m_candidate(bad)
        assert exc_info.value.row == 0
        assert exc_info.value.col == 0

    def test_diagonal_negative_abs_greater_equal_one_raises(self) -> None:
        bad = (
            (-1.0, 0.0, 0.0, 0.0, 0.0),
            (0.3, 0.5, 0.0, 0.0, 0.0),
            (0.0, 0.3, 0.5, 0.0, 0.0),
            (0.3, 0.0, 0.0, 0.5, 0.0),
            (0.3, 0.3, 0.3, 0.3, 0.5),
        )
        with pytest.raises(MatrixCandidateError):
            validate_m_candidate(bad)

    def test_diagonal_abs_less_than_one_passes(self) -> None:
        ok = (
            (0.999, 0.0, 0.0, 0.0, 0.0),
            (0.3, -0.999, 0.0, 0.0, 0.0),
            (0.0, 0.3, 0.5, 0.0, 0.0),
            (0.3, 0.0, 0.0, 0.5, 0.0),
            (0.3, 0.3, 0.3, 0.3, 0.5),
        )
        validate_m_candidate(ok)

    def test_does_not_mutate_input(self) -> None:
        before = copy.deepcopy(VALID_M)
        validate_m_candidate(VALID_M)
        assert VALID_M == before


class TestValidBCandidate:
    def test_valid_b_passes(self) -> None:
        validate_b_candidate(VALID_B)

    def test_wrong_shape_raises_dimension_error(self) -> None:
        bad = tuple(tuple(0.0 for _ in range(2)) for _ in range(5))
        with pytest.raises(DimensionError):
            validate_b_candidate(bad)

    def test_nan_raises(self) -> None:
        bad = (
            (NAN, 0.0, -0.1),
            (0.0, 0.0, -0.1),
            (0.0, -0.1, 0.0),
            (-0.1, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        with pytest.raises(MatrixCandidateError):
            validate_b_candidate(bad)

    def test_infinite_raises(self) -> None:
        bad = (
            (INF, 0.0, -0.1),
            (0.0, 0.0, -0.1),
            (0.0, -0.1, 0.0),
            (-0.1, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        with pytest.raises(MatrixCandidateError):
            validate_b_candidate(bad)

    def test_frozen_entry_nonzero_raises(self) -> None:
        """B[0][1] is frozen by D13 (T row, only Psy and Pharm channels are free)."""
        bad = (
            (-0.1, 0.2, -0.1),
            (0.0, 0.0, -0.1),
            (0.0, -0.1, 0.0),
            (-0.1, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        with pytest.raises(MatrixCandidateError) as exc_info:
            validate_b_candidate(bad)
        assert exc_info.value.row == 0
        assert exc_info.value.col == 1

    def test_free_entry_zero_raises(self) -> None:
        bad = (
            (0.0, 0.0, -0.1),
            (0.0, 0.0, -0.1),
            (0.0, -0.1, 0.0),
            (-0.1, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        with pytest.raises(MatrixCandidateError) as exc_info:
            validate_b_candidate(bad)
        assert exc_info.value.row == 0
        assert exc_info.value.col == 0

    def test_free_entry_positive_raises(self) -> None:
        bad = (
            (0.1, 0.0, -0.1),
            (0.0, 0.0, -0.1),
            (0.0, -0.1, 0.0),
            (-0.1, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        with pytest.raises(MatrixCandidateError) as exc_info:
            validate_b_candidate(bad)
        assert exc_info.value.row == 0
        assert exc_info.value.col == 0

    def test_free_entry_negative_passes(self) -> None:
        validate_b_candidate(VALID_B)

    def test_f_row_frozen_nonzero_raises(self) -> None:
        bad = (
            (-0.1, 0.0, -0.1),
            (0.0, 0.0, -0.1),
            (0.0, -0.1, 0.0),
            (-0.1, 0.0, 0.0),
            (0.1, 0.0, 0.0),
        )
        with pytest.raises(MatrixCandidateError) as exc_info:
            validate_b_candidate(bad)
        assert exc_info.value.row == 4

    def test_does_not_mutate_input(self) -> None:
        before = copy.deepcopy(VALID_B)
        validate_b_candidate(VALID_B)
        assert VALID_B == before


class TestValidECandidate:
    def test_valid_e_passes(self) -> None:
        validate_e_candidate(VALID_E)

    def test_wrong_shape_raises_dimension_error(self) -> None:
        bad = tuple(tuple(0.0 for _ in range(2)) for _ in range(5))
        with pytest.raises(DimensionError):
            validate_e_candidate(bad)

    def test_nan_raises(self) -> None:
        bad = ((NAN, 0.0, 0.0),) + VALID_E[1:]
        with pytest.raises(MatrixCandidateError):
            validate_e_candidate(bad)

    def test_infinite_raises(self) -> None:
        bad = ((INF, 0.0, 0.0),) + VALID_E[1:]
        with pytest.raises(MatrixCandidateError):
            validate_e_candidate(bad)

    def test_accepts_positive_negative_and_zero(self) -> None:
        mixed = (
            (0.0, 0.0, 0.0),
            (1.5, -1.5, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        validate_e_candidate(mixed)

    def test_no_sparsity_imposed_all_zero_passes(self) -> None:
        all_zero = tuple(tuple(0.0 for _ in range(3)) for _ in range(5))
        validate_e_candidate(all_zero)

    def test_no_sparsity_imposed_fully_dense_passes(self) -> None:
        dense = tuple(tuple(0.42 for _ in range(3)) for _ in range(5))
        validate_e_candidate(dense)

    def test_does_not_mutate_input(self) -> None:
        before = copy.deepcopy(VALID_E)
        validate_e_candidate(VALID_E)
        assert VALID_E == before


class TestValidateMatrixCandidates:
    def test_valid_triple_passes(self) -> None:
        validate_matrix_candidates(VALID_M, VALID_B, VALID_E)

    def test_invalid_m_propagates(self) -> None:
        bad_m = ((1.0, 0.0, 0.0, 0.0, 0.0),) + VALID_M[1:]
        with pytest.raises(MatrixCandidateError):
            validate_matrix_candidates(bad_m, VALID_B, VALID_E)

    def test_no_clipping_performed(self) -> None:
        """Validators return None and never coerce values — an invalid candidate always raises."""
        bad_b = ((0.1, 0.0, -0.1),) + VALID_B[1:]
        with pytest.raises(MatrixCandidateError):
            validate_matrix_candidates(VALID_M, bad_b, VALID_E)


class TestValidateSignCodeAdmissiblePositive:
    """ADMISSIBLE_POSITIVE is a declared sign code (dynpsy.m2.types, M2-P1) not
    currently used by any DECIDED mask (M/B/E). These tests exercise the
    generic ``_validate_sign_code`` helper directly against a synthetic mask
    so the branch is covered without inventing a new mask or numeric value
    for M, B, or E.
    """

    def test_positive_entry_passes(self) -> None:
        mask: SignMask = ((ADMISSIBLE_POSITIVE,),)
        _validate_sign_code("synthetic", ((0.1,),), mask)

    def test_zero_entry_raises(self) -> None:
        mask: SignMask = ((ADMISSIBLE_POSITIVE,),)
        with pytest.raises(MatrixCandidateError):
            _validate_sign_code("synthetic", ((0.0,),), mask)

    def test_negative_entry_raises(self) -> None:
        mask: SignMask = ((ADMISSIBLE_POSITIVE,),)
        with pytest.raises(MatrixCandidateError):
            _validate_sign_code("synthetic", ((-0.1,),), mask)

    def test_frozen_zero_still_enforced(self) -> None:
        mask: SignMask = ((FROZEN_ZERO,),)
        with pytest.raises(MatrixCandidateError):
            _validate_sign_code("synthetic", ((0.1,),), mask)
