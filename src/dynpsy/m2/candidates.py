"""Validation of candidate M2-core matrices M, B, E (M2-P2).

Validates candidate numeric instances of ``M``, ``B``, ``E`` against shape,
the structural masks fixed by D12 (``M``), D13 (``B``), D18 (``E``)
(``dynpsy.m2.structure``), finiteness, and the specific numeric constraints
already DECIDED for each matrix:

    - ``M``: entries frozen by ``M_STRUCTURAL_MASK`` must be exactly 0.0;
      the diagonal must strictly satisfy ``|M_ii| < 1`` (D12). D12 imposes
      no other stability criterion (no eigenvalue bound, no diagonal
      dominance) — none is enforced here.
    - ``B``: entries frozen by ``B_STRUCTURAL_MASK`` must be exactly 0.0;
      free entries must be strictly negative (D13).
    - ``E``: all 15 entries are structurally admissible (D18); only shape
      and finiteness are checked, no sparsity or sign restriction.

This module chooses no numeric value for ``M``, ``B``, or ``E`` — magnitudes
remain OPEN (D12, D13, D18). It performs no clipping, projection, or
automatic correction anywhere: an invalid candidate raises immediately
(D07, D17). It implements no simulation, observation, noise, estimation, or
generative model.
"""

from __future__ import annotations

import math

from dynpsy.exceptions import DimensionError, MatrixCandidateError
from dynpsy.m2.structure import B_STRUCTURAL_MASK, E_STRUCTURAL_MASK, M_STRUCTURAL_MASK
from dynpsy.m2.types import (
    ADMISSIBLE_NEGATIVE,
    ADMISSIBLE_POSITIVE,
    CONTEXT_DIM,
    FROZEN_ZERO,
    INTERVENTION_DIM,
    STATE_DIM,
    Matrix,
    SignMask,
)


def _validate_shape(name: str, matrix: Matrix, expected_rows: int, expected_cols: int) -> None:
    expected_shape = (expected_rows, expected_cols)
    actual_rows = len(matrix)
    if actual_rows != expected_rows:
        raise DimensionError(name, expected_shape=expected_shape, actual_shape=(actual_rows,))
    for row_index, row in enumerate(matrix):
        if len(row) != expected_cols:
            raise DimensionError(
                f"{name}[row {row_index}]",
                expected_shape=expected_shape,
                actual_shape=(actual_rows, len(row)),
            )


def _validate_finite(name: str, matrix: Matrix) -> None:
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            if math.isnan(value):
                raise MatrixCandidateError(
                    name, row_index, col_index, value, "NaN is not admissible"
                )
            if math.isinf(value):
                raise MatrixCandidateError(
                    name, row_index, col_index, value, "infinite value is not admissible"
                )


def _validate_sign_code(name: str, matrix: Matrix, mask: SignMask) -> None:
    """Check each entry against its structural code: frozen-zero or admissible sign."""
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            code = mask[row_index][col_index]
            if code == FROZEN_ZERO:
                if value != 0.0:
                    raise MatrixCandidateError(
                        name, row_index, col_index, value, "structurally frozen entry must be 0.0"
                    )
            elif code == ADMISSIBLE_NEGATIVE:
                if not value < 0.0:
                    raise MatrixCandidateError(
                        name, row_index, col_index, value, "admissible-negative entry must be < 0.0"
                    )
            elif code == ADMISSIBLE_POSITIVE:
                if not value > 0.0:
                    raise MatrixCandidateError(
                        name, row_index, col_index, value, "admissible-positive entry must be > 0.0"
                    )
            # ADMISSIBLE_UNRESTRICTED: any finite value is admissible, no sign check.


def _validate_diagonal_stability(name: str, matrix: Matrix) -> None:
    """D12: the diagonal of M must strictly satisfy |M_ii| < 1; no other criterion applies."""
    for i in range(STATE_DIM):
        value = matrix[i][i]
        if not abs(value) < 1.0:
            raise MatrixCandidateError(
                name, i, i, value, "diagonal entry must satisfy |value| < 1 (D12)"
            )


def validate_m_candidate(M: Matrix) -> None:
    """Validate a candidate ``M`` against shape, D12's structural mask, and diagonal stability.

    Args:
        M: Candidate state transition matrix, shape (5, 5).

    Raises:
        DimensionError: If ``M`` is not shape (5, 5).
        MatrixCandidateError: If any entry is non-finite, a frozen entry is
            not exactly 0.0, or a diagonal entry fails ``|M_ii| < 1``.
    """
    _validate_shape("M", M, STATE_DIM, STATE_DIM)
    _validate_finite("M", M)
    _validate_sign_code("M", M, M_STRUCTURAL_MASK)
    _validate_diagonal_stability("M", M)


def validate_b_candidate(B: Matrix) -> None:
    """Validate a candidate ``B`` against shape, D13's structural mask, and sign.

    Args:
        B: Candidate intervention matrix, shape (5, 3).

    Raises:
        DimensionError: If ``B`` is not shape (5, 3).
        MatrixCandidateError: If any entry is non-finite, a frozen entry is
            not exactly 0.0, or a free entry is not strictly negative.
    """
    _validate_shape("B", B, STATE_DIM, INTERVENTION_DIM)
    _validate_finite("B", B)
    _validate_sign_code("B", B, B_STRUCTURAL_MASK)


def validate_e_candidate(E: Matrix) -> None:
    """Validate a candidate ``E`` against shape and finiteness (D18: no sparsity/sign restriction).

    Args:
        E: Candidate context matrix, shape (5, 3).

    Raises:
        DimensionError: If ``E`` is not shape (5, 3).
        MatrixCandidateError: If any entry is non-finite.
    """
    _validate_shape("E", E, STATE_DIM, CONTEXT_DIM)
    _validate_finite("E", E)
    _validate_sign_code("E", E, E_STRUCTURAL_MASK)


def validate_matrix_candidates(M: Matrix, B: Matrix, E: Matrix) -> None:
    """Validate ``M``, ``B``, ``E`` candidates together against D12, D13, D18.

    Args:
        M: Candidate state transition matrix, shape (5, 5).
        B: Candidate intervention matrix, shape (5, 3).
        E: Candidate context matrix, shape (5, 3).

    Raises:
        DimensionError: If any matrix has the wrong shape.
        MatrixCandidateError: If any matrix violates its DECIDED numeric constraints.
    """
    validate_m_candidate(M)
    validate_b_candidate(B)
    validate_e_candidate(E)
