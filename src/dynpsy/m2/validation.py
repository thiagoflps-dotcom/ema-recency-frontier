"""Structural validation for M2-core arrays.

Validates only dimensions and declared admissible domains (D07, D08-B).
Never corrects, clips, or silently coerces a value — an invalid array is
detected and signalled by raising an exception, matching the "sem correção
automática" rule registered in D07 and D17.
"""

from __future__ import annotations

from dynpsy.exceptions import DimensionError, DomainError
from dynpsy.m2.types import Matrix, Vector


def validate_vector_dim(name: str, vector: Vector, expected_dim: int) -> None:
    """Raise DimensionError if ``vector`` does not have exactly ``expected_dim`` entries."""
    actual_dim = len(vector)
    if actual_dim != expected_dim:
        raise DimensionError(name, expected_shape=(expected_dim,), actual_shape=(actual_dim,))


def validate_matrix_shape(
    name: str, matrix: Matrix, expected_rows: int, expected_cols: int
) -> None:
    """Raise DimensionError if ``matrix`` is not exactly ``expected_rows`` x ``expected_cols``."""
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


def validate_unit_interval(name: str, vector: Vector, minimum: float, maximum: float) -> None:
    """Raise DomainError if any entry of ``vector`` falls outside ``[minimum, maximum]``.

    No clipping, projection, or coercion is performed (D07, D08-B, D17).
    """
    for index, value in enumerate(vector):
        if value < minimum or value > maximum:
            raise DomainError(name, index=index, value=value)
