"""Tests for M2-core structural validation (dimensions and domains)."""

from __future__ import annotations

import pytest

from dynpsy.exceptions import DimensionError, DomainError
from dynpsy.m2.validation import (
    validate_matrix_shape,
    validate_unit_interval,
    validate_vector_dim,
)


class TestValidateVectorDim:
    def test_correct_dim_passes(self) -> None:
        validate_vector_dim("x", (0.1, 0.2, 0.3), 3)

    def test_too_few_entries_raises(self) -> None:
        with pytest.raises(DimensionError) as exc_info:
            validate_vector_dim("x", (0.1, 0.2), 3)
        assert exc_info.value.name == "x"
        assert exc_info.value.expected_shape == (3,)
        assert exc_info.value.actual_shape == (2,)

    def test_too_many_entries_raises(self) -> None:
        with pytest.raises(DimensionError):
            validate_vector_dim("u", (0.1, 0.2, 0.3, 0.4), 3)

    def test_empty_vector_raises(self) -> None:
        with pytest.raises(DimensionError):
            validate_vector_dim("c", (), 3)


class TestValidateMatrixShape:
    def test_correct_shape_passes(self) -> None:
        matrix = tuple(tuple(0.0 for _ in range(3)) for _ in range(5))
        validate_matrix_shape("B", matrix, 5, 3)

    def test_wrong_row_count_raises(self) -> None:
        matrix = tuple(tuple(0.0 for _ in range(3)) for _ in range(4))
        with pytest.raises(DimensionError) as exc_info:
            validate_matrix_shape("B", matrix, 5, 3)
        assert exc_info.value.expected_shape == (5, 3)
        assert exc_info.value.actual_shape == (4,)

    def test_wrong_col_count_raises(self) -> None:
        matrix = tuple(tuple(0.0 for _ in range(2)) for _ in range(5))
        with pytest.raises(DimensionError) as exc_info:
            validate_matrix_shape("B", matrix, 5, 3)
        assert exc_info.value.expected_shape == (5, 3)
        assert exc_info.value.actual_shape == (5, 2)

    def test_ragged_matrix_raises_on_first_bad_row(self) -> None:
        matrix = ((0.0, 0.0, 0.0), (0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        with pytest.raises(DimensionError):
            validate_matrix_shape("B", matrix, 5, 3)

    def test_empty_matrix_raises(self) -> None:
        with pytest.raises(DimensionError):
            validate_matrix_shape("M", (), 5, 5)


class TestValidateUnitInterval:
    def test_values_inside_domain_pass(self) -> None:
        validate_unit_interval("x", (0.0, 0.25, 0.5, 0.75, 1.0), 0.0, 1.0)

    def test_boundary_values_are_inclusive(self) -> None:
        validate_unit_interval("u", (0.0, 1.0, 0.5), 0.0, 1.0)

    def test_value_below_minimum_raises(self) -> None:
        with pytest.raises(DomainError) as exc_info:
            validate_unit_interval("x", (-0.0001, 0.5, 0.5, 0.5, 0.5), 0.0, 1.0)
        assert exc_info.value.name == "x"
        assert exc_info.value.index == 0

    def test_value_above_maximum_raises(self) -> None:
        with pytest.raises(DomainError) as exc_info:
            validate_unit_interval("u", (0.5, 0.5, 1.0001), 0.0, 1.0)
        assert exc_info.value.name == "u"
        assert exc_info.value.index == 2

    def test_no_clipping_is_performed(self) -> None:
        """An out-of-domain value must raise, never be silently coerced (D07)."""
        with pytest.raises(DomainError):
            validate_unit_interval("x", (2.0, 0.0, 0.0, 0.0, 0.0), 0.0, 1.0)
