"""Tests for M2-core structural admissibility masks (M, B, E) — D12, D13, D18."""

from __future__ import annotations

import pytest

from dynpsy.exceptions import DimensionError, StructuralMaskError
from dynpsy.m2.structure import (
    B_STRUCTURAL_MASK,
    E_STRUCTURAL_MASK,
    M_STRUCTURAL_MASK,
    admissible_count,
    free_entries,
    validate_structural_mask,
)
from dynpsy.m2.types import (
    ADMISSIBLE_NEGATIVE,
    ADMISSIBLE_UNRESTRICTED,
    CONTEXT_DIM,
    FROZEN_ZERO,
    INTERVENTION_DIM,
    STATE_DIM,
    VALID_SIGN_CODES,
)

M_FREE_INDICES = frozenset(
    {
        (0, 0),
        (1, 0),
        (1, 1),
        (2, 1),
        (2, 2),
        (3, 0),
        (3, 3),
        (4, 0),
        (4, 1),
        (4, 2),
        (4, 3),
        (4, 4),
    }
)

B_FREE_INDICES = frozenset({(0, 0), (3, 0), (2, 1), (0, 2), (1, 2)})


class TestMStructuralMask:
    def test_shape_is_5x5(self) -> None:
        assert len(M_STRUCTURAL_MASK) == STATE_DIM
        assert all(len(row) == STATE_DIM for row in M_STRUCTURAL_MASK)

    def test_admissible_count_is_12(self) -> None:
        assert admissible_count(M_STRUCTURAL_MASK) == 12

    def test_free_indices_match_d12(self) -> None:
        assert free_entries(M_STRUCTURAL_MASK) == M_FREE_INDICES

    def test_all_codes_are_valid(self) -> None:
        for row in M_STRUCTURAL_MASK:
            for code in row:
                assert code in VALID_SIGN_CODES

    def test_no_upper_triangular_entries_free(self) -> None:
        """D12: M is lower triangular — no entry above the diagonal is free."""
        for row_index, row in enumerate(M_STRUCTURAL_MASK):
            for col_index, code in enumerate(row):
                if col_index > row_index:
                    assert code == FROZEN_ZERO


class TestBStructuralMask:
    def test_shape_is_5x3(self) -> None:
        assert len(B_STRUCTURAL_MASK) == STATE_DIM
        assert all(len(row) == INTERVENTION_DIM for row in B_STRUCTURAL_MASK)

    def test_admissible_count_is_5(self) -> None:
        assert admissible_count(B_STRUCTURAL_MASK) == 5

    def test_free_indices_match_d13(self) -> None:
        assert free_entries(B_STRUCTURAL_MASK) == B_FREE_INDICES

    def test_free_entries_are_admissible_negative(self) -> None:
        for row_index, col_index in B_FREE_INDICES:
            assert B_STRUCTURAL_MASK[row_index][col_index] == ADMISSIBLE_NEGATIVE

    def test_f_row_fully_frozen(self) -> None:
        f_row_index = 4
        assert all(code == FROZEN_ZERO for code in B_STRUCTURAL_MASK[f_row_index])


class TestEStructuralMask:
    def test_shape_is_5x3(self) -> None:
        assert len(E_STRUCTURAL_MASK) == STATE_DIM
        assert all(len(row) == CONTEXT_DIM for row in E_STRUCTURAL_MASK)

    def test_all_15_entries_admissible(self) -> None:
        assert admissible_count(E_STRUCTURAL_MASK) == STATE_DIM * CONTEXT_DIM

    def test_all_entries_are_unrestricted_sign(self) -> None:
        for row in E_STRUCTURAL_MASK:
            for code in row:
                assert code == ADMISSIBLE_UNRESTRICTED


class TestValidateStructuralMask:
    def test_canonical_masks_pass(self) -> None:
        validate_structural_mask("M", M_STRUCTURAL_MASK, STATE_DIM, STATE_DIM)
        validate_structural_mask("B", B_STRUCTURAL_MASK, STATE_DIM, INTERVENTION_DIM)
        validate_structural_mask("E", E_STRUCTURAL_MASK, STATE_DIM, CONTEXT_DIM)

    def test_wrong_row_count_raises_dimension_error(self) -> None:
        mask = tuple(tuple(0 for _ in range(3)) for _ in range(4))
        with pytest.raises(DimensionError) as exc_info:
            validate_structural_mask("B", mask, 5, 3)
        assert exc_info.value.expected_shape == (5, 3)
        assert exc_info.value.actual_shape == (4,)

    def test_wrong_col_count_raises_dimension_error(self) -> None:
        mask = tuple(tuple(0 for _ in range(2)) for _ in range(5))
        with pytest.raises(DimensionError) as exc_info:
            validate_structural_mask("B", mask, 5, 3)
        assert exc_info.value.expected_shape == (5, 3)
        assert exc_info.value.actual_shape == (5, 2)

    def test_invalid_sign_code_raises_structural_mask_error(self) -> None:
        mask = tuple(
            tuple(99 if (r, c) == (0, 0) else 0 for c in range(3)) for r in range(5)
        )
        with pytest.raises(StructuralMaskError) as exc_info:
            validate_structural_mask("B", mask, 5, 3)
        assert exc_info.value.name == "B"
        assert exc_info.value.row == 0
        assert exc_info.value.col == 0
        assert exc_info.value.code == 99

    def test_numeric_magnitude_like_value_is_rejected(self) -> None:
        """A fractional magnitude (e.g. -0.7) is not a declared structural code."""
        mask: tuple[tuple[float, ...], ...] = tuple(
            tuple(-0.7 if (r, c) == (0, 0) else 0.0 for c in range(3)) for r in range(5)
        )
        with pytest.raises(StructuralMaskError):
            validate_structural_mask("B", mask, 5, 3)  # type: ignore[arg-type]


class TestNoNumericMagnitudeDefined:
    def test_m_contains_only_declared_codes(self) -> None:
        values = {code for row in M_STRUCTURAL_MASK for code in row}
        assert values <= VALID_SIGN_CODES

    def test_b_contains_only_declared_codes(self) -> None:
        values = {code for row in B_STRUCTURAL_MASK for code in row}
        assert values <= VALID_SIGN_CODES

    def test_e_contains_only_declared_codes(self) -> None:
        values = {code for row in E_STRUCTURAL_MASK for code in row}
        assert values <= VALID_SIGN_CODES
