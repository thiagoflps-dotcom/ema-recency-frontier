"""Tests for the deterministic M2-core one-step transition.

Test fixtures below (identity/zero matrices, simple coefficients) are
synthetic values used solely to verify the arithmetic and validation
behaviour of `transition`. They are not scientific parameter values for
the model — M, B, E magnitudes remain OPEN (D12, D13).
"""

from __future__ import annotations

import pytest

from dynpsy.exceptions import DimensionError, DomainError
from dynpsy.m2.transition import transition

IDENTITY_5x5 = tuple(tuple(1.0 if i == j else 0.0 for j in range(5)) for i in range(5))
ZERO_5x3 = tuple(tuple(0.0 for _ in range(3)) for _ in range(5))
ZERO_5x5 = tuple(tuple(0.0 for _ in range(5)) for _ in range(5))

X0 = (0.1, 0.2, 0.3, 0.4, 0.5)
U0 = (0.0, 0.0, 0.0)
C0 = (0.0, 0.0, 0.0)


class TestTransitionArithmetic:
    def test_identity_M_zero_B_zero_E_returns_x(self) -> None:
        x_next = transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, X0, U0, C0)
        assert x_next == X0

    def test_zero_M_zero_B_zero_E_returns_zero(self) -> None:
        x_next = transition(ZERO_5x5, ZERO_5x3, ZERO_5x3, X0, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        assert x_next == (0.0, 0.0, 0.0, 0.0, 0.0)

    def test_B_column_contributes_to_correct_row(self) -> None:
        # B has a single nonzero entry: row 0 (T), column 0 (u_Psy) = 1.0.
        b = tuple(
            tuple(1.0 if (i, j) == (0, 0) else 0.0 for j in range(3)) for i in range(5)
        )
        x_next = transition(ZERO_5x5, b, ZERO_5x3, X0, (1.0, 0.0, 0.0), C0)
        assert x_next == (1.0, 0.0, 0.0, 0.0, 0.0)

    def test_E_column_contributes_to_correct_row(self) -> None:
        # E has a single nonzero entry: row 4 (F), column 1 (Caff) = 1.0.
        e = tuple(
            tuple(1.0 if (i, j) == (4, 1) else 0.0 for j in range(3)) for i in range(5)
        )
        x_next = transition(ZERO_5x5, ZERO_5x3, e, X0, U0, (0.0, 1.0, 0.0))
        assert x_next == (0.0, 0.0, 0.0, 0.0, 1.0)

    def test_terms_are_additive(self) -> None:
        b = tuple(tuple(1.0 if j == 0 else 0.0 for j in range(3)) for _ in range(5))
        e = tuple(tuple(1.0 if j == 0 else 0.0 for j in range(3)) for _ in range(5))
        x_next = transition(IDENTITY_5x5, b, e, X0, (0.1, 0.0, 0.0), (0.1, 0.0, 0.0))
        expected = tuple(xi + 0.1 + 0.1 for xi in X0)
        assert x_next == pytest.approx(expected)

    def test_pure_function_is_deterministic(self) -> None:
        """No process noise, no hidden state: same inputs always give same output (D10, D17)."""
        first = transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, X0, U0, C0)
        second = transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, X0, U0, C0)
        assert first == second

    def test_does_not_validate_output_domain(self) -> None:
        """x_next may fall outside [0,1]^5: a trajectory-level concern (D07), not enforced here."""
        x_high = (0.6, 0.2, 0.3, 0.4, 0.5)
        m = tuple(tuple(2.0 if i == j else 0.0 for j in range(5)) for i in range(5))
        x_next = transition(m, ZERO_5x3, ZERO_5x3, x_high, U0, C0)
        assert x_next == tuple(2 * xi for xi in x_high)
        assert any(v > 1.0 for v in x_next)


class TestTransitionShapeValidation:
    def test_wrong_M_shape_raises(self) -> None:
        bad_m = tuple(tuple(0.0 for _ in range(5)) for _ in range(4))
        with pytest.raises(DimensionError):
            transition(bad_m, ZERO_5x3, ZERO_5x3, X0, U0, C0)

    def test_wrong_B_shape_raises(self) -> None:
        bad_b = tuple(tuple(0.0 for _ in range(2)) for _ in range(5))
        with pytest.raises(DimensionError):
            transition(IDENTITY_5x5, bad_b, ZERO_5x3, X0, U0, C0)

    def test_wrong_E_shape_raises(self) -> None:
        bad_e = tuple(tuple(0.0 for _ in range(4)) for _ in range(5))
        with pytest.raises(DimensionError):
            transition(IDENTITY_5x5, ZERO_5x3, bad_e, X0, U0, C0)

    def test_wrong_x_dim_raises(self) -> None:
        with pytest.raises(DimensionError):
            transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, (0.1, 0.2), U0, C0)

    def test_wrong_u_dim_raises(self) -> None:
        with pytest.raises(DimensionError):
            transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, X0, (0.1, 0.2), C0)

    def test_wrong_c_dim_raises(self) -> None:
        with pytest.raises(DimensionError):
            transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, X0, U0, (0.1, 0.2))


class TestTransitionDomainValidation:
    def test_x_below_zero_raises(self) -> None:
        with pytest.raises(DomainError):
            transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, (-0.1, 0.2, 0.3, 0.4, 0.5), U0, C0)

    def test_x_above_one_raises(self) -> None:
        with pytest.raises(DomainError):
            transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, (0.1, 0.2, 0.3, 0.4, 1.1), U0, C0)

    def test_x_boundary_values_are_valid(self) -> None:
        transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, (0.0, 0.0, 0.0, 0.0, 1.0), U0, C0)

    def test_u_below_zero_raises(self) -> None:
        with pytest.raises(DomainError):
            transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, X0, (-0.1, 0.0, 0.0), C0)

    def test_u_above_one_raises(self) -> None:
        with pytest.raises(DomainError):
            transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, X0, (1.5, 0.0, 0.0), C0)

    def test_c_has_no_domain_restriction(self) -> None:
        """c_t has no declared bound (D01, D02, D16) — only dimension is checked."""
        x_next = transition(ZERO_5x5, ZERO_5x3, ZERO_5x3, X0, U0, (100.0, -50.0, 3.7))
        assert x_next == (0.0, 0.0, 0.0, 0.0, 0.0)

    def test_no_clipping_no_correction(self) -> None:
        """An out-of-domain x or u must raise, never be silently clipped into range (D07)."""
        with pytest.raises(DomainError):
            transition(IDENTITY_5x5, ZERO_5x3, ZERO_5x3, (5.0, 0.2, 0.3, 0.4, 0.5), U0, C0)
