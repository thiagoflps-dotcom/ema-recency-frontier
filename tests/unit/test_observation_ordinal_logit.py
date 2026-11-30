"""Tests for the ordered-logit observation kernel (D04, first channel type).

Test fixtures below (state/context/loading/threshold values) are synthetic
values used solely to verify the arithmetic and validation behaviour of
``ordered_logit_probabilities``. They are not scientific parameter values,
instruments, or clinical channels — D04 explicitly defers binding this
kernel to any concrete channel.
"""

from __future__ import annotations

import inspect
import math

import pytest

from dynpsy.exceptions import DimensionError, NonFiniteInputError, ThresholdError
from dynpsy.observation import ordinal_logit
from dynpsy.observation.ordinal_logit import (
    channel_eta,
    ordered_logit_fisher_information,
    ordered_logit_log_probabilities,
    ordered_logit_probabilities,
)

X0 = (0.1, 0.2, 0.3, 0.4, 0.5)
C0 = (0.0, 0.0, 0.0)
A_ZERO = (0.0, 0.0, 0.0, 0.0, 0.0)
B_ZERO = (0.0, 0.0, 0.0)
A_UNIT_T = (1.0, 0.0, 0.0, 0.0, 0.0)


class TestBinaryChannel:
    def test_single_threshold_returns_two_categories(self) -> None:
        probs = ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, (0.0,))
        assert len(probs) == 2

    def test_eta_zero_threshold_zero_is_balanced(self) -> None:
        probs = ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, (0.0,))
        assert probs == pytest.approx((0.5, 0.5))


class TestOrdinalChannel:
    def test_five_categories(self) -> None:
        thresholds = (-2.0, -1.0, 0.0, 1.0)
        probs = ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, thresholds)
        assert len(probs) == 5

    def test_ten_categories(self) -> None:
        thresholds = tuple(float(i) for i in range(-4, 5))
        probs = ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, thresholds)
        assert len(probs) == 10


class TestSimplexProperties:
    @pytest.mark.parametrize(
        "thresholds",
        [(0.0,), (-1.0, 0.0, 1.0), (-3.0, -1.0, 0.5, 2.0, 5.0)],
    )
    def test_probabilities_sum_to_one(self, thresholds: tuple[float, ...]) -> None:
        probs = ordered_logit_probabilities(X0, C0, A_UNIT_T, B_ZERO, thresholds)
        assert sum(probs) == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.parametrize(
        "thresholds",
        [(0.0,), (-1.0, 0.0, 1.0), (-3.0, -1.0, 0.5, 2.0, 5.0)],
    )
    def test_no_negative_probability(self, thresholds: tuple[float, ...]) -> None:
        probs = ordered_logit_probabilities(X0, C0, A_UNIT_T, B_ZERO, thresholds)
        assert all(p >= 0.0 for p in probs)

    def test_probabilities_bounded_by_one(self) -> None:
        probs = ordered_logit_probabilities(X0, C0, A_UNIT_T, B_ZERO, (-1.0, 0.0, 1.0))
        assert all(p <= 1.0 for p in probs)


class TestThresholdValidation:
    def test_repeated_thresholds_raise(self) -> None:
        with pytest.raises(ThresholdError):
            ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, (0.0, 0.0))

    def test_out_of_order_thresholds_raise(self) -> None:
        with pytest.raises(ThresholdError):
            ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, (1.0, -1.0))

    def test_empty_thresholds_raise(self) -> None:
        with pytest.raises(ThresholdError):
            ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, ())

    def test_non_finite_threshold_raises(self) -> None:
        with pytest.raises(ThresholdError):
            ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, (float("nan"),))


class TestDimensionValidation:
    def test_wrong_x_dim_raises(self) -> None:
        with pytest.raises(DimensionError):
            ordered_logit_probabilities((0.1, 0.2), C0, A_ZERO, B_ZERO, (0.0,))

    def test_wrong_c_dim_raises(self) -> None:
        with pytest.raises(DimensionError):
            ordered_logit_probabilities(X0, (0.1, 0.2), A_ZERO, B_ZERO, (0.0,))

    def test_wrong_a_dim_raises(self) -> None:
        with pytest.raises(DimensionError):
            ordered_logit_probabilities(X0, C0, (0.1, 0.2), B_ZERO, (0.0,))

    def test_wrong_b_dim_raises(self) -> None:
        with pytest.raises(DimensionError):
            ordered_logit_probabilities(X0, C0, A_ZERO, (0.1, 0.2), (0.0,))


class TestNonFiniteInputValidation:
    def test_non_finite_x_entry_raises(self) -> None:
        bad_x = (float("inf"), 0.2, 0.3, 0.4, 0.5)
        with pytest.raises(NonFiniteInputError):
            ordered_logit_probabilities(bad_x, C0, A_ZERO, B_ZERO, (0.0,))

    def test_non_finite_c_entry_raises(self) -> None:
        bad_c = (float("nan"), 0.0, 0.0)
        with pytest.raises(NonFiniteInputError):
            ordered_logit_probabilities(X0, bad_c, A_ZERO, B_ZERO, (0.0,))


class TestNumericalStability:
    def test_very_positive_eta_does_not_overflow(self) -> None:
        a = tuple(1000.0 for _ in range(5))
        probs = ordered_logit_probabilities(X0, C0, a, B_ZERO, (-1.0, 0.0, 1.0))
        assert all(math.isfinite(p) for p in probs)
        assert sum(probs) == pytest.approx(1.0, abs=1e-9)
        assert probs[-1] == pytest.approx(1.0, abs=1e-9)

    def test_very_negative_eta_does_not_overflow(self) -> None:
        a = tuple(-1000.0 for _ in range(5))
        probs = ordered_logit_probabilities(X0, C0, a, B_ZERO, (-1.0, 0.0, 1.0))
        assert all(math.isfinite(p) for p in probs)
        assert sum(probs) == pytest.approx(1.0, abs=1e-9)
        assert probs[0] == pytest.approx(1.0, abs=1e-9)


class TestMonotonicity:
    def test_increasing_eta_shifts_mass_to_higher_categories(self) -> None:
        thresholds = (-1.0, 0.0, 1.0)
        low = ordered_logit_probabilities(X0, C0, (-2.0, 0.0, 0.0, 0.0, 0.0), B_ZERO, thresholds)
        mid = ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, thresholds)
        high = ordered_logit_probabilities(X0, C0, (2.0, 0.0, 0.0, 0.0, 0.0), B_ZERO, thresholds)

        def expected_category(probs: tuple[float, ...]) -> float:
            return sum((i + 1) * p for i, p in enumerate(probs))

        assert expected_category(low) < expected_category(mid) < expected_category(high)

    def test_increasing_eta_increases_top_category_probability(self) -> None:
        probs_low = ordered_logit_probabilities(X0, C0, A_ZERO, B_ZERO, (0.0,))
        probs_high = ordered_logit_probabilities(X0, C0, A_UNIT_T, B_ZERO, (0.0,))
        assert probs_high[-1] > probs_low[-1]


class TestLogProbabilities:
    """Tests for ``ordered_logit_log_probabilities`` (Gate 2, Part 1)."""

    THRESHOLDS = (0.5, 1.5, 2.5, 3.5)

    @pytest.mark.parametrize(
        "thresholds",
        [(0.0,), (-1.0, 0.0, 1.0), (-3.0, -1.0, 0.5, 2.0, 5.0)],
    )
    def test_correct_shape(self, thresholds: tuple[float, ...]) -> None:
        log_probs = ordered_logit_log_probabilities(X0, C0, A_UNIT_T, B_ZERO, thresholds)
        assert len(log_probs) == len(thresholds) + 1

    @pytest.mark.parametrize("eta_loading", [-1000.0, -50.0, -1.0, 0.0, 1.0, 50.0, 1000.0])
    def test_log_sum_exp_approximately_zero(self, eta_loading: float) -> None:
        a = (eta_loading, 0.0, 0.0, 0.0, 0.0)
        log_probs = ordered_logit_log_probabilities(X0, C0, a, B_ZERO, self.THRESHOLDS)
        log_sum_exp = math.log(sum(math.exp(v) for v in log_probs))
        assert log_sum_exp == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize("eta_loading", [-50.0, -5.0, -1.0, 0.0, 1.0, 5.0, 50.0])
    def test_consistent_with_existing_probabilities(self, eta_loading: float) -> None:
        a = (eta_loading, 0.0, 0.0, 0.0, 0.0)
        probs = ordered_logit_probabilities(X0, C0, a, B_ZERO, self.THRESHOLDS)
        log_probs = ordered_logit_log_probabilities(X0, C0, a, B_ZERO, self.THRESHOLDS)
        exp_log_probs = tuple(math.exp(v) for v in log_probs)
        assert exp_log_probs == pytest.approx(probs, abs=1e-9)

    def test_very_positive_eta_stable(self) -> None:
        a = (1000.0, 0.0, 0.0, 0.0, 0.0)
        log_probs = ordered_logit_log_probabilities(X0, C0, a, B_ZERO, self.THRESHOLDS)
        assert all(math.isfinite(v) for v in log_probs)
        assert all(v <= 0.0 for v in log_probs)
        assert log_probs[-1] == pytest.approx(0.0, abs=1e-9)

    def test_very_negative_eta_stable(self) -> None:
        a = (-1000.0, 0.0, 0.0, 0.0, 0.0)
        log_probs = ordered_logit_log_probabilities(X0, C0, a, B_ZERO, self.THRESHOLDS)
        assert all(math.isfinite(v) for v in log_probs)
        assert all(v <= 0.0 for v in log_probs)
        assert log_probs[0] == pytest.approx(0.0, abs=1e-9)

    def test_non_positive(self) -> None:
        log_probs = ordered_logit_log_probabilities(X0, C0, A_UNIT_T, B_ZERO, self.THRESHOLDS)
        assert all(v <= 1e-12 for v in log_probs)

    def test_no_nan_across_extreme_eta(self) -> None:
        for eta_loading in (-1e6, -1000.0, -1.0, 0.0, 1.0, 1000.0, 1e6):
            a = (eta_loading, 0.0, 0.0, 0.0, 0.0)
            log_probs = ordered_logit_log_probabilities(X0, C0, a, B_ZERO, self.THRESHOLDS)
            assert not any(math.isnan(v) for v in log_probs)

    def test_dimension_error_propagates(self) -> None:
        with pytest.raises(DimensionError):
            ordered_logit_log_probabilities((0.1, 0.2), C0, A_ZERO, B_ZERO, self.THRESHOLDS)

    def test_threshold_error_propagates(self) -> None:
        with pytest.raises(ThresholdError):
            ordered_logit_log_probabilities(X0, C0, A_ZERO, B_ZERO, ())

    def test_non_finite_input_error_propagates(self) -> None:
        bad_x = (float("inf"), 0.2, 0.3, 0.4, 0.5)
        with pytest.raises(NonFiniteInputError):
            ordered_logit_log_probabilities(bad_x, C0, A_ZERO, B_ZERO, self.THRESHOLDS)


class TestNoRNG:
    def test_module_does_not_import_random(self) -> None:
        source = inspect.getsource(ordinal_logit)
        assert "random" not in source.lower()
        assert "seed" not in source.lower()


class TestChannelEta:
    def test_matches_manual_dot_product(self) -> None:
        a = (1.0, 2.0, 0.0, 0.0, 0.0)
        b = (0.5, 0.0, 0.0)
        x = (0.1, 0.2, 0.3, 0.4, 0.5)
        c = (0.3, 0.2, 0.1)
        expected = a[0] * x[0] + a[1] * x[1] + b[0] * c[0]
        assert channel_eta(x, c, a, b) == pytest.approx(expected)

    def test_dimension_error_propagates(self) -> None:
        with pytest.raises(DimensionError):
            channel_eta((0.1, 0.2), C0, A_ZERO, B_ZERO)


class TestFisherInformation:
    def test_non_negative_and_finite(self) -> None:
        thresholds = (0.5, 1.5, 2.5, 3.5)
        for eta_loading in (-5.0, -1.0, 0.0, 1.0, 5.0):
            a = (eta_loading, 0.0, 0.0, 0.0, 0.0)
            info = ordered_logit_fisher_information(X0, C0, a, B_ZERO, thresholds)
            assert info >= 0.0
            assert math.isfinite(info)

    def test_deterministic(self) -> None:
        thresholds = (0.5, 1.5, 2.5, 3.5)
        a = (4.0, 0.0, 0.0, 0.0, 0.0)
        info_1 = ordered_logit_fisher_information(X0, C0, a, B_ZERO, thresholds)
        info_2 = ordered_logit_fisher_information(X0, C0, a, B_ZERO, thresholds)
        assert info_1 == info_2

    def test_reduced_in_saturated_region(self) -> None:
        """Far from every threshold (saturated tails), information should be small."""
        thresholds = (0.5, 1.5, 2.5, 3.5)
        near_middle = ordered_logit_fisher_information(
            (0.5, 0.0, 0.0, 0.0, 0.0), C0, (4.0, 0.0, 0.0, 0.0, 0.0), B_ZERO, thresholds
        )
        far_saturated = ordered_logit_fisher_information(
            (100.0, 0.0, 0.0, 0.0, 0.0), C0, (4.0, 0.0, 0.0, 0.0, 0.0), B_ZERO, thresholds
        )
        assert far_saturated < near_middle

    def test_matches_reference_svn001_trajectory_first_step(self) -> None:
        """Cross-check against a hand-derived value for eta=2.0, thresholds=(0.5,1.5,2.5,3.5).

        F_j = sigmoid(tau_j - eta): F = [sigmoid(-1.5), sigmoid(-0.5),
        sigmoid(0.5), sigmoid(1.5)].
        """
        thresholds = (0.5, 1.5, 2.5, 3.5)
        eta = 2.0
        x = (eta / 4.0, 0.0, 0.0, 0.0, 0.0)
        a = (4.0, 0.0, 0.0, 0.0, 0.0)

        def sigmoid(z: float) -> float:
            return 1.0 / (1.0 + math.exp(-z))

        cum = [sigmoid(tau - eta) for tau in thresholds]
        d_cum = [-f * (1.0 - f) for f in cum]
        probs = [cum[0]] + [cum[j] - cum[j - 1] for j in range(1, 4)] + [1.0 - cum[-1]]
        d_probs = [d_cum[0]] + [d_cum[j] - d_cum[j - 1] for j in range(1, 4)] + [-d_cum[-1]]
        expected = sum((dp * dp) / p for dp, p in zip(d_probs, probs, strict=True) if p > 0.0)

        info = ordered_logit_fisher_information(x, C0, a, B_ZERO, thresholds)
        assert info == pytest.approx(expected)

    def test_no_finite_differences_in_source(self) -> None:
        source = inspect.getsource(ordinal_logit)
        assert "ordered_logit_fisher_information" in source
        # Confirm the derivative is computed analytically (no epsilon-based
        # finite-difference step) rather than by perturbing eta numerically.
        assert "eps" not in source.lower()
