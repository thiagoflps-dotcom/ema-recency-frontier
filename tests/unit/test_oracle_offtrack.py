"""Tests for the deterministic off-track oracle classifier (Gate 3, G3-O1).

The classifier is applied directly to true latent states ``X`` (shape
``n_times x 5``, order ``[T, A, D, V, F]``, entries in ``[0,1]``, larger =
worse). All thresholds used here are the module's synthetic, configurable
defaults — none is clinically validated. The trajectories below are synthetic
constructions designed to exercise the frozen class semantics; they name no
real patient, instrument, or clinical population.
"""

from __future__ import annotations

import math

import pytest

from dynpsy.exceptions import (
    DimensionError,
    DomainError,
    NonFiniteInputError,
    OffTrackConfigError,
    OffTrackInputError,
)
from dynpsy.m2.types import Vector
from dynpsy.oracle import (
    OffTrackAction,
    OffTrackClass,
    OffTrackConfig,
    OffTrackResult,
    classify_offtrack,
)

# --------------------------------------------------------------------------- #
# Synthetic trajectory builders                                               #
# --------------------------------------------------------------------------- #


def _flat(value: float, n: int) -> tuple[float, ...]:
    return tuple(value for _ in range(n))


def _ramp(start: float, stop: float, n: int) -> tuple[float, ...]:
    if n == 1:
        return (start,)
    return tuple(start + (stop - start) * i / (n - 1) for i in range(n))


def _stack(columns: tuple[tuple[float, ...], ...]) -> tuple[Vector, ...]:
    """Assemble per-domain columns [T, A, D, V, F] into an ``n x 5`` matrix."""
    n = len(columns[0])
    assert all(len(col) == n for col in columns)
    return tuple(tuple(col[t] for col in columns) for t in range(n))


N = 12  # default trajectory length used across scenarios


def _s1_adequate_response() -> tuple[Vector, ...]:
    # All domains start elevated and steadily recover to a low, favourable level.
    recover = _ramp(0.70, 0.15, N)
    f_recover = _ramp(0.62, 0.15, N)
    return _stack((recover, recover, recover, recover, f_recover))


def _s2_sustained_deterioration() -> tuple[Vector, ...]:
    # A single domain (A) ramps up and keeps worsening well past threshold.
    flat = _flat(0.40, N)
    a_worsen = (0.40, 0.40, 0.40, 0.48, 0.58, 0.68, 0.75, 0.82, 0.86, 0.90, 0.92, 0.94)
    return _stack((flat, a_worsen, flat, flat, flat))


def _s3_transient_worsening() -> tuple[Vector, ...]:
    # A single one-step spike in A, below the persistence requirement.
    flat = _flat(0.40, N)
    a_spike = (0.40, 0.40, 0.40, 0.40, 0.40, 0.80, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40)
    return _stack((flat, a_spike, flat, flat, flat))


def _s4_insufficient_response() -> tuple[Vector, ...]:
    # T, A, D are elevated at baseline and fail to improve; V, F favourable.
    t_flat = _flat(0.70, N)
    a_flat = _flat(0.68, N)
    d_flat = _flat(0.62, N)
    low = _flat(0.30, N)
    return _stack((t_flat, a_flat, d_flat, low, low))


def _s5_unfavourable_plateau() -> tuple[Vector, ...]:
    # T, A improve materially vs baseline (so NRESP is satisfied) then settle
    # onto an unfavourable flat plateau; D, V, F stay low and favourable.
    t_plat = (0.72, 0.72, 0.72, 0.63, 0.58, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55)
    a_plat = (0.70, 0.70, 0.70, 0.62, 0.57, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55)
    low = _flat(0.30, N)
    return _stack((t_plat, a_plat, low, low, low))


def _s6_symptomatic_without_functional() -> tuple[Vector, ...]:
    # T, A, D, V recover symptomatically; F stays elevated and flat.
    symptom = _ramp(0.70, 0.25, N)
    v_symptom = _ramp(0.55, 0.22, N)
    f_stuck = _flat(0.62, N)
    return _stack((symptom, symptom, symptom, v_symptom, f_stuck))


# --------------------------------------------------------------------------- #
# S1–S6: the six mandated scenarios                                           #
# --------------------------------------------------------------------------- #


class TestMandatedScenarios:
    def test_s1_adequate_response_is_a0(self) -> None:
        result = classify_offtrack(_s1_adequate_response())
        assert result.active_classes == ()
        assert result.action is OffTrackAction.A0

    def test_s2_sustained_deterioration_is_det_a3(self) -> None:
        result = classify_offtrack(_s2_sustained_deterioration())
        assert OffTrackClass.DET in result.active_classes
        assert result.action is OffTrackAction.A3
        det = result.detection(OffTrackClass.DET)
        assert det.active is True
        assert "A" in det.contributing_domains
        assert det.episodes  # a non-empty deterioration episode is reported

    def test_s3_transient_worsening_has_no_det_and_is_a0(self) -> None:
        result = classify_offtrack(_s3_transient_worsening())
        assert OffTrackClass.DET not in result.active_classes
        assert result.action is OffTrackAction.A0

    def test_s4_insufficient_response_is_nresp_a2(self) -> None:
        result = classify_offtrack(_s4_insufficient_response())
        assert OffTrackClass.NRESP in result.active_classes
        assert OffTrackClass.DET not in result.active_classes
        assert result.action is OffTrackAction.A2

    def test_s5_unfavourable_plateau_is_plat_a2(self) -> None:
        result = classify_offtrack(_s5_unfavourable_plateau())
        assert OffTrackClass.PLAT in result.active_classes
        assert OffTrackClass.NRESP not in result.active_classes
        assert OffTrackClass.DET not in result.active_classes
        assert result.action is OffTrackAction.A2

    def test_s6_symptomatic_without_functional_is_func_a2(self) -> None:
        result = classify_offtrack(_s6_symptomatic_without_functional())
        assert OffTrackClass.FUNC in result.active_classes
        assert OffTrackClass.DET not in result.active_classes
        assert result.action is OffTrackAction.A2
        func = result.detection(OffTrackClass.FUNC)
        assert "F" in func.contributing_domains


# --------------------------------------------------------------------------- #
# Input format and domain validation                                          #
# --------------------------------------------------------------------------- #


class TestInputValidation:
    def test_empty_matrix_raises(self) -> None:
        with pytest.raises(OffTrackInputError):
            classify_offtrack(())

    def test_too_few_rows_for_baseline_raises(self) -> None:
        X = _stack((_flat(0.4, 2), _flat(0.4, 2), _flat(0.4, 2), _flat(0.4, 2), _flat(0.4, 2)))
        with pytest.raises(OffTrackInputError):
            classify_offtrack(X)

    def test_wrong_row_width_raises_dimension_error(self) -> None:
        X: tuple[Vector, ...] = tuple((0.4, 0.4, 0.4, 0.4) for _ in range(N))  # length-4 rows
        with pytest.raises(DimensionError):
            classify_offtrack(X)

    def test_value_above_one_raises_domain_error(self) -> None:
        rows = list(_s1_adequate_response())
        rows[5] = (1.4, 0.2, 0.2, 0.2, 0.2)
        with pytest.raises(DomainError):
            classify_offtrack(tuple(rows))

    def test_value_below_zero_raises_domain_error(self) -> None:
        rows = list(_s1_adequate_response())
        rows[5] = (-0.1, 0.2, 0.2, 0.2, 0.2)
        with pytest.raises(DomainError):
            classify_offtrack(tuple(rows))

    def test_non_finite_raises(self) -> None:
        rows = list(_s1_adequate_response())
        rows[5] = (math.nan, 0.2, 0.2, 0.2, 0.2)
        with pytest.raises(NonFiniteInputError):
            classify_offtrack(tuple(rows))

    def test_invalid_config_raises(self) -> None:
        with pytest.raises(OffTrackConfigError):
            OffTrackConfig(baseline_window=0)

    def test_invalid_domain_count_raises(self) -> None:
        with pytest.raises(OffTrackConfigError):
            OffTrackConfig(det_multi_domains=6)

    def test_non_finite_config_threshold_raises(self) -> None:
        with pytest.raises(OffTrackConfigError):
            OffTrackConfig(min_improvement=math.nan)


class TestDeteriorationRules:
    def test_multi_domain_worsening_is_det(self) -> None:
        # Two domains (D, V) each worsen by ~0.15 (>= det_multi_worsening but
        # < det_domain_worsening), simultaneously and persistently: the
        # multi-domain DET rule fires even though no single domain qualifies.
        flat = _flat(0.40, N)
        worsen = (0.40, 0.40, 0.40, 0.48, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55)
        result = classify_offtrack(_stack((flat, flat, worsen, worsen, flat)))
        det = result.detection(OffTrackClass.DET)
        assert det.active is True
        assert set(det.contributing_domains) >= {"D", "V"}
        assert result.action is OffTrackAction.A3

    def test_single_and_multi_domain_coexist(self) -> None:
        # T crosses the single-domain threshold while T, D, V together satisfy
        # the multi-domain rule; both DET sub-rules fire and their overlapping
        # episodes merge into one.
        flat = _flat(0.40, N)
        strong = (0.40, 0.40, 0.40, 0.52, 0.65, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82)
        mild = (0.40, 0.40, 0.40, 0.48, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55)
        result = classify_offtrack(_stack((strong, flat, mild, mild, flat)))
        det = result.detection(OffTrackClass.DET)
        assert det.active is True
        assert "T" in det.contributing_domains
        assert len(det.episodes) == 1  # overlapping single/multi episodes merged
        assert result.action is OffTrackAction.A3

    def test_two_separate_deterioration_episodes(self) -> None:
        # One domain worsens, recovers, then worsens again: two disjoint,
        # sustained episodes are reported separately (not merged).
        flat = _flat(0.40, 14)
        a_two = (0.40, 0.40, 0.40, 0.70, 0.70, 0.70, 0.40, 0.40, 0.40, 0.70, 0.70, 0.70, 0.70, 0.40)
        result = classify_offtrack(_stack((flat, a_two, flat, flat, flat)))
        det = result.detection(OffTrackClass.DET)
        assert det.active is True
        assert len(det.episodes) == 2


# --------------------------------------------------------------------------- #
# Determinism, evaluability, coexistence, priority                            #
# --------------------------------------------------------------------------- #


class TestDeterminism:
    def test_repeated_calls_are_identical(self) -> None:
        X = _s6_symptomatic_without_functional()
        first = classify_offtrack(X)
        second = classify_offtrack(X)
        assert first == second

    def test_result_is_typed(self) -> None:
        result = classify_offtrack(_s2_sustained_deterioration())
        assert isinstance(result, OffTrackResult)
        assert len(result.detections) == 4


class TestEvaluability:
    def test_short_post_t0_window_is_not_evaluable(self) -> None:
        # Exactly baseline_window rows: no post-t0 window at all.
        X = _stack(tuple(_flat(0.7, 3) for _ in range(5)))
        result = classify_offtrack(X)
        assert OffTrackClass.NRESP in result.not_evaluable
        assert OffTrackClass.PLAT in result.not_evaluable
        assert OffTrackClass.FUNC in result.not_evaluable
        assert result.detection(OffTrackClass.NRESP).evaluable is False
        # DET is always evaluable and inactive on a flat trajectory.
        assert result.detection(OffTrackClass.DET).evaluable is True
        assert OffTrackClass.NRESP not in result.active_classes

    def test_det_still_evaluable_on_short_trajectory(self) -> None:
        det = classify_offtrack(_stack(tuple(_flat(0.7, 3) for _ in range(5)))).detection(
            OffTrackClass.DET
        )
        assert det.evaluable is True


class TestCoexistenceAndPriority:
    def _det_plus_func(self) -> tuple[Vector, ...]:
        # Symptoms recover (FUNC precondition) while F worsens in a sustained
        # way (DET single-domain on F, and F inadequate for FUNC).
        symptom = _ramp(0.70, 0.25, N)
        f_worsen = (0.55, 0.55, 0.55, 0.63, 0.70, 0.76, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90)
        return _stack((symptom, symptom, symptom, symptom, f_worsen))

    def test_det_and_func_coexist(self) -> None:
        result = classify_offtrack(self._det_plus_func())
        assert OffTrackClass.DET in result.active_classes
        assert OffTrackClass.FUNC in result.active_classes

    def test_det_priority_over_a2_classes(self) -> None:
        # DET must force A3 even when an A2-level class is also active.
        result = classify_offtrack(self._det_plus_func())
        assert result.action is OffTrackAction.A3

    def test_det_priority_with_nresp(self) -> None:
        # Elevated domains fail to respond (NRESP) while one domain deteriorates
        # (DET); the action is A3, not A2.
        t_flat = _flat(0.70, N)
        a_flat = _flat(0.68, N)
        d_flat = _flat(0.66, N)
        v_worsen = (0.40, 0.40, 0.40, 0.48, 0.58, 0.66, 0.72, 0.78, 0.82, 0.86, 0.88, 0.90)
        low = _flat(0.30, N)
        result = classify_offtrack(_stack((t_flat, a_flat, d_flat, v_worsen, low)))
        assert OffTrackClass.DET in result.active_classes
        assert OffTrackClass.NRESP in result.active_classes
        assert result.action is OffTrackAction.A3
