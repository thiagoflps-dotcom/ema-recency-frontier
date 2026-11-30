"""Tests for episode-level scoring, operating curves and boundary diagnostics.

These cover the Gate 3 gain *correction*: episode definition, the refractory
window, the shared operating knob, saturation exclusion, matched-load
interpolation and boundary occupancy. They assert structural and mathematical
properties only and make no claim about the experiment's scientific outcome.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynpsy.experiments.g3_gain_analysis import _curve, _interpolate, build_score_tables
from dynpsy.experiments.g3_gain_corrected import CorrectedDesign, build_cases
from dynpsy.experiments.g3_gain_operating import (
    BOUNDARY_DOMINANCE_FRACTION,
    DYNAMIC_OFFSETS,
    REFRACTORY_DAYS,
    SATURATION_FRACTION,
    BoundaryStats,
    _boundary_stats,
    _episodes_from_flags,
    score_episodes,
    shifted_offtrack_config,
)
from dynpsy.m2.types import Vector
from dynpsy.oracle.offtrack import OffTrackClass, OffTrackConfig, classify_offtrack

_DET = OffTrackClass.DET


def _flags(active_days: set[int], days: range) -> dict[int, frozenset[OffTrackClass]]:
    return {day: (frozenset({_DET}) if day in active_days else frozenset()) for day in days}


# --------------------------------------------------------------------------- #
# Episode definition                                                          #
# --------------------------------------------------------------------------- #


class TestEpisodeDefinition:
    def test_consecutive_active_days_form_one_episode(self) -> None:
        episodes = _episodes_from_flags(_flags({5, 6, 7, 8}, range(0, 20)), _DET)
        assert episodes == ((5, 8),)

    def test_gap_splits_into_two_episodes(self) -> None:
        episodes = _episodes_from_flags(_flags({3, 4, 9, 10, 11}, range(0, 20)), _DET)
        assert episodes == ((3, 4), (9, 11))

    def test_trailing_run_is_closed(self) -> None:
        episodes = _episodes_from_flags(_flags({17, 18, 19}, range(0, 20)), _DET)
        assert episodes == ((17, 19),)

    def test_no_activity_gives_no_episode(self) -> None:
        assert _episodes_from_flags(_flags(set(), range(0, 20)), _DET) == ()


# --------------------------------------------------------------------------- #
# Refractory scoring                                                          #
# --------------------------------------------------------------------------- #


class TestEpisodeScoring:
    def test_one_episode_is_credited_at_most_once(self) -> None:
        # The arm alerts on every day of a long episode; only one detection counts.
        episodes = ((10, 60),)
        flags = _flags(set(range(10, 61)), range(0, 80))
        detected, false_alerts, lag = score_episodes(flags, episodes, _DET)
        assert detected == 1
        assert lag == 0
        assert false_alerts == 0

    def test_refractory_window_suppresses_redundant_alerts(self) -> None:
        # Alerts outside any episode, closer together than the refractory window,
        # must be counted once rather than once per day.
        episodes: tuple[tuple[int, int], ...] = ()
        flags = _flags(set(range(10, 10 + REFRACTORY_DAYS)), range(0, 80))
        _, false_alerts, _ = score_episodes(flags, episodes, _DET)
        assert false_alerts == 1

    def test_alerts_beyond_the_refractory_window_count_separately(self) -> None:
        episodes: tuple[tuple[int, int], ...] = ()
        flags = _flags({10, 10 + REFRACTORY_DAYS, 10 + 2 * REFRACTORY_DAYS}, range(0, 80))
        _, false_alerts, _ = score_episodes(flags, episodes, _DET)
        assert false_alerts == 3

    def test_alert_outside_every_episode_is_a_false_alert(self) -> None:
        episodes = ((50, 55),)
        flags = _flags({10}, range(0, 80))
        detected, false_alerts, lag = score_episodes(flags, episodes, _DET)
        assert detected == 0
        assert false_alerts == 1
        assert lag is None

    def test_lag_is_measured_from_episode_start(self) -> None:
        episodes = ((30, 60),)
        flags = _flags({37}, range(0, 80))
        detected, _, lag = score_episodes(flags, episodes, _DET)
        assert detected == 1
        assert lag == 7

    def test_silent_arm_detects_nothing_and_raises_no_false_alert(self) -> None:
        episodes = ((30, 60),)
        detected, false_alerts, lag = score_episodes(_flags(set(), range(0, 80)), episodes, _DET)
        assert (detected, false_alerts, lag) == (0, 0, None)

    def test_two_episodes_can_both_be_credited(self) -> None:
        episodes = ((10, 12), (60, 70))
        flags = _flags({11, 61}, range(0, 80))
        detected, false_alerts, _ = score_episodes(flags, episodes, _DET)
        assert detected == 2
        assert false_alerts == 0


# --------------------------------------------------------------------------- #
# Shared operating knob                                                       #
# --------------------------------------------------------------------------- #


class TestOperatingKnob:
    def test_zero_offset_is_the_frozen_default_config(self) -> None:
        assert shifted_offtrack_config(0.0) == OffTrackConfig()

    def test_larger_offset_never_increases_the_number_of_active_classes(self) -> None:
        rng = np.random.default_rng(0)
        trajectory: tuple[Vector, ...] = tuple(
            tuple(float(v) for v in row) for row in rng.uniform(0.2, 0.9, (60, 5))
        )
        counts = [
            len(classify_offtrack(trajectory, shifted_offtrack_config(offset)).active_classes)
            for offset in sorted(DYNAMIC_OFFSETS)
        ]
        assert all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1))

    def test_ground_truth_uses_the_unshifted_config(self) -> None:
        # A shifted config must not be able to masquerade as the default one.
        assert shifted_offtrack_config(0.15) != OffTrackConfig()


# --------------------------------------------------------------------------- #
# Boundary diagnostics                                                        #
# --------------------------------------------------------------------------- #


class TestBoundaryStats:
    def test_counts_exact_boundaries_only(self) -> None:
        states: tuple[Vector, ...] = (
            (0.0, 0.5, 0.5, 0.5, 1.0),
            (0.5, 0.5, 0.5, 0.5, 0.5),
            (0.0, 0.5, 0.5, 0.5, 0.5),
            (0.001, 0.5, 0.5, 0.5, 0.999),
        )
        stats = _boundary_stats(states)
        assert stats.at_min[0] == pytest.approx(0.5)
        assert stats.at_max[4] == pytest.approx(0.25)
        # Rows 0 and 2 touch a boundary; rows 1 and 3 (0.001 / 0.999) do not.
        assert stats.boundary_day_fraction == pytest.approx(0.5)

    def test_interior_trajectory_has_no_boundary_occupancy(self) -> None:
        states: tuple[Vector, ...] = tuple((0.4, 0.4, 0.4, 0.4, 0.4) for _ in range(20))
        stats = _boundary_stats(states)
        assert stats.boundary_day_fraction == 0.0
        assert stats.is_boundary_dominated is False

    def test_dominance_threshold_is_ten_percent_of_days(self) -> None:
        below = BoundaryStats((0.0,) * 5, (0.0,) * 5, BOUNDARY_DOMINANCE_FRACTION - 1e-9)
        at = BoundaryStats((0.0,) * 5, (0.0,) * 5, BOUNDARY_DOMINANCE_FRACTION)
        assert below.is_boundary_dominated is False
        assert at.is_boundary_dominated is True


# --------------------------------------------------------------------------- #
# Curves, saturation and matched-load interpolation                           #
# --------------------------------------------------------------------------- #


class TestCurveConstruction:
    def test_interpolation_outside_the_achievable_range_returns_none(self) -> None:
        points = [(5.0, 0.2), (20.0, 0.6)]
        assert _interpolate(points, 1.0) is None
        assert _interpolate(points, 50.0) is None
        assert _interpolate(points, 12.5) == pytest.approx(0.4, abs=1e-9)

    def test_empty_curve_interpolates_to_none(self) -> None:
        assert _interpolate([], 10.0) is None

    def test_curve_excludes_saturated_operating_points(self) -> None:
        design = CorrectedDesign(
            horizon_days=40, min_decision_day=15, n_cases=6, n_particles=40
        )
        cases = build_cases(design, 0.03, 0.10)
        tables = build_score_tables(cases)
        n_days = len(design.decision_days())
        indices = np.arange(len(cases))
        for offtrack_class in (OffTrackClass.DET, OffTrackClass.FUNC):
            unfiltered = _curve(
                tables, "rom", offtrack_class, indices, n_days, drop_saturated=False
            )
            filtered = _curve(tables, "rom", offtrack_class, indices, n_days)
            assert len(filtered) <= len(unfiltered)
            # No retained point may alert more than half of the instants.
            for offset in tables["rom"]:
                table = tables["rom"][offset][offtrack_class.value]
                fraction = table.alerted_instants[indices].sum() / (len(cases) * n_days)
                if fraction > SATURATION_FRACTION:
                    load = (
                        table.false_alerts[indices].sum()
                        / (len(cases) * n_days / 30.0)
                        * 100.0
                    )
                    sensitivity = (
                        table.detected[indices].sum() / table.episodes[indices].sum()
                        if table.episodes[indices].sum() > 0
                        else None
                    )
                    if sensitivity is not None:
                        assert (float(load), float(sensitivity)) not in filtered

    def test_curve_is_sorted_by_alert_load(self) -> None:
        design = CorrectedDesign(
            horizon_days=40, min_decision_day=15, n_cases=6, n_particles=40
        )
        cases = build_cases(design, 0.03, 0.10)
        tables = build_score_tables(cases)
        indices = np.arange(len(cases))
        curve = _curve(tables, "dynamic", OffTrackClass.DET, indices, len(design.decision_days()))
        loads = [x for x, _ in curve]
        assert loads == sorted(loads)
