"""Tests for E2 — joint recovery of a_T and thresholds (Gate 2, Part 5).

Uses a smaller grid/replicate count than the notebook's official run to keep
the suite fast; the qualitative properties asserted here (positivity,
monotonicity, convergence, reasonable recovery, narrow-design information
deficit) do not require the notebook's full sample size.
"""

from __future__ import annotations

import math

import pytest

from dynpsy.experiments.e2_observation_recovery import (
    build_grid_states_and_contexts,
    run_e2_design,
    top_category_probability_at_t_max,
    unconstrained_to_a_t,
    unconstrained_to_thresholds,
)
from dynpsy.experiments.synthetic_design import (
    E2_INITIAL_THETAS,
    E2_NARROW_T_RANGE,
    E2_RICH_T_RANGE,
)

FAST_SEEDS = (0, 1, 2)


class TestParametrizationInvariants:
    """Items 14/15: the unconstrained parametrization always yields valid values."""

    @pytest.mark.parametrize("alpha", [-100.0, -5.0, -1.0, 0.0, 1.0, 5.0, 100.0])
    def test_a_t_always_positive(self, alpha: float) -> None:
        a_t = unconstrained_to_a_t(alpha)
        assert a_t > 0.0
        assert math.isfinite(a_t)

    @pytest.mark.parametrize(
        "gamma_1,deltas",
        [
            (0.0, (0.0, 0.0, 0.0)),
            (-5.0, (-10.0, -10.0, -10.0)),
            (5.0, (10.0, 10.0, 10.0)),
            (-2.0, (3.0, -3.0, 0.5)),
        ],
    )
    def test_thresholds_always_strictly_increasing(
        self, gamma_1: float, deltas: tuple[float, float, float]
    ) -> None:
        thresholds = unconstrained_to_thresholds(gamma_1, deltas)
        assert all(math.isfinite(t) for t in thresholds)
        for lower, upper in zip(thresholds, thresholds[1:], strict=False):
            assert lower < upper


class TestE2RichDesignRecovery:
    """Item 18: E2 recovers parameters (qualitatively) under a well-excited design."""

    def test_converges_and_recovers_reasonably(self) -> None:
        summary = run_e2_design(
            "rich-fast",
            E2_RICH_T_RANGE,
            grid_points=11,
            replicates_per_point=30,
            seeds=FAST_SEEDS,
            initial_thetas=E2_INITIAL_THETAS,
        )
        assert summary.convergence_rate == 1.0
        assert summary.a_t_median_relative_error < 0.25
        assert all(err < 0.30 for err in summary.threshold_median_absolute_error)


class TestE2NarrowDesignInferior:
    """Item 19: the narrow design carries less information near the upper thresholds."""

    def test_top_category_probability_much_lower_at_narrow_t_max(self) -> None:
        rich_top_prob = top_category_probability_at_t_max(E2_RICH_T_RANGE)
        narrow_top_prob = top_category_probability_at_t_max(E2_NARROW_T_RANGE)
        assert narrow_top_prob < rich_top_prob
        # The narrow design's T range never approaches where the top
        # category dominates (D22); the gap should be large, not marginal.
        assert rich_top_prob - narrow_top_prob > 0.3


class TestBuildGridStatesAndContexts:
    def test_shape_and_ordering(self) -> None:
        states, contexts = build_grid_states_and_contexts((0.0, 1.0), 3, 2)
        assert len(states) == 6
        assert len(contexts) == 6
        assert states[0][0] == pytest.approx(0.0)
        assert states[1][0] == pytest.approx(0.0)
        assert states[2][0] == pytest.approx(0.5)
        assert states[-1][0] == pytest.approx(1.0)

    def test_single_grid_point_uses_t_min(self) -> None:
        states, contexts = build_grid_states_and_contexts((0.2, 0.8), 1, 3)
        assert len(states) == 3
        assert all(state[0] == pytest.approx(0.2) for state in states)
