"""Tests for the aligned-observation log-likelihood (D04, Gate 2 Part 2).

Fixtures below are synthetic values used solely to verify arithmetic and
validation behaviour — not scientific parameter values or clinical channels.
"""

from __future__ import annotations

import pytest

from dynpsy.exceptions import CategoryError, DimensionError, LikelihoodInputError
from dynpsy.observation import SYN_OBS_001, OrdinalChannelSpec
from dynpsy.observation.likelihood import (
    log_likelihood,
    log_likelihood_contributions,
    observation_log_likelihood,
)

X0 = (0.5, 0.0, 0.0, 0.0, 0.0)
C0 = (0.0, 0.0, 0.0)

STATES = (X0, (0.1, 0.0, 0.0, 0.0, 0.0), (0.9, 0.0, 0.0, 0.0, 0.0))
CONTEXTS = (C0, C0, C0)
CATEGORIES = (2, 1, 5)


class TestObservationLogLikelihood:
    def test_matches_channel_log_probability_at_category(self) -> None:
        from dynpsy.observation.channel import channel_log_probabilities

        value = observation_log_likelihood(SYN_OBS_001, X0, C0, 3)
        expected = channel_log_probabilities(SYN_OBS_001, X0, C0)[2]
        assert value == pytest.approx(expected)

    def test_invalid_category_raises(self) -> None:
        with pytest.raises(CategoryError):
            observation_log_likelihood(SYN_OBS_001, X0, C0, 0)
        with pytest.raises(CategoryError):
            observation_log_likelihood(SYN_OBS_001, X0, C0, 6)

    def test_non_integer_category_raises(self) -> None:
        with pytest.raises(CategoryError):
            observation_log_likelihood(SYN_OBS_001, X0, C0, 2.5)  # type: ignore[arg-type]


class TestLogLikelihoodSumsContributions:
    def test_total_equals_sum_of_contributions(self) -> None:
        total = log_likelihood(SYN_OBS_001, STATES, CONTEXTS, CATEGORIES)
        contributions = log_likelihood_contributions(SYN_OBS_001, STATES, CONTEXTS, CATEGORIES)
        assert total == pytest.approx(sum(contributions))
        assert len(contributions) == len(STATES)

    def test_deterministic(self) -> None:
        first = log_likelihood(SYN_OBS_001, STATES, CONTEXTS, CATEGORIES)
        second = log_likelihood(SYN_OBS_001, STATES, CONTEXTS, CATEGORIES)
        assert first == second


class TestLogLikelihoodValidation:
    def test_mismatched_lengths_raise(self) -> None:
        with pytest.raises(LikelihoodInputError):
            log_likelihood(SYN_OBS_001, STATES, CONTEXTS, (1, 2))

    def test_empty_input_raises(self) -> None:
        with pytest.raises(LikelihoodInputError):
            log_likelihood(SYN_OBS_001, (), (), ())

    def test_invalid_category_in_sequence_raises(self) -> None:
        with pytest.raises(CategoryError):
            log_likelihood(SYN_OBS_001, STATES, CONTEXTS, (1, 2, 0))

    def test_wrong_state_dim_raises(self) -> None:
        bad_states = ((0.1, 0.2), (0.1, 0.2), (0.1, 0.2))
        with pytest.raises(DimensionError):
            log_likelihood(SYN_OBS_001, bad_states, CONTEXTS, CATEGORIES)


class TestCustomSpec:
    def test_works_with_arbitrary_spec(self) -> None:
        spec = OrdinalChannelSpec(
            channel_id="TEST",
            name="test",
            num_categories=2,
            a=(1.0, 0.0, 0.0, 0.0, 0.0),
            b=(0.0, 0.0, 0.0),
            thresholds=(0.0,),
            clinically_calibrated=False,
        )
        value = log_likelihood(spec, (X0,), (C0,), (1,))
        assert value <= 0.0
