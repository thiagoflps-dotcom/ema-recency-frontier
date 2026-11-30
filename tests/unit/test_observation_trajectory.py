"""Tests for the trajectory-level ordinal channel projection.

Uses ``SYN_OBS_001`` (``dynpsy.observation``), a synthetic,
non-clinically-calibrated fixture, solely to verify the alignment,
validation, and delegation behaviour of ``trajectory_channel_probabilities``.
No trajectory simulation, dynamics, or clinical meaning is exercised here.
"""

from __future__ import annotations

import inspect
import math

import pytest

from dynpsy.exceptions import ChannelTrajectoryInputError, DimensionError, NonFiniteInputError
from dynpsy.observation import SYN_OBS_001, channel_probabilities
from dynpsy.observation import trajectory as trajectory_module
from dynpsy.observation.trajectory import trajectory_channel_probabilities

STATES = (
    (0.0, 0.0, 0.0, 0.0, 0.0),
    (0.25, 0.0, 0.0, 0.0, 0.0),
    (0.5, 0.0, 0.0, 0.0, 0.0),
    (0.75, 0.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0),
)
CONTEXTS = ((0.0, 0.0, 0.0),) * 5


class TestShapeAndSimplex:
    def test_output_shape(self) -> None:
        P = trajectory_channel_probabilities(SYN_OBS_001, STATES, CONTEXTS)
        assert len(P) == 5
        assert all(len(row) == SYN_OBS_001.num_categories for row in P)

    def test_rows_sum_to_one(self) -> None:
        P = trajectory_channel_probabilities(SYN_OBS_001, STATES, CONTEXTS)
        for row in P:
            assert sum(row) == pytest.approx(1.0, abs=1e-9)

    def test_no_negative_probabilities(self) -> None:
        P = trajectory_channel_probabilities(SYN_OBS_001, STATES, CONTEXTS)
        assert all(p >= 0.0 for row in P for p in row)


class TestRowMatchesIndividualCall:
    def test_each_row_matches_channel_probabilities(self) -> None:
        P = trajectory_channel_probabilities(SYN_OBS_001, STATES, CONTEXTS)
        for t, (x_t, c_t) in enumerate(zip(STATES, CONTEXTS, strict=True)):
            assert P[t] == channel_probabilities(SYN_OBS_001, x_t, c_t)


class TestAlignmentValidation:
    def test_mismatched_lengths_raise(self) -> None:
        with pytest.raises(ChannelTrajectoryInputError):
            trajectory_channel_probabilities(SYN_OBS_001, STATES, CONTEXTS[:-1])

    def test_wrong_states_dim_raises(self) -> None:
        bad_states = ((0.0, 0.0, 0.0, 0.0),) * 5
        with pytest.raises(DimensionError):
            trajectory_channel_probabilities(SYN_OBS_001, bad_states, CONTEXTS)

    def test_wrong_contexts_dim_raises(self) -> None:
        bad_contexts = ((0.0, 0.0),) * 5
        with pytest.raises(DimensionError):
            trajectory_channel_probabilities(SYN_OBS_001, STATES, bad_contexts)

    def test_empty_sequence_raises(self) -> None:
        with pytest.raises(ChannelTrajectoryInputError):
            trajectory_channel_probabilities(SYN_OBS_001, (), ())

    def test_non_finite_entry_raises(self) -> None:
        bad_states = STATES[:-1] + ((math.nan, 0.0, 0.0, 0.0, 0.0),)
        with pytest.raises(NonFiniteInputError):
            trajectory_channel_probabilities(SYN_OBS_001, bad_states, CONTEXTS)


class TestContextInvariance:
    def test_changing_contexts_does_not_change_output(self) -> None:
        alt_contexts = ((10.0, -5.0, 3.7),) * 5
        P_zero = trajectory_channel_probabilities(SYN_OBS_001, STATES, CONTEXTS)
        P_alt = trajectory_channel_probabilities(SYN_OBS_001, STATES, alt_contexts)
        assert P_zero == P_alt


class TestDeterminism:
    def test_repeated_calls_are_identical(self) -> None:
        first = trajectory_channel_probabilities(SYN_OBS_001, STATES, CONTEXTS)
        second = trajectory_channel_probabilities(SYN_OBS_001, STATES, CONTEXTS)
        assert first == second


class TestNoRNGAndSingleImplementation:
    def test_module_does_not_import_random(self) -> None:
        source = inspect.getsource(trajectory_module)
        assert "random" not in source.lower()
        assert "seed" not in source.lower()

    def test_module_does_not_reimplement_sigmoid(self) -> None:
        source = inspect.getsource(trajectory_module)
        assert "_sigmoid" not in source
        assert "math.exp" not in source

    def test_module_delegates_to_channel_probabilities(self) -> None:
        source = inspect.getsource(trajectory_module)
        assert "channel_probabilities" in source
