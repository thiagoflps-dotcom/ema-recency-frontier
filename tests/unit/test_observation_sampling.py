"""Tests for seeded categorical sampling (D04, Gate 2 Part 3)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from dynpsy.exceptions import ChannelTrajectoryInputError
from dynpsy.observation import SYN_OBS_001, channel_probabilities
from dynpsy.observation import sampling as sampling_module
from dynpsy.observation.sampling import sample_ordered_logit, sample_ordered_logit_trajectory

X0 = (0.5, 0.0, 0.0, 0.0, 0.0)
C0 = (0.0, 0.0, 0.0)


class TestReproducibility:
    def test_same_seed_reproducible(self) -> None:
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        draws_a = [sample_ordered_logit(SYN_OBS_001, X0, C0, rng_a) for _ in range(50)]
        draws_b = [sample_ordered_logit(SYN_OBS_001, X0, C0, rng_b) for _ in range(50)]
        assert draws_a == draws_b

    def test_different_seed_can_differ(self) -> None:
        rng_a = np.random.default_rng(1)
        rng_b = np.random.default_rng(2)
        draws_a = [sample_ordered_logit(SYN_OBS_001, X0, C0, rng_a) for _ in range(50)]
        draws_b = [sample_ordered_logit(SYN_OBS_001, X0, C0, rng_b) for _ in range(50)]
        assert draws_a != draws_b

    def test_trajectory_reproducible(self) -> None:
        states = (X0, (0.2, 0.0, 0.0, 0.0, 0.0), (0.8, 0.0, 0.0, 0.0, 0.0))
        contexts = (C0, C0, C0)
        rng_a = np.random.default_rng(7)
        rng_b = np.random.default_rng(7)
        draws_a = sample_ordered_logit_trajectory(SYN_OBS_001, states, contexts, rng_a)
        draws_b = sample_ordered_logit_trajectory(SYN_OBS_001, states, contexts, rng_b)
        assert draws_a == draws_b


class TestCategoryRange:
    def test_categories_in_valid_range(self) -> None:
        rng = np.random.default_rng(0)
        draws = [sample_ordered_logit(SYN_OBS_001, X0, C0, rng) for _ in range(200)]
        assert all(1 <= d <= SYN_OBS_001.num_categories for d in draws)


class TestEmpiricalFrequencies:
    def test_large_sample_matches_theoretical_probabilities(self) -> None:
        rng = np.random.default_rng(123)
        n = 200_000
        draws = [sample_ordered_logit(SYN_OBS_001, X0, C0, rng) for _ in range(n)]
        theoretical = channel_probabilities(SYN_OBS_001, X0, C0)
        empirical = [draws.count(j + 1) / n for j in range(SYN_OBS_001.num_categories)]
        for emp, theo in zip(empirical, theoretical, strict=True):
            assert emp == pytest.approx(theo, abs=0.01)


class TestNoGlobalRNG:
    def test_rng_parameter_has_no_default(self) -> None:
        # `rng` must be a required, caller-supplied argument on every public
        # sampling function — there is no way to call these functions
        # without explicitly passing a Generator, so no internal
        # `default_rng()` substitution or global seed is possible.
        for function in (sample_ordered_logit, sample_ordered_logit_trajectory):
            rng_parameter = inspect.signature(function).parameters["rng"]
            assert rng_parameter.default is inspect.Parameter.empty

    def test_module_does_not_import_python_random(self) -> None:
        source = inspect.getsource(sampling_module)
        assert "\nimport random" not in source
        assert "from random import" not in source

    def test_module_does_not_set_global_seed(self) -> None:
        source = inspect.getsource(sampling_module)
        assert "np.random.seed" not in source
        assert "numpy.random.seed" not in source


class _FakeRNGAtUpperBound:
    """Stub exposing only ``.random()``, returning the theoretical supremum of ``rng.random()``."""

    def random(self) -> float:
        return 1.0


class TestFloatingPointFallback:
    def test_cumulative_sum_edge_case_falls_back_to_last_category(self) -> None:
        # rng.random() is documented to return values in [0, 1); this stub
        # models the boundary case where floating-point summation of the
        # category probabilities lands marginally below the drawn value, to
        # exercise the defensive fallback (rather than an infinite/failed
        # search over categories).
        category = sample_ordered_logit(SYN_OBS_001, X0, C0, _FakeRNGAtUpperBound())  # type: ignore[arg-type]
        assert category == SYN_OBS_001.num_categories


class TestTrajectoryAlignment:
    def test_mismatched_lengths_raise(self) -> None:
        rng = np.random.default_rng(0)
        with pytest.raises(ChannelTrajectoryInputError):
            sample_ordered_logit_trajectory(SYN_OBS_001, (X0, X0), (C0,), rng)

    def test_empty_inputs_raise(self) -> None:
        rng = np.random.default_rng(0)
        with pytest.raises(ChannelTrajectoryInputError):
            sample_ordered_logit_trajectory(SYN_OBS_001, (), (), rng)
