"""Tests for the ordinal-channel specification and its first concrete synthetic fixture.

``SYN_OBS_001`` (imported from ``dynpsy.observation``, defined in
``dynpsy.observation.fixtures``) is a synthetic, non-clinically-calibrated
fixture used here to verify the arithmetic and validation behaviour of
``OrdinalChannelSpec``/``channel_probabilities``. It names no real
instrument, item, or clinical population, and its thresholds are not
clinical cutoffs — D04 explicitly defers any concrete channel binding.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import pytest

from dynpsy.exceptions import ChannelSpecError, DimensionError, NonFiniteInputError, ThresholdError
from dynpsy.observation import SYN_OBS_001
from dynpsy.observation import channel as channel_module
from dynpsy.observation.channel import OrdinalChannelSpec, channel_probabilities

C0 = (0.0, 0.0, 0.0)


def _state_with_T(t_value: float) -> tuple[float, float, float, float, float]:
    return (t_value, 0.0, 0.0, 0.0, 0.0)


def _mode_category(probs: tuple[float, ...]) -> int:
    """1-indexed category with the highest probability."""
    return max(range(len(probs)), key=lambda i: probs[i]) + 1


def _expected_category(probs: tuple[float, ...]) -> float:
    return sum((i + 1) * p for i, p in enumerate(probs))


class TestFixtureShape:
    def test_five_categories(self) -> None:
        assert SYN_OBS_001.num_categories == 5

    def test_a_vector(self) -> None:
        assert SYN_OBS_001.a == (4.0, 0.0, 0.0, 0.0, 0.0)

    def test_b_is_null(self) -> None:
        assert SYN_OBS_001.b == (0.0, 0.0, 0.0)

    def test_thresholds(self) -> None:
        assert SYN_OBS_001.thresholds == (0.5, 1.5, 2.5, 3.5)

    def test_marked_not_clinically_calibrated(self) -> None:
        assert SYN_OBS_001.clinically_calibrated is False


class TestModeByState:
    def test_T_zero_mode_is_category_one(self) -> None:
        probs = channel_probabilities(SYN_OBS_001, _state_with_T(0.0), C0)
        assert _mode_category(probs) == 1

    def test_T_one_mode_is_category_five(self) -> None:
        probs = channel_probabilities(SYN_OBS_001, _state_with_T(1.0), C0)
        assert _mode_category(probs) == 5

    def test_T_half_mode_is_category_three(self) -> None:
        probs = channel_probabilities(SYN_OBS_001, _state_with_T(0.5), C0)
        assert _mode_category(probs) == 3


class TestSymmetry:
    def test_p1_at_T0_equals_p5_at_T1(self) -> None:
        probs_t0 = channel_probabilities(SYN_OBS_001, _state_with_T(0.0), C0)
        probs_t1 = channel_probabilities(SYN_OBS_001, _state_with_T(1.0), C0)
        assert probs_t0[0] == pytest.approx(probs_t1[4], abs=1e-9)

    def test_p2_at_T0_equals_p4_at_T1(self) -> None:
        probs_t0 = channel_probabilities(SYN_OBS_001, _state_with_T(0.0), C0)
        probs_t1 = channel_probabilities(SYN_OBS_001, _state_with_T(1.0), C0)
        assert probs_t0[1] == pytest.approx(probs_t1[3], abs=1e-9)


class TestMonotonicity:
    def test_expected_category_increases_with_T(self) -> None:
        grid = [0.0, 0.25, 0.5, 0.75, 1.0]
        expected_values = [
            _expected_category(channel_probabilities(SYN_OBS_001, _state_with_T(t), C0))
            for t in grid
        ]
        assert expected_values == sorted(expected_values)
        assert len(set(expected_values)) == len(expected_values)


class TestContextInvariance:
    def test_changing_c_does_not_change_probabilities(self) -> None:
        x = _state_with_T(0.3)
        probs_c0 = channel_probabilities(SYN_OBS_001, x, (0.0, 0.0, 0.0))
        probs_c1 = channel_probabilities(SYN_OBS_001, x, (10.0, -5.0, 3.7))
        assert probs_c0 == probs_c1


class TestSimplex:
    @pytest.mark.parametrize("t_value", [0.0, 0.2, 0.5, 0.8, 1.0])
    def test_probabilities_sum_to_one_and_bounded(self, t_value: float) -> None:
        probs = channel_probabilities(SYN_OBS_001, _state_with_T(t_value), C0)
        assert sum(probs) == pytest.approx(1.0, abs=1e-9)
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert len(probs) == SYN_OBS_001.num_categories


class TestIncompatibleSpecsRaise:
    def test_wrong_a_dim_raises(self) -> None:
        with pytest.raises(DimensionError):
            OrdinalChannelSpec(
                channel_id="X",
                name="Y",
                num_categories=5,
                a=(1.0, 0.0),
                b=(0.0, 0.0, 0.0),
                thresholds=(0.5, 1.5, 2.5, 3.5),
                clinically_calibrated=False,
            )

    def test_wrong_b_dim_raises(self) -> None:
        with pytest.raises(DimensionError):
            OrdinalChannelSpec(
                channel_id="X",
                name="Y",
                num_categories=5,
                a=(1.0, 0.0, 0.0, 0.0, 0.0),
                b=(0.0, 0.0),
                thresholds=(0.5, 1.5, 2.5, 3.5),
                clinically_calibrated=False,
            )

    def test_num_categories_mismatch_raises(self) -> None:
        with pytest.raises(ChannelSpecError):
            OrdinalChannelSpec(
                channel_id="X",
                name="Y",
                num_categories=4,
                a=(1.0, 0.0, 0.0, 0.0, 0.0),
                b=(0.0, 0.0, 0.0),
                thresholds=(0.5, 1.5, 2.5, 3.5),
                clinically_calibrated=False,
            )

    def test_out_of_order_thresholds_raise(self) -> None:
        with pytest.raises(ThresholdError):
            OrdinalChannelSpec(
                channel_id="X",
                name="Y",
                num_categories=3,
                a=(1.0, 0.0, 0.0, 0.0, 0.0),
                b=(0.0, 0.0, 0.0),
                thresholds=(1.0, 0.0),
                clinically_calibrated=False,
            )

    def test_empty_channel_id_raises(self) -> None:
        with pytest.raises(ChannelSpecError):
            OrdinalChannelSpec(
                channel_id="",
                name="Y",
                num_categories=2,
                a=(0.0, 0.0, 0.0, 0.0, 0.0),
                b=(0.0, 0.0, 0.0),
                thresholds=(0.0,),
                clinically_calibrated=False,
            )

    def test_empty_name_raises(self) -> None:
        with pytest.raises(ChannelSpecError):
            OrdinalChannelSpec(
                channel_id="X",
                name="",
                num_categories=2,
                a=(0.0, 0.0, 0.0, 0.0, 0.0),
                b=(0.0, 0.0, 0.0),
                thresholds=(0.0,),
                clinically_calibrated=False,
            )

    def test_num_categories_below_two_raises(self) -> None:
        with pytest.raises(ThresholdError):
            OrdinalChannelSpec(
                channel_id="X",
                name="Y",
                num_categories=1,
                a=(0.0, 0.0, 0.0, 0.0, 0.0),
                b=(0.0, 0.0, 0.0),
                thresholds=(),
                clinically_calibrated=False,
            )

    def test_non_finite_a_entry_raises(self) -> None:
        with pytest.raises(NonFiniteInputError):
            OrdinalChannelSpec(
                channel_id="X",
                name="Y",
                num_categories=2,
                a=(math.nan, 0.0, 0.0, 0.0, 0.0),
                b=(0.0, 0.0, 0.0),
                thresholds=(0.0,),
                clinically_calibrated=False,
            )


class TestSingleKernelImplementation:
    def test_channel_module_does_not_reimplement_sigmoid(self) -> None:
        source = inspect.getsource(channel_module)
        assert "_sigmoid" not in source
        assert "math.exp" not in source
        assert "import math" not in source

    def test_channel_module_delegates_to_ordinal_logit(self) -> None:
        source = inspect.getsource(channel_module)
        assert "ordered_logit_probabilities" in source

    def test_sigmoid_defined_exactly_once_in_observation_package(self) -> None:
        observation_dir = Path(channel_module.__file__).parent
        occurrences = 0
        for py_file in observation_dir.glob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            occurrences += text.count("def _sigmoid(")
        assert occurrences == 1
