"""Contrast of the off-track oracle against a simple MBC/ROM rule (G3-O3).

Scientific question (minimal): on the directed synthetic scenarios already
covered by G3-O2, does a simple Measurement-Based Care / Response-Outcome-
Monitoring (MBC/ROM) rule detect the same regimes, miss a pattern, or fire
differently relative to the off-track classifier?

The MBC/ROM comparator (``classify_mbc_rom``) is deliberately minimal: it
collapses the five domains ``[T, A, D, V, F]`` into a single aggregate
severity and bands the baseline-to-current relative change. It has no dynamic
model, estimator, observation model, posterior, or automatic threshold tuning,
and its fractions are synthetic defaults — none clinically validated.

The scenarios are imported unchanged from the G3-O2 probe tests, so both rules
see *exactly* the same M2-core trajectories. Where the two rules disagree, the
tests pin the disagreement as an expected fact and its likely interpretation;
thresholds are not adjusted to force agreement (G3-O3 criterion).
"""

from __future__ import annotations

import math

import pytest

from dynpsy.exceptions import (
    DimensionError,
    DomainError,
    MbcRomConfigError,
    MbcRomInputError,
    NonFiniteInputError,
)
from dynpsy.m2.types import Vector
from dynpsy.oracle import (
    MbcRomConfig,
    MbcRomResult,
    OffTrackAction,
    RomClass,
    classify_mbc_rom,
)

# The six directed M2-core scenarios, reused verbatim from G3-O2 so the
# comparator sees the identical trajectories the off-track oracle saw.
from tests.unit.test_oracle_synthetic_probe import (
    _s1_improvement,
    _s2_deterioration,
    _s3_transient,
    _s4_insufficient,
    _s5_plateau,
    _s6_functional_dissociation,
)

# --------------------------------------------------------------------------- #
# MBC/ROM comparator on each directed scenario                                #
# --------------------------------------------------------------------------- #


class TestMbcRomOnScenarios:
    def test_s1_improvement_is_response_a0(self) -> None:
        result = classify_mbc_rom(_s1_improvement().trajectory.states)
        assert result.rom_class is RomClass.RESPONSE
        assert result.action is OffTrackAction.A0

    def test_s2_deterioration_is_partial_a2(self) -> None:
        # A single domain deteriorates, but four others improve strongly; the
        # aggregate nets to a partial response, so the ROM rule bands A2.
        result = classify_mbc_rom(_s2_deterioration().trajectory.states)
        assert result.rom_class is RomClass.PARTIAL_RESPONSE
        assert result.action is OffTrackAction.A2

    def test_s3_transient_is_response_a0(self) -> None:
        result = classify_mbc_rom(_s3_transient().trajectory.states)
        assert result.rom_class is RomClass.RESPONSE
        assert result.action is OffTrackAction.A0

    def test_s4_insufficient_is_partial_a2(self) -> None:
        result = classify_mbc_rom(_s4_insufficient().trajectory.states)
        assert result.rom_class is RomClass.PARTIAL_RESPONSE
        assert result.action is OffTrackAction.A2

    def test_s5_plateau_is_partial_a2(self) -> None:
        result = classify_mbc_rom(_s5_plateau().trajectory.states)
        assert result.rom_class is RomClass.PARTIAL_RESPONSE
        assert result.action is OffTrackAction.A2

    def test_s6_functional_dissociation_is_response_a0(self) -> None:
        # Symptoms recover strongly while F stays elevated; the aggregate is
        # dominated by the symptom improvement, so the ROM rule bands RESPONSE.
        result = classify_mbc_rom(_s6_functional_dissociation().trajectory.states)
        assert result.rom_class is RomClass.RESPONSE
        assert result.action is OffTrackAction.A0


# --------------------------------------------------------------------------- #
# Off-track vs MBC/ROM: the minimal contrast                                  #
# --------------------------------------------------------------------------- #

# (builder, off-track action, MBC/ROM action, agree?) — every value is verified
# empirically, not adjusted to force agreement.
_CONTRAST = (
    (_s1_improvement, OffTrackAction.A0, OffTrackAction.A0, True),
    (_s2_deterioration, OffTrackAction.A3, OffTrackAction.A2, False),
    (_s3_transient, OffTrackAction.A0, OffTrackAction.A0, True),
    (_s4_insufficient, OffTrackAction.A2, OffTrackAction.A2, True),
    (_s5_plateau, OffTrackAction.A2, OffTrackAction.A2, True),
    (_s6_functional_dissociation, OffTrackAction.A2, OffTrackAction.A0, False),
)


class TestOffTrackVsMbcRomContrast:
    @pytest.mark.parametrize(("builder", "off_action", "rom_action", "agree"), _CONTRAST)
    def test_scenario_contrast(self, builder, off_action, rom_action, agree) -> None:  # type: ignore[no-untyped-def]
        probe = builder()
        rom = classify_mbc_rom(probe.trajectory.states)
        assert probe.result.action is off_action
        assert rom.action is rom_action
        assert (probe.result.action is rom.action) is agree

    def test_s2_divergence_offtrack_flags_det_rom_misses_it(self) -> None:
        # Off-track raises A3 (DET on the single deteriorating domain); the
        # aggregate ROM rule only sees a net partial improvement (A2).
        probe = _s2_deterioration()
        rom = classify_mbc_rom(probe.trajectory.states)
        assert probe.result.action is OffTrackAction.A3
        assert rom.action is OffTrackAction.A2
        assert rom.relative_change > 0.0  # aggregate still improves overall

    def test_s6_divergence_offtrack_flags_func_rom_misses_it(self) -> None:
        # Off-track raises A2 (FUNC: symptoms improved, F stuck); the aggregate
        # ROM rule sees a strong net response and bands A0.
        probe = _s6_functional_dissociation()
        rom = classify_mbc_rom(probe.trajectory.states)
        assert probe.result.action is OffTrackAction.A2
        assert rom.action is OffTrackAction.A0
        assert rom.rom_class is RomClass.RESPONSE


# --------------------------------------------------------------------------- #
# Rule mechanics, guards, and validation                                      #
# --------------------------------------------------------------------------- #


def _flat_state_matrix(value: float, n: int) -> tuple[Vector, ...]:
    return tuple((value, value, value, value, value) for _ in range(n))


class TestRuleMechanics:
    def test_result_is_typed(self) -> None:
        result = classify_mbc_rom(_s1_improvement().trajectory.states)
        assert isinstance(result, MbcRomResult)

    def test_deterioration_band_fires_on_uniform_worsening(self) -> None:
        # Severity rises from 0.30 to 0.70 (> deterioration_fraction): A3.
        X = _flat_state_matrix(0.30, 3) + _flat_state_matrix(0.70, 3)
        result = classify_mbc_rom(X)
        assert result.rom_class is RomClass.DETERIORATION
        assert result.action is OffTrackAction.A3
        assert result.relative_change < 0.0

    def test_already_well_baseline_stays_well_is_response(self) -> None:
        # Guard: (near-)zero baseline severity that stays at zero -> full response.
        result = classify_mbc_rom(_flat_state_matrix(0.0, 6))
        assert result.rom_class is RomClass.RESPONSE
        assert result.action is OffTrackAction.A0

    def test_rise_from_zero_baseline_is_deterioration(self) -> None:
        # Guard: rising from a zero baseline is unbounded relative worsening.
        X = _flat_state_matrix(0.0, 3) + _flat_state_matrix(0.40, 3)
        result = classify_mbc_rom(X)
        assert result.rom_class is RomClass.DETERIORATION
        assert result.action is OffTrackAction.A3


class TestInputValidation:
    def test_empty_matrix_raises(self) -> None:
        with pytest.raises(MbcRomInputError):
            classify_mbc_rom(())

    def test_too_few_rows_raises(self) -> None:
        with pytest.raises(MbcRomInputError):
            classify_mbc_rom(_flat_state_matrix(0.4, 2))

    def test_wrong_row_width_raises_dimension_error(self) -> None:
        X: tuple[Vector, ...] = tuple((0.4, 0.4, 0.4, 0.4) for _ in range(4))
        with pytest.raises(DimensionError):
            classify_mbc_rom(X)

    def test_value_outside_unit_interval_raises_domain_error(self) -> None:
        X = list(_flat_state_matrix(0.4, 4))
        X[2] = (1.5, 0.4, 0.4, 0.4, 0.4)
        with pytest.raises(DomainError):
            classify_mbc_rom(tuple(X))

    def test_non_finite_raises(self) -> None:
        X = list(_flat_state_matrix(0.4, 4))
        X[2] = (math.nan, 0.4, 0.4, 0.4, 0.4)
        with pytest.raises(NonFiniteInputError):
            classify_mbc_rom(tuple(X))

    def test_invalid_window_raises(self) -> None:
        with pytest.raises(MbcRomConfigError):
            MbcRomConfig(baseline_window=0)

    def test_non_positive_fraction_raises(self) -> None:
        with pytest.raises(MbcRomConfigError):
            MbcRomConfig(response_fraction=0.0)

    def test_non_finite_fraction_raises(self) -> None:
        with pytest.raises(MbcRomConfigError):
            MbcRomConfig(deterioration_fraction=math.inf)
