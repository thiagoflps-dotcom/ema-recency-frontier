"""Sensitivity of the S2/S6 off-track vs MBC/ROM divergence (Gate 3, G3-O4).

Scientific question (minimal): do the G3-O3 divergences in S2 (localized
deterioration) and S6 (symptom-function dissociation) depend on a single
arbitrary threshold or scenario, or do they survive small controlled synthetic
variations?

These tests do not add any new production logic. They reuse the G3-O2 scenario
helpers (`_diag_M`, `_E`, `_const_c`, `_probe`) to build small, explicit grids
of variants around S2 and S6, and contrast the off-track oracle against the
simple MBC/ROM comparator on each. Thresholds are never adjusted to force
agreement or divergence — the grids report what the two rules actually do.

Empirical summary (verified before pinning these assertions):

- S2: the off-track oracle escalates to ``A3`` (``DET``) across the whole
  deterioration-intensity grid and across a small ROM-threshold grid, while the
  aggregate ROM rule *never* reaches ``A3``. Its specific band is itself
  intensity-sensitive (``RESPONSE``/``A0`` at low intensity, ``PARTIAL``/``A2``
  higher up) — i.e. the ROM label is fragile, but the escalation gap is robust.
- S6: the off-track oracle reports ``FUNC``/``A2`` while the aggregate ROM rule
  reports ``RESPONSE``/``A0`` across the functional-stagnation grid, the
  symptom-improvement grid, and a small ROM-threshold grid — a fully robust
  divergence in this neighbourhood.
"""

from __future__ import annotations

import pytest

from dynpsy.oracle import (
    MbcRomConfig,
    OffTrackAction,
    OffTrackClass,
    OffTrackProbe,
    RomClass,
    classify_mbc_rom,
)

# Reuse the exact G3-O2 scenario helpers so variants stay on the same M2-core.
from tests.unit.test_oracle_synthetic_probe import (
    _E,
    _const_c,
    _diag_M,
    _probe,
)

# --------------------------------------------------------------------------- #
# Small, explicit variation grids                                             #
# --------------------------------------------------------------------------- #

# S2: context loading on the single deteriorating domain A; its fixed point is
# g / (1 - 0.7) = g / 0.3, so g in [0.21, 0.30] drives A* in [0.70, 1.00].
_S2_INTENSITY_LOADINGS = (0.21, 0.24, 0.27, 0.30)

# S6: level at which F is held flat (fixed point of a_F = 0.85 requires
# E(4,0) = 0.15 * h); all >= func_f_elevated (0.5) so F stays "elevated".
_S6_STAGNATION_LEVELS = (0.52, 0.55, 0.62, 0.70)

# S6: shared baseline of the four symptom domains (they decay to ~0).
_S6_SYMPTOM_BASELINES = (0.55, 0.60, 0.70, 0.80)

# Small ROM-threshold grid around the defaults (response 0.50, deterioration 0.20).
_ROM_RESPONSE_FRACTIONS = (0.40, 0.50, 0.60)
_ROM_DET_FRACTIONS = (0.15, 0.20, 0.25)


def _s2_variant(loading: float) -> OffTrackProbe:
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.7),
        _E({(1, 0): loading}),
        (0.40, 0.40, 0.40, 0.40, 0.40),
        _const_c((1.0, 0.0, 0.0)),
    )


def _s6_stagnation_variant(level: float) -> OffTrackProbe:
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.85),
        _E({(4, 0): 0.15 * level}),
        (0.70, 0.70, 0.70, 0.70, level),
        _const_c((1.0, 0.0, 0.0)),
    )


def _s6_symptom_variant(baseline: float) -> OffTrackProbe:
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.85),
        _E({(4, 0): 0.093}),
        (baseline, baseline, baseline, baseline, 0.62),
        _const_c((1.0, 0.0, 0.0)),
    )


# --------------------------------------------------------------------------- #
# S2: localized-deterioration divergence is robust                           #
# --------------------------------------------------------------------------- #


class TestS2DeteriorationSensitivity:
    @pytest.mark.parametrize("loading", _S2_INTENSITY_LOADINGS)
    def test_offtrack_escalates_rom_never_reaches_a3(self, loading: float) -> None:
        probe = _s2_variant(loading)
        rom = classify_mbc_rom(probe.trajectory.states)
        assert probe.result.action is OffTrackAction.A3
        assert OffTrackClass.DET in probe.result.active_classes
        # The aggregate ROM rule never escalates to the deterioration action.
        assert rom.action is not OffTrackAction.A3
        # The divergence persists at every intensity in the grid.
        assert probe.result.action is not rom.action

    def test_offtrack_action_is_constant_while_rom_label_is_fragile(self) -> None:
        off_actions: set[OffTrackAction] = set()
        rom_actions: set[OffTrackAction] = set()
        for loading in _S2_INTENSITY_LOADINGS:
            probe = _s2_variant(loading)
            rom = classify_mbc_rom(probe.trajectory.states)
            off_actions.add(probe.result.action)
            rom_actions.add(rom.action)
        # Off-track robustly escalates to A3 across the whole grid...
        assert off_actions == {OffTrackAction.A3}
        # ...while the ROM band is intensity-sensitive (A0 low, A2 higher)...
        assert len(rom_actions) > 1
        # ...but never reaches A3: the escalation gap itself is robust.
        assert OffTrackAction.A3 not in rom_actions

    @pytest.mark.parametrize("response_fraction", _ROM_RESPONSE_FRACTIONS)
    @pytest.mark.parametrize("deterioration_fraction", _ROM_DET_FRACTIONS)
    def test_divergence_under_small_rom_threshold_grid(
        self, response_fraction: float, deterioration_fraction: float
    ) -> None:
        probe = _s2_variant(0.30)
        rom = classify_mbc_rom(
            probe.trajectory.states,
            MbcRomConfig(
                response_fraction=response_fraction,
                deterioration_fraction=deterioration_fraction,
            ),
        )
        assert probe.result.action is OffTrackAction.A3
        assert rom.action is not OffTrackAction.A3
        assert probe.result.action is not rom.action


# --------------------------------------------------------------------------- #
# S6: symptom-function-dissociation divergence is robust                     #
# --------------------------------------------------------------------------- #


class TestS6FunctionalSensitivity:
    @pytest.mark.parametrize("level", _S6_STAGNATION_LEVELS)
    def test_stagnation_level_keeps_func_vs_response(self, level: float) -> None:
        probe = _s6_stagnation_variant(level)
        rom = classify_mbc_rom(probe.trajectory.states)
        assert probe.result.action is OffTrackAction.A2
        assert OffTrackClass.FUNC in probe.result.active_classes
        assert rom.action is OffTrackAction.A0
        assert rom.rom_class is RomClass.RESPONSE

    @pytest.mark.parametrize("baseline", _S6_SYMPTOM_BASELINES)
    def test_symptom_magnitude_keeps_func_vs_response(self, baseline: float) -> None:
        probe = _s6_symptom_variant(baseline)
        rom = classify_mbc_rom(probe.trajectory.states)
        assert probe.result.action is OffTrackAction.A2
        assert OffTrackClass.FUNC in probe.result.active_classes
        assert rom.action is OffTrackAction.A0

    @pytest.mark.parametrize("response_fraction", _ROM_RESPONSE_FRACTIONS)
    def test_divergence_under_small_rom_threshold_grid(self, response_fraction: float) -> None:
        probe = _s6_symptom_variant(0.70)
        rom = classify_mbc_rom(
            probe.trajectory.states, MbcRomConfig(response_fraction=response_fraction)
        )
        assert probe.result.action is OffTrackAction.A2
        assert OffTrackClass.FUNC in probe.result.active_classes
        assert rom.action is OffTrackAction.A0
