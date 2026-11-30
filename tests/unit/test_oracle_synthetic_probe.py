"""Directed synthetic trial of the off-track oracle over M2-core trajectories (G3-O2).

Scientific question (minimal): when the *unmodified* M2-core generator
(``run_trajectory``, ``x_{t+1} = M x_t + B u_t + E c_t``) is driven into
trajectories with a known qualitative pattern — adequate improvement, sustained
deterioration, transient worsening, persistent insufficient response, an
unfavourable plateau, or symptom improvement with inadequate functional
recovery — does the G3-O1 off-track classifier report the expected regime and
supervisory action, without gross spurious firing?

Every scenario is a synthetic construction. The transition matrices are
structurally valid M2-core candidates (D12/D13/D18): ``M`` is diagonal (all
free off-diagonal couplings set to 0.0) so each domain evolves independently
and the intended per-domain pattern is transparent; ``B`` free entries are
strictly negative (interventions are held at 0, so ``B`` is inert); ``E`` is
zero except for the single context loading that drives the scenario. No value
here is clinically validated, and no named patient, instrument, or population
is implied. Thresholds are the classifier's synthetic defaults.

Some scenarios legitimately activate more than one class (e.g. a domain that
shoots up and stays high is both deteriorating and non-responding). Each test
asserts the *mandated* class and action for its regime and, where the mandate
requires it, the absence of ``DET``; it does not over-constrain benign
coexisting classes, matching the frozen G3-O1 semantics.
"""

from __future__ import annotations

import pytest

from dynpsy.exceptions import OffTrackProbeError
from dynpsy.m2.types import Matrix, Vector
from dynpsy.oracle import (
    OffTrackAction,
    OffTrackClass,
    OffTrackProbe,
    probe_offtrack,
)

# --------------------------------------------------------------------------- #
# Synthetic M2-core scenario fixtures                                          #
# --------------------------------------------------------------------------- #

NSTEPS = 15  # 15 steps -> 16 states, well past baseline_window + min_response_window

# Structurally valid, inert B (free entries strictly negative; u is held at 0).
_B: Matrix = (
    (-0.10, 0.0, -0.10),  # T: B_11 (Psy), B_13 (Pharm)
    (0.0, 0.0, -0.10),  # A: B_23 (Pharm)
    (0.0, -0.10, 0.0),  # D: B_32 (Sleep)
    (-0.10, 0.0, 0.0),  # V: B_41 (Psy)
    (0.0, 0.0, 0.0),  # F: fully frozen
)

_ZERO_U: Vector = (0.0, 0.0, 0.0)
_ZERO_C: Vector = (0.0, 0.0, 0.0)
_U_SEQUENCE: tuple[Vector, ...] = tuple(_ZERO_U for _ in range(NSTEPS))


def _diag_M(aT: float, aA: float, aD: float, aV: float, aF: float) -> Matrix:
    """Diagonal, structurally valid ``M`` (free off-diagonal couplings set to 0.0)."""
    return (
        (aT, 0.0, 0.0, 0.0, 0.0),
        (0.0, aA, 0.0, 0.0, 0.0),
        (0.0, 0.0, aD, 0.0, 0.0),
        (0.0, 0.0, 0.0, aV, 0.0),
        (0.0, 0.0, 0.0, 0.0, aF),
    )


def _E(loadings: dict[tuple[int, int], float]) -> Matrix:
    """Build a (5, 3) context matrix that is zero except at the given ``(row, col)``."""
    grid = [[0.0, 0.0, 0.0] for _ in range(5)]
    for (row, col), value in loadings.items():
        grid[row][col] = value
    return tuple(tuple(r) for r in grid)


def _const_c(c: Vector) -> tuple[Vector, ...]:
    return tuple(c for _ in range(NSTEPS))


def _probe(M: Matrix, E: Matrix, x0: Vector, c_sequence: tuple[Vector, ...]) -> OffTrackProbe:
    return probe_offtrack(M, _B, E, x0, _U_SEQUENCE, c_sequence)


# S1: all domains start elevated and decay autonomously to a low, favourable
# level (u = c = 0). Adequate improvement -> A0.
def _s1_improvement() -> OffTrackProbe:
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.7),
        _E({}),
        (0.80, 0.80, 0.80, 0.80, 0.75),
        _const_c(_ZERO_C),
    )


# S2: a single domain (A) is driven by a sustained positive context toward a
# high fixed point while the others decay. Sustained deterioration -> DET/A3.
def _s2_deterioration() -> OffTrackProbe:
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.7),
        _E({(1, 0): 0.30}),  # context S loads onto A only
        (0.40, 0.40, 0.40, 0.40, 0.40),
        _const_c((1.0, 0.0, 0.0)),
    )


# S3: a one-step context pulse on A produces an isolated spike that decays back
# below threshold in one step (run shorter than det_persistence). Transient
# worsening -> no DET / A0.
def _s3_transient() -> OffTrackProbe:
    c_seq = [_ZERO_C] * NSTEPS
    c_seq[5] = (1.0, 0.0, 0.0)
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.7),
        _E({(1, 0): 0.60}),  # strong, but applied for a single step
        (0.40, 0.40, 0.40, 0.40, 0.40),
        tuple(c_seq),
    )


# S4: two domains (T, A) are held at an unfavourable fixed point and never
# improve; the rest are favourable. Persistent insufficient response -> NRESP/A2.
def _s4_insufficient() -> OffTrackProbe:
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.7),
        _E({(0, 1): 0.195, (1, 1): 0.195}),  # context Caff holds T and A at 0.65
        (0.65, 0.65, 0.30, 0.30, 0.30),
        _const_c((0.0, 1.0, 0.0)),
    )


# S5: two domains (T, A) improve materially from baseline (so NRESP does not
# fire) but settle onto an unfavourable flat plateau at ~0.55. Plateau -> PLAT/A2.
def _s5_plateau() -> OffTrackProbe:
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.7),
        _E({(0, 0): 0.165, (1, 0): 0.165}),  # context S pulls T and A toward 0.55
        (0.72, 0.72, 0.30, 0.30, 0.30),
        _const_c((1.0, 0.0, 0.0)),
    )


# S6: symptom domains (T, A, D, V) recover well while F is held elevated and
# flat. Symptom improvement with inadequate functional recovery -> FUNC/A2.
def _s6_functional_dissociation() -> OffTrackProbe:
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.85),
        _E({(4, 0): 0.093}),  # context S holds F at 0.62; symptoms decay freely
        (0.70, 0.70, 0.70, 0.70, 0.62),
        _const_c((1.0, 0.0, 0.0)),
    )


# --------------------------------------------------------------------------- #
# S1–S6: the six mandated regimes, driven by the M2-core generator            #
# --------------------------------------------------------------------------- #


class TestDirectedRegimes:
    def test_s1_improvement_is_a0(self) -> None:
        probe = _s1_improvement()
        assert probe.trajectory.domain_admissible is True
        assert probe.result.active_classes == ()
        assert probe.result.action is OffTrackAction.A0

    def test_s2_deterioration_is_det_a3(self) -> None:
        probe = _s2_deterioration()
        result = probe.result
        assert OffTrackClass.DET in result.active_classes
        assert result.action is OffTrackAction.A3
        det = result.detection(OffTrackClass.DET)
        assert det.active is True
        assert "A" in det.contributing_domains
        assert det.episodes  # a non-empty deterioration episode is reported

    def test_s3_transient_worsening_has_no_det_and_is_a0(self) -> None:
        result = _s3_transient().result
        assert OffTrackClass.DET not in result.active_classes
        assert result.action is OffTrackAction.A0

    def test_s4_insufficient_response_is_nresp_a2(self) -> None:
        result = _s4_insufficient().result
        assert OffTrackClass.NRESP in result.active_classes
        assert OffTrackClass.DET not in result.active_classes
        assert result.action is OffTrackAction.A2

    def test_s5_unfavourable_plateau_is_plat_a2(self) -> None:
        result = _s5_plateau().result
        assert OffTrackClass.PLAT in result.active_classes
        assert OffTrackClass.NRESP not in result.active_classes
        assert OffTrackClass.DET not in result.active_classes
        assert result.action is OffTrackAction.A2

    def test_s6_functional_dissociation_is_func_a2(self) -> None:
        result = _s6_functional_dissociation().result
        assert OffTrackClass.FUNC in result.active_classes
        assert OffTrackClass.DET not in result.active_classes
        assert result.action is OffTrackAction.A2
        func = result.detection(OffTrackClass.FUNC)
        assert "F" in func.contributing_domains


# --------------------------------------------------------------------------- #
# Probe helper contract                                                        #
# --------------------------------------------------------------------------- #


class TestProbeHelper:
    def test_probe_returns_typed_bundle(self) -> None:
        probe = _s1_improvement()
        assert isinstance(probe, OffTrackProbe)
        # x0 plus one state per step.
        assert len(probe.trajectory.states) == NSTEPS + 1
        assert len(probe.result.detections) == 4

    def test_probe_is_deterministic(self) -> None:
        assert _s2_deterioration().result == _s2_deterioration().result

    def test_domain_violation_raises_probe_error(self) -> None:
        # A strong sustained context pushes A above 1.0 on the first step: the
        # M2-core reports a violation and the probe refuses to classify it.
        c_seq = _const_c((1.0, 0.0, 0.0))
        with pytest.raises(OffTrackProbeError):
            probe_offtrack(
                _diag_M(0.7, 0.7, 0.7, 0.7, 0.7),
                _B,
                _E({(1, 0): 0.50}),
                (0.90, 0.40, 0.40, 0.40, 0.40),
                _U_SEQUENCE,
                c_seq,
            )
