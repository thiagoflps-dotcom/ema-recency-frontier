"""Simple synthetic MBC/ROM comparator over true latent states (Gate 3, G3-O3).

A deliberately minimal Measurement-Based Care / Response-Outcome-Monitoring
(MBC/ROM) rule, provided *only* as a contrast baseline for the off-track
oracle (G3-O1/G3-O2). Like clinical ROM, it reduces the state to a single
aggregate severity score and bands the baseline-to-current relative change
into response / partial-response / deterioration. Unlike the off-track oracle
it has no per-domain classes, no persistence logic, and no notion of
symptom-function dissociation — that loss of resolution is exactly what makes
it a useful comparator.

The rule is applied *directly to the true latent states* ``X`` (shape
``n_times x 5``, canonical order ``[T, A, D, V, F]``, entries in ``[0,1]``,
larger = worse), the same input the off-track oracle consumes. It uses **no
dynamic model, no state estimator, no observation model, no ordinal channel,
no missingness handling, no posterior, and no automatic threshold tuning**
(G3-O3 constraints). The aggregate severity is the unweighted mean of the five
domains, so every domain contributes directly and equally.

Bands (priority ``deterioration > response > partial``): with baseline
severity ``s_base`` (mean aggregate over the first ``baseline_window`` rows),
current severity ``s_cur`` (mean aggregate over the last ``final_window``
rows), and relative change ``r = (s_base - s_cur) / s_base`` (positive =
improvement):

- ``r <= -deterioration_fraction`` -> ``DETERIORATION`` -> ``A3``;
- ``r >= response_fraction`` -> ``RESPONSE`` -> ``A0``;
- otherwise -> ``PARTIAL_RESPONSE`` -> ``A2``.

The resulting action reuses ``OffTrackAction`` purely so the two rules can be
contrasted on the same ``A0``/``A2``/``A3`` scale. Both fractions and window
sizes are synthetic design parameters (``MbcRomConfig``) and are **not**
clinically validated. This module makes no clinical claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from dynpsy.exceptions import MbcRomConfigError, MbcRomInputError
from dynpsy.m2.types import STATE_DIM, STATE_DOMAIN_MAX, STATE_DOMAIN_MIN, Vector
from dynpsy.m2.validation import validate_unit_interval, validate_vector_dim
from dynpsy.observation.validation import validate_finite_vector
from dynpsy.oracle.offtrack import OffTrackAction

_SEVERITY_EPS = 1e-12


class RomClass(Enum):
    """The three frozen MBC/ROM bands of the simple comparator."""

    RESPONSE = "RESPONSE"
    PARTIAL_RESPONSE = "PARTIAL_RESPONSE"
    DETERIORATION = "DETERIORATION"


@dataclass(frozen=True)
class MbcRomConfig:
    """Synthetic, explicit thresholds for the simple MBC/ROM comparator.

    Every field is a synthetic design parameter — **not** a clinically
    validated cut-off. Defaults are internal synthetic choices for G3-O3
    (a 50% relative reduction for response, a 20% relative rise for
    deterioration).

    Attributes:
        baseline_window: Number of leading rows whose mean aggregate severity
            defines the baseline severity.
        final_window: Number of trailing rows whose mean aggregate severity
            defines the current severity.
        response_fraction: Minimum relative reduction in aggregate severity
            (baseline to current) counted as a response.
        deterioration_fraction: Minimum relative rise in aggregate severity
            (baseline to current) counted as a deterioration.
    """

    baseline_window: int = 3
    final_window: int = 3
    response_fraction: float = 0.50
    deterioration_fraction: float = 0.20

    def __post_init__(self) -> None:
        _validate_config(self)


@dataclass(frozen=True)
class MbcRomResult:
    """Typed result of applying the simple MBC/ROM comparator to a trajectory.

    Attributes:
        rom_class: The MBC/ROM band that fired.
        action: The resulting supervisory action (``A0``/``A2``/``A3``),
            reusing ``OffTrackAction`` for direct comparison with the oracle.
        baseline_severity: Mean aggregate severity over the baseline window.
        final_severity: Mean aggregate severity over the final window.
        relative_change: ``(baseline_severity - final_severity) /
            baseline_severity`` (positive = improvement); defined via a small
            epsilon guard when the baseline severity is (near) zero.
        rule: Short description of the satisfied band.
    """

    rom_class: RomClass
    action: OffTrackAction
    baseline_severity: float
    final_severity: float
    relative_change: float
    rule: str


def _validate_config(config: MbcRomConfig) -> None:
    """Raise ``MbcRomConfigError`` if any configured value is internally incoherent."""
    positive_int_fields = (
        ("baseline_window", config.baseline_window),
        ("final_window", config.final_window),
    )
    for name, int_value in positive_int_fields:
        if int_value < 1:
            raise MbcRomConfigError(name, int_value, "must be a positive integer")

    positive_float_fields = (
        ("response_fraction", config.response_fraction),
        ("deterioration_fraction", config.deterioration_fraction),
    )
    for name, float_value in positive_float_fields:
        if math.isnan(float_value) or math.isinf(float_value):
            raise MbcRomConfigError(name, float_value, "must be finite")
        if not float_value > 0.0:
            raise MbcRomConfigError(name, float_value, "must be positive")


def _validate_matrix(X: tuple[Vector, ...], config: MbcRomConfig) -> None:
    """Validate shape, finiteness, and ``[0,1]`` domain of the latent-state matrix.

    Reuses the existing per-row detectors (``DimensionError``,
    ``NonFiniteInputError``, ``DomainError``); an empty matrix or one with
    fewer rows than ``baseline_window`` raises ``MbcRomInputError``. No value
    is padded, truncated, clipped, or corrected.
    """
    n_times = len(X)
    if n_times == 0:
        raise MbcRomInputError("X has no rows; at least one time step is required")
    if n_times < config.baseline_window:
        raise MbcRomInputError(
            f"X has {n_times} rows, fewer than baseline_window={config.baseline_window}"
        )
    for t, row in enumerate(X):
        validate_vector_dim(f"X[{t}]", row, STATE_DIM)
        validate_finite_vector(f"X[{t}]", row)
        validate_unit_interval(f"X[{t}]", row, STATE_DOMAIN_MIN, STATE_DOMAIN_MAX)


def _aggregate_severity(row: Vector) -> float:
    """Unweighted mean severity over the five domains (larger = worse)."""
    return sum(row) / STATE_DIM


def classify_mbc_rom(
    X: tuple[Vector, ...],
    config: MbcRomConfig | None = None,
) -> MbcRomResult:
    """Classify a true latent-state trajectory with the simple MBC/ROM comparator.

    The comparator reduces each state to an aggregate severity (unweighted mean
    of the five domains) and bands the baseline-to-current relative change into
    ``RESPONSE`` / ``PARTIAL_RESPONSE`` / ``DETERIORATION`` with the resulting
    action ``A0`` / ``A2`` / ``A3``. It is applied directly to the true latent
    states and uses no dynamic model, estimator, observation model, posterior,
    or automatic threshold tuning. All thresholds are synthetic
    (``MbcRomConfig``) and are **not** clinically validated.

    Args:
        X: Latent states, shape ``n_times x 5``, canonical order
            ``[T, A, D, V, F]``, every entry in ``[0,1]`` (larger = worse).
        config: Synthetic comparator configuration; defaults to
            ``MbcRomConfig()`` when omitted.

    Returns:
        An ``MbcRomResult`` with the fired band, the resolved action, the
        baseline and final aggregate severities, the relative change, and a
        short rule description.

    Raises:
        MbcRomInputError: If ``X`` is empty or has fewer rows than ``baseline_window``.
        DimensionError: If any row of ``X`` does not have length 5.
        NonFiniteInputError: If any entry of ``X`` is NaN or infinite.
        DomainError: If any entry of ``X`` falls outside ``[0,1]``.
        MbcRomConfigError: If ``config`` is internally incoherent.
    """
    resolved_config = MbcRomConfig() if config is None else config
    _validate_matrix(X, resolved_config)

    n_times = len(X)
    baseline_rows = X[: resolved_config.baseline_window]
    final_start = max(0, n_times - resolved_config.final_window)
    final_rows = X[final_start:]

    baseline_severity = sum(_aggregate_severity(row) for row in baseline_rows) / len(baseline_rows)
    final_severity = sum(_aggregate_severity(row) for row in final_rows) / len(final_rows)

    delta = baseline_severity - final_severity
    if baseline_severity > _SEVERITY_EPS:
        relative_change = delta / baseline_severity
    elif final_severity <= _SEVERITY_EPS:
        # Already-well baseline that stays well: treat as a full response.
        relative_change = 1.0
    else:
        # Rising from a (near-)zero baseline: unbounded relative worsening.
        relative_change = delta / _SEVERITY_EPS

    if relative_change <= -resolved_config.deterioration_fraction:
        rom_class = RomClass.DETERIORATION
        action = OffTrackAction.A3
        rule = "aggregate severity rose by >= deterioration_fraction vs baseline"
    elif relative_change >= resolved_config.response_fraction:
        rom_class = RomClass.RESPONSE
        action = OffTrackAction.A0
        rule = "aggregate severity fell by >= response_fraction vs baseline"
    else:
        rom_class = RomClass.PARTIAL_RESPONSE
        action = OffTrackAction.A2
        rule = "aggregate severity change between deterioration and response bands"

    return MbcRomResult(
        rom_class=rom_class,
        action=action,
        baseline_severity=baseline_severity,
        final_severity=final_severity,
        relative_change=relative_change,
        rule=rule,
    )
