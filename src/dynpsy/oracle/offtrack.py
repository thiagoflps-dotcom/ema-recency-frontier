"""Deterministic off-track oracle classifier over true latent states (Gate 3, G3-O1).

Classifies a latent-state trajectory ``X`` (shape ``n_times x 5``, canonical
order ``[T, A, D, V, F]``, values in ``[0,1]`` with a larger value always
meaning greater severity or impairment) into a fixed, frozen set of
"off-track" classes and a resulting supervisory action. The classifier is
applied *directly to the true latent states* — it is an oracle. It is not an
estimator, filter, or observation model: no ``M``/``B``/``E`` is used, no
posterior is computed, no missingness is handled, and no observation channel
is touched. It is external to the trajectory generator and never modifies the
M2-core.

Implemented classes (semantics frozen by the G3-O1 task):

- ``DET`` — sustained deterioration: sufficient, persistent worsening in one
  domain, or simultaneous smaller worsenings persisting across several
  domains; isolated and transient worsening is rejected. ``DET`` -> action
  ``A3``.
- ``NRESP`` — persistent insufficient response: after ``t0`` and a minimum
  window, fewer than the minimum number of baseline-elevated domains show
  minimal improvement, and at least one remains unfavourable. Before the
  window it is *not yet evaluable*.
- ``PLAT`` — unfavourable plateau: after a minimum window, an unfavourable
  mean level, a near-zero slope, and no relevant improvement within the
  window — distinguished from slow improvement (negative slope) and from
  active worsening (positive slope).
- ``FUNC`` — inadequate functional recovery: sufficient improvement in the
  minimum number of symptom domains among ``T, A, D, V`` while ``F`` stays
  elevated and improves less than the minimum (or worsens).

Action resolution (priority ``A3 > A2 > A0``): ``DET`` active -> ``A3``; any of
``NRESP``/``PLAT``/``FUNC`` active without ``DET`` -> ``A2``; no class active
-> ``A0``. Classes may coexist.

All thresholds, windows, persistences, and minimum-domain counts are
synthetic, explicit, and configurable via ``OffTrackConfig``. **None of them
is clinically validated.** This module makes no clinical claim; it is a
mathematical labelling of synthetic trajectories.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from dynpsy.exceptions import OffTrackConfigError, OffTrackInputError
from dynpsy.m2.types import STATE_DIM, STATE_DOMAIN_MAX, STATE_DOMAIN_MIN, STATE_LABELS, Vector
from dynpsy.m2.validation import validate_unit_interval, validate_vector_dim
from dynpsy.observation.validation import validate_finite_vector

# Canonical domain indices (D12, D13): x_t = [T, A, D, V, F].
_SYMPTOM_INDICES: tuple[int, ...] = (0, 1, 2, 3)  # T, A, D, V
_F_INDEX = 4


class OffTrackClass(Enum):
    """The four frozen off-track classes implemented by G3-O1."""

    DET = "DET"
    NRESP = "NRESP"
    PLAT = "PLAT"
    FUNC = "FUNC"


class OffTrackAction(Enum):
    """Supervisory action resulting from the active classes (priority A3 > A2 > A0)."""

    A0 = "A0"
    A2 = "A2"
    A3 = "A3"


# Fixed evaluation order of the classes, used for deterministic iteration and
# for the ordering of ``OffTrackResult.detections``.
_CLASS_ORDER: tuple[OffTrackClass, ...] = (
    OffTrackClass.DET,
    OffTrackClass.NRESP,
    OffTrackClass.PLAT,
    OffTrackClass.FUNC,
)


@dataclass(frozen=True)
class OffTrackConfig:
    """Synthetic, explicit, configurable thresholds for the off-track oracle.

    Every field is a synthetic design parameter — **not** a clinically
    validated cut-off. Defaults are internal synthetic choices for G3-O1.

    Attributes:
        baseline_window: Number of leading rows whose per-domain mean defines
            the baseline level. Also fixes ``t0 = baseline_window`` (the first
            post-baseline index).
        final_window: Number of trailing rows whose per-domain mean defines
            the "current" level used for improvement comparisons.
        min_response_window: Minimum number of post-``t0`` rows required before
            ``NRESP``, ``PLAT``, and ``FUNC`` can be evaluated; with fewer, they
            are reported as not yet evaluable.
        elevated_threshold: A domain level ``>= elevated_threshold`` is
            "elevated" / "unfavourable".
        min_improvement: Minimum drop (baseline minus current) counted as a
            minimal improvement in a domain.
        det_domain_worsening: Worsening (level minus baseline) that, sustained,
            qualifies a single domain for ``DET``.
        det_multi_worsening: Smaller worsening that, simultaneous and sustained
            across ``det_multi_domains`` domains, qualifies for ``DET``.
        det_multi_domains: Minimum number of simultaneously, persistently
            worsening domains for the multi-domain ``DET`` rule.
        det_persistence: Minimum number of consecutive rows a worsening must
            persist to count as sustained (rejecting transient spikes).
        nresp_min_domains: Minimum number of baseline-elevated domains that
            must show minimal improvement; fewer improving triggers ``NRESP``.
        plat_slope_tol: Maximum absolute per-step slope treated as near zero.
        plat_level: Minimum mean level over the evaluation window treated as an
            unfavourable plateau level.
        func_min_symptom_domains: Minimum number of symptom domains among
            ``T, A, D, V`` that must improve sufficiently for the ``FUNC``
            precondition.
        func_symptom_improvement: Minimum drop counted as sufficient symptom
            improvement for ``FUNC``.
        func_f_elevated: Minimum final ``F`` level for ``F`` to count as
            remaining elevated.
        func_f_min_improvement: Minimum ``F`` improvement; ``F`` improving less
            than this (or worsening) is inadequate functional recovery.
    """

    baseline_window: int = 3
    final_window: int = 3
    min_response_window: int = 3
    elevated_threshold: float = 0.5
    min_improvement: float = 0.10
    det_domain_worsening: float = 0.20
    det_multi_worsening: float = 0.10
    det_multi_domains: int = 2
    det_persistence: int = 3
    nresp_min_domains: int = 2
    plat_slope_tol: float = 0.02
    plat_level: float = 0.5
    func_min_symptom_domains: int = 2
    func_symptom_improvement: float = 0.10
    func_f_elevated: float = 0.5
    func_f_min_improvement: float = 0.10

    def __post_init__(self) -> None:
        _validate_config(self)


@dataclass(frozen=True)
class ClassDetection:
    """Per-class outcome of the off-track classifier.

    Attributes:
        offtrack_class: Which class this detection describes.
        active: Whether the class fired.
        evaluable: Whether the class could be evaluated at all. ``DET`` is
            always evaluable; ``NRESP``/``PLAT``/``FUNC`` are not evaluable when
            the post-``t0`` window is shorter than ``min_response_window``. A
            non-evaluable class is never ``active``.
        contributing_domains: Domain labels (subset of ``[T, A, D, V, F]``) that
            drove the detection; empty when inactive.
        episodes: Inclusive ``(start, end)`` row-index intervals of the
            supporting episodes; empty when inactive.
        rule: Short description of the satisfied rule, or of why the class was
            not evaluated / did not fire.
    """

    offtrack_class: OffTrackClass
    active: bool
    evaluable: bool
    contributing_domains: tuple[str, ...]
    episodes: tuple[tuple[int, int], ...]
    rule: str


@dataclass(frozen=True)
class OffTrackResult:
    """Full typed result of classifying one latent-state trajectory.

    Attributes:
        active_classes: The classes that fired, in fixed class order.
        action: The resolved supervisory action (``A3 > A2 > A0``).
        detections: One ``ClassDetection`` per class, in fixed class order.
        not_evaluable: The classes that could not yet be evaluated.
    """

    active_classes: tuple[OffTrackClass, ...]
    action: OffTrackAction
    detections: tuple[ClassDetection, ...]
    not_evaluable: tuple[OffTrackClass, ...] = ()

    def detection(self, offtrack_class: OffTrackClass) -> ClassDetection:
        """Return the ``ClassDetection`` for ``offtrack_class``."""
        for detection in self.detections:
            if detection.offtrack_class is offtrack_class:
                return detection
        raise KeyError(offtrack_class)


def _validate_config(config: OffTrackConfig) -> None:
    """Raise ``OffTrackConfigError`` if any configured value is internally incoherent."""
    positive_int_fields = (
        ("baseline_window", config.baseline_window),
        ("final_window", config.final_window),
        ("min_response_window", config.min_response_window),
        ("det_persistence", config.det_persistence),
    )
    for name, int_value in positive_int_fields:
        if int_value < 1:
            raise OffTrackConfigError(name, int_value, "must be a positive integer")

    domain_count_fields = (
        ("det_multi_domains", config.det_multi_domains),
        ("nresp_min_domains", config.nresp_min_domains),
        ("func_min_symptom_domains", config.func_min_symptom_domains),
    )
    for name, count_value in domain_count_fields:
        if not 1 <= count_value <= STATE_DIM:
            raise OffTrackConfigError(name, count_value, f"must be in 1..{STATE_DIM}")

    float_fields = (
        ("elevated_threshold", config.elevated_threshold),
        ("min_improvement", config.min_improvement),
        ("det_domain_worsening", config.det_domain_worsening),
        ("det_multi_worsening", config.det_multi_worsening),
        ("plat_slope_tol", config.plat_slope_tol),
        ("plat_level", config.plat_level),
        ("func_symptom_improvement", config.func_symptom_improvement),
        ("func_f_elevated", config.func_f_elevated),
        ("func_f_min_improvement", config.func_f_min_improvement),
    )
    for name, float_value in float_fields:
        if math.isnan(float_value) or math.isinf(float_value):
            raise OffTrackConfigError(name, float_value, "must be finite")


def _validate_matrix(X: tuple[Vector, ...], config: OffTrackConfig) -> None:
    """Validate shape, finiteness, and ``[0,1]`` domain of the latent-state matrix.

    Structural, per-row failures reuse the existing detectors
    (``DimensionError``, ``NonFiniteInputError``, ``DomainError``); an empty
    matrix or one with fewer rows than ``baseline_window`` raises
    ``OffTrackInputError``. No value is padded, truncated, clipped, or
    corrected (D07, D17).
    """
    n_times = len(X)
    if n_times == 0:
        raise OffTrackInputError("X has no rows; at least one time step is required")
    if n_times < config.baseline_window:
        raise OffTrackInputError(
            f"X has {n_times} rows, fewer than baseline_window={config.baseline_window}"
        )
    for t, row in enumerate(X):
        validate_vector_dim(f"X[{t}]", row, STATE_DIM)
        validate_finite_vector(f"X[{t}]", row)
        validate_unit_interval(f"X[{t}]", row, STATE_DOMAIN_MIN, STATE_DOMAIN_MAX)


def _column(X: tuple[Vector, ...], d: int) -> tuple[float, ...]:
    """Return domain ``d`` as a column vector over time."""
    return tuple(row[d] for row in X)


def _mean(values: tuple[float, ...]) -> float:
    """Arithmetic mean of a non-empty sequence."""
    return sum(values) / len(values)


def _slope(values: tuple[float, ...]) -> float:
    """Least-squares slope of ``values`` against evenly spaced times ``0..m-1``.

    Requires ``len(values) >= 2`` (guaranteed by the evaluability gate). A
    positive slope means worsening over time; a negative slope means
    improvement.
    """
    m = len(values)
    mean_t = (m - 1) / 2.0
    mean_v = _mean(values)
    numerator = sum((t - mean_t) * (v - mean_v) for t, v in enumerate(values))
    denominator = sum((t - mean_t) ** 2 for t in range(m))
    return numerator / denominator


def _true_runs(mask: tuple[bool, ...]) -> tuple[tuple[int, int], ...]:
    """Return inclusive ``(start, end)`` intervals of maximal ``True`` runs in ``mask``."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return tuple(runs)


def _sustained_mask(mask: tuple[bool, ...], persistence: int) -> tuple[bool, ...]:
    """Per-row flag: ``True`` iff the row is inside a ``True`` run of length ``>= persistence``."""
    out = [False] * len(mask)
    for start, end in _true_runs(mask):
        if end - start + 1 >= persistence:
            for i in range(start, end + 1):
                out[i] = True
    return tuple(out)


def _merge_intervals(intervals: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Merge overlapping/adjacent inclusive intervals into a sorted, disjoint tuple."""
    if not intervals:
        return ()
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + 1:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _classify_det(
    X: tuple[Vector, ...],
    baseline: tuple[float, ...],
    config: OffTrackConfig,
) -> ClassDetection:
    """Detect sustained deterioration (``DET``) over the full trajectory.

    Two independent rules; either suffices:

    - single-domain: a domain worsens by ``>= det_domain_worsening`` relative to
      baseline for a run of at least ``det_persistence`` consecutive rows;
    - multi-domain: at some row, at least ``det_multi_domains`` domains are each
      inside a ``>= det_multi_worsening`` worsening run of at least
      ``det_persistence`` rows (persistent and simultaneous).

    Transient spikes (runs shorter than ``det_persistence``) and isolated minor
    worsening (a single sub-``det_domain_worsening`` domain) are rejected.
    """
    n_times = len(X)
    single_domains: list[int] = []
    single_intervals: list[tuple[int, int]] = []
    sustained_multi: list[tuple[bool, ...]] = []
    for d in range(STATE_DIM):
        worsening = tuple(X[t][d] - baseline[d] for t in range(n_times))
        single_mask = tuple(w >= config.det_domain_worsening for w in worsening)
        single_runs = [
            run
            for run in _true_runs(single_mask)
            if run[1] - run[0] + 1 >= config.det_persistence
        ]
        if single_runs:
            single_domains.append(d)
            single_intervals.extend(single_runs)
        multi_mask = tuple(w >= config.det_multi_worsening for w in worsening)
        sustained_multi.append(_sustained_mask(multi_mask, config.det_persistence))

    multi_domains: set[int] = set()
    multi_intervals: list[tuple[int, int]] = []
    multi_row_mask = [False] * n_times
    for t in range(n_times):
        active_here = [d for d in range(STATE_DIM) if sustained_multi[d][t]]
        if len(active_here) >= config.det_multi_domains:
            multi_row_mask[t] = True
            multi_domains.update(active_here)
    for start, end in _true_runs(tuple(multi_row_mask)):
        multi_intervals.append((start, end))

    single_fires = len(single_domains) > 0
    multi_fires = len(multi_intervals) > 0
    active = single_fires or multi_fires
    contributing = tuple(STATE_LABELS[d] for d in sorted(set(single_domains) | multi_domains))
    episodes = _merge_intervals(single_intervals + multi_intervals)

    if not active:
        rule = "no sustained single- or multi-domain deterioration"
    elif single_fires and multi_fires:
        rule = "sustained single-domain and simultaneous multi-domain worsening"
    elif single_fires:
        rule = "sustained single-domain worsening >= det_domain_worsening"
    else:
        rule = "simultaneous sustained worsening across >= det_multi_domains domains"

    return ClassDetection(
        offtrack_class=OffTrackClass.DET,
        active=active,
        evaluable=True,
        contributing_domains=contributing,
        episodes=episodes,
        rule=rule,
    )


def _classify_nresp(
    baseline: tuple[float, ...],
    final: tuple[float, ...],
    evaluable: bool,
    episode: tuple[int, int],
    config: OffTrackConfig,
) -> ClassDetection:
    """Detect persistent insufficient response (``NRESP``) relative to baseline.

    Among baseline-elevated domains, ``NRESP`` fires when fewer than
    ``nresp_min_domains`` show minimal improvement and at least one remains
    unfavourable. Not evaluable before the minimum post-``t0`` window.
    """
    if not evaluable:
        return ClassDetection(
            offtrack_class=OffTrackClass.NRESP,
            active=False,
            evaluable=False,
            contributing_domains=(),
            episodes=(),
            rule="not evaluable: post-t0 window shorter than min_response_window",
        )

    elevated = [d for d in range(STATE_DIM) if baseline[d] >= config.elevated_threshold]
    improving = [d for d in elevated if baseline[d] - final[d] >= config.min_improvement]
    still_unfavourable = [d for d in elevated if final[d] >= config.elevated_threshold]

    active = (
        len(elevated) >= 1
        and len(improving) < config.nresp_min_domains
        and len(still_unfavourable) >= 1
    )
    contributing = tuple(
        STATE_LABELS[d] for d in elevated if d not in improving and d in still_unfavourable
    ) if active else ()
    episodes = (episode,) if active else ()
    rule = (
        "fewer than nresp_min_domains elevated-baseline domains improved; "
        ">= 1 remains unfavourable"
        if active
        else "adequate response or no elevated-baseline domain remaining unfavourable"
    )
    return ClassDetection(
        offtrack_class=OffTrackClass.NRESP,
        active=active,
        evaluable=True,
        contributing_domains=contributing,
        episodes=episodes,
        rule=rule,
    )


def _classify_plat(
    eval_window: tuple[Vector, ...],
    evaluable: bool,
    episode: tuple[int, int],
    config: OffTrackConfig,
) -> ClassDetection:
    """Detect an unfavourable plateau (``PLAT``) over the evaluation window.

    A domain plateaus when, over the post-``t0`` window, its mean level is
    ``>= plat_level``, ``|slope| <= plat_slope_tol`` (distinguishing slow
    improvement and active worsening), and the internal early-to-late change is
    below ``min_improvement`` (no relevant improvement within the window). Not
    evaluable before the minimum post-``t0`` window.
    """
    if not evaluable:
        return ClassDetection(
            offtrack_class=OffTrackClass.PLAT,
            active=False,
            evaluable=False,
            contributing_domains=(),
            episodes=(),
            rule="not evaluable: post-t0 window shorter than min_response_window",
        )

    m = len(eval_window)
    w = min(config.final_window, m)
    plateau_domains: list[int] = []
    for d in range(STATE_DIM):
        column = _column(eval_window, d)
        mean_level = _mean(column)
        slope = _slope(column)
        internal_improvement = _mean(column[:w]) - _mean(column[m - w :])
        if (
            mean_level >= config.plat_level
            and abs(slope) <= config.plat_slope_tol
            and internal_improvement < config.min_improvement
        ):
            plateau_domains.append(d)

    active = len(plateau_domains) > 0
    contributing = tuple(STATE_LABELS[d] for d in plateau_domains)
    episodes = (episode,) if active else ()
    rule = (
        "unfavourable mean level, near-zero slope, no relevant improvement in window"
        if active
        else "no unfavourable flat domain (improving, favourable, or actively worsening)"
    )
    return ClassDetection(
        offtrack_class=OffTrackClass.PLAT,
        active=active,
        evaluable=True,
        contributing_domains=contributing,
        episodes=episodes,
        rule=rule,
    )


def _classify_func(
    baseline: tuple[float, ...],
    final: tuple[float, ...],
    evaluable: bool,
    episode: tuple[int, int],
    config: OffTrackConfig,
) -> ClassDetection:
    """Detect inadequate functional recovery (``FUNC``).

    Fires when at least ``func_min_symptom_domains`` of ``T, A, D, V`` improve
    by ``>= func_symptom_improvement`` while ``F`` remains elevated
    (``final_F >= func_f_elevated``) and improves by less than
    ``func_f_min_improvement`` (which includes worsening). Not evaluable before
    the minimum post-``t0`` window.
    """
    if not evaluable:
        return ClassDetection(
            offtrack_class=OffTrackClass.FUNC,
            active=False,
            evaluable=False,
            contributing_domains=(),
            episodes=(),
            rule="not evaluable: post-t0 window shorter than min_response_window",
        )

    improved_symptoms = [
        d
        for d in _SYMPTOM_INDICES
        if baseline[d] - final[d] >= config.func_symptom_improvement
    ]
    f_improvement = baseline[_F_INDEX] - final[_F_INDEX]
    f_inadequate = (
        final[_F_INDEX] >= config.func_f_elevated
        and f_improvement < config.func_f_min_improvement
    )
    active = len(improved_symptoms) >= config.func_min_symptom_domains and f_inadequate

    contributing = (
        tuple(STATE_LABELS[d] for d in improved_symptoms) + (STATE_LABELS[_F_INDEX],)
        if active
        else ()
    )
    episodes = (episode,) if active else ()
    rule = (
        "symptom improvement in >= func_min_symptom_domains while F stays elevated "
        "and improves less than the minimum"
        if active
        else "no inadequate functional recovery (F recovered or symptoms not improved)"
    )
    return ClassDetection(
        offtrack_class=OffTrackClass.FUNC,
        active=active,
        evaluable=True,
        contributing_domains=contributing,
        episodes=episodes,
        rule=rule,
    )


def _resolve_action(active_classes: tuple[OffTrackClass, ...]) -> OffTrackAction:
    """Resolve the action from the active classes with priority ``A3 > A2 > A0``."""
    if OffTrackClass.DET in active_classes:
        return OffTrackAction.A3
    if active_classes:
        return OffTrackAction.A2
    return OffTrackAction.A0


def classify_offtrack(
    X: tuple[Vector, ...],
    config: OffTrackConfig | None = None,
) -> OffTrackResult:
    """Classify a true latent-state trajectory into off-track classes and an action.

    The classifier is a deterministic oracle applied directly to the true
    latent states ``X``; it is not an estimator, filter, or observation model,
    and it never modifies the trajectory generator (M2-core). All thresholds
    are synthetic and configurable (``OffTrackConfig``) and are **not**
    clinically validated.

    Args:
        X: Latent states, shape ``n_times x 5``, canonical order
            ``[T, A, D, V, F]``, every entry in ``[0,1]`` (larger = worse).
        config: Synthetic classifier configuration; defaults to
            ``OffTrackConfig()`` when omitted.

    Returns:
        An ``OffTrackResult`` with the active classes, the resolved action, one
        ``ClassDetection`` per class (in fixed class order), and the classes not
        yet evaluable.

    Raises:
        OffTrackInputError: If ``X`` is empty or has fewer rows than
            ``baseline_window``.
        DimensionError: If any row of ``X`` does not have length 5.
        NonFiniteInputError: If any entry of ``X`` is NaN or infinite.
        DomainError: If any entry of ``X`` falls outside ``[0,1]``.
        OffTrackConfigError: If ``config`` is internally incoherent.
    """
    resolved_config = OffTrackConfig() if config is None else config
    _validate_matrix(X, resolved_config)

    n_times = len(X)
    t0 = resolved_config.baseline_window
    baseline = tuple(
        _mean(_column(X[: resolved_config.baseline_window], d)) for d in range(STATE_DIM)
    )
    final_start = max(0, n_times - resolved_config.final_window)
    final = tuple(_mean(_column(X[final_start:], d)) for d in range(STATE_DIM))

    eval_window = X[t0:]
    response_evaluable = len(eval_window) >= resolved_config.min_response_window
    episode = (t0, n_times - 1)

    detections = (
        _classify_det(X, baseline, resolved_config),
        _classify_nresp(baseline, final, response_evaluable, episode, resolved_config),
        _classify_plat(eval_window, response_evaluable, episode, resolved_config),
        _classify_func(baseline, final, response_evaluable, episode, resolved_config),
    )
    by_class = {detection.offtrack_class: detection for detection in detections}
    ordered_detections = tuple(by_class[cls] for cls in _CLASS_ORDER)

    active_classes = tuple(cls for cls in _CLASS_ORDER if by_class[cls].active)
    not_evaluable = tuple(cls for cls in _CLASS_ORDER if not by_class[cls].evaluable)
    action = _resolve_action(active_classes)

    return OffTrackResult(
        active_classes=active_classes,
        action=action,
        detections=ordered_detections,
        not_evaluable=not_evaluable,
    )
