"""Matched-load comparison of the two arms on episode-level operating curves.

Aggregates the per-case episode scores produced by
``dynpsy.experiments.g3_gain_operating`` into an operating curve per arm, and
compares the arms only where both are non-saturated and their false-alert ranges
overlap. Uncertainty comes from a case-level bootstrap: each resample recomputes
both full curves from precomputed per-case counts and re-interpolates at the
fixed matched loads, so the interval reflects sampling of trajectories rather
than of a single fixed threshold.

The whole analysis is run twice per cell — on the full sample and excluding
trajectories that spend at least 10% of days on a ``[0,1]`` boundary. The second
run is a diagnostic on the boundary artefact, not a redefinition of the target
population.

Nothing here changes the model, the filter, the battery, the four clinical
rules, the oracle, or the comparator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dynpsy.experiments.g3_gain_operating import (
    DYNAMIC_OFFSETS,
    ROM_OFFSETS,
    SATURATION_FRACTION,
    OperatingCase,
    score_episodes,
)
from dynpsy.oracle.offtrack import OffTrackClass

_CLASSES: tuple[OffTrackClass, ...] = (
    OffTrackClass.DET,
    OffTrackClass.NRESP,
    OffTrackClass.PLAT,
    OffTrackClass.FUNC,
)
_DAYS_PER_MONTH = 30.0

#: Number of matched, non-saturated operating loads compared per class.
N_MATCHED_POINTS = 3


@dataclass(frozen=True)
class ScoreTable:
    """Per-case episode counts for one arm, one offset, one class."""

    episodes: np.ndarray
    detected: np.ndarray
    false_alerts: np.ndarray
    alerted_instants: np.ndarray


def build_score_tables(
    cases: list[OperatingCase],
) -> dict[str, dict[float, dict[str, ScoreTable]]]:
    """Precompute per-case counts so the bootstrap only sums cached arrays."""
    tables: dict[str, dict[float, dict[str, ScoreTable]]] = {"dynamic": {}, "rom": {}}
    for arm, offsets in (("dynamic", DYNAMIC_OFFSETS), ("rom", ROM_OFFSETS)):
        for offset in offsets:
            per_class: dict[str, ScoreTable] = {}
            for offtrack_class in _CLASSES:
                episodes = np.zeros(len(cases))
                detected = np.zeros(len(cases))
                false_alerts = np.zeros(len(cases))
                instants = np.zeros(len(cases))
                for index, case in enumerate(cases):
                    flags = (
                        case.dynamic_flags[offset]
                        if arm == "dynamic"
                        else case.rom_flags[offset]
                    )
                    case_episodes = case.episodes[offtrack_class.value]
                    hits, falses, _ = score_episodes(flags, case_episodes, offtrack_class)
                    episodes[index] = len(case_episodes)
                    detected[index] = hits
                    false_alerts[index] = falses
                    instants[index] = sum(
                        1 for day in flags if offtrack_class in flags[day]
                    )
                per_class[offtrack_class.value] = ScoreTable(
                    episodes=episodes,
                    detected=detected,
                    false_alerts=false_alerts,
                    alerted_instants=instants,
                )
            tables[arm][offset] = per_class
    return tables


def _curve(
    tables: dict[str, dict[float, dict[str, ScoreTable]]],
    arm: str,
    offtrack_class: OffTrackClass,
    indices: np.ndarray,
    n_decision_days: int,
    drop_saturated: bool = True,
) -> list[tuple[float, float]]:
    """``(false alerts per 100 patient-months, sensitivity)`` points for one arm."""
    offsets = DYNAMIC_OFFSETS if arm == "dynamic" else ROM_OFFSETS
    n_cases = indices.size
    patient_months = n_cases * n_decision_days / _DAYS_PER_MONTH
    points: list[tuple[float, float]] = []
    for offset in offsets:
        table = tables[arm][offset][offtrack_class.value]
        total_episodes = table.episodes[indices].sum()
        if total_episodes <= 0:
            continue
        instant_fraction = table.alerted_instants[indices].sum() / (
            n_cases * n_decision_days
        )
        if drop_saturated and instant_fraction > SATURATION_FRACTION:
            continue
        sensitivity = table.detected[indices].sum() / total_episodes
        load = table.false_alerts[indices].sum() / patient_months * 100.0
        points.append((float(load), float(sensitivity)))
    points.sort()
    return points


def _interpolate(points: list[tuple[float, float]], target: float) -> float | None:
    """Sensitivity at ``target`` load, or ``None`` outside the achievable range."""
    if not points:
        return None
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    if target < xs[0] or target > xs[-1]:
        return None
    return float(np.interp(target, xs, ys))


def compare_class(
    tables: dict[str, dict[float, dict[str, ScoreTable]]],
    offtrack_class: OffTrackClass,
    n_cases: int,
    n_decision_days: int,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, object]:
    """Compare both arms for one class at matched, non-saturated alert loads."""
    all_indices = np.arange(n_cases)
    dynamic_curve = _curve(tables, "dynamic", offtrack_class, all_indices, n_decision_days)
    rom_curve = _curve(tables, "rom", offtrack_class, all_indices, n_decision_days)

    result: dict[str, object] = {
        "dynamic_curve": dynamic_curve,
        "rom_curve": rom_curve,
    }
    if len(dynamic_curve) < 2 or len(rom_curve) < 2:
        result["matched_points"] = []
        result["note"] = "insufficient non-saturated operating points in one or both arms"
        return result

    low = max(dynamic_curve[0][0], rom_curve[0][0])
    high = min(dynamic_curve[-1][0], rom_curve[-1][0])
    if not high > low:
        result["matched_points"] = []
        result["note"] = "no overlapping non-saturated false-alert range"
        return result

    targets = [
        low + (high - low) * fraction
        for fraction in np.linspace(0.25, 0.75, N_MATCHED_POINTS)
    ]

    rng = np.random.default_rng(seed)
    resamples = rng.integers(0, n_cases, (bootstrap_resamples, n_cases))
    draws: dict[float, list[float]] = {target: [] for target in targets}
    for row in resamples:
        boot_dynamic = _curve(tables, "dynamic", offtrack_class, row, n_decision_days)
        boot_rom = _curve(tables, "rom", offtrack_class, row, n_decision_days)
        for target in targets:
            a = _interpolate(boot_dynamic, target)
            b = _interpolate(boot_rom, target)
            if a is not None and b is not None:
                draws[target].append(a - b)

    matched: list[dict[str, object]] = []
    for target in targets:
        dynamic_sensitivity = _interpolate(dynamic_curve, target)
        rom_sensitivity = _interpolate(rom_curve, target)
        sample = draws[target]
        matched.append(
            {
                "false_alerts_per_100_patient_months": target,
                "sensitivity_dynamic": dynamic_sensitivity,
                "sensitivity_rom": rom_sensitivity,
                "difference": (
                    None
                    if dynamic_sensitivity is None or rom_sensitivity is None
                    else dynamic_sensitivity - rom_sensitivity
                ),
                "ci_low": float(np.quantile(sample, 0.025)) if sample else None,
                "ci_high": float(np.quantile(sample, 0.975)) if sample else None,
                "n_bootstrap": len(sample),
            }
        )
    result["matched_points"] = matched
    return result


def analyse_cases(
    cases: list[OperatingCase],
    n_decision_days: int,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, object]:
    """Full per-class matched-load comparison for one sample of cases."""
    tables = build_score_tables(cases)
    return {
        offtrack_class.value: compare_class(
            tables,
            offtrack_class,
            len(cases),
            n_decision_days,
            bootstrap_resamples,
            seed + 7919 * (index + 1),
        )
        for index, offtrack_class in enumerate(_CLASSES)
    }


def boundary_report(cases: list[OperatingCase]) -> dict[str, object]:
    """Boundary occupancy of a sample, plus class prevalence split by dominance."""
    at_min = np.asarray([case.boundary.at_min for case in cases])
    at_max = np.asarray([case.boundary.at_max for case in cases])
    dominated = np.asarray(
        [case.boundary.is_boundary_dominated for case in cases], dtype=bool
    )

    prevalence: dict[str, dict[str, float | None]] = {}
    for offtrack_class in _CLASSES:
        has_episode = np.asarray(
            [bool(case.episodes[offtrack_class.value]) for case in cases]
        )
        prevalence[offtrack_class.value] = {
            "boundary_dominated": (
                float(has_episode[dominated].mean()) if dominated.any() else None
            ),
            "not_boundary_dominated": (
                float(has_episode[~dominated].mean()) if (~dominated).any() else None
            ),
        }

    return {
        "fraction_at_zero_by_domain": [float(v) for v in at_min.mean(axis=0)],
        "fraction_at_one_by_domain": [float(v) for v in at_max.mean(axis=0)],
        "fraction_boundary_dominated_trajectories": float(dominated.mean()),
        "class_prevalence_by_boundary_dominance": prevalence,
    }
