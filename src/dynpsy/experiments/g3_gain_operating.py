"""Episode-level operating curves and boundary diagnostics (Gate 3 gain correction).

Corrects three validity threats in the first pass of the incremental-gain
experiment, without changing the model, the filter, the battery, the clinical
rules, the oracle, the comparator, the noise grid, or the MCAR levels:

1. **Alert-regime saturation.** The first pass scored every decision day
   independently, at an operating point where ~80% of instants carried an alert.
   Scoring here is per *episode*: each oracle episode can be credited at most one
   true detection, and a refractory window suppresses redundant alerts about the
   same episode. Instead of a single invented "ideal" alert rate, each arm is
   traced over an operating curve of sensitivity against false alerts per 100
   patient-months, and the arms are compared only at matched, **non-saturated**
   alert loads.

2. **No common operating knob.** The comparator already had a ``strictness``
   offset. The dynamic arm gets an exactly analogous one: a scalar shift applied
   to the *existing configuration surface* of the frozen off-track classifier
   (``OffTrackConfig``). The classifier code, its four rules, and their semantics
   are untouched — only the operating point moves, which is what a matched-load
   comparison requires. Ground truth always uses the unshifted default config.

3. **Boundary artefacts.** ``[0,1]`` truncation piles probability mass on the
   boundaries, especially for ``F`` (SYN-001 maps the upper corner to 1.24). Each
   cell reports boundary occupancy, and the whole analysis is repeated excluding
   trajectories that spend at least 10% of days on a boundary. That exclusion is
   a **diagnostic**, never a redefinition of the target population.

Definitions used throughout:

- *Episode* — a maximal run of consecutive decision days on which the oracle,
  applied to the true latent prefix with the default config, reports the class
  as active. Its start is the first day of the run.
- *Refractory window* — after a counted alert for a class, further alerts for
  that class are suppressed for ``refractory_days`` days. An episode can be
  credited at most once.
- *True detection* — a counted alert falling inside an as-yet-uncredited episode.
- *False alert* — a counted alert falling outside every episode of that class.

Every threshold here is a synthetic engineering parameter; none is clinically
validated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from dynpsy.experiments.g3_gain_inference import (
    ParticleFilterConfig,
    RomMultidomainConfig,
    rom_multidomain_flags,
    run_particle_filter,
)
from dynpsy.experiments.g3_gain_simulation import (
    MissingnessSpec,
    ProcessNoiseSpec,
    sample_battery_observations,
    simulate_latent_trajectory,
)
from dynpsy.experiments.synthetic_design import SYN_001_B, SYN_001_E, SYN_001_M
from dynpsy.m2.types import STATE_DIM, STATE_DOMAIN_MAX, STATE_DOMAIN_MIN, Vector
from dynpsy.observation.fixtures import SYN_OBS_BATTERY_5D
from dynpsy.oracle.offtrack import OffTrackClass, OffTrackConfig, classify_offtrack

_CLASSES: tuple[OffTrackClass, ...] = (
    OffTrackClass.DET,
    OffTrackClass.NRESP,
    OffTrackClass.PLAT,
    OffTrackClass.FUNC,
)
_DAYS_PER_MONTH = 30.0

#: Refractory window, in days, applied identically to both arms.
REFRACTORY_DAYS = 14

#: Fraction of days on a boundary above which a trajectory counts as
#: boundary-dominated for the diagnostic split.
BOUNDARY_DOMINANCE_FRACTION = 0.10

#: An operating point is saturated (and excluded) when more than this fraction
#: of patients, or of decision instants, carries an alert.
SATURATION_FRACTION = 0.50

#: Operating grids: scalar offsets applied to each arm's own configuration.
DYNAMIC_OFFSETS: tuple[float, ...] = (-0.05, 0.0, 0.05, 0.10, 0.15, 0.22, 0.30, 0.40)
ROM_OFFSETS: tuple[float, ...] = (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def shifted_offtrack_config(offset: float) -> OffTrackConfig:
    """Return the frozen off-track config with every trigger shifted by ``offset``.

    Larger ``offset`` makes every rule harder to satisfy, so the alert count is
    monotone non-increasing. This moves the *operating point* only: no rule,
    formula, or class semantics in ``dynpsy.oracle.offtrack`` is modified, and
    the oracle ground truth always uses ``OffTrackConfig()`` unshifted.
    """
    base = OffTrackConfig()
    return replace(
        base,
        elevated_threshold=base.elevated_threshold + offset,
        min_improvement=base.min_improvement - offset,
        det_domain_worsening=base.det_domain_worsening + offset,
        det_multi_worsening=base.det_multi_worsening + offset,
        plat_level=base.plat_level + offset,
        func_symptom_improvement=base.func_symptom_improvement + offset,
        func_f_elevated=base.func_f_elevated + offset,
        func_f_min_improvement=base.func_f_min_improvement - offset,
    )


@dataclass(frozen=True)
class BoundaryStats:
    """Boundary occupancy of one simulated trajectory.

    Attributes:
        at_min: Fraction of state entries exactly at 0, per domain.
        at_max: Fraction of state entries exactly at 1, per domain.
        boundary_day_fraction: Fraction of days with any component on a boundary.
    """

    at_min: tuple[float, ...]
    at_max: tuple[float, ...]
    boundary_day_fraction: float

    @property
    def is_boundary_dominated(self) -> bool:
        """Whether the trajectory spends at least 10% of days on a boundary."""
        return self.boundary_day_fraction >= BOUNDARY_DOMINANCE_FRACTION


@dataclass(frozen=True)
class OperatingCase:
    """One simulated case scored at every operating point of both arms.

    Attributes:
        episodes: Per class, the inclusive ``(start, end)`` oracle episodes.
        dynamic_flags: ``offset -> {day -> flagged classes}`` for the filtered arm.
        rom_flags: ``offset -> {day -> flagged classes}`` for the comparator.
        boundary: Boundary occupancy of the true trajectory.
    """

    episodes: dict[str, tuple[tuple[int, int], ...]]
    dynamic_flags: dict[float, dict[int, frozenset[OffTrackClass]]]
    rom_flags: dict[float, dict[int, frozenset[OffTrackClass]]]
    boundary: BoundaryStats


def _boundary_stats(states: tuple[Vector, ...]) -> BoundaryStats:
    """Compute exact-boundary occupancy of a true latent trajectory."""
    array = np.asarray(states, dtype=float)
    at_min = (array == STATE_DOMAIN_MIN).mean(axis=0)
    at_max = (array == STATE_DOMAIN_MAX).mean(axis=0)
    on_boundary = ((array == STATE_DOMAIN_MIN) | (array == STATE_DOMAIN_MAX)).any(axis=1)
    return BoundaryStats(
        at_min=tuple(float(v) for v in at_min),
        at_max=tuple(float(v) for v in at_max),
        boundary_day_fraction=float(on_boundary.mean()),
    )


def _episodes_from_flags(
    per_day: dict[int, frozenset[OffTrackClass]], offtrack_class: OffTrackClass
) -> tuple[tuple[int, int], ...]:
    """Maximal runs of consecutive days on which ``offtrack_class`` is active."""
    days = sorted(per_day)
    episodes: list[tuple[int, int]] = []
    start: int | None = None
    previous: int | None = None
    for day in days:
        active = offtrack_class in per_day[day]
        if active and start is None:
            start = day
        elif not active and start is not None and previous is not None:
            episodes.append((start, previous))
            start = None
        previous = day
    if start is not None and previous is not None:
        episodes.append((start, previous))
    return tuple(episodes)


def score_episodes(
    flags: dict[int, frozenset[OffTrackClass]],
    episodes: tuple[tuple[int, int], ...],
    offtrack_class: OffTrackClass,
    refractory_days: int = REFRACTORY_DAYS,
) -> tuple[int, int, int | None]:
    """Score one arm on one class with episode credit and a refractory window.

    Walks the decision days in order. An alert is *counted* only if at least
    ``refractory_days`` have passed since the last counted alert for this class.
    A counted alert inside an uncredited episode credits that episode exactly
    once; a counted alert outside every episode is a false alert.

    Returns:
        ``(detected_episodes, false_alerts, first_detection_lag)`` where the lag
        is measured from the start of the first credited episode, or ``None``.
    """
    credited: set[int] = set()
    false_alerts = 0
    last_counted = -(10**9)
    first_lag: int | None = None

    for day in sorted(flags):
        if offtrack_class not in flags[day]:
            continue
        if day - last_counted < refractory_days:
            continue
        last_counted = day
        inside = next(
            (
                index
                for index, (start, end) in enumerate(episodes)
                if start <= day <= end
            ),
            None,
        )
        if inside is None:
            false_alerts += 1
        elif inside not in credited:
            credited.add(inside)
            if first_lag is None:
                first_lag = day - episodes[inside][0]
    return len(credited), false_alerts, first_lag


def prepare_operating_case(
    noise: ProcessNoiseSpec,
    missingness: MissingnessSpec,
    seed: int,
    decision_days: tuple[int, ...],
    horizon_days: int,
    n_particles: int,
    x0_low: float,
    x0_high: float,
    u_high: float,
    c_low: float,
    c_high: float,
) -> OperatingCase:
    """Simulate, filter and score one case at every operating point of both arms."""
    rng = np.random.default_rng(seed)
    x0 = tuple(float(v) for v in rng.uniform(x0_low, x0_high, STATE_DIM))
    u = tuple(float(v) for v in rng.uniform(0.0, u_high, 3))
    c = tuple(float(v) for v in rng.uniform(c_low, c_high, 3))
    u_sequence = tuple(u for _ in range(horizon_days))
    c_sequence = tuple(c for _ in range(horizon_days))
    aligned = (*c_sequence, c_sequence[-1])

    true_states = simulate_latent_trajectory(
        SYN_001_M, SYN_001_B, SYN_001_E, x0, u_sequence, c_sequence, noise, rng
    )
    observations = sample_battery_observations(
        SYN_OBS_BATTERY_5D, true_states, aligned, missingness, rng
    )
    filtered = run_particle_filter(
        SYN_001_M,
        SYN_001_B,
        SYN_001_E,
        rng.uniform(x0_low, x0_high, (n_particles, STATE_DIM)),
        u_sequence,
        aligned,
        SYN_OBS_BATTERY_5D,
        observations,
        noise,
        ParticleFilterConfig(n_particles=n_particles),
        rng,
    )

    default_config = OffTrackConfig()
    oracle_per_day = {
        day: frozenset(classify_offtrack(true_states[: day + 1], default_config).active_classes)
        for day in decision_days
    }
    episodes = {
        offtrack_class.value: _episodes_from_flags(oracle_per_day, offtrack_class)
        for offtrack_class in _CLASSES
    }

    dynamic_flags: dict[float, dict[int, frozenset[OffTrackClass]]] = {}
    for offset in DYNAMIC_OFFSETS:
        dynamic_config = shifted_offtrack_config(offset)
        dynamic_flags[offset] = {
            day: frozenset(
                classify_offtrack(filtered[: day + 1], dynamic_config).active_classes
            )
            for day in decision_days
        }

    rom_flags: dict[float, dict[int, frozenset[OffTrackClass]]] = {}
    for offset in ROM_OFFSETS:
        rom_config = RomMultidomainConfig(strictness=offset)
        rom_flags[offset] = {
            day: rom_multidomain_flags(observations, day, rom_config)
            for day in decision_days
        }

    return OperatingCase(
        episodes=episodes,
        dynamic_flags=dynamic_flags,
        rom_flags=rom_flags,
        boundary=_boundary_stats(true_states),
    )


def operating_point(
    cases: list[OperatingCase],
    flags_by_offset: list[dict[int, frozenset[OffTrackClass]]],
    offtrack_class: OffTrackClass,
    n_decision_days: int,
) -> dict[str, float | int | None]:
    """Aggregate one arm at one operating point, on episode-level scoring."""
    total_episodes = 0
    detected = 0
    false_alerts = 0
    alerted_patients = 0
    alerted_instants = 0
    lags: list[float] = []
    per_case_sensitivity: list[float] = []

    for case, flags in zip(cases, flags_by_offset, strict=True):
        episodes = case.episodes[offtrack_class.value]
        case_detected, case_false, lag = score_episodes(flags, episodes, offtrack_class)
        total_episodes += len(episodes)
        detected += case_detected
        false_alerts += case_false
        instants = sum(1 for day in flags if offtrack_class in flags[day])
        alerted_instants += instants
        if instants:
            alerted_patients += 1
        if lag is not None:
            lags.append(float(lag))
        if episodes:
            per_case_sensitivity.append(case_detected / len(episodes))

    n_cases = len(cases)
    patient_months = n_cases * n_decision_days / _DAYS_PER_MONTH
    return {
        "n_episodes": total_episodes,
        "detected": detected,
        "sensitivity": (detected / total_episodes) if total_episodes else None,
        "false_alerts_per_100_patient_months": false_alerts / patient_months * 100.0,
        "alerted_patient_fraction": alerted_patients / n_cases if n_cases else 0.0,
        "alerted_instant_fraction": (
            alerted_instants / (n_cases * n_decision_days) if n_cases else 0.0
        ),
        "median_lag": float(np.median(lags)) if lags else None,
        "n_cases_with_episode": len(per_case_sensitivity),
    }


def is_saturated(point: dict[str, float | int | None]) -> bool:
    """Whether an operating point alerts more than half of patients or instants."""
    patients = point["alerted_patient_fraction"]
    instants = point["alerted_instant_fraction"]
    assert isinstance(patients, float) and isinstance(instants, float)
    return patients > SATURATION_FRACTION or instants > SATURATION_FRACTION


# Matched-load interpolation lives in ``dynpsy.experiments.g3_gain_analysis``,
# which owns curve construction and the case-level bootstrap.
