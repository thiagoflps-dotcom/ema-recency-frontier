"""Incremental-gain experiment: dynamic estimation vs multidomain ROM (Gate 3).

Answers one question: does estimating the latent state from partial, noisy
ordinal observations produce a *decisional* gain over a pre-specified
multidomain ROM rule set reading the same observations, at a matched global
alert rate?

Framing (post-audit): the off-track classifier is treated as an intermediate
readout used to adapt monitoring intensity or bring a reassessment forward — not
as an autonomous clinical contribution. The oracle applied to the true latent
trajectory is ground truth only; neither arm ever sees it.

Design, all explicit and synthetic:

- dynamics: the registered SYN-001 candidate (D20), treated as **known**; no
  element of ``M``, ``B``, ``E`` is estimated;
- process noise: additive Gaussian of caller-supplied magnitude, swept over a
  grid because **D05 remains OPEN** — every result is reported conditional on
  the magnitude and none of them resolves D05;
- observation: the registered 5-domain ordinal battery, one channel per domain;
- missingness: planned simulation-scope MCAR (D15) at 0%, 10% and 30%;
- initial conditions, contexts and interventions: independent uniform draws over
  explicitly stated ranges chosen so trajectories stay admissible in ``[0,1]^5``;
- calibration of the ROM strictness offset happens on a **disjoint** seed set,
  never on the evaluation seeds, so the comparator is not tuned on the data used
  to score it.

Each case is simulated and filtered exactly once; the ROM strictness bisection
then re-scores the cached observations only, so calibration costs no extra
particle-filter runs.

Long runs follow the project's interruption rules: the resolved configuration is
written before any work starts, each ``(noise, missingness)`` cell is
checkpointed as it completes, and a re-run resumes idempotently from the
checkpoint rather than recomputing or overwriting completed cells.

No metric here is clinically validated, and the go/no-go thresholds are
provisional engineering criteria only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from numpy.random import Generator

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
from dynpsy.m2.types import STATE_DIM, Vector
from dynpsy.observation.fixtures import SYN_OBS_BATTERY_5D
from dynpsy.oracle.offtrack import OffTrackClass, classify_offtrack

_CLASSES: tuple[OffTrackClass, ...] = (
    OffTrackClass.DET,
    OffTrackClass.NRESP,
    OffTrackClass.PLAT,
    OffTrackClass.FUNC,
)
_DAYS_PER_MONTH = 30.0


@dataclass(frozen=True)
class GainDesign:
    """Explicit, frozen design of the incremental-gain experiment.

    Attributes:
        horizon_days: Number of transition steps; the trajectory has one more state.
        min_decision_day: First index at which either arm may issue a decision,
            leaving room for the baseline and current windows to fill.
        n_evaluation: Number of evaluation trajectories per cell.
        n_calibration: Number of calibration trajectories used only to fit the
            ROM strictness offset.
        noise_std_grid: Swept per-domain noise magnitudes (each entry is one
            uniform standard deviation applied to all five domains). D05 stays OPEN.
        missing_rates: Swept MCAR rates.
        x0_low: Lower bound of the uniform initial-condition range.
        x0_high: Upper bound of the uniform initial-condition range.
        u_high: Upper bound of the uniform intervention range (lower bound 0).
        c_low: Lower bound of the uniform context range.
        c_high: Upper bound of the uniform context range.
        evaluation_seed_base: Base seed of the evaluation set.
        calibration_seed_base: Base seed of the calibration set; disjoint from
            the evaluation set by construction.
        n_particles: Particle count of the bootstrap filter.
        bootstrap_resamples: Monte Carlo resamples for the uncertainty intervals.
    """

    horizon_days: int = 120
    min_decision_day: int = 21
    n_evaluation: int = 500
    n_calibration: int = 200
    noise_std_grid: tuple[float, ...] = (0.01, 0.03, 0.06)
    missing_rates: tuple[float, ...] = (0.0, 0.10, 0.30)
    x0_low: float = 0.05
    x0_high: float = 0.85
    u_high: float = 0.20
    c_low: float = 0.20
    c_high: float = 0.60
    evaluation_seed_base: int = 900_000
    calibration_seed_base: int = 100_000
    n_particles: int = 500
    bootstrap_resamples: int = 2000

    def decision_times(self) -> tuple[int, ...]:
        """Indices at which both arms issue a decision."""
        return tuple(range(self.min_decision_day, self.horizon_days + 1))


@dataclass
class CaseOutcome:
    """Per-trajectory outcome for one arm, reduced to what the metrics need."""

    detection_day: dict[str, int | None] = field(default_factory=dict)
    alert_days: int = 0
    false_alert_days: int = 0


@dataclass(frozen=True)
class CaseData:
    """Everything one simulated case contributes, computed exactly once.

    Attributes:
        observations: Partial ordinal observations, one row per timestep.
        oracle_per_day: Oracle classes on the true prefix at each decision day.
        dynamic_per_day: Classes on the particle-filtered prefix at each day.
        oracle_classes: Oracle classes on the full true trajectory.
        oracle_onset: First day each oracle class becomes active, if ever.
    """

    observations: tuple[tuple[int | None, ...], ...]
    oracle_per_day: dict[int, frozenset[OffTrackClass]]
    dynamic_per_day: dict[int, frozenset[OffTrackClass]]
    oracle_classes: frozenset[OffTrackClass]
    oracle_onset: dict[str, int | None]


def _draw_case_inputs(
    design: GainDesign, rng: Generator
) -> tuple[Vector, tuple[Vector, ...], tuple[Vector, ...]]:
    """Draw the explicit initial condition and the constant intervention/context."""
    x0 = tuple(float(v) for v in rng.uniform(design.x0_low, design.x0_high, STATE_DIM))
    u = tuple(float(v) for v in rng.uniform(0.0, design.u_high, 3))
    c = tuple(float(v) for v in rng.uniform(design.c_low, design.c_high, 3))
    return x0, tuple(u for _ in range(design.horizon_days)), tuple(
        c for _ in range(design.horizon_days)
    )


def _active_classes(states: tuple[Vector, ...]) -> frozenset[OffTrackClass]:
    """Off-track classes active on a state trajectory (oracle or filtered)."""
    return frozenset(classify_offtrack(states).active_classes)


def _first_detection(
    per_day_flags: dict[int, frozenset[OffTrackClass]], offtrack_class: OffTrackClass
) -> int | None:
    """First decision day at which ``offtrack_class`` was flagged, if any."""
    for day in sorted(per_day_flags):
        if offtrack_class in per_day_flags[day]:
            return day
    return None


def prepare_case(
    design: GainDesign,
    noise: ProcessNoiseSpec,
    missingness: MissingnessSpec,
    seed: int,
) -> CaseData:
    """Simulate, observe and filter one case once, caching everything reusable."""
    rng = np.random.default_rng(seed)
    x0, u_sequence, c_sequence = _draw_case_inputs(design, rng)
    aligned_contexts = (*c_sequence, c_sequence[-1])

    true_states = simulate_latent_trajectory(
        SYN_001_M, SYN_001_B, SYN_001_E, x0, u_sequence, c_sequence, noise, rng
    )
    observations = sample_battery_observations(
        SYN_OBS_BATTERY_5D, true_states, aligned_contexts, missingness, rng
    )
    initial_particles = rng.uniform(
        design.x0_low, design.x0_high, (design.n_particles, STATE_DIM)
    )
    filtered_states = run_particle_filter(
        SYN_001_M,
        SYN_001_B,
        SYN_001_E,
        initial_particles,
        u_sequence,
        aligned_contexts,
        SYN_OBS_BATTERY_5D,
        observations,
        noise,
        ParticleFilterConfig(n_particles=design.n_particles),
        rng,
    )

    days = design.decision_times()
    oracle_per_day = {day: _active_classes(true_states[: day + 1]) for day in days}
    dynamic_per_day = {day: _active_classes(filtered_states[: day + 1]) for day in days}
    return CaseData(
        observations=observations,
        oracle_per_day=oracle_per_day,
        dynamic_per_day=dynamic_per_day,
        oracle_classes=_active_classes(true_states),
        oracle_onset={
            offtrack_class.value: _first_detection(oracle_per_day, offtrack_class)
            for offtrack_class in _CLASSES
        },
    )


def _summarise(
    per_day_flags: dict[int, frozenset[OffTrackClass]],
    oracle_per_day: dict[int, frozenset[OffTrackClass]],
) -> CaseOutcome:
    """Reduce per-day flags to detection days and alert / false-alert counts."""
    outcome = CaseOutcome()
    for offtrack_class in _CLASSES:
        outcome.detection_day[offtrack_class.value] = _first_detection(
            per_day_flags, offtrack_class
        )
    for day, flags in per_day_flags.items():
        if not flags:
            continue
        outcome.alert_days += 1
        if not oracle_per_day[day]:
            outcome.false_alert_days += 1
    return outcome


def score_dynamic(case: CaseData) -> CaseOutcome:
    """Score the dynamic arm on a prepared case."""
    return _summarise(case.dynamic_per_day, case.oracle_per_day)


def score_rom(case: CaseData, config: RomMultidomainConfig) -> CaseOutcome:
    """Score the multidomain ROM arm on a prepared case (no re-simulation)."""
    flags = {
        day: rom_multidomain_flags(case.observations, day, config)
        for day in case.oracle_per_day
    }
    return _summarise(flags, case.oracle_per_day)


def _alert_rate(outcomes: list[CaseOutcome], n_days: int) -> float:
    """Alert-days per decision-day, the quantity matched across arms."""
    if not outcomes:
        return 0.0
    return sum(o.alert_days for o in outcomes) / (len(outcomes) * n_days)


def calibrate_rom_strictness(
    calibration_cases: list[CaseData],
    n_days: int,
    target_rate: float,
    tolerance: float = 0.002,
    max_iterations: int = 40,
) -> float:
    """Bisect the ROM strictness offset so its alert rate matches ``target_rate``.

    Operates only on prepared calibration cases, whose seeds are disjoint from
    the evaluation seeds, so the comparator is never tuned on the data used to
    score it. The alert rate is monotone non-increasing in the offset.
    """

    def rate_at(strictness: float) -> float:
        config = RomMultidomainConfig(strictness=strictness)
        return _alert_rate([score_rom(case, config) for case in calibration_cases], n_days)

    low, high = -3.0, 4.0
    if rate_at(low) < target_rate:
        return low
    if rate_at(high) > target_rate:
        return high
    for _ in range(max_iterations):
        mid = (low + high) / 2.0
        rate = rate_at(mid)
        if abs(rate - target_rate) <= tolerance:
            return mid
        if rate > target_rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _sensitivity_indicators(
    outcomes: list[CaseOutcome],
    cases: list[CaseData],
    offtrack_class: OffTrackClass,
) -> list[float]:
    """Per-case 0/1 detection indicators, restricted to oracle-positive cases."""
    return [
        1.0 if outcome.detection_day[offtrack_class.value] is not None else 0.0
        for outcome, case in zip(outcomes, cases, strict=True)
        if offtrack_class in case.oracle_classes
    ]


def _paired_bootstrap_interval(
    dynamic_values: list[float],
    rom_values: list[float],
    resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    """Paired bootstrap mean difference and 95% Monte Carlo interval."""
    if not dynamic_values:
        return float("nan"), float("nan"), float("nan")
    a = np.asarray(dynamic_values, dtype=float)
    b = np.asarray(rom_values, dtype=float)
    difference = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, a.size, (resamples, a.size))
    draws = a[indices].mean(axis=1) - b[indices].mean(axis=1)
    return difference, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _median_or_none(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def evaluate_cell(
    design: GainDesign,
    noise_std: float,
    missing_rate: float,
) -> dict[str, object]:
    """Run and score one ``(noise, missingness)`` cell at a matched alert rate."""
    noise = ProcessNoiseSpec(std=tuple(noise_std for _ in range(STATE_DIM)))
    missingness = MissingnessSpec(missing_rate=missing_rate)
    n_days = len(design.decision_times())

    calibration_cases = [
        prepare_case(design, noise, missingness, design.calibration_seed_base + index)
        for index in range(design.n_calibration)
    ]
    target_rate = _alert_rate(
        [score_dynamic(case) for case in calibration_cases], n_days
    )
    strictness = calibrate_rom_strictness(calibration_cases, n_days, target_rate)
    rom_config = RomMultidomainConfig(strictness=strictness)

    cases = [
        prepare_case(design, noise, missingness, design.evaluation_seed_base + index)
        for index in range(design.n_evaluation)
    ]
    dynamic_outcomes = [score_dynamic(case) for case in cases]
    rom_outcomes = [score_rom(case, rom_config) for case in cases]

    patient_months = design.n_evaluation * n_days / _DAYS_PER_MONTH
    result: dict[str, object] = {
        "noise_std": noise_std,
        "missing_rate": missing_rate,
        "rom_strictness": strictness,
        "calibration_target_rate": target_rate,
        "alert_rate_dynamic": _alert_rate(dynamic_outcomes, n_days),
        "alert_rate_rom": _alert_rate(rom_outcomes, n_days),
        "false_alerts_per_100_patient_months_dynamic": (
            sum(o.false_alert_days for o in dynamic_outcomes) / patient_months * 100.0
        ),
        "false_alerts_per_100_patient_months_rom": (
            sum(o.false_alert_days for o in rom_outcomes) / patient_months * 100.0
        ),
        "prevalence": {
            offtrack_class.value: sum(
                1 for case in cases if offtrack_class in case.oracle_classes
            )
            for offtrack_class in _CLASSES
        },
    }

    per_class: dict[str, object] = {}
    for class_index, offtrack_class in enumerate(_CLASSES):
        key = offtrack_class.value
        dynamic_indicators = _sensitivity_indicators(dynamic_outcomes, cases, offtrack_class)
        rom_indicators = _sensitivity_indicators(rom_outcomes, cases, offtrack_class)
        difference, low, high = _paired_bootstrap_interval(
            dynamic_indicators,
            rom_indicators,
            design.bootstrap_resamples,
            seed=design.evaluation_seed_base + 7919 * (class_index + 1),
        )

        dynamic_lags: list[float] = []
        rom_lags: list[float] = []
        for dynamic, rom, case in zip(dynamic_outcomes, rom_outcomes, cases, strict=True):
            onset = case.oracle_onset[key]
            if offtrack_class not in case.oracle_classes or onset is None:
                continue
            dynamic_day = dynamic.detection_day[key]
            rom_day = rom.detection_day[key]
            if dynamic_day is not None:
                dynamic_lags.append(float(dynamic_day - onset))
            if rom_day is not None:
                rom_lags.append(float(rom_day - onset))

        per_class[key] = {
            "n_positive": len(dynamic_indicators),
            "sensitivity_dynamic": (
                sum(dynamic_indicators) / len(dynamic_indicators)
                if dynamic_indicators
                else None
            ),
            "sensitivity_rom": (
                sum(rom_indicators) / len(rom_indicators) if rom_indicators else None
            ),
            "sensitivity_difference": difference,
            "sensitivity_ci_low": low,
            "sensitivity_ci_high": high,
            "median_lag_dynamic": _median_or_none(dynamic_lags),
            "median_lag_rom": _median_or_none(rom_lags),
        }
    result["per_class"] = per_class
    return result


def run_experiment(output_dir: Path, design: GainDesign | None = None) -> dict[str, object]:
    """Run every cell with incremental checkpointing and idempotent resume.

    The resolved design is written before any computation. Each completed cell is
    appended to ``checkpoint.json`` and is never recomputed on a re-run; the run
    status moves ``running`` -> ``completed`` (or ``failed``).
    """
    resolved = design if design is not None else GainDesign()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    checkpoint_path = output_dir / "checkpoint.json"
    status_path = output_dir / "status.json"

    config_path.write_text(json.dumps(asdict(resolved), indent=2), encoding="utf-8")
    status_path.write_text(json.dumps({"status": "running"}, indent=2), encoding="utf-8")

    completed: dict[str, object] = {}
    if checkpoint_path.exists():
        completed = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    try:
        for noise_std in resolved.noise_std_grid:
            for missing_rate in resolved.missing_rates:
                key = f"noise={noise_std}|missing={missing_rate}"
                if key in completed:
                    continue
                completed[key] = evaluate_cell(resolved, noise_std, missing_rate)
                checkpoint_path.write_text(json.dumps(completed, indent=2), encoding="utf-8")
    except BaseException:
        status_path.write_text(json.dumps({"status": "failed"}, indent=2), encoding="utf-8")
        raise

    status_path.write_text(json.dumps({"status": "completed"}, indent=2), encoding="utf-8")
    return completed
