"""Corrected incremental-gain run: episode scoring, operating curves, boundary split.

Drives the corrected analysis over the *same* cells as the first pass — the same
noise grid, the same MCAR levels, the same dynamics, filter, battery, rules,
oracle and comparator — replacing only how performance is scored and compared.

Each cell is checkpointed as it completes and a re-run resumes idempotently,
following the project's rules for long processes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from dynpsy.experiments.g3_gain_analysis import analyse_cases, boundary_report
from dynpsy.experiments.g3_gain_operating import (
    OperatingCase,
    prepare_operating_case,
)
from dynpsy.experiments.g3_gain_simulation import MissingnessSpec, ProcessNoiseSpec
from dynpsy.m2.types import STATE_DIM


@dataclass(frozen=True)
class CorrectedDesign:
    """Design of the corrected run; cells and generative settings are unchanged.

    Attributes:
        horizon_days: Trajectory length in transition steps.
        min_decision_day: First decision index.
        n_cases: Trajectories per cell.
        noise_std_grid: The same process-noise magnitudes as the first pass.
        missing_rates: The same MCAR levels as the first pass.
        x0_low: Lower bound of the uniform initial-condition range.
        x0_high: Upper bound of the uniform initial-condition range.
        u_high: Upper bound of the uniform intervention range.
        c_low: Lower bound of the uniform context range.
        c_high: Upper bound of the uniform context range.
        n_particles: Particle count of the bootstrap filter.
        bootstrap_resamples: Case-level bootstrap resamples.
        seed_base: Base seed of the evaluation set.
    """

    horizon_days: int = 120
    min_decision_day: int = 21
    n_cases: int = 500
    noise_std_grid: tuple[float, ...] = (0.01, 0.03, 0.06)
    missing_rates: tuple[float, ...] = (0.0, 0.10, 0.30)
    x0_low: float = 0.05
    x0_high: float = 0.85
    u_high: float = 0.20
    c_low: float = 0.20
    c_high: float = 0.60
    n_particles: int = 500
    bootstrap_resamples: int = 400
    seed_base: int = 900_000

    def decision_days(self) -> tuple[int, ...]:
        """Indices at which both arms issue a decision."""
        return tuple(range(self.min_decision_day, self.horizon_days + 1))


def build_cases(
    design: CorrectedDesign, noise_std: float, missing_rate: float
) -> list[OperatingCase]:
    """Simulate, filter and score every case of one cell at all operating points."""
    noise = ProcessNoiseSpec(std=tuple(noise_std for _ in range(STATE_DIM)))
    missingness = MissingnessSpec(missing_rate=missing_rate)
    days = design.decision_days()
    return [
        prepare_operating_case(
            noise,
            missingness,
            design.seed_base + index,
            days,
            design.horizon_days,
            design.n_particles,
            design.x0_low,
            design.x0_high,
            design.u_high,
            design.c_low,
            design.c_high,
        )
        for index in range(design.n_cases)
    ]


def evaluate_cell(
    design: CorrectedDesign, noise_std: float, missing_rate: float
) -> dict[str, object]:
    """Full and boundary-excluded matched-load comparison for one cell."""
    cases = build_cases(design, noise_std, missing_rate)
    n_days = len(design.decision_days())
    retained = [case for case in cases if not case.boundary.is_boundary_dominated]

    result: dict[str, object] = {
        "noise_std": noise_std,
        "missing_rate": missing_rate,
        "n_cases_full": len(cases),
        "n_cases_boundary_excluded": len(retained),
        "boundary": boundary_report(cases),
        "full_sample": analyse_cases(
            cases, n_days, design.bootstrap_resamples, design.seed_base
        ),
    }
    result["boundary_excluded"] = (
        analyse_cases(retained, n_days, design.bootstrap_resamples, design.seed_base + 13)
        if len(retained) >= 30
        else {"note": "too few trajectories survive the boundary exclusion"}
    )
    return result


def run_corrected(
    output_dir: Path, design: CorrectedDesign | None = None
) -> dict[str, object]:
    """Run every cell with incremental checkpointing and idempotent resume."""
    resolved = design if design is not None else CorrectedDesign()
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
