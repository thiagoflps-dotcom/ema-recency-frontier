"""Tests for the Gate 3 incremental-gain machinery (simulation, filter, ROM).

Covers the three new experiment modules and the registered 5-domain battery.
Every parameter used here is synthetic and none is clinically validated. The
tests assert structural and mathematical properties only — they make no claim
about the scientific outcome of the experiment itself.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from dynpsy.exceptions import (
    MissingnessSpecError,
    ParticleFilterError,
    ProcessNoiseError,
)
from dynpsy.experiments.g3_gain_experiment import (
    GainDesign,
    calibrate_rom_strictness,
    prepare_case,
    run_experiment,
    score_dynamic,
    score_rom,
)
from dynpsy.experiments.g3_gain_inference import (
    ParticleFilterConfig,
    RomMultidomainConfig,
    channel_log_probability_matrix,
    rom_multidomain_flags,
    run_particle_filter,
)
from dynpsy.experiments.g3_gain_simulation import (
    MissingnessSpec,
    ProcessNoiseSpec,
    sample_battery_observations,
    simulate_latent_trajectory,
    truncated_normal_step,
)
from dynpsy.experiments.synthetic_design import SYN_001_B, SYN_001_E, SYN_001_M
from dynpsy.m2.trajectory import run_trajectory
from dynpsy.m2.types import STATE_DIM, Vector
from dynpsy.observation import (
    SYN_OBS_001,
    SYN_OBS_BATTERY_5D,
    channel_log_probabilities,
)
from dynpsy.oracle.offtrack import OffTrackClass

_ZERO_U: Vector = (0.0, 0.0, 0.0)
_CONTEXT: Vector = (0.3, 0.3, 0.3)


def _sequences(n: int) -> tuple[tuple[Vector, ...], tuple[Vector, ...]]:
    return tuple(_ZERO_U for _ in range(n)), tuple(_CONTEXT for _ in range(n))


# --------------------------------------------------------------------------- #
# Registered 5-domain battery                                                 #
# --------------------------------------------------------------------------- #


class TestBattery:
    def test_battery_covers_every_domain_exactly_once(self) -> None:
        assert len(SYN_OBS_BATTERY_5D) == STATE_DIM
        for domain, spec in enumerate(SYN_OBS_BATTERY_5D):
            loaded = [index for index, value in enumerate(spec.a) if value != 0.0]
            assert loaded == [domain]

    def test_syn_obs_001_is_unchanged_and_heads_the_battery(self) -> None:
        assert SYN_OBS_BATTERY_5D[0] is SYN_OBS_001
        assert SYN_OBS_001.a == (4.0, 0.0, 0.0, 0.0, 0.0)
        assert SYN_OBS_001.thresholds == (0.5, 1.5, 2.5, 3.5)

    def test_battery_channels_are_not_clinically_calibrated(self) -> None:
        assert all(not spec.clinically_calibrated for spec in SYN_OBS_BATTERY_5D)

    def test_battery_channel_ids_are_unique(self) -> None:
        ids = [spec.channel_id for spec in SYN_OBS_BATTERY_5D]
        assert len(set(ids)) == len(ids)


# --------------------------------------------------------------------------- #
# Process noise and truncation                                                #
# --------------------------------------------------------------------------- #


class TestProcessNoise:
    def test_wrong_length_raises(self) -> None:
        with pytest.raises(ProcessNoiseError):
            ProcessNoiseSpec(std=(0.01, 0.01))

    def test_negative_std_raises(self) -> None:
        with pytest.raises(ProcessNoiseError):
            ProcessNoiseSpec(std=(0.01, 0.01, -0.01, 0.01, 0.01))

    def test_non_finite_std_raises(self) -> None:
        with pytest.raises(ProcessNoiseError):
            ProcessNoiseSpec(std=(0.01, math.nan, 0.01, 0.01, 0.01))

    def test_truncated_draws_stay_in_unit_interval(self) -> None:
        rng = np.random.default_rng(0)
        mean = np.full((2000, STATE_DIM), 0.02)
        draws = truncated_normal_step(mean, np.full(STATE_DIM, 0.20), rng)
        assert np.all(draws >= 0.0)
        assert np.all(draws <= 1.0)

    def test_zero_std_returns_mean(self) -> None:
        rng = np.random.default_rng(0)
        mean = np.full((10, STATE_DIM), 0.4)
        draws = truncated_normal_step(mean, np.zeros(STATE_DIM), rng)
        assert np.allclose(draws, mean)

    def test_mean_far_above_domain_degenerates_to_upper_boundary(self) -> None:
        # SYN-001 is not [0,1]-invariant (M @ 1 sends F to 1.24). Far outside the
        # admissible interval the truncated Gaussian converges to a point mass at
        # the nearer boundary; that exact limit must be used, not an error.
        rng = np.random.default_rng(0)
        draws = truncated_normal_step(
            np.full((50, STATE_DIM), 1.30), np.full(STATE_DIM, 0.01), rng
        )
        assert np.allclose(draws, 1.0)

    def test_mean_far_below_domain_degenerates_to_lower_boundary(self) -> None:
        rng = np.random.default_rng(0)
        draws = truncated_normal_step(
            np.full((50, STATE_DIM), -0.40), np.full(STATE_DIM, 0.01), rng
        )
        assert np.allclose(draws, 0.0)

    def test_zero_std_outside_domain_raises(self) -> None:
        rng = np.random.default_rng(0)
        with pytest.raises(ProcessNoiseError):
            truncated_normal_step(np.full((1, STATE_DIM), 1.5), np.zeros(STATE_DIM), rng)


class TestSimulateLatentTrajectory:
    def test_zero_noise_reproduces_m2_core_exactly(self) -> None:
        # The deterministic part must be the unmodified M2-core recursion.
        u_sequence, c_sequence = _sequences(20)
        x0: Vector = (0.4, 0.4, 0.4, 0.4, 0.4)
        expected = run_trajectory(
            SYN_001_M, SYN_001_B, SYN_001_E, x0, u_sequence, c_sequence
        )
        assert expected.domain_admissible is True
        actual = simulate_latent_trajectory(
            SYN_001_M,
            SYN_001_B,
            SYN_001_E,
            x0,
            u_sequence,
            c_sequence,
            ProcessNoiseSpec(std=tuple(0.0 for _ in range(STATE_DIM))),
            np.random.default_rng(0),
        )
        assert len(actual) == len(expected.states)
        for produced, reference in zip(actual, expected.states, strict=True):
            assert np.allclose(produced, reference, atol=1e-12)

    def test_states_stay_admissible_under_noise(self) -> None:
        u_sequence, c_sequence = _sequences(120)
        states = simulate_latent_trajectory(
            SYN_001_M,
            SYN_001_B,
            SYN_001_E,
            (0.5, 0.5, 0.5, 0.5, 0.5),
            u_sequence,
            c_sequence,
            ProcessNoiseSpec(std=tuple(0.06 for _ in range(STATE_DIM))),
            np.random.default_rng(1),
        )
        assert all(0.0 <= value <= 1.0 for row in states for value in row)

    def test_same_seed_is_reproducible(self) -> None:
        u_sequence, c_sequence = _sequences(30)
        noise = ProcessNoiseSpec(std=tuple(0.03 for _ in range(STATE_DIM)))
        args = (SYN_001_M, SYN_001_B, SYN_001_E, (0.5,) * 5, u_sequence, c_sequence, noise)
        first = simulate_latent_trajectory(*args, np.random.default_rng(7))
        second = simulate_latent_trajectory(*args, np.random.default_rng(7))
        assert first == second


# --------------------------------------------------------------------------- #
# MCAR observation                                                            #
# --------------------------------------------------------------------------- #


class TestObservation:
    def _states(self) -> tuple[Vector, ...]:
        return tuple((0.5, 0.5, 0.5, 0.5, 0.5) for _ in range(40))

    def test_invalid_missing_rate_raises(self) -> None:
        with pytest.raises(MissingnessSpecError):
            MissingnessSpec(missing_rate=1.4)
        with pytest.raises(MissingnessSpecError):
            MissingnessSpec(missing_rate=math.nan)

    def test_zero_missing_rate_observes_everything(self) -> None:
        states = self._states()
        rows = sample_battery_observations(
            SYN_OBS_BATTERY_5D,
            states,
            tuple(_CONTEXT for _ in states),
            MissingnessSpec(missing_rate=0.0),
            np.random.default_rng(0),
        )
        assert all(value is not None for row in rows for value in row)

    def test_full_missing_rate_observes_nothing(self) -> None:
        states = self._states()
        rows = sample_battery_observations(
            SYN_OBS_BATTERY_5D,
            states,
            tuple(_CONTEXT for _ in states),
            MissingnessSpec(missing_rate=1.0),
            np.random.default_rng(0),
        )
        assert all(value is None for row in rows for value in row)

    def test_categories_are_in_range(self) -> None:
        states = self._states()
        rows = sample_battery_observations(
            SYN_OBS_BATTERY_5D,
            states,
            tuple(_CONTEXT for _ in states),
            MissingnessSpec(missing_rate=0.3),
            np.random.default_rng(3),
        )
        for row in rows:
            for value in row:
                assert value is None or 1 <= value <= 5


# --------------------------------------------------------------------------- #
# Particle filter                                                             #
# --------------------------------------------------------------------------- #


class TestParticleFilter:
    def test_vectorised_log_probabilities_match_canonical_kernel(self) -> None:
        # The filter's vectorised kernel must be the same model, not a second one.
        rng = np.random.default_rng(0)
        particles = rng.uniform(0.0, 1.0, (64, STATE_DIM))
        for spec in SYN_OBS_BATTERY_5D:
            matrix = channel_log_probability_matrix(spec, particles, _CONTEXT)
            for index, particle in enumerate(particles):
                reference = channel_log_probabilities(
                    spec, tuple(float(v) for v in particle), _CONTEXT
                )
                assert np.allclose(matrix[index], reference, atol=1e-12)

    def test_invalid_config_raises(self) -> None:
        with pytest.raises(ParticleFilterError):
            ParticleFilterConfig(n_particles=0)
        with pytest.raises(ParticleFilterError):
            ParticleFilterConfig(resample_threshold=0.0)

    def _run(self, missing_rate: float, seed: int) -> tuple[tuple[Vector, ...], tuple[Vector, ...]]:
        n_steps = 60
        u_sequence, c_sequence = _sequences(n_steps)
        aligned = (*c_sequence, c_sequence[-1])
        noise = ProcessNoiseSpec(std=tuple(0.03 for _ in range(STATE_DIM)))
        rng = np.random.default_rng(seed)
        states = simulate_latent_trajectory(
            SYN_001_M, SYN_001_B, SYN_001_E, (0.6,) * 5, u_sequence, c_sequence, noise, rng
        )
        observations = sample_battery_observations(
            SYN_OBS_BATTERY_5D, states, aligned, MissingnessSpec(missing_rate), rng
        )
        filtered = run_particle_filter(
            SYN_001_M,
            SYN_001_B,
            SYN_001_E,
            rng.uniform(0.05, 0.85, (300, STATE_DIM)),
            u_sequence,
            aligned,
            SYN_OBS_BATTERY_5D,
            observations,
            noise,
            ParticleFilterConfig(n_particles=300),
            rng,
        )
        return states, filtered

    def test_filter_tracks_the_latent_state_better_than_the_prior_mean(self) -> None:
        states, filtered = self._run(0.0, seed=11)
        truth = np.asarray(states[10:])
        estimate = np.asarray(filtered[10:])
        prior_mean = 0.45  # midpoint of the initial-condition range
        filter_error = np.mean(np.abs(estimate - truth))
        prior_error = np.mean(np.abs(prior_mean - truth))
        assert filter_error < prior_error

    def test_filter_output_is_admissible_and_correctly_shaped(self) -> None:
        states, filtered = self._run(0.3, seed=12)
        assert len(filtered) == len(states)
        assert all(0.0 <= value <= 1.0 for row in filtered for value in row)

    def test_filter_runs_with_heavy_missingness(self) -> None:
        states, filtered = self._run(0.9, seed=13)
        assert len(filtered) == len(states)

    def test_same_seed_is_reproducible(self) -> None:
        assert self._run(0.1, seed=14)[1] == self._run(0.1, seed=14)[1]


# --------------------------------------------------------------------------- #
# Multidomain ROM comparator                                                  #
# --------------------------------------------------------------------------- #


def _observations_from_columns(
    columns: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int | None, ...], ...]:
    n = len(columns[0])
    return tuple(tuple(column[t] for column in columns) for t in range(n))


class TestRomMultidomain:
    def test_detects_single_domain_rise_that_a_global_mean_would_mask(self) -> None:
        # A rises from 1 to 5 while the other four fall from 5 to 1: the global
        # mean is flat, but a per-domain rule must still flag deterioration.
        n = 40
        rising = tuple(1 if t < n // 2 else 5 for t in range(n))
        falling = tuple(5 if t < n // 2 else 1 for t in range(n))
        observations = _observations_from_columns(
            (falling, rising, falling, falling, falling)
        )
        flags = rom_multidomain_flags(observations, n - 1, RomMultidomainConfig())
        assert OffTrackClass.DET in flags

    def test_flat_favourable_trajectory_raises_no_flag(self) -> None:
        n = 40
        low = tuple(1 for _ in range(n))
        observations = _observations_from_columns((low, low, low, low, low))
        assert rom_multidomain_flags(observations, n - 1, RomMultidomainConfig()) == frozenset()

    def test_missing_domain_is_not_evaluable_and_never_imputed(self) -> None:
        n = 40
        rising = tuple(1 if t < n // 2 else 5 for t in range(n))
        rows = list(_observations_from_columns((rising, rising, rising, rising, rising)))
        blanked = tuple(tuple(None for _ in row) for row in rows)
        assert rom_multidomain_flags(blanked, n - 1, RomMultidomainConfig()) == frozenset()

    def test_strictness_is_monotone_non_increasing_in_flag_count(self) -> None:
        n = 40
        rising = tuple(1 if t < n // 2 else 5 for t in range(n))
        high = tuple(5 for _ in range(n))
        observations = _observations_from_columns((rising, high, rising, high, high))
        counts = [
            len(rom_multidomain_flags(observations, n - 1, RomMultidomainConfig(strictness=s)))
            for s in (-1.0, 0.0, 1.0, 2.0, 3.0)
        ]
        assert all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1))


# --------------------------------------------------------------------------- #
# Experiment orchestration                                                    #
# --------------------------------------------------------------------------- #


class TestExperimentOrchestration:
    def _design(self) -> GainDesign:
        return GainDesign(
            horizon_days=30,
            min_decision_day=12,
            n_evaluation=4,
            n_calibration=4,
            noise_std_grid=(0.03,),
            missing_rates=(0.1,),
            n_particles=40,
            bootstrap_resamples=50,
        )

    def test_calibration_and_evaluation_seeds_are_disjoint(self) -> None:
        design = self._design()
        calibration = set(
            range(design.calibration_seed_base, design.calibration_seed_base + design.n_calibration)
        )
        evaluation = set(
            range(design.evaluation_seed_base, design.evaluation_seed_base + design.n_evaluation)
        )
        assert calibration.isdisjoint(evaluation)

    def test_prepare_case_is_reproducible(self) -> None:
        design = self._design()
        noise = ProcessNoiseSpec(std=tuple(0.03 for _ in range(STATE_DIM)))
        missingness = MissingnessSpec(missing_rate=0.1)
        first = prepare_case(design, noise, missingness, 4242)
        second = prepare_case(design, noise, missingness, 4242)
        assert first.observations == second.observations
        assert first.oracle_classes == second.oracle_classes
        assert first.dynamic_per_day == second.dynamic_per_day

    def test_scoring_uses_only_causal_information(self) -> None:
        # Every decision day must be inside the declared decision grid.
        design = self._design()
        case = prepare_case(
            design,
            ProcessNoiseSpec(std=tuple(0.03 for _ in range(STATE_DIM))),
            MissingnessSpec(missing_rate=0.1),
            4243,
        )
        days = set(design.decision_times())
        assert set(case.dynamic_per_day) == days
        outcome = score_dynamic(case)
        for day in outcome.detection_day.values():
            assert day is None or day in days

    def test_calibration_reduces_alert_rate_monotonically(self) -> None:
        design = self._design()
        noise = ProcessNoiseSpec(std=tuple(0.03 for _ in range(STATE_DIM)))
        missingness = MissingnessSpec(missing_rate=0.1)
        cases = [
            prepare_case(design, noise, missingness, design.calibration_seed_base + i)
            for i in range(design.n_calibration)
        ]
        n_days = len(design.decision_times())
        rates = []
        for strictness in (-1.0, 0.0, 1.0, 2.0):
            config = RomMultidomainConfig(strictness=strictness)
            outcomes = [score_rom(case, config) for case in cases]
            rates.append(sum(o.alert_days for o in outcomes) / (len(outcomes) * n_days))
        assert all(rates[i] >= rates[i + 1] for i in range(len(rates) - 1))

    def test_calibrated_strictness_is_finite(self) -> None:
        design = self._design()
        noise = ProcessNoiseSpec(std=tuple(0.03 for _ in range(STATE_DIM)))
        missingness = MissingnessSpec(missing_rate=0.1)
        cases = [
            prepare_case(design, noise, missingness, design.calibration_seed_base + i)
            for i in range(design.n_calibration)
        ]
        n_days = len(design.decision_times())
        target = sum(score_dynamic(c).alert_days for c in cases) / (len(cases) * n_days)
        strictness = calibrate_rom_strictness(cases, n_days, target)
        assert math.isfinite(strictness)

    def test_run_experiment_checkpoints_and_resumes_idempotently(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        design = self._design()
        first = run_experiment(tmp_path, design)
        assert (tmp_path / "config.json").exists()
        assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["status"] == (
            "completed"
        )
        checkpoint = json.loads((tmp_path / "checkpoint.json").read_text(encoding="utf-8"))
        assert set(checkpoint) == set(first)
        # A re-run must reuse the checkpoint rather than recompute or overwrite.
        second = run_experiment(tmp_path, design)
        assert second == first
