"""Tests of the AS1 active-sensing experiment (load, causality, EIG, holdout, metric)."""

from __future__ import annotations

import numpy as np
import pytest

from dynpsy.exceptions import ParticleFilterError
from dynpsy.experiments.as1_active_sensing import (
    AS1_MISSPEC_FACTOR,
    AS1_MISSPEC_M,
    AS1_PERTURBED_M_ENTRIES,
    AS1Case,
    AS1Design,
    _branch_mi,
    evaluate_case,
    prepare_case,
    run_policy,
    select_adaptive,
)
from dynpsy.experiments.g3_gain_inference import channel_log_probability_matrix
from dynpsy.experiments.synthetic_design import SYN_001_B, SYN_001_E, SYN_001_M
from dynpsy.m2.candidates import validate_matrix_candidates
from dynpsy.observation.channel import channel_probabilities
from dynpsy.observation.fixtures import SYN_OBS_BATTERY_5D

SMALL = AS1Design(horizon_days=12, n_evaluation=2, n_particles=60)
CONTEXT = (0.3, 0.3, 0.3)


def _log_matrices(particles: np.ndarray) -> dict[int, np.ndarray]:
    return {
        k: channel_log_probability_matrix(SYN_OBS_BATTERY_5D[k], particles, CONTEXT)
        for k in range(5)
    }


def _run_pair(case: AS1Case, policy: str, seed: int = 77):
    policy_seed = 991 if policy == "random" else None
    return run_policy(case, SMALL, policy, filter_seed=seed, policy_seed=policy_seed)


# ---------------------------------------------------------------------------
# Load matching.
# ---------------------------------------------------------------------------


def test_load_exactly_matched_between_adaptive_and_random() -> None:
    case = prepare_case(SMALL, SYN_001_M, 0)
    adaptive = _run_pair(case, "adaptive")
    random_run = _run_pair(case, "random")
    assert adaptive.n_items == random_run.n_items == SMALL.budget_total()
    for t, (sel_a, sel_r) in enumerate(
        zip(adaptive.selections, random_run.selections, strict=True)
    ):
        assert len(sel_a) == len(sel_r) == SMALL.items_per_day(t)


def test_budget_alternation_is_two_three() -> None:
    assert [SMALL.items_per_day(t) for t in range(4)] == [2, 3, 2, 3]
    full_design = AS1Design()
    assert full_design.budget_total() == 302


# ---------------------------------------------------------------------------
# Temporal causality of the adaptive policy.
# ---------------------------------------------------------------------------


def test_adaptive_policy_is_causal() -> None:
    case = prepare_case(SMALL, SYN_001_M, 1)
    cutoff = 6
    altered = np.array(case.observations, copy=True)
    altered[cutoff + 1 :, :] = (altered[cutoff + 1 :, :] % 5) + 1
    assert not np.array_equal(altered, case.observations)
    altered_case = AS1Case(
        true_states=case.true_states,
        observations=altered,
        u_sequence=case.u_sequence,
        contexts=case.contexts,
        holdout=case.holdout,
    )
    baseline = _run_pair(case, "adaptive")
    modified = _run_pair(altered_case, "adaptive")
    # Selections at day t use only observations strictly before t, so every
    # selection up to cutoff + 1 must be identical.
    for t in range(cutoff + 2):
        assert baseline.selections[t] == modified.selections[t]


# ---------------------------------------------------------------------------
# Seed reproducibility.
# ---------------------------------------------------------------------------


def test_policy_runs_are_seed_reproducible() -> None:
    case = prepare_case(SMALL, SYN_001_M, 0)
    for policy in ("adaptive", "random", "full"):
        first = _run_pair(case, policy)
        second = _run_pair(case, policy)
        assert first.selections == second.selections
        assert np.array_equal(first.holdout_logloss, second.holdout_logloss)
        assert first.posterior_means == second.posterior_means


def test_evaluate_case_is_reproducible() -> None:
    assert evaluate_case(SMALL, SYN_001_M, 0) == evaluate_case(SMALL, SYN_001_M, 0)


# ---------------------------------------------------------------------------
# Expected information gain.
# ---------------------------------------------------------------------------


def test_mi_zero_for_degenerate_particles() -> None:
    particles = np.full((40, 5), 0.4)
    weights = np.full(40, 1.0 / 40)
    matrices = _log_matrices(particles)
    for k in range(5):
        score = _branch_mi(
            weights[None, :], np.ones(1), np.exp(matrices[k]), matrices[k]
        )
        assert score == pytest.approx(0.0, abs=1e-10)


def test_mi_positive_only_for_informative_channel() -> None:
    particles = np.full((50, 5), 0.4)
    particles[:, 0] = np.linspace(0.05, 0.95, 50)  # only T varies
    weights = np.full(50, 1.0 / 50)
    matrices = _log_matrices(particles)
    mi_t = _branch_mi(weights[None, :], np.ones(1), np.exp(matrices[0]), matrices[0])
    mi_d = _branch_mi(weights[None, :], np.ones(1), np.exp(matrices[2]), matrices[2])
    assert mi_t > 0.05
    assert mi_d == pytest.approx(0.0, abs=1e-10)
    # Greedy selection must therefore pick channel 0 first.
    selected = select_adaptive((0, 1, 2, 3), weights, matrices, 2)
    assert selected[0] == 0


def test_mi_matches_hand_computation_two_particles() -> None:
    particles = np.array([[0.2, 0.4, 0.4, 0.4, 0.4], [0.8, 0.4, 0.4, 0.4, 0.4]])
    weights = np.array([0.3, 0.7])
    matrices = _log_matrices(particles)
    p = np.exp(matrices[0])
    marginal = weights @ p
    h_marginal = -np.sum(marginal * np.log(marginal))
    h_conditional = -np.sum(weights[:, None] * p * matrices[0])
    expected = h_marginal - h_conditional
    score = _branch_mi(weights[None, :], np.ones(1), p, matrices[0])
    assert score == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------
# Holdout masking and non-access to unobserved categories.
# ---------------------------------------------------------------------------


def test_holdout_is_never_observed_by_any_policy() -> None:
    case = prepare_case(SMALL, SYN_001_M, 0)
    for policy in ("adaptive", "random", "full"):
        run = _run_pair(case, policy)
        for t, selection in enumerate(run.selections):
            held = int(case.holdout[t])
            assert held not in selection
            if policy == "full":
                assert sorted(selection) == [k for k in range(5) if k != held]


def test_no_access_to_unobserved_holdout_category() -> None:
    case = prepare_case(SMALL, SYN_001_M, 1)
    day = 5
    held = int(case.holdout[day])
    altered = np.array(case.observations, copy=True)
    altered[day, held] = (altered[day, held] % 5) + 1
    altered_case = AS1Case(
        true_states=case.true_states,
        observations=altered,
        u_sequence=case.u_sequence,
        contexts=case.contexts,
        holdout=case.holdout,
    )
    baseline = _run_pair(case, "adaptive")
    modified = _run_pair(altered_case, "adaptive")
    # The filter never reads the holdout category: identical selections and
    # identical predictive distributions everywhere.
    assert baseline.selections == modified.selections
    assert np.allclose(baseline.holdout_predictive, modified.holdout_predictive)
    # Only the scored log-loss at the altered day may change, and it must equal
    # the predictive log-probability of the altered category.
    new_category = int(altered[day, held])
    assert modified.holdout_logloss[day] == pytest.approx(
        -np.log(modified.holdout_predictive[day, new_category - 1])
    )
    mask = np.ones(len(case.true_states), dtype=bool)
    mask[day] = False
    assert np.allclose(
        baseline.holdout_logloss[mask], modified.holdout_logloss[mask]
    )


# ---------------------------------------------------------------------------
# Reconstruction metric.
# ---------------------------------------------------------------------------


def test_reconstruction_metric_is_log_loss_of_predictive() -> None:
    case = prepare_case(SMALL, SYN_001_M, 0)
    run = _run_pair(case, "adaptive")
    for t in range(len(case.true_states)):
        category = int(case.observations[t, int(case.holdout[t])])
        assert run.holdout_logloss[t] == pytest.approx(
            -np.log(run.holdout_predictive[t, category - 1])
        )


def test_predictive_matches_kernel_for_single_particle() -> None:
    design = AS1Design(horizon_days=3, n_particles=1)
    case = prepare_case(design, SYN_001_M, 0)
    seed = 123
    run = run_policy(case, design, "full", filter_seed=seed)
    particle = np.random.default_rng(seed).uniform(
        design.x0_low, design.x0_high, (1, 5)
    )[0]
    held = int(case.holdout[0])
    expected = channel_probabilities(
        SYN_OBS_BATTERY_5D[held], tuple(particle), case.contexts[0]
    )
    assert np.allclose(run.holdout_predictive[0], np.asarray(expected))


# ---------------------------------------------------------------------------
# Frozen misspecified generator.
# ---------------------------------------------------------------------------


def test_misspecified_generator_is_frozen_and_valid() -> None:
    for i in range(5):
        for j in range(5):
            nominal = SYN_001_M[i][j]
            value = AS1_MISSPEC_M[i][j]
            if (i, j) in AS1_PERTURBED_M_ENTRIES:
                assert value == nominal * AS1_MISSPEC_FACTOR
                assert nominal != 0.0
            else:
                assert value == nominal
    validate_matrix_candidates(AS1_MISSPEC_M, SYN_001_B, SYN_001_E)
    for i in range(5):
        assert abs(AS1_MISSPEC_M[i][i]) < 1.0


def test_random_policy_requires_seed() -> None:
    case = prepare_case(SMALL, SYN_001_M, 0)
    with pytest.raises(ParticleFilterError):
        run_policy(case, SMALL, "random", filter_seed=1, policy_seed=None)
    with pytest.raises(ParticleFilterError):
        run_policy(case, SMALL, "adaptive", filter_seed=1, policy_seed=5)
