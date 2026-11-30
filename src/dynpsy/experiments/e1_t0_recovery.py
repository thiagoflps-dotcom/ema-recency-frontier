"""E1 — recovery of ``T_0`` alone, with known SYN-001 dynamics (Gate 2, Part 4).

Demonstrates the simplest possible inversion: given known dynamics
(``SYN_001_M``/``B``/``E``), a known, fixed sequence of interventions/contexts,
and the ``SYN_OBS_001`` channel (D04, ``a = [4,0,0,0,0]``, so the channel
depends only on ``T_t``), only ``T_0`` is estimated from replicated
categorical observations — ``A_0``, ``D_0``, ``V_0``, ``F_0`` are held fixed
purely to generate the trajectory and are never estimated. This module does
not perform state filtering or general parameter estimation; it profiles a
one-dimensional log-likelihood in ``T_0`` and estimates it by bounded
unidimensional optimization (``scipy.optimize.minimize_scalar``, no
optimizer of its own is implemented).
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from scipy.optimize import minimize_scalar

from dynpsy.exceptions import ExperimentDesignError
from dynpsy.experiments.synthetic_design import (
    E1_FLATNESS_OTHER_STATE_GRID,
    E1_NUM_STEPS,
    E1_OTHER_STATES_FIXED,
    E1_T0_TRUE,
    SYN_001_B,
    SYN_001_E,
    SYN_001_M,
    ZERO_CONTEXT,
    ZERO_INTERVENTION,
)
from dynpsy.m2.trajectory import run_trajectory
from dynpsy.m2.types import Matrix, Vector
from dynpsy.observation import (
    SYN_OBS_001,
    OrdinalChannelSpec,
    log_likelihood,
    sample_ordered_logit_trajectory,
)


def true_state_trajectory(
    t0: float,
    other_states: float = E1_OTHER_STATES_FIXED,
    num_steps: int = E1_NUM_STEPS,
) -> Matrix:
    """Compute the SYN-001 state trajectory for ``x0 = (t0, other_states x4)``.

    Uses ``run_trajectory`` (M2-P4) under the fixed, zero intervention and
    context sequences of this experiment's design (``synthetic_design``); no
    dynamics are reimplemented here. The terminal state (which has no
    matching context, D19/alignment) is dropped, so the returned matrix is
    already aligned with a same-length, all-zero context sequence.

    Args:
        t0: Candidate or true value of ``T_0``, in ``[0, 1]``.
        other_states: Shared fixed value of ``A_0``, ``D_0``, ``V_0``, ``F_0``.
        num_steps: Number of trajectory steps (and observations produced).

    Returns:
        A matrix of shape ``(num_steps, 5)``: ``x_0`` through ``x_{num_steps-1}``.

    Raises:
        DomainError: If ``x0`` itself falls outside ``[0,1]^5``.
        ExperimentDesignError: If the trajectory exits ``[0,1]^5`` before
            ``num_steps`` states are produced — this experiment's design was
            verified in advance to avoid this for ``t0 in [0,1]`` combined
            with ``other_states`` in ``E1_FLATNESS_OTHER_STATE_GRID`` (or
            ``E1_OTHER_STATES_FIXED``) over ``E1_NUM_STEPS`` steps, so a
            violation indicates the design assumption no longer holds for
              the arguments supplied.
    """
    x0: Vector = (t0, other_states, other_states, other_states, other_states)
    u_sequence = tuple(ZERO_INTERVENTION for _ in range(num_steps))
    c_sequence = tuple(ZERO_CONTEXT for _ in range(num_steps))
    result = run_trajectory(SYN_001_M, SYN_001_B, SYN_001_E, x0, u_sequence, c_sequence)
    if not result.domain_admissible:
        raise ExperimentDesignError(
            f"true_state_trajectory(t0={t0}, other_states={other_states}) left "
            f"[0,1]^5 at step {result.violation_step}: {result.violation_state}"
        )
    return result.states[:-1]


def context_sequence(num_steps: int = E1_NUM_STEPS) -> Matrix:
    """Return the fixed, all-zero context sequence used throughout E1."""
    return tuple(ZERO_CONTEXT for _ in range(num_steps))


def generate_replicated_observations(
    t0_true: float,
    num_replicates: int,
    rng: Generator,
    spec: OrdinalChannelSpec = SYN_OBS_001,
    other_states: float = E1_OTHER_STATES_FIXED,
    num_steps: int = E1_NUM_STEPS,
) -> tuple[int, ...]:
    """Draw ``num_replicates`` independent replicate sequences of categorical observations.

    The underlying trajectory (``true_state_trajectory(t0_true, ...)``) is
    fixed and known; only the categorical draws vary across replicates, via
    ``sample_ordered_logit_trajectory``, advancing the single supplied
    ``rng`` sequentially (replicate 0's ``num_steps`` draws, then
    replicate 1's, and so on) so the whole run is reproducible for a given
    seed.

    Args:
        t0_true: The true value of ``T_0`` used to generate the trajectory.
        num_replicates: Number of independent replicate observation sequences.
        rng: An explicitly constructed ``numpy.random.Generator``.
        spec: The observation channel (default ``SYN_OBS_001``).
        other_states: Shared fixed value of ``A_0``, ``D_0``, ``V_0``, ``F_0``.
        num_steps: Number of trajectory steps per replicate.

    Returns:
        A flat tuple of length ``num_replicates * num_steps`` of sampled
        ordinal categories, replicate-major (all of replicate 0, then all of
        replicate 1, ...).
    """
    states = true_state_trajectory(t0_true, other_states, num_steps)
    contexts = context_sequence(num_steps)
    categories: list[int] = []
    for _ in range(num_replicates):
        categories.extend(sample_ordered_logit_trajectory(spec, states, contexts, rng))
    return tuple(categories)


def profiled_log_likelihood(
    t0_candidate: float,
    categories: tuple[int, ...],
    num_replicates: int,
    spec: OrdinalChannelSpec = SYN_OBS_001,
    other_states: float = E1_OTHER_STATES_FIXED,
    num_steps: int = E1_NUM_STEPS,
) -> float:
    """Log-likelihood of ``categories`` profiled over a candidate ``T_0``.

    Recomputes the (deterministic, known-dynamics) state trajectory at
    ``t0_candidate`` — holding ``other_states`` fixed exactly as in
    ``true_state_trajectory`` — tiles it across ``num_replicates`` replicate
    blocks to match ``categories``, and evaluates
    ``dynpsy.observation.log_likelihood`` against the observed (fixed,
    already-sampled) categories. No re-sampling occurs here.

    Args:
        t0_candidate: Candidate value of ``T_0``, in ``[0, 1]``.
        categories: Flat, replicate-major categories, length
            ``num_replicates * num_steps`` (as returned by
            ``generate_replicated_observations``).
        num_replicates: Number of replicate blocks represented in ``categories``.
        spec: The observation channel (default ``SYN_OBS_001``).
        other_states: Shared fixed value of ``A_0``, ``D_0``, ``V_0``, ``F_0``.
        num_steps: Number of trajectory steps per replicate.

    Returns:
        The total log-likelihood at ``t0_candidate``, a finite, non-positive
        float.
    """
    states_candidate = true_state_trajectory(t0_candidate, other_states, num_steps)
    contexts = context_sequence(num_steps)
    states_tiled = states_candidate * num_replicates
    contexts_tiled = contexts * num_replicates
    return log_likelihood(spec, states_tiled, contexts_tiled, categories)


def estimate_t0(
    categories: tuple[int, ...],
    num_replicates: int,
    spec: OrdinalChannelSpec = SYN_OBS_001,
    other_states: float = E1_OTHER_STATES_FIXED,
    num_steps: int = E1_NUM_STEPS,
) -> float:
    """Estimate ``T_0`` by bounded unidimensional maximization of the profiled log-likelihood.

    Uses ``scipy.optimize.minimize_scalar`` (method ``"bounded"``, bounds
    ``[0, 1]``) on the negative profiled log-likelihood; no optimizer is
    implemented from scratch.

    Args:
        categories: Flat, replicate-major categories (as returned by
            ``generate_replicated_observations``).
        num_replicates: Number of replicate blocks represented in ``categories``.
        spec: The observation channel (default ``SYN_OBS_001``).
        other_states: Shared fixed value of ``A_0``, ``D_0``, ``V_0``, ``F_0``.
        num_steps: Number of trajectory steps per replicate.

    Returns:
        The estimated ``T_0`` in ``[0, 1]``.

    Raises:
        ExperimentDesignError: If the bounded optimizer does not converge.
    """

    def negative_log_likelihood(t0_candidate: float) -> float:
        return -profiled_log_likelihood(
            t0_candidate, categories, num_replicates, spec, other_states, num_steps
        )

    result = minimize_scalar(
        negative_log_likelihood,
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-8},
    )
    if not result.success:
        raise ExperimentDesignError(f"E1 T_0 optimizer did not converge: {result.message}")
    return float(result.x)


@dataclass(frozen=True)
class E1SeedResult:
    """Result of one E1 replicate-run/seed combination.

    Attributes:
        seed: The RNG seed used to generate this run's observations.
        num_replicates: Number of replicate observation sequences used.
        t0_true: The true ``T_0`` used to generate the observations.
        t0_hat: The estimated ``T_0``.
        error: ``t0_hat - t0_true``.
    """

    seed: int
    num_replicates: int
    t0_true: float
    t0_hat: float
    error: float


@dataclass(frozen=True)
class E1SampleSizeSummary:
    """Aggregate E1 recovery metrics across seeds, for one replicate count.

    Attributes:
        num_replicates: Number of replicate observation sequences used.
        t0_true: The true ``T_0`` used to generate the observations.
        seed_results: One ``E1SeedResult`` per seed.
        bias: Mean signed error across seeds.
        rmse: Root-mean-squared error across seeds.
        median_absolute_error: Median of ``|error|`` across seeds.
    """

    num_replicates: int
    t0_true: float
    seed_results: tuple[E1SeedResult, ...]
    bias: float
    rmse: float
    median_absolute_error: float


def run_e1_for_sample_size(
    num_replicates: int,
    seeds: tuple[int, ...],
    t0_true: float = E1_T0_TRUE,
    spec: OrdinalChannelSpec = SYN_OBS_001,
    other_states: float = E1_OTHER_STATES_FIXED,
    num_steps: int = E1_NUM_STEPS,
) -> E1SampleSizeSummary:
    """Run E1 (generate observations, estimate ``T_0``) once per seed, for one replicate count.

    Args:
        num_replicates: Number of replicate observation sequences per seed.
        seeds: Fixed, documented list of RNG seeds, one independent run each.
        t0_true: The true ``T_0`` used to generate the observations.
        spec: The observation channel (default ``SYN_OBS_001``).
        other_states: Shared fixed value of ``A_0``, ``D_0``, ``V_0``, ``F_0``.
        num_steps: Number of trajectory steps per replicate.

    Returns:
        An ``E1SampleSizeSummary`` with one ``E1SeedResult`` per seed and
        aggregate bias/RMSE/median-absolute-error metrics.
    """
    seed_results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        categories = generate_replicated_observations(
            t0_true, num_replicates, rng, spec, other_states, num_steps
        )
        t0_hat = estimate_t0(categories, num_replicates, spec, other_states, num_steps)
        seed_results.append(
            E1SeedResult(
                seed=seed,
                num_replicates=num_replicates,
                t0_true=t0_true,
                t0_hat=t0_hat,
                error=t0_hat - t0_true,
            )
        )

    errors = tuple(r.error for r in seed_results)
    bias = sum(errors) / len(errors)
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    median_absolute_error = statistics.median(abs(error) for error in errors)
    return E1SampleSizeSummary(
        num_replicates=num_replicates,
        t0_true=t0_true,
        seed_results=tuple(seed_results),
        bias=bias,
        rmse=rmse,
        median_absolute_error=median_absolute_error,
    )


def check_t0_channel_invariance(
    t0_true: float = E1_T0_TRUE,
    other_state_grid: tuple[float, ...] = E1_FLATNESS_OTHER_STATE_GRID,
    spec: OrdinalChannelSpec = SYN_OBS_001,
    num_steps: int = E1_NUM_STEPS,
) -> float:
    """Confirm the T-only channel's log-likelihood is invariant to ``A_0, D_0, V_0, F_0``.

    Holds ``T_0`` fixed and recomputes the trajectory for every value in
    ``other_state_grid`` (shared across ``A_0``, ``D_0``, ``V_0``, ``F_0``),
    evaluating the log-likelihood of one fixed, arbitrary reference category
    sequence (all-category-1) at each. Because ``SYN_OBS_001`` loads only on
    ``T_t`` (``a = [4,0,0,0,0]``) and SYN-001's ``T`` row of ``M`` is
    ``[0.70, 0, 0, 0, 0]`` (D12: `T`'s row depends only on `T_t`, `u_t`,
    `c_t`), the ``T`` trajectory — and hence every channel log-probability —
    does not depend on ``A_0, D_0, V_0, F_0`` at all; this function makes
    that structural invariance numerically explicit rather than assumed.

    Args:
        t0_true: The fixed value of ``T_0`` held constant across the grid.
        other_state_grid: Values of ``A_0 = D_0 = V_0 = F_0`` to probe.
        spec: The observation channel (default ``SYN_OBS_001``).
        num_steps: Number of trajectory steps.

    Returns:
        The maximum absolute difference in total log-likelihood between any
        two values in ``other_state_grid``, expected to be at most ``1e-12``
        (D22 non-observability of ``A, D, V, F`` under a T-only channel).
    """
    reference_categories = tuple(1 for _ in range(num_steps))
    contexts = context_sequence(num_steps)

    log_likelihoods = [
        log_likelihood(
            spec,
            true_state_trajectory(t0_true, other_states, num_steps),
            contexts,
            reference_categories,
        )
        for other_states in other_state_grid
    ]
    return max(log_likelihoods) - min(log_likelihoods)
