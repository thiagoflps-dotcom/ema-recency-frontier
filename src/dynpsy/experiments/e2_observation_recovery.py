"""E2 — joint recovery of ``a_T`` and thresholds from known states (Gate 2, Part 5).

Given known states ``x_n`` and contexts ``c_n`` (``b = 0``, no intercept,
positive loading sign known in advance), jointly estimates the pure loading
on ``T`` (``a_T > 0``) and four strictly increasing thresholds by maximum
likelihood, using an unconstrained reparametrization and
``scipy.optimize.minimize`` (no optimizer implemented from scratch).
Loadings on ``A, D, V, F`` are never estimated — they are fixed at 0
throughout, matching the D22 scale-anchor convention (one pure, known,
non-zero loading per anchored state).
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy.random import Generator
from scipy.optimize import minimize

from dynpsy.exceptions import ExperimentDesignError
from dynpsy.experiments.synthetic_design import E2_OTHER_STATES_FIXED, ZERO_CONTEXT
from dynpsy.m2.types import Matrix, Vector
from dynpsy.observation import (
    SYN_OBS_001,
    OrdinalChannelSpec,
    channel_probabilities,
    log_likelihood,
    sample_ordered_logit_trajectory,
)

Theta = tuple[float, float, float, float, float]
Thresholds4 = tuple[float, float, float, float]


def stable_softplus(z: float) -> float:
    """Numerically stable ``softplus(z) = log(1 + exp(z))``, safe for large-magnitude ``z``."""
    if z > 0.0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def unconstrained_to_a_t(alpha: float) -> float:
    """Map an unconstrained ``alpha`` to a strictly positive loading ``a_T = exp(alpha)``."""
    return math.exp(alpha)


def unconstrained_to_thresholds(gamma_1: float, deltas: tuple[float, float, float]) -> Thresholds4:
    """Map unconstrained ``(gamma_1, deltas)`` to four strictly increasing thresholds.

    ``tau_1 = gamma_1``; ``tau_j = tau_{j-1} + softplus(delta_j)`` for
    ``j = 2, 3, 4``. Since ``softplus`` is always strictly positive, the
    resulting thresholds are strictly increasing for any finite input.
    """
    tau_1 = gamma_1
    tau_2 = tau_1 + stable_softplus(deltas[0])
    tau_3 = tau_2 + stable_softplus(deltas[1])
    tau_4 = tau_3 + stable_softplus(deltas[2])
    return (tau_1, tau_2, tau_3, tau_4)


def unpack_theta(theta: Theta) -> tuple[float, Thresholds4]:
    """Decode an unconstrained parameter vector into ``(a_T, thresholds)``."""
    alpha, gamma_1, delta_2, delta_3, delta_4 = theta
    a_t = unconstrained_to_a_t(alpha)
    thresholds = unconstrained_to_thresholds(gamma_1, (delta_2, delta_3, delta_4))
    return a_t, thresholds


def _spec_from_theta(theta: Theta) -> OrdinalChannelSpec:
    a_t, thresholds = unpack_theta(theta)
    return OrdinalChannelSpec(
        channel_id="E2-FIT",
        name="E2 candidate fit (T-only, no intercept)",
        num_categories=5,
        a=(a_t, 0.0, 0.0, 0.0, 0.0),
        b=(0.0, 0.0, 0.0),
        thresholds=thresholds,
        clinically_calibrated=False,
    )


def negative_log_likelihood(
    theta: npt.NDArray[np.float64],
    states: Matrix,
    contexts: Matrix,
    categories: tuple[int, ...],
) -> float:
    """Negative log-likelihood of ``categories`` under the candidate ``theta`` (D04).

    Args:
        theta: Unconstrained parameter vector ``(alpha, gamma_1, delta_2,
            delta_3, delta_4)``, as supplied by ``scipy.optimize.minimize``.
        states: Known latent states, shape ``(N, 5)``.
        contexts: Known contexts, shape ``(N, 3)``.
        categories: Observed ordinal categories, length ``N``.

    Returns:
        The negative total log-likelihood, a finite float.
    """
    theta_tuple: Theta = tuple(float(v) for v in theta)  # type: ignore[assignment]
    spec = _spec_from_theta(theta_tuple)
    return -log_likelihood(spec, states, contexts, categories)


def build_grid_states_and_contexts(
    t_range: tuple[float, float],
    grid_points: int,
    replicates_per_point: int,
    other_states: float = E2_OTHER_STATES_FIXED,
) -> tuple[Matrix, Matrix]:
    """Build a deterministic set of known states with ``T`` on an evenly spaced grid.

    ``A, D, V, F`` are held fixed at ``other_states`` for every row — the
    fitted channel never loads on them, so their value does not affect the
    recovery, only ``T`` varies structurally.

    Args:
        t_range: ``(t_min, t_max)``, inclusive, of the ``T`` grid.
        grid_points: Number of distinct ``T`` grid points ``K``.
        replicates_per_point: Number of repeated rows per grid point ``M``
            (each will receive an independent categorical draw).
        other_states: Shared fixed value of ``A``, ``D``, ``V``, ``F``.

    Returns:
        ``(states, contexts)``, each of length ``K * M``, grid-point-major
        (all ``M`` replicates of grid point 0, then all of grid point 1, ...).
    """
    t_min, t_max = t_range
    if grid_points < 2:
        step = 0.0
    else:
        step = (t_max - t_min) / (grid_points - 1)
    t_grid = tuple(t_min + i * step for i in range(grid_points))

    states: list[Vector] = []
    for t_value in t_grid:
        row: Vector = (t_value, other_states, other_states, other_states, other_states)
        states.extend([row] * replicates_per_point)
    contexts = tuple(ZERO_CONTEXT for _ in states)
    return tuple(states), contexts


def sample_observations(
    states: Matrix, contexts: Matrix, rng: Generator, spec: OrdinalChannelSpec = SYN_OBS_001
) -> tuple[int, ...]:
    """Draw one categorical observation per aligned ``(x_n, c_n)`` row, from the true channel.

    Thin, explicit wrapper over ``sample_ordered_logit_trajectory`` — no
    sampling mathematics is reimplemented here.
    """
    return sample_ordered_logit_trajectory(spec, states, contexts, rng)


def top_category_probability_at_t_max(
    t_range: tuple[float, float],
    true_spec: OrdinalChannelSpec = SYN_OBS_001,
    other_states: float = E2_OTHER_STATES_FIXED,
) -> float:
    """True probability of the top ordinal category at the upper end of ``t_range``.

    A design whose ``T`` grid never approaches the region where the top
    category dominates carries little empirical information to locate the
    upper thresholds precisely — categories near the top are rarely, if
    ever, observed. This is a structural, deterministic property of the
    design and the true channel (no sampling or fitting).

    Args:
        t_range: ``(t_min, t_max)`` of the ``T`` grid; only ``t_max`` is used.
        true_spec: The channel whose true parameters are evaluated (default
            ``SYN_OBS_001``).
        other_states: Shared fixed value of ``A``, ``D``, ``V``, ``F``
            (irrelevant to the result, since ``true_spec`` loads only on ``T``).

    Returns:
        ``P(y = num_categories | x, c)`` at ``T = t_max``, the other states
        fixed at ``other_states``, and ``c = 0``.
    """
    _, t_max = t_range
    x: Vector = (t_max, other_states, other_states, other_states, other_states)
    probabilities = channel_probabilities(true_spec, x, ZERO_CONTEXT)
    return probabilities[-1]


@dataclass(frozen=True)
class E2FitResult:
    """Result of one maximum-likelihood fit of ``(a_T, thresholds)``.

    Attributes:
        a_t_hat: Estimated ``a_T > 0``.
        thresholds_hat: Estimated, strictly increasing thresholds, length 4.
        converged: Whether at least one deterministic starting point converged.
        num_converged_starts: How many of the deterministic starting points converged.
        log_likelihood: Log-likelihood at the best converged fit.
    """

    a_t_hat: float
    thresholds_hat: Thresholds4
    converged: bool
    num_converged_starts: int
    log_likelihood: float


def fit_e2(
    states: Matrix,
    contexts: Matrix,
    categories: tuple[int, ...],
    initial_thetas: tuple[Theta, ...],
) -> E2FitResult:
    """Fit ``(a_T, thresholds)`` by maximum likelihood from a fixed set of deterministic starts.

    Runs ``scipy.optimize.minimize`` (method ``"BFGS"``) from every point in
    ``initial_thetas`` (no random initialization) and selects, among the
    converged runs, the one with the highest log-likelihood (lowest negative
    log-likelihood).

    Args:
        states: Known latent states, shape ``(N, 5)``.
        contexts: Known contexts, shape ``(N, 3)``.
        categories: Observed ordinal categories, length ``N``.
        initial_thetas: Fixed, deterministic starting points in the
            unconstrained parametrization.

    Returns:
        An ``E2FitResult`` describing the best converged fit.

    Raises:
        ExperimentDesignError: If none of ``initial_thetas`` converges.
    """
    best_theta: Theta | None = None
    best_fun = math.inf
    num_converged = 0

    for theta_0 in initial_thetas:
        result = minimize(
            negative_log_likelihood,
            x0=np.array(theta_0, dtype=float),
            args=(states, contexts, categories),
            method="L-BFGS-B",
        )
        if result.success:
            num_converged += 1
            if result.fun < best_fun:
                best_fun = float(result.fun)
                best_theta = tuple(float(v) for v in result.x)  # type: ignore[assignment]

    if best_theta is None:
        raise ExperimentDesignError(
            "E2 fit: none of the deterministic initial points converged"
        )

    a_t_hat, thresholds_hat = unpack_theta(best_theta)
    return E2FitResult(
        a_t_hat=a_t_hat,
        thresholds_hat=thresholds_hat,
        converged=True,
        num_converged_starts=num_converged,
        log_likelihood=-best_fun,
    )


@dataclass(frozen=True)
class E2SeedResult:
    """Result of one E2 seed run: one sampled dataset and its fit.

    Attributes:
        seed: The RNG seed used to sample ``categories``.
        fit: The ``E2FitResult`` for this seed's dataset.
    """

    seed: int
    fit: E2FitResult


@dataclass(frozen=True)
class E2DesignSummary:
    """Aggregate E2 recovery metrics across seeds, for one observational design.

    Attributes:
        design_name: Short label (e.g. ``"rich"``, ``"narrow"``).
        t_range: The ``T`` grid range used by this design.
        grid_points: Number of ``T`` grid points ``K``.
        replicates_per_point: Number of replicate draws per grid point ``M``.
        a_t_true: True ``a_T`` used to generate the data.
        thresholds_true: True thresholds used to generate the data.
        seed_results: One ``E2SeedResult`` per seed.
        convergence_rate: Fraction of seeds with at least one converged start.
        a_t_bias: Mean signed error of ``a_T`` across converged seeds.
        a_t_rmse: RMSE of ``a_T`` across converged seeds.
        a_t_median_relative_error: Median of ``|a_T_hat - a_T_true| / a_T_true``
            across converged seeds.
        threshold_median_absolute_error: Median absolute error of each of the
            four thresholds, across converged seeds.
    """

    design_name: str
    t_range: tuple[float, float]
    grid_points: int
    replicates_per_point: int
    a_t_true: float
    thresholds_true: Thresholds4
    seed_results: tuple[E2SeedResult, ...]
    convergence_rate: float
    a_t_bias: float
    a_t_rmse: float
    a_t_median_relative_error: float
    threshold_median_absolute_error: Thresholds4


def run_e2_design(
    design_name: str,
    t_range: tuple[float, float],
    grid_points: int,
    replicates_per_point: int,
    seeds: tuple[int, ...],
    initial_thetas: tuple[Theta, ...],
    true_spec: OrdinalChannelSpec = SYN_OBS_001,
    other_states: float = E2_OTHER_STATES_FIXED,
) -> E2DesignSummary:
    """Run E2 (sample observations, fit) once per seed, for one observational design.

    Args:
        design_name: Short label for this design (e.g. ``"rich"``, ``"narrow"``).
        t_range: ``(t_min, t_max)`` of the ``T`` grid for this design.
        grid_points: Number of distinct ``T`` grid points ``K``.
        replicates_per_point: Number of repeated categorical draws per grid
            point ``M``.
        seeds: Fixed, documented list of RNG seeds, one independent dataset
            and fit each.
        initial_thetas: Fixed, deterministic starting points for every fit.
        true_spec: The channel used to generate the synthetic data (default
            ``SYN_OBS_001``); its ``a[0]`` and ``thresholds`` are the
            recovery targets.
        other_states: Shared fixed value of ``A``, ``D``, ``V``, ``F``.

    Returns:
        An ``E2DesignSummary`` with one fit per seed and aggregate recovery
        metrics.
    """
    states, contexts = build_grid_states_and_contexts(
        t_range, grid_points, replicates_per_point, other_states
    )
    a_t_true = true_spec.a[0]
    thresholds_true: Thresholds4 = tuple(true_spec.thresholds)  # type: ignore[assignment]

    seed_results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        categories = sample_observations(states, contexts, rng, true_spec)
        fit = fit_e2(states, contexts, categories, initial_thetas)
        seed_results.append(E2SeedResult(seed=seed, fit=fit))

    convergence_rate = sum(1 for r in seed_results if r.fit.converged) / len(seed_results)
    converged = [r.fit for r in seed_results if r.fit.converged]
    if len(converged) == 0:
        raise ExperimentDesignError(f"E2 design '{design_name}': no seed converged")

    a_t_errors = tuple(fit.a_t_hat - a_t_true for fit in converged)
    a_t_bias = sum(a_t_errors) / len(a_t_errors)
    a_t_rmse = math.sqrt(sum(e * e for e in a_t_errors) / len(a_t_errors))
    a_t_median_relative_error = statistics.median(
        abs(fit.a_t_hat - a_t_true) / a_t_true for fit in converged
    )
    threshold_median_absolute_error = tuple(
        statistics.median(abs(fit.thresholds_hat[j] - thresholds_true[j]) for fit in converged)
        for j in range(4)
    )

    return E2DesignSummary(
        design_name=design_name,
        t_range=t_range,
        grid_points=grid_points,
        replicates_per_point=replicates_per_point,
        a_t_true=a_t_true,
        thresholds_true=thresholds_true,
        seed_results=tuple(seed_results),
        convergence_rate=convergence_rate,
        a_t_bias=a_t_bias,
        a_t_rmse=a_t_rmse,
        a_t_median_relative_error=a_t_median_relative_error,
        threshold_median_absolute_error=tuple(threshold_median_absolute_error),  # type: ignore[arg-type]
    )
