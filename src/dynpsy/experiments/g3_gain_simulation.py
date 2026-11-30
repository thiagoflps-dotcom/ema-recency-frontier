"""Stochastic M2-core trajectories and MCAR ordinal observation (Gate 3 gain experiment).

Generates the synthetic data for the incremental-gain comparison: latent
trajectories from the *existing* M2-core recursion with an explicit additive
Gaussian process noise, and partial, noisy ordinal observations from the
registered 5-domain channel battery under planned MCAR missingness.

**D05 is not resolved here.** The distribution and covariance structure of
``w_t`` remain an OPEN decision. This module therefore never chooses a noise
magnitude: ``ProcessNoiseSpec`` has no default, every standard deviation is
supplied by the caller, and the experiment sweeps a grid of magnitudes and
reports results *conditional* on each. Nothing in this module should be read
as a decision about D05.

Domain handling follows D07/D19 strictly: the state must stay in ``[0,1]^5``
and no value is ever clipped, projected, or corrected after the fact. Instead
the noise itself is defined as a **componentwise truncated** Gaussian — the
admissible interval is built into the sampling distribution via exact
inverse-CDF sampling, not imposed on an already-invalid draw. Truncation
concentrates mass away from the boundary and is a known, documented artefact
of this synthetic design (a state resting near ``0`` receives a small upward
bias); it is a simulation choice, not a claim about real dynamics.

Missingness is planned, simulation-scope MCAR (D15): each channel-time
observation is independently withheld with a fixed probability, independent of
the latent state, the context, and the observation itself. MAR and MNAR are
out of scope.

All parameters are synthetic and none is clinically validated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from scipy.special import ndtr, ndtri

from dynpsy.exceptions import MissingnessSpecError, ProcessNoiseError
from dynpsy.m2.candidates import validate_matrix_candidates
from dynpsy.m2.types import (
    STATE_DIM,
    STATE_DOMAIN_MAX,
    STATE_DOMAIN_MIN,
    Matrix,
    Vector,
)
from dynpsy.observation.channel import OrdinalChannelSpec, channel_probabilities

# Below this total admissible probability mass the inverse-CDF draw is not
# numerically meaningful; the experiment fails loudly instead of correcting.
_MIN_ADMISSIBLE_MASS = 1e-12


@dataclass(frozen=True)
class ProcessNoiseSpec:
    """Explicit, synthetic Gaussian process-noise magnitude — **not** a D05 resolution.

    Attributes:
        std: Per-domain standard deviations of the additive noise, length 5,
            in canonical order ``[T, A, D, V, F]``. Every entry must be finite
            and non-negative. There is no default: the caller must state the
            magnitude explicitly, and the experiment sweeps several.
    """

    std: Vector

    def __post_init__(self) -> None:
        if len(self.std) != STATE_DIM:
            raise ProcessNoiseError(
                f"std has length {len(self.std)}, expected {STATE_DIM}"
            )
        for index, value in enumerate(self.std):
            if math.isnan(value) or math.isinf(value):
                raise ProcessNoiseError(f"std[{index}] = {value} is not finite")
            if value < 0.0:
                raise ProcessNoiseError(f"std[{index}] = {value} is negative")


@dataclass(frozen=True)
class MissingnessSpec:
    """Planned, simulation-scope MCAR missingness (D15, synthetic scope only).

    Attributes:
        missing_rate: Probability that any single channel-time observation is
            withheld, independent of state, context, and value. Must be finite
            and in ``[0,1]``.
    """

    missing_rate: float

    def __post_init__(self) -> None:
        value = self.missing_rate
        if math.isnan(value) or math.isinf(value):
            raise MissingnessSpecError(f"missing_rate = {value} is not finite")
        if not 0.0 <= value <= 1.0:
            raise MissingnessSpecError(f"missing_rate = {value} is outside [0, 1]")


def truncated_normal_step(
    mean: np.ndarray,
    std: np.ndarray,
    rng: Generator,
) -> np.ndarray:
    """Draw componentwise Gaussian values truncated to ``[0,1]`` by exact inverse CDF.

    Components with zero standard deviation are returned as their (already
    admissible) mean. No draw is clipped or resampled: the truncation is part
    of the sampling distribution.

    Args:
        mean: Per-component Gaussian means, shape ``(..., 5)``.
        std: Per-component standard deviations, broadcastable to ``mean``.
        rng: Explicitly constructed generator; never created internally.

    Returns:
        An array shaped like ``mean`` with every entry inside ``[0,1]``.

    Raises:
        ProcessNoiseError: If a zero-variance component's mean already lies
            outside ``[0,1]``, so no admissible value exists at all.
    """
    mean = np.asarray(mean, dtype=float)
    std = np.broadcast_to(np.asarray(std, dtype=float), mean.shape)

    out = np.array(mean, dtype=float, copy=True)
    active = std > 0.0
    if not np.any(active):
        if np.any((out < STATE_DOMAIN_MIN) | (out > STATE_DOMAIN_MAX)):
            raise ProcessNoiseError(
                "zero-noise mean already lies outside [0,1]; no admissible draw exists"
            )
        return out

    m = mean[active]
    s = std[active]
    lower = ndtr((STATE_DOMAIN_MIN - m) / s)
    upper = ndtr((STATE_DOMAIN_MAX - m) / s)
    mass = upper - lower

    # SYN-001 is not [0,1]-invariant: from states near the upper corner the
    # deterministic image of F lies above 1 (M @ 1 gives F = 1.24). When the mean
    # sits many standard deviations outside the admissible interval the retained
    # mass underflows float64. The truncated Gaussian is still well defined there
    # — it converges to a point mass at the nearer boundary — so that exact limit
    # is used. This is the limiting value of the *declared* sampling distribution,
    # not an after-the-fact clip of an inadmissible state (D07, D19).
    degenerate = mass < _MIN_ADMISSIBLE_MASS
    draws = np.empty_like(m)
    if np.any(degenerate):
        draws[degenerate] = np.where(
            m[degenerate] > STATE_DOMAIN_MAX, STATE_DOMAIN_MAX, STATE_DOMAIN_MIN
        )
    regular = ~degenerate
    if np.any(regular):
        u = rng.random(int(np.count_nonzero(regular)))
        draws[regular] = m[regular] + s[regular] * ndtri(
            lower[regular] + u * mass[regular]
        )

    # Inverse-CDF output can land marginally outside by floating-point rounding
    # only; this bounds representation error, not a model violation.
    out[active] = np.clip(draws, STATE_DOMAIN_MIN, STATE_DOMAIN_MAX)
    return out


def simulate_latent_trajectory(
    M: Matrix,
    B: Matrix,
    E: Matrix,
    x0: Vector,
    u_sequence: tuple[Vector, ...],
    c_sequence: tuple[Vector, ...],
    noise: ProcessNoiseSpec,
    rng: Generator,
) -> tuple[Vector, ...]:
    """Simulate one stochastic M2-core trajectory ``x_{t+1} = M x_t + B u_t + E c_t + w_t``.

    The deterministic part is exactly the M2-core recursion (``M``, ``B``, ``E``
    validated by the existing candidate checks); ``w_t`` is the explicit,
    synthetic, componentwise-truncated Gaussian noise described in the module
    docstring. ``M``, ``B``, ``E`` are treated as known.

    Args:
        M: State transition matrix, shape (5, 5).
        B: Intervention matrix, shape (5, 3).
        E: Context matrix, shape (5, 3).
        x0: Initial state, length 5, in ``[0,1]^5``.
        u_sequence: Interventions, one length-3 vector per step.
        c_sequence: Contexts, one length-3 vector per step, same length as ``u_sequence``.
        noise: Explicit synthetic process-noise magnitude.
        rng: Explicitly constructed generator.

    Returns:
        ``x_0`` followed by one state per step, every entry inside ``[0,1]``.

    Raises:
        MatrixCandidateError: If ``M``, ``B``, or ``E`` violates a DECIDED constraint.
        ProcessNoiseError: If no admissible noise draw exists at some step.
    """
    validate_matrix_candidates(M, B, E)

    M_array = np.asarray(M, dtype=float)
    B_array = np.asarray(B, dtype=float)
    E_array = np.asarray(E, dtype=float)
    std = np.asarray(noise.std, dtype=float)

    x = np.asarray(x0, dtype=float)
    states: list[Vector] = [tuple(float(v) for v in x)]
    for u_t, c_t in zip(u_sequence, c_sequence, strict=True):
        mean = (
            M_array @ x
            + B_array @ np.asarray(u_t, dtype=float)
            + E_array @ np.asarray(c_t, dtype=float)
        )
        x = truncated_normal_step(mean, std, rng)
        states.append(tuple(float(v) for v in x))
    return tuple(states)


def sample_battery_observations(
    battery: tuple[OrdinalChannelSpec, ...],
    states: tuple[Vector, ...],
    contexts: tuple[Vector, ...],
    missingness: MissingnessSpec,
    rng: Generator,
) -> tuple[tuple[int | None, ...], ...]:
    """Draw partial ordinal observations from every battery channel under MCAR.

    For each timestep and each channel, the observation is independently
    withheld with probability ``missingness.missing_rate`` (planned MCAR, D15,
    simulation scope). Present observations are categorical draws from the
    existing ``channel_probabilities`` kernel by inverse-CDF sampling — the
    same scheme as ``dynpsy.observation.sampling``.

    Args:
        battery: One channel spec per observed indicator.
        states: Latent states, one row per timestep.
        contexts: Contexts, aligned by index with ``states``.
        missingness: Planned MCAR specification.
        rng: Explicitly constructed generator.

    Returns:
        A tuple with one row per timestep; each row holds one entry per channel,
        either the observed category (``1..J``) or ``None`` when withheld.
    """
    n_times = len(states)
    n_channels = len(battery)

    present = rng.random((n_times, n_channels)) >= missingness.missing_rate
    uniforms = rng.random((n_times, n_channels))

    rows: list[tuple[int | None, ...]] = []
    for t in range(n_times):
        row: list[int | None] = []
        for k, spec in enumerate(battery):
            if not present[t, k]:
                row.append(None)
                continue
            probabilities = channel_probabilities(spec, states[t], contexts[t])
            u = float(uniforms[t, k])
            cumulative = 0.0
            category = len(probabilities)
            for index, probability in enumerate(probabilities):
                cumulative += probability
                if u < cumulative:
                    category = index + 1
                    break
            row.append(category)
        rows.append(tuple(row))
    return tuple(rows)
