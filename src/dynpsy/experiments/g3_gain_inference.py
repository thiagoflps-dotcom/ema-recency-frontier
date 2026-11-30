"""Bootstrap particle filter and multidomain ROM comparator (Gate 3 gain experiment).

Two decision arms consuming *exactly the same* partial ordinal observations:

- ``run_particle_filter`` — a bootstrap particle filter over the known M2-core
  dynamics with the existing ordinal likelihood. ``M``, ``B``, ``E`` are known
  and are never estimated. Particles are propagated by the same
  componentwise-truncated Gaussian used by the generator and weighted by the
  ordinal categories actually observed at each step; withheld observations
  simply contribute no likelihood factor. The filter outputs the posterior-mean
  latent trajectory, to which the frozen off-track classifier is applied — the
  filter never sees the true state.
- ``rom_multidomain_flags`` — a pre-specified **per-domain** ROM rule set on the
  observed ordinal categories. It applies one rule per domain and never reduces
  the five domains to a single global mean or sum, which is what distinguishes
  it from the aggregate comparator of G3-O3. A single scalar ``strictness``
  offset shifts every rule monotonically so the arm's global alert rate can be
  calibrated to match the dynamic arm's on a disjoint calibration seed set.

Both arms are causal: at decision time ``t`` each sees only observations up to
and including ``t``. Neither arm has access to the true latent state.

The vectorised ordinal log-probability used inside the filter is a performance
specialisation of the canonical kernel, not a second model: it is checked for
exact agreement with ``channel_log_probabilities`` in the test suite.

All thresholds here are synthetic engineering parameters and none is clinically
validated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from dynpsy.exceptions import ParticleFilterError
from dynpsy.experiments.g3_gain_simulation import ProcessNoiseSpec, truncated_normal_step
from dynpsy.m2.types import STATE_DIM, Matrix, Vector
from dynpsy.observation.channel import OrdinalChannelSpec
from dynpsy.oracle.offtrack import OffTrackClass

# Symptom domains (T, A, D, V) and the functional domain F, canonical order.
_SYMPTOM_INDICES: tuple[int, ...] = (0, 1, 2, 3)
_F_INDEX = 4
_PROBABILITY_FLOOR = 1e-300


@dataclass(frozen=True)
class ParticleFilterConfig:
    """Synthetic configuration of the bootstrap particle filter.

    Attributes:
        n_particles: Number of particles; must be positive.
        resample_threshold: Resample when the effective sample size falls below
            this fraction of ``n_particles``; must lie in ``(0, 1]``.
    """

    n_particles: int = 500
    resample_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.n_particles < 1:
            raise ParticleFilterError(f"n_particles = {self.n_particles} must be positive")
        threshold = self.resample_threshold
        if math.isnan(threshold) or not 0.0 < threshold <= 1.0:
            raise ParticleFilterError(
                f"resample_threshold = {threshold} must lie in (0, 1]"
            )


def channel_log_probability_matrix(
    spec: OrdinalChannelSpec, particles: np.ndarray, context: Vector
) -> np.ndarray:
    """Vectorised ``log P(y = j | x_n, c)`` for every particle and category.

    Mirrors ``dynpsy.observation.channel.channel_log_probabilities`` exactly;
    agreement is asserted in the test suite.

    Args:
        spec: The channel specification.
        particles: Particle states, shape ``(n_particles, 5)``.
        context: The context vector at this step, length 3.

    Returns:
        An array of shape ``(n_particles, spec.num_categories)``.
    """
    a = np.asarray(spec.a, dtype=float)
    b = np.asarray(spec.b, dtype=float)
    eta = particles @ a + float(np.asarray(context, dtype=float) @ b)

    tau = np.asarray(spec.thresholds, dtype=float)
    # Cumulative logistic F_j = sigmoid(tau_j - eta), with F_0 = 0 and F_J = 1.
    cumulative = 1.0 / (1.0 + np.exp(-(tau[None, :] - eta[:, None])))
    lower = np.concatenate([np.zeros((eta.size, 1)), cumulative], axis=1)
    upper = np.concatenate([cumulative, np.ones((eta.size, 1))], axis=1)
    probabilities = np.maximum(upper - lower, _PROBABILITY_FLOOR)
    log_probabilities: np.ndarray = np.log(probabilities)
    return log_probabilities


def _systematic_resample(weights: np.ndarray, rng: Generator) -> np.ndarray:
    """Systematic resampling indices for a normalised weight vector."""
    n = weights.size
    positions = (rng.random() + np.arange(n)) / n
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions)


def run_particle_filter(
    M: Matrix,
    B: Matrix,
    E: Matrix,
    initial_particles: np.ndarray,
    u_sequence: tuple[Vector, ...],
    c_sequence: tuple[Vector, ...],
    battery: tuple[OrdinalChannelSpec, ...],
    observations: tuple[tuple[int | None, ...], ...],
    noise: ProcessNoiseSpec,
    config: ParticleFilterConfig,
    rng: Generator,
) -> tuple[Vector, ...]:
    """Run a bootstrap particle filter and return the posterior-mean trajectory.

    The filter uses the known ``M``, ``B``, ``E`` and the known synthetic noise
    magnitude — nothing is estimated. At step ``t`` particles are propagated (for
    ``t >= 1``) and reweighted by the ordinal categories observed at ``t``;
    channels withheld by MCAR contribute no factor. The returned trajectory is
    causal: entry ``t`` uses only observations up to ``t``.

    Args:
        M: Known state transition matrix, shape (5, 5).
        B: Known intervention matrix, shape (5, 3).
        E: Known context matrix, shape (5, 3).
        initial_particles: Draws from the explicit initial-condition prior,
            shape ``(n_particles, 5)``, every entry in ``[0,1]``.
        u_sequence: Interventions, one length-3 vector per transition step.
        c_sequence: Contexts, one length-3 vector per transition step.
        battery: Channel specs, aligned with the columns of ``observations``.
        observations: One row per timestep; ``None`` marks a withheld channel.
        noise: The known synthetic process-noise magnitude.
        config: Filter configuration.
        rng: Explicitly constructed generator.

    Returns:
        The posterior-mean latent trajectory, one length-5 tuple per timestep,
        every entry inside ``[0,1]``.

    Raises:
        ParticleFilterError: If the particle weights collapse entirely at some step.
        ProcessNoiseError: If no admissible propagation draw exists at some step.
    """
    M_array = np.asarray(M, dtype=float)
    B_array = np.asarray(B, dtype=float)
    E_array = np.asarray(E, dtype=float)
    std = np.asarray(noise.std, dtype=float)

    particles = np.array(initial_particles, dtype=float, copy=True)
    n_particles = particles.shape[0]
    estimates: list[Vector] = []

    for t, row in enumerate(observations):
        if t >= 1:
            drift = (
                B_array @ np.asarray(u_sequence[t - 1], dtype=float)
                + E_array @ np.asarray(c_sequence[t - 1], dtype=float)
            )
            mean = particles @ M_array.T + drift[None, :]
            particles = truncated_normal_step(mean, std[None, :], rng)

        log_weights = np.zeros(n_particles)
        for k, category in enumerate(row):
            if category is None:
                continue
            log_matrix = channel_log_probability_matrix(battery[k], particles, c_sequence[t])
            log_weights += log_matrix[:, category - 1]

        log_weights -= log_weights.max()
        weights = np.exp(log_weights)
        total = weights.sum()
        if not np.isfinite(total) or total <= 0.0:
            raise ParticleFilterError(f"particle weights collapsed at step {t}")
        weights /= total

        estimates.append(tuple(float(v) for v in weights @ particles))

        effective = 1.0 / np.sum(weights**2)
        if effective < config.resample_threshold * n_particles:
            particles = particles[_systematic_resample(weights, rng)]

    return tuple(estimates)


@dataclass(frozen=True)
class RomMultidomainConfig:
    """Pre-specified, per-domain ROM rules on the observed ordinal scale.

    Thresholds are expressed in ordinal-category units (``1..J``). The single
    ``strictness`` offset shifts every rule monotonically — larger values make
    every rule harder to trigger — and is the only quantity calibrated, on a
    disjoint calibration seed set, to match the dynamic arm's global alert rate.

    Attributes:
        baseline_days: Length of the leading baseline window, in days.
        window_days: Length of the trailing current window, in days.
        elevated_category: Mean observed category at or above which a domain
            counts as unfavourable.
        det_rise: Rise in mean observed category, current minus baseline, that
            marks deterioration in a domain.
        response_drop: Drop in mean observed category counted as a response.
        flat_tolerance: Absolute change below which a domain counts as flat.
        min_response_domains: Minimum number of baseline-elevated domains that
            must respond before non-response stops firing.
        min_symptom_domains: Minimum number of improving symptom domains for the
            functional-dissociation rule.
        strictness: Global monotone offset applied to every rule.
    """

    baseline_days: int = 7
    window_days: int = 14
    elevated_category: float = 3.0
    det_rise: float = 0.5
    response_drop: float = 0.5
    flat_tolerance: float = 0.25
    min_response_domains: int = 2
    min_symptom_domains: int = 2
    strictness: float = 0.0


def _window_mean(
    observations: tuple[tuple[int | None, ...], ...],
    channel: int,
    start: int,
    stop: int,
) -> float | None:
    """Mean observed category for ``channel`` over ``[start, stop)``, or ``None`` if empty."""
    values: list[float] = []
    for row in observations[start:stop]:
        category = row[channel]
        if category is not None:
            values.append(float(category))
    if not values:
        return None
    return sum(values) / len(values)


def rom_multidomain_flags(
    observations: tuple[tuple[int | None, ...], ...],
    upto: int,
    config: RomMultidomainConfig,
) -> frozenset[OffTrackClass]:
    """Evaluate the per-domain ROM rules using observations up to index ``upto``.

    Each of the four off-track classes has a direct per-domain analogue computed
    on the observed ordinal categories. Domains whose baseline or current window
    holds no observation are simply not evaluable and contribute nothing — the
    rule set never imputes a missing value.

    Args:
        observations: One row per timestep; ``None`` marks a withheld channel.
        upto: Inclusive index of the current decision time.
        config: The pre-specified rule configuration.

    Returns:
        The set of off-track classes flagged by the comparator at this time.
    """
    delta = config.strictness
    baseline_stop = min(config.baseline_days, upto + 1)
    current_start = max(baseline_stop, upto + 1 - config.window_days)

    # Only domains with at least one observation in *both* windows are evaluable;
    # a missing window is never imputed, the domain simply drops out.
    evaluable: dict[int, tuple[float, float]] = {}
    for channel in range(STATE_DIM):
        baseline_mean = _window_mean(observations, channel, 0, baseline_stop)
        current_mean = _window_mean(observations, channel, current_start, upto + 1)
        if baseline_mean is not None and current_mean is not None:
            evaluable[channel] = (baseline_mean, current_mean)

    flags: set[OffTrackClass] = set()
    elevated = config.elevated_category + delta
    response_drop = config.response_drop - delta

    # DET — any domain rising by at least the deterioration threshold.
    if any(
        current_mean - baseline_mean >= config.det_rise + delta
        for baseline_mean, current_mean in evaluable.values()
    ):
        flags.add(OffTrackClass.DET)

    elevated_domains = {
        d: pair for d, pair in evaluable.items() if pair[0] >= elevated
    }
    responded = [d for d, (b, c) in elevated_domains.items() if b - c >= response_drop]
    still_unfavourable = [d for d, (_, c) in elevated_domains.items() if c >= elevated]

    # NRESP — too few baseline-elevated domains responded, at least one still bad.
    if (
        elevated_domains
        and len(responded) < config.min_response_domains
        and still_unfavourable
    ):
        flags.add(OffTrackClass.NRESP)

    # PLAT — a domain sitting unfavourably flat, neither responding nor rising.
    if any(
        current_mean >= elevated
        and abs(current_mean - baseline_mean) <= config.flat_tolerance
        and baseline_mean - current_mean < response_drop
        for baseline_mean, current_mean in evaluable.values()
    ):
        flags.add(OffTrackClass.PLAT)

    # FUNC — symptoms responding while the functional domain stays unfavourable.
    improved_symptoms = [
        d
        for d in _SYMPTOM_INDICES
        if d in evaluable and evaluable[d][0] - evaluable[d][1] >= response_drop
    ]
    functional = evaluable.get(_F_INDEX)
    if (
        len(improved_symptoms) >= config.min_symptom_domains
        and functional is not None
        and functional[1] >= elevated
        and functional[0] - functional[1] < response_drop
    ):
        flags.add(OffTrackClass.FUNC)

    return frozenset(flags)
