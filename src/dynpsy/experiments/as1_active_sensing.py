"""AS1 — active sensing under a fixed observation budget (minimal decisive experiment).

Question: under a deliberately reduced collection budget, does a policy guided by
the filtering posterior of the known M2-core select ordinal observations that
preserve more observable clinical information than a load-matched random policy?

Three policies over the registered 5-domain ordinal battery, one decision per day:

- ``adaptive`` — exact greedy maximisation of the mutual information between the
  latent state and the candidate channel outcome under the current particle
  approximation, with later picks conditioned on the joint outcome of the already
  selected channels by enumerating their (at most 25) outcome tuples;
- ``random`` — load-matched uniform selection without replacement, same budget
  alternation, same trajectories, same holdout, dedicated seed;
- ``full`` — every available (non-holdout) channel; information ceiling, **not** a
  load-matched comparator.

Frozen design, declared before execution and not adjusted afterwards:

- horizon 120 transitions (121 days); budget alternation ``k_t = 2`` on even days
  and ``3`` on odd days (mean 2.5/day, 302 of 605 items = 49.9%);
- holdout: exactly one channel per day, drawn uniformly per trajectory with a
  dedicated seed, identical across policies; holdout cells are unobservable by
  every policy (including ``full``) and are the only cells scored by the primary
  reconstruction metric — the evaluation set is therefore identical across arms;
- process noise std 0.03 on every domain (middle of the G3 grid; **D05 stays OPEN**);
- misspecified generator: every non-null off-diagonal coupling of ``SYN_001_M``
  and ``M[0][0]`` multiplied by exactly ``1.20`` (``AS1_MISSPEC_M``); ``M`` is lower
  triangular, so the eigenvalues remain the diagonal (0.84, 0.60, 0.65, 0.70, 0.85),
  all inside the unit circle — D12 stability, signs, and sparsity are preserved.
  ``B``, ``E``, the noise magnitude, and the observation battery are unchanged, and
  the filter always uses the *nominal* matrices;
- particle filter: bootstrap filter with carried log-weights and ESS-triggered
  systematic resampling, reusing the canonical ordinal kernel via
  ``channel_log_probability_matrix`` and the generator's ``truncated_normal_step``;
- safety readout: the frozen off-track classifier applied to posterior-mean
  prefixes on the weekly grid (days 21, 28, ..., <= 120); off-track is a secondary
  safety metric here, never the target.

Causality: the day-``t`` selection uses only the pre-update posterior at ``t``
(observations strictly before ``t``); the day-``t`` categories of the selected
channels are revealed only after the selection is committed. No policy, filter, or
metric ever reads the true latent state or an unselected category, except that the
primary metric scores the (never revealed) holdout category against the posterior
predictive.

All parameters are synthetic and none is clinically validated. GO/NO-GO reading of
the outputs is analysed outside this module; nothing here auto-decides.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.random import Generator

from dynpsy.exceptions import ParticleFilterError
from dynpsy.experiments.g3_gain_experiment import _paired_bootstrap_interval
from dynpsy.experiments.g3_gain_inference import channel_log_probability_matrix
from dynpsy.experiments.g3_gain_simulation import (
    MissingnessSpec,
    ProcessNoiseSpec,
    sample_battery_observations,
    simulate_latent_trajectory,
    truncated_normal_step,
)
from dynpsy.experiments.synthetic_design import SYN_001_B, SYN_001_E, SYN_001_M
from dynpsy.m2.types import STATE_DIM, STATE_LABELS, Matrix, Vector
from dynpsy.observation.fixtures import SYN_OBS_BATTERY_5D
from dynpsy.oracle.offtrack import OffTrackClass, classify_offtrack

_CLASSES: tuple[OffTrackClass, ...] = (
    OffTrackClass.DET,
    OffTrackClass.NRESP,
    OffTrackClass.PLAT,
    OffTrackClass.FUNC,
)
_POLICIES: tuple[str, ...] = ("adaptive", "random", "full")
_PROBABILITY_FLOOR = 1e-300
_BRANCH_PRUNE = 1e-12

# ---------------------------------------------------------------------------
# Frozen misspecification of the generator (declared before execution).
# ---------------------------------------------------------------------------

AS1_MISSPEC_FACTOR = 1.20
AS1_PERTURBED_M_ENTRIES: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 0),
    (2, 1),
    (3, 0),
    (4, 0),
    (4, 1),
    (4, 2),
    (4, 3),
)

AS1_MISSPEC_M: Matrix = tuple(
    tuple(
        value * AS1_MISSPEC_FACTOR if (i, j) in AS1_PERTURBED_M_ENTRIES else value
        for j, value in enumerate(row)
    )
    for i, row in enumerate(SYN_001_M)
)


@dataclass(frozen=True)
class AS1Design:
    """Explicit, frozen design of the AS1 active-sensing experiment.

    Attributes:
        horizon_days: Number of transition steps; the trajectory has one more day.
        n_evaluation: Number of evaluation trajectories per generator.
        noise_std: Uniform per-domain process-noise std (D05 stays OPEN).
        x0_low: Lower bound of the uniform initial-condition range.
        x0_high: Upper bound of the uniform initial-condition range.
        u_high: Upper bound of the uniform intervention range (lower bound 0).
        c_low: Lower bound of the uniform context range.
        c_high: Upper bound of the uniform context range.
        n_particles: Particle count of the bootstrap filter.
        resample_threshold: ESS fraction below which systematic resampling fires.
        safety_start_day: First day of the weekly off-track safety grid.
        safety_step_days: Step of the weekly off-track safety grid.
        trajectory_seed_base: Seed base of trajectory/observation randomness.
        holdout_seed_base: Seed base of the per-trajectory holdout draw.
        random_policy_seed_base: Seed base of the random policy's selections.
        filter_seed_base: Seed base of the per-(trajectory, policy) filter RNG.
        bootstrap_seed: Seed of the paired bootstrap over cases.
        bootstrap_resamples: Monte Carlo resamples of the paired bootstrap.
        checkpoint_every: Cases per generator between checkpoint writes.
    """

    horizon_days: int = 120
    n_evaluation: int = 500
    noise_std: float = 0.03
    x0_low: float = 0.05
    x0_high: float = 0.85
    u_high: float = 0.20
    c_low: float = 0.20
    c_high: float = 0.60
    n_particles: int = 500
    resample_threshold: float = 0.5
    safety_start_day: int = 21
    safety_step_days: int = 7
    trajectory_seed_base: int = 3_000_000
    holdout_seed_base: int = 4_000_000
    random_policy_seed_base: int = 5_000_000
    filter_seed_base: int = 6_000_000
    bootstrap_seed: int = 20_260_726
    bootstrap_resamples: int = 2000
    checkpoint_every: int = 25

    def items_per_day(self, day: int) -> int:
        """Pre-specified budget alternation: 2 items on even days, 3 on odd days."""
        return 2 if day % 2 == 0 else 3

    def budget_total(self) -> int:
        """Total items collected by a load-matched policy over the horizon."""
        return sum(self.items_per_day(t) for t in range(self.horizon_days + 1))

    def safety_days(self) -> tuple[int, ...]:
        """Weekly off-track safety grid (may be empty for short test horizons)."""
        return tuple(
            range(self.safety_start_day, self.horizon_days + 1, self.safety_step_days)
        )


@dataclass(frozen=True)
class AS1Case:
    """One simulated case: everything policies share, computed exactly once.

    Attributes:
        true_states: Latent trajectory, one length-5 tuple per day.
        observations: Complete ordinal table, shape ``(n_days, 5)``; policies only
            ever reveal subsets of it, so pairing across policies is exact.
        u_sequence: Interventions, one length-3 vector per transition.
        contexts: Contexts aligned with days (length ``n_days``).
        holdout: Held-out channel index per day, shape ``(n_days,)``.
    """

    true_states: tuple[Vector, ...]
    observations: np.ndarray
    u_sequence: tuple[Vector, ...]
    contexts: tuple[Vector, ...]
    holdout: np.ndarray


@dataclass(frozen=True)
class PolicyRun:
    """Full causal output of one policy on one case.

    Attributes:
        selections: Channels revealed per day, in selection order.
        posterior_means: Posterior-mean state per day.
        holdout_predictive: Posterior-predictive category distribution of the
            held-out channel per day, shape ``(n_days, J)``.
        holdout_logloss: ``-log p(true category)`` of the held-out cell per day.
        n_items: Total revealed items.
    """

    selections: tuple[tuple[int, ...], ...]
    posterior_means: tuple[Vector, ...]
    holdout_predictive: np.ndarray
    holdout_logloss: np.ndarray
    n_items: int


def prepare_case(design: AS1Design, generator_m: Matrix, index: int) -> AS1Case:
    """Simulate one case and freeze its complete observation table and holdout.

    The full ordinal table is drawn once per case (no MCAR — absence is produced
    only by the selection policies), so every policy reveals subsets of *the same*
    realised categories and the held-out "true" category is well defined.
    """
    rng = np.random.default_rng(design.trajectory_seed_base + index)
    x0 = tuple(float(v) for v in rng.uniform(design.x0_low, design.x0_high, STATE_DIM))
    u = tuple(float(v) for v in rng.uniform(0.0, design.u_high, 3))
    c = tuple(float(v) for v in rng.uniform(design.c_low, design.c_high, 3))
    u_sequence = tuple(u for _ in range(design.horizon_days))
    c_sequence = tuple(c for _ in range(design.horizon_days))
    contexts = (*c_sequence, c_sequence[-1])

    noise = ProcessNoiseSpec(std=tuple(design.noise_std for _ in range(STATE_DIM)))
    true_states = simulate_latent_trajectory(
        generator_m, SYN_001_B, SYN_001_E, x0, u_sequence, c_sequence, noise, rng
    )
    rows = sample_battery_observations(
        SYN_OBS_BATTERY_5D, true_states, contexts, MissingnessSpec(missing_rate=0.0), rng
    )
    observations = np.array(rows, dtype=int)

    holdout_rng = np.random.default_rng(design.holdout_seed_base + index)
    holdout = holdout_rng.integers(0, STATE_DIM, size=len(true_states))
    return AS1Case(
        true_states=true_states,
        observations=observations,
        u_sequence=u_sequence,
        contexts=contexts,
        holdout=holdout,
    )


# ---------------------------------------------------------------------------
# Expected-information-gain selection (exact greedy with outcome enumeration).
# ---------------------------------------------------------------------------


def _branch_mi(
    branch_weights: np.ndarray,
    branch_probs: np.ndarray,
    probabilities: np.ndarray,
    log_probabilities: np.ndarray,
) -> float:
    """Expected mutual information ``I(x; y_k | already-selected outcomes)``.

    Each branch ``b`` is one outcome tuple of the already-selected channels, with
    posterior particle weights ``branch_weights[b]`` and probability
    ``branch_probs[b]``. Within a branch the mutual information is

        ``I_b = H(sum_n w_n p(.|x_n)) - sum_n w_n H(p(.|x_n))``

    and the score is ``sum_b branch_probs[b] * I_b`` — the exact expected reduction
    of posterior entropy about ``x`` from observing channel ``k`` next.
    """
    marginal = branch_weights @ probabilities
    marginal = np.maximum(marginal, _PROBABILITY_FLOOR)
    h_marginal = -(marginal * np.log(marginal)).sum(axis=1)
    row_entropy = -(probabilities * log_probabilities).sum(axis=1)
    h_conditional = branch_weights @ row_entropy
    return float(branch_probs @ np.maximum(h_marginal - h_conditional, 0.0))


def select_adaptive(
    available: tuple[int, ...],
    weights: np.ndarray,
    log_matrices: dict[int, np.ndarray],
    n_select: int,
) -> tuple[int, ...]:
    """Greedy expected-information-gain selection of ``n_select`` channels.

    Deterministic: candidates are scanned in ascending channel order and ties keep
    the first (lowest-index) maximiser. Uses only the supplied pre-update weights
    and per-channel log-probability matrices — never an observed category.
    """
    probabilities = {k: np.exp(log_matrices[k]) for k in available}
    branch_weights = weights[None, :].astype(float)
    branch_probs = np.ones(1)
    remaining = list(available)
    selected: list[int] = []
    for _ in range(min(n_select, len(remaining))):
        best_channel = -1
        best_score = -np.inf
        for channel in remaining:
            score = _branch_mi(
                branch_weights, branch_probs, probabilities[channel], log_matrices[channel]
            )
            if score > best_score:
                best_score = score
                best_channel = channel
        selected.append(best_channel)
        remaining.remove(best_channel)

        chosen = probabilities[best_channel]
        unnorm = branch_weights[:, :, None] * chosen[None, :, :]
        mass = unnorm.sum(axis=1)
        new_probs = (branch_probs[:, None] * mass).reshape(-1)
        conditional = unnorm / np.maximum(mass[:, None, :], _PROBABILITY_FLOOR)
        new_weights = conditional.transpose(0, 2, 1).reshape(-1, weights.size)
        keep = new_probs > _BRANCH_PRUNE
        branch_probs = new_probs[keep]
        branch_probs = branch_probs / branch_probs.sum()
        branch_weights = new_weights[keep]
    return tuple(selected)


# ---------------------------------------------------------------------------
# Policy-driven bootstrap particle filter (carried log-weights).
# ---------------------------------------------------------------------------


def _systematic_resample(weights: np.ndarray, rng: Generator) -> np.ndarray:
    """Systematic resampling indices for a normalised weight vector."""
    n = weights.size
    positions = (rng.random() + np.arange(n)) / n
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions)


def run_policy(
    case: AS1Case,
    design: AS1Design,
    policy: str,
    filter_seed: int,
    policy_seed: int | None = None,
) -> PolicyRun:
    """Run one selection policy and its bootstrap filter causally over one case.

    Day-``t`` order of operations: propagate; compute per-channel kernels from the
    *pre-update* particles; select channels (budget ``k_t``, holdout excluded);
    reveal only the selected categories and update the carried log-weights; record
    the posterior mean and the held-out channel's posterior predictive; resample
    when the effective sample size falls below the threshold.

    Args:
        case: The prepared case (shared across policies).
        design: The frozen design.
        policy: ``"adaptive"``, ``"random"``, or ``"full"``.
        filter_seed: Seed of the filter RNG (initial particles + propagation).
        policy_seed: Seed of the random policy's selections; required iff
            ``policy == "random"``.

    Raises:
        ParticleFilterError: If the particle weights collapse at some step, or the
            policy/seed combination is inconsistent.
    """
    if policy not in _POLICIES:
        raise ParticleFilterError(f"unknown policy '{policy}'")
    if (policy == "random") != (policy_seed is not None):
        raise ParticleFilterError("policy_seed must be given exactly for the random policy")

    rng = np.random.default_rng(filter_seed)
    policy_rng = np.random.default_rng(policy_seed) if policy == "random" else None
    battery = SYN_OBS_BATTERY_5D
    n = design.n_particles
    n_days = len(case.true_states)

    m_array = np.asarray(SYN_001_M, dtype=float)
    b_array = np.asarray(SYN_001_B, dtype=float)
    e_array = np.asarray(SYN_001_E, dtype=float)
    std = np.full(STATE_DIM, design.noise_std)

    particles = rng.uniform(design.x0_low, design.x0_high, (n, STATE_DIM))
    log_weights = np.full(n, -np.log(n))

    selections: list[tuple[int, ...]] = []
    means: list[Vector] = []
    predictive = np.zeros((n_days, battery[0].num_categories))
    logloss = np.zeros(n_days)
    n_items = 0

    for t in range(n_days):
        if t >= 1:
            drift = b_array @ np.asarray(case.u_sequence[t - 1], dtype=float) + e_array @ (
                np.asarray(case.contexts[t - 1], dtype=float)
            )
            mean = particles @ m_array.T + drift[None, :]
            particles = truncated_normal_step(mean, std[None, :], rng)

        log_matrices = {
            k: channel_log_probability_matrix(battery[k], particles, case.contexts[t])
            for k in range(STATE_DIM)
        }
        shifted = log_weights - log_weights.max()
        pre_weights = np.exp(shifted)
        pre_weights = pre_weights / pre_weights.sum()

        held = int(case.holdout[t])
        available = tuple(k for k in range(STATE_DIM) if k != held)
        if policy == "full":
            selected = available
        elif policy == "adaptive":
            selected = select_adaptive(
                available, pre_weights, log_matrices, design.items_per_day(t)
            )
        else:
            assert policy_rng is not None
            drawn = policy_rng.choice(
                available, size=design.items_per_day(t), replace=False
            )
            selected = tuple(int(v) for v in sorted(drawn))

        for channel in selected:
            category = int(case.observations[t, channel])
            log_weights = log_weights + log_matrices[channel][:, category - 1]
        shifted = log_weights - log_weights.max()
        weights = np.exp(shifted)
        total = weights.sum()
        if not np.isfinite(total) or total <= 0.0:
            raise ParticleFilterError(f"particle weights collapsed at step {t}")
        weights = weights / total

        means.append(tuple(float(v) for v in weights @ particles))
        held_probabilities = weights @ np.exp(log_matrices[held])
        held_probabilities = held_probabilities / held_probabilities.sum()
        predictive[t] = held_probabilities
        true_category = int(case.observations[t, held])
        logloss[t] = -np.log(max(held_probabilities[true_category - 1], _PROBABILITY_FLOOR))

        selections.append(selected)
        n_items += len(selected)

        effective = 1.0 / np.sum(weights**2)
        if effective < design.resample_threshold * n:
            particles = particles[_systematic_resample(weights, rng)]
            log_weights = np.full(n, -np.log(n))
        else:
            log_weights = np.log(np.maximum(weights, _PROBABILITY_FLOOR))

    return PolicyRun(
        selections=tuple(selections),
        posterior_means=tuple(means),
        holdout_predictive=predictive,
        holdout_logloss=logloss,
        n_items=n_items,
    )


# ---------------------------------------------------------------------------
# Per-case evaluation and aggregation.
# ---------------------------------------------------------------------------


def _clip_states(states: tuple[Vector, ...]) -> tuple[Vector, ...]:
    """Bound float representation error only, so the oracle's domain check passes."""
    return tuple(
        tuple(float(min(max(v, 0.0), 1.0)) for v in row) for row in states
    )


def _grid_flags(
    states: tuple[Vector, ...], days: tuple[int, ...]
) -> dict[int, frozenset[OffTrackClass]]:
    """Active off-track classes of each prefix of ``states`` on the safety grid."""
    return {
        day: frozenset(classify_offtrack(_clip_states(states[: day + 1])).active_classes)
        for day in days
        if day < len(states)
    }


def _first_flag_day(
    flags: dict[int, frozenset[OffTrackClass]], offtrack_class: OffTrackClass
) -> int | None:
    for day in sorted(flags):
        if offtrack_class in flags[day]:
            return day
    return None


def evaluate_case(design: AS1Design, generator_m: Matrix, index: int) -> dict[str, Any]:
    """Prepare one case, run the three policies, and reduce to a JSON-safe record."""
    case = prepare_case(design, generator_m, index)
    n_days = len(case.true_states)
    truth = np.asarray(case.true_states, dtype=float)
    safety_grid = design.safety_days()

    oracle_full = frozenset(
        classify_offtrack(_clip_states(case.true_states)).active_classes
    )
    oracle_flags = _grid_flags(case.true_states, safety_grid)

    record: dict[str, Any] = {
        "index": index,
        "oracle_classes": sorted(cls.value for cls in oracle_full),
        "oracle_onset": {
            cls.value: _first_flag_day(oracle_flags, cls) for cls in _CLASSES
        },
    }

    per_policy: dict[str, Any] = {}
    budget = design.budget_total()
    load_matched_items: dict[str, int] = {}
    for code, policy in enumerate(_POLICIES):
        run = run_policy(
            case,
            design,
            policy,
            filter_seed=design.filter_seed_base + 10 * index + code,
            policy_seed=(
                design.random_policy_seed_base + index if policy == "random" else None
            ),
        )
        if policy in ("adaptive", "random"):
            load_matched_items[policy] = run.n_items
            if run.n_items != budget:
                raise ParticleFilterError(
                    f"{policy} collected {run.n_items} items, budget is {budget}"
                )

        held_domain = case.holdout
        logloss_by_domain = [0.0] * STATE_DIM
        count_by_domain = [0] * STATE_DIM
        for t in range(n_days):
            logloss_by_domain[int(held_domain[t])] += float(run.holdout_logloss[t])
            count_by_domain[int(held_domain[t])] += 1

        means = np.asarray(run.posterior_means, dtype=float)
        rmse_by_domain = np.sqrt(((means - truth) ** 2).mean(axis=0))

        selection_counts = [0] * STATE_DIM
        for day_selection in run.selections:
            for channel in day_selection:
                selection_counts[channel] += 1

        policy_flags = _grid_flags(run.posterior_means, safety_grid)
        detection = {
            cls.value: _first_flag_day(policy_flags, cls) for cls in _CLASSES
        }

        per_policy[policy] = {
            "holdout_logloss_mean": float(run.holdout_logloss.mean()),
            "holdout_logloss_sum_by_domain": logloss_by_domain,
            "holdout_count_by_domain": count_by_domain,
            "state_rmse_by_domain": [float(v) for v in rmse_by_domain],
            "state_rmse_global": float(
                np.sqrt(((means - truth) ** 2).mean())
            ),
            "selection_counts": selection_counts,
            "n_items": run.n_items,
            "detection_day": detection,
        }
    if load_matched_items["adaptive"] != load_matched_items["random"]:
        raise ParticleFilterError("adaptive and random collected different loads")
    record["policies"] = per_policy
    return record


def summarise(records: list[dict[str, Any]], design: AS1Design) -> dict[str, Any]:
    """Aggregate per-case records of one generator into the reported metrics."""
    summary: dict[str, Any] = {"n_cases": len(records)}

    per_case_mean: dict[str, list[float]] = {policy: [] for policy in _POLICIES}
    for record in records:
        policies = record["policies"]
        for policy in _POLICIES:
            per_case_mean[policy].append(policies[policy]["holdout_logloss_mean"])

    policy_stats: dict[str, Any] = {}
    for policy in _POLICIES:
        sums = np.zeros(STATE_DIM)
        counts = np.zeros(STATE_DIM)
        rmse = []
        items = []
        selection = np.zeros(STATE_DIM)
        for record in records:
            entry = record["policies"][policy]
            sums += np.asarray(entry["holdout_logloss_sum_by_domain"], dtype=float)
            counts += np.asarray(entry["holdout_count_by_domain"], dtype=float)
            rmse.append(entry["state_rmse_global"])
            items.append(entry["n_items"])
            selection += np.asarray(entry["selection_counts"], dtype=float)
        policy_stats[policy] = {
            "holdout_logloss_mean": float(np.mean(per_case_mean[policy])),
            "holdout_logloss_by_domain": {
                STATE_LABELS[d]: float(sums[d] / counts[d]) for d in range(STATE_DIM)
            },
            "state_rmse_global_mean": float(np.mean(rmse)),
            "total_items_mean": float(np.mean(items)),
            "selection_frequency": {
                STATE_LABELS[d]: float(selection[d] / selection.sum())
                for d in range(STATE_DIM)
            },
        }
    summary["policies"] = policy_stats

    difference, low, high = _paired_bootstrap_interval(
        per_case_mean["adaptive"],
        per_case_mean["random"],
        design.bootstrap_resamples,
        seed=design.bootstrap_seed,
    )
    summary["adaptive_minus_random_logloss"] = {
        "difference": difference,
        "ci_low": low,
        "ci_high": high,
    }
    difference_full, low_full, high_full = _paired_bootstrap_interval(
        per_case_mean["adaptive"],
        per_case_mean["full"],
        design.bootstrap_resamples,
        seed=design.bootstrap_seed + 1,
    )
    summary["adaptive_minus_full_logloss"] = {
        "difference": difference_full,
        "ci_low": low_full,
        "ci_high": high_full,
    }

    safety: dict[str, Any] = {}
    for cls in _CLASSES:
        positives = [
            record for record in records if cls.value in record["oracle_classes"]
        ]
        per_policy_safety: dict[str, Any] = {}
        for policy in _POLICIES:
            missed = 0
            delays: list[float] = []
            for record in positives:
                detection = record["policies"][policy]["detection_day"][cls.value]
                onset = record["oracle_onset"][cls.value]
                if detection is None:
                    missed += 1
                elif onset is not None:
                    delays.append(float(detection - onset))
            per_policy_safety[policy] = {
                "missed_episodes": missed,
                "median_delay_days": (
                    float(np.median(delays)) if delays else None
                ),
            }
        safety[cls.value] = {
            "n_oracle_positive": len(positives),
            "per_policy": per_policy_safety,
        }
    summary["offtrack_safety"] = safety
    return summary


# ---------------------------------------------------------------------------
# Driver with incremental checkpointing.
# ---------------------------------------------------------------------------

GENERATORS: dict[str, Matrix] = {
    "nominal": SYN_001_M,
    "misspecified": AS1_MISSPEC_M,
}


def run_experiment(output_dir: Path, design: AS1Design | None = None) -> dict[str, Any]:
    """Run both generators with per-case checkpointing and idempotent resume."""
    resolved = design if design is not None else AS1Design()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    checkpoint_path = output_dir / "checkpoint.json"
    status_path = output_dir / "status.json"
    results_path = output_dir / "results.json"

    frozen = asdict(resolved)
    frozen["misspec_factor"] = AS1_MISSPEC_FACTOR
    frozen["perturbed_m_entries"] = [list(entry) for entry in AS1_PERTURBED_M_ENTRIES]
    frozen["misspec_m"] = [list(row) for row in AS1_MISSPEC_M]
    config_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    status_path.write_text(json.dumps({"status": "running"}, indent=2), encoding="utf-8")

    completed: dict[str, list[dict[str, Any]]] = {name: [] for name in GENERATORS}
    if checkpoint_path.exists():
        completed = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    try:
        for name, generator_m in GENERATORS.items():
            records = completed.setdefault(name, [])
            while len(records) < resolved.n_evaluation:
                index = len(records)
                records.append(evaluate_case(resolved, generator_m, index))
                if (index + 1) % resolved.checkpoint_every == 0:
                    checkpoint_path.write_text(
                        json.dumps(completed), encoding="utf-8"
                    )
            checkpoint_path.write_text(json.dumps(completed), encoding="utf-8")

        results = {
            name: summarise(completed[name], resolved) for name in GENERATORS
        }
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    except BaseException:
        status_path.write_text(json.dumps({"status": "failed"}, indent=2), encoding="utf-8")
        raise

    status_path.write_text(json.dumps({"status": "completed"}, indent=2), encoding="utf-8")
    return results


def run_confirmatory_nominal(
    output_dir: Path,
    source_checkpoint: Path,
    design: AS1Design | None = None,
) -> dict[str, Any]:
    """Deterministic N-extension of the *nominal* generator only (AS1 confirmation).

    Pre-specified escalation: when the N=500 primary interval does not allow a
    decision, extend the nominal evaluation set to ``design.n_evaluation`` cases.
    Every seed is index-based, so the already-computed nominal records loaded from
    ``source_checkpoint`` are reused byte-identically and cases ``i >= 500`` extend
    the set without replacing any previously used seed. The misspecified generator
    is not rerun. Nothing of the frozen design (policies, budget, holdout, noise,
    metrics) is altered; the only addition to the summary is the empirical
    information ceiling, i.e. the paired maximum-observation-minus-random contrast.
    """
    resolved = design if design is not None else AS1Design(n_evaluation=2000)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.json"
    status_path = output_dir / "status.json"
    results_path = output_dir / "results.json"
    status_path.write_text(json.dumps({"status": "running"}, indent=2), encoding="utf-8")

    if checkpoint_path.exists():
        records = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    else:
        source = json.loads(source_checkpoint.read_text(encoding="utf-8"))
        records = list(source["nominal"])

    try:
        while len(records) < resolved.n_evaluation:
            index = len(records)
            records.append(evaluate_case(resolved, GENERATORS["nominal"], index))
            if (index + 1) % resolved.checkpoint_every == 0:
                checkpoint_path.write_text(json.dumps(records), encoding="utf-8")
        checkpoint_path.write_text(json.dumps(records), encoding="utf-8")

        summary = summarise(records, resolved)
        per_case_full = [
            record["policies"]["full"]["holdout_logloss_mean"] for record in records
        ]
        per_case_random = [
            record["policies"]["random"]["holdout_logloss_mean"] for record in records
        ]
        difference, low, high = _paired_bootstrap_interval(
            per_case_full,
            per_case_random,
            resolved.bootstrap_resamples,
            seed=resolved.bootstrap_seed + 2,
        )
        summary["full_minus_random_logloss"] = {
            "difference": difference,
            "ci_low": low,
            "ci_high": high,
        }
        results_path.write_text(
            json.dumps({"nominal": summary}, indent=2), encoding="utf-8"
        )
    except BaseException:
        status_path.write_text(json.dumps({"status": "failed"}, indent=2), encoding="utf-8")
        raise

    status_path.write_text(json.dumps({"status": "completed"}, indent=2), encoding="utf-8")
    return {"nominal": summary}
