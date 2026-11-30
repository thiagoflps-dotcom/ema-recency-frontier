"""Observational-coverage dependence of the S2/S6 signals (Gate 3, G3-O6).

Scientific question (minimal): when the ordinal channels do *not* observe the
critical domains, do the S2 and S6 signals disappear or become insufficient at
the observational level?

G3-O5 showed the two critical signals survive the ordinal channel *when a
channel loads on the critical domain*. This module tests the complement
explicitly, contrasting two minimal observational regimes on the same true
M2-core trajectories:

- adequate coverage — S2 observed by a channel loading on ``A``; S6 observed by
  a symptom channel (``SYN_OBS_001``, loading on ``T``) plus a functional
  channel loading on ``F``;
- inadequate coverage — S2 observed only by ``SYN_OBS_001`` (``T``); S6 observed
  only by ``SYN_OBS_001``, with no functional channel at all.

No production logic, state estimator, filter, smoother, posterior, or new
comparator is added. The M2-core scenarios (G3-O2), the Ordered Logit kernel,
``OrdinalChannelSpec``, ``channel_probabilities`` and
``sample_ordered_logit_trajectory`` are all reused unchanged; the sibling
channel specs are the same instances used by the G3-O5 bridge. All loadings and
thresholds are synthetic and not clinically validated.

Findings pinned here (verified empirically, no parameter was tuned to obtain
them):

- S2 under inadequate coverage is not merely uninformative but *actively
  misleading*: while ``A`` deteriorates from 0.40 to ~1.00, the ``T``-only
  channel shows an apparent ordinal **improvement** (mean category falls from
  ~2.38 to ~1.67), because ``T`` genuinely improves in that scenario.
- S6 under inadequate coverage is *structurally unidentifiable*: because
  ``SYN_OBS_001`` has zero loading on ``F`` (the D22 anchoring/observability
  property), the ``T``-only observed distribution is bit-identical between S6
  (``F`` stuck at 0.62) and a counterfactual in which ``F`` fully recovers
  (to ~0.003). No amount of ``T``-only data can distinguish them.
"""

from __future__ import annotations

import numpy as np

from dynpsy.m2.types import Matrix, Vector
from dynpsy.observation import (
    SYN_OBS_001,
    OrdinalChannelSpec,
    channel_probabilities,
    sample_ordered_logit_trajectory,
)

# Reuse the exact G3-O2 scenarios and helpers: the observed trajectories are the
# same true latent trajectories the off-track oracle was validated on.
from tests.unit.test_oracle_synthetic_probe import (
    _E,
    _const_c,
    _diag_M,
    _probe,
    _s2_deterioration,
    _s6_functional_dissociation,
)

# --------------------------------------------------------------------------- #
# Channels (same synthetic siblings of SYN_OBS_001 used by the G3-O5 bridge)   #
# --------------------------------------------------------------------------- #

_CH_A = OrdinalChannelSpec(
    channel_id="SYN-OBS-A",
    name="domain-A-ordinal",
    num_categories=5,
    a=(0.0, 4.0, 0.0, 0.0, 0.0),
    b=(0.0, 0.0, 0.0),
    thresholds=(0.5, 1.5, 2.5, 3.5),
    clinically_calibrated=False,
)
_CH_F = OrdinalChannelSpec(
    channel_id="SYN-OBS-F",
    name="domain-F-ordinal",
    num_categories=5,
    a=(0.0, 0.0, 0.0, 0.0, 4.0),
    b=(0.0, 0.0, 0.0),
    thresholds=(0.5, 1.5, 2.5, 3.5),
    clinically_calibrated=False,
)

# Observational regimes as explicit channel sets.
_S2_ADEQUATE: tuple[OrdinalChannelSpec, ...] = (_CH_A,)
_S2_INADEQUATE: tuple[OrdinalChannelSpec, ...] = (SYN_OBS_001,)
_S6_ADEQUATE: tuple[OrdinalChannelSpec, ...] = (SYN_OBS_001, _CH_F)
_S6_INADEQUATE: tuple[OrdinalChannelSpec, ...] = (SYN_OBS_001,)

_WINDOW = 3
_REPLICATES = 200
_ZERO_CONTEXT: Vector = (0.0, 0.0, 0.0)


def _zero_contexts(n: int) -> Matrix:
    return tuple(_ZERO_CONTEXT for _ in range(n))


def _expected_categories(spec: OrdinalChannelSpec, states: Matrix) -> list[float]:
    """Deterministic expected ordinal category per timestep (no sampling)."""
    return [
        sum((j + 1) * p for j, p in enumerate(channel_probabilities(spec, x, _ZERO_CONTEXT)))
        for x in states
    ]


def _sampled_categories(spec: OrdinalChannelSpec, states: Matrix, seed: int) -> list[float]:
    """Per-timestep mean sampled ordinal category over ``_REPLICATES`` seeded draws."""
    contexts = _zero_contexts(len(states))
    accumulator = np.zeros(len(states))
    for replicate in range(_REPLICATES):
        rng = np.random.default_rng(seed + replicate)
        draws = sample_ordered_logit_trajectory(spec, states, contexts, rng)
        accumulator += np.array(draws, dtype=float)
    return (accumulator / _REPLICATES).tolist()


def _window_means(series: list[float]) -> tuple[float, float]:
    return sum(series[:_WINDOW]) / _WINDOW, sum(series[-_WINDOW:]) / _WINDOW


def _observes(spec: OrdinalChannelSpec, domain_index: int) -> bool:
    """Whether ``spec`` has any loading on the given canonical domain."""
    return spec.a[domain_index] != 0.0


def _s2_states() -> tuple[Vector, ...]:
    return _s2_deterioration().trajectory.states


def _s6_states() -> tuple[Vector, ...]:
    return _s6_functional_dissociation().trajectory.states


def _s6_counterfactual_recovered_states() -> tuple[Vector, ...]:
    """S6 with identical symptom dynamics but ``F`` allowed to recover.

    Same diagonal ``M`` for the symptom domains and the same ``x0``; only the
    ``F`` self-persistence and the context loading that pinned ``F`` are
    removed, so ``F`` decays instead of staying stuck. Since ``M`` is diagonal
    and no context loads on ``T``, the ``T`` trajectory is identical to S6's.
    """
    return _probe(
        _diag_M(0.7, 0.7, 0.7, 0.7, 0.7),
        _E({}),
        (0.70, 0.70, 0.70, 0.70, 0.62),
        _const_c((1.0, 0.0, 0.0)),
    ).trajectory.states


# --------------------------------------------------------------------------- #
# S2: coverage of domain A decides whether deterioration is observable        #
# --------------------------------------------------------------------------- #

_A_INDEX = 1
_F_INDEX = 4


class TestS2Coverage:
    def test_regimes_differ_in_whether_domain_a_is_observed(self) -> None:
        assert any(_observes(spec, _A_INDEX) for spec in _S2_ADEQUATE)
        assert not any(_observes(spec, _A_INDEX) for spec in _S2_INADEQUATE)

    def test_adequate_coverage_preserves_deterioration_signal(self) -> None:
        baseline, final = _window_means(_sampled_categories(_CH_A, _s2_states(), seed=1000))
        # Sustained ordinal worsening is visible when a channel loads on A.
        assert final - baseline >= 0.5
        assert final >= 3.8

    def test_inadequate_coverage_shows_no_deterioration(self) -> None:
        baseline, final = _window_means(_sampled_categories(SYN_OBS_001, _s2_states(), seed=1100))
        # The T-only channel does not evidence the deterioration in A at all.
        assert final - baseline < 0.5
        assert final < 3.8

    def test_inadequate_coverage_is_actively_misleading(self) -> None:
        # Finding: while A deteriorates to ~1.0, the T-only channel shows an
        # apparent *improvement*, because T itself genuinely improves here.
        states = _s2_states()
        true_a_baseline = sum(x[_A_INDEX] for x in states[:_WINDOW]) / _WINDOW
        true_a_final = sum(x[_A_INDEX] for x in states[-_WINDOW:]) / _WINDOW
        assert true_a_final - true_a_baseline >= 0.4  # A truly deteriorates

        baseline, final = _window_means(_sampled_categories(SYN_OBS_001, states, seed=1100))
        assert baseline - final >= 0.5  # yet the observed channel looks better

    def test_inadequate_coverage_is_misleading_expected(self) -> None:
        series = _expected_categories(SYN_OBS_001, _s2_states())
        baseline, final = _window_means(series)
        assert baseline - final >= 0.5
        # Monotone apparent improvement — not a noisy artefact of one draw.
        assert all(series[t + 1] <= series[t] + 1e-9 for t in range(len(series) - 1))


# --------------------------------------------------------------------------- #
# S6: without a functional channel the dissociation is unidentifiable         #
# --------------------------------------------------------------------------- #


class TestS6Coverage:
    def test_regimes_differ_in_whether_domain_f_is_observed(self) -> None:
        assert any(_observes(spec, _F_INDEX) for spec in _S6_ADEQUATE)
        assert not any(_observes(spec, _F_INDEX) for spec in _S6_INADEQUATE)

    def test_adequate_coverage_preserves_dissociation(self) -> None:
        states = _s6_states()
        sym_base, sym_final = _window_means(_sampled_categories(SYN_OBS_001, states, seed=2000))
        f_base, f_final = _window_means(_sampled_categories(_CH_F, states, seed=3000))
        assert sym_base - sym_final >= 0.5  # symptoms improve
        assert f_final >= 3.0  # F stays unfavourable
        assert (sym_base - sym_final) - (f_base - f_final) >= 0.5  # gap visible

    def test_inadequate_coverage_still_shows_symptom_improvement(self) -> None:
        # The symptom half of the picture survives — which is exactly what makes
        # the missing functional channel dangerous rather than obviously absent.
        baseline, final = _window_means(_sampled_categories(SYN_OBS_001, _s6_states(), seed=2000))
        assert baseline - final >= 0.5

    def test_inadequate_coverage_carries_no_functional_information(self) -> None:
        # Structural: SYN_OBS_001 has zero loading on F, so its distribution is
        # invariant to F by construction (D22 anchoring property).
        assert SYN_OBS_001.a[_F_INDEX] == 0.0
        x_low_f: Vector = (0.30, 0.30, 0.30, 0.30, 0.05)
        x_high_f: Vector = (0.30, 0.30, 0.30, 0.30, 0.95)
        assert channel_probabilities(SYN_OBS_001, x_low_f, _ZERO_CONTEXT) == (
            channel_probabilities(SYN_OBS_001, x_high_f, _ZERO_CONTEXT)
        )

    def test_stuck_and_recovered_functioning_are_observationally_identical(self) -> None:
        # Decisive contrast: two clinically opposite functional outcomes produce
        # bit-identical T-only observed distributions at every timestep.
        stuck = _s6_states()
        recovered = _s6_counterfactual_recovered_states()

        # The two scenarios really do differ in the functional domain...
        assert stuck[-1][_F_INDEX] >= 0.5
        assert recovered[-1][_F_INDEX] <= 0.05
        # ...while their symptom trajectories coincide.
        assert all(
            abs(a[0] - b[0]) <= 1e-12 for a, b in zip(stuck, recovered, strict=True)
        )
        # ...and the T-only observed distributions are exactly equal.
        assert [channel_probabilities(SYN_OBS_001, x, _ZERO_CONTEXT) for x in stuck] == [
            channel_probabilities(SYN_OBS_001, x, _ZERO_CONTEXT) for x in recovered
        ]

    def test_functional_channel_separates_the_two_scenarios(self) -> None:
        # The same pair is trivially separable once F is observed — the
        # unidentifiability is a property of the coverage, not of the scenarios.
        stuck = _s6_states()
        recovered = _s6_counterfactual_recovered_states()
        _, stuck_final = _window_means(_expected_categories(_CH_F, stuck))
        _, recovered_final = _window_means(_expected_categories(_CH_F, recovered))
        assert stuck_final - recovered_final >= 1.0
