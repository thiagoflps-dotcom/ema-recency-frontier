"""Shared synthetic fixtures for the Gate 2 recovery experiments (E1, E2).

``SYN_001_M``/``SYN_001_B``/``SYN_001_E`` are transcribed verbatim from the
already-registered candidate matrix ``docs/candidate_matrices/SYN-001.md``
(D20) — no new numeric value of ``M``, ``B``, or ``E`` is introduced or
altered here. The fixed input sequence (``ZERO_INTERVENTION``,
``ZERO_CONTEXT``, ``E1_NUM_STEPS``) and the fixed "other-state" values used
by E1 are technical design choices for this gate, documented here (and in
notebook 05) before any experiment is run, and are not adjusted afterwards.
"""

from __future__ import annotations

from dynpsy.m2.types import Matrix, Vector

SYN_001_M: Matrix = (
    (0.70, 0.00, 0.00, 0.00, 0.00),
    (0.12, 0.60, 0.00, 0.00, 0.00),
    (0.00, 0.15, 0.65, 0.00, 0.00),
    (0.10, 0.00, 0.00, 0.70, 0.00),
    (0.06, 0.05, 0.10, 0.18, 0.85),
)

SYN_001_B: Matrix = (
    (-0.10, 0.00, -0.08),
    (0.00, 0.00, -0.10),
    (0.00, -0.12, 0.00),
    (-0.08, 0.00, 0.00),
    (0.00, 0.00, 0.00),
)

SYN_001_E: Matrix = (
    (0.10, 0.03, 0.02),
    (0.07, 0.08, 0.03),
    (0.04, 0.06, 0.08),
    (0.05, 0.00, 0.04),
    (0.03, 0.00, 0.03),
)

# E1 fixed technical design (chosen before running any experiment; not
# adjusted post hoc). u_t = c_t = 0 isolates the pure autonomous decay of
# SYN-001's dynamics, which keeps the trajectory inside [0,1]^5 (D07) for
# every T_0 in [0,1] combined with the fixed "other-state" values below, over
# the full horizon (verified numerically prior to running E1).
ZERO_INTERVENTION: Vector = (0.0, 0.0, 0.0)
ZERO_CONTEXT: Vector = (0.0, 0.0, 0.0)
E1_NUM_STEPS = 15
E1_T0_TRUE = 0.4
E1_OTHER_STATES_FIXED = 0.3  # A_0 = D_0 = V_0 = F_0, held fixed for the main E1 run
E1_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
E1_SAMPLE_SIZES: tuple[int, ...] = (50, 500)

# Values of A_0, D_0, V_0, F_0 (shared across the four) probed by the
# flatness/non-observability check, chosen to keep every combination with
# every T_0 in [0, 1] inside [0,1]^5 over E1_NUM_STEPS steps (verified
# numerically prior to running E1; see docstring of
# ``dynpsy.experiments.e1_t0_recovery.check_t0_channel_invariance``).
E1_FLATNESS_OTHER_STATE_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)

# E2 fixed technical design (chosen before running any experiment; not
# adjusted post hoc). Known states x_n are constructed directly (not via
# run_trajectory): T is placed on a deterministic grid, A/D/V/F are held at a
# shared fixed value irrelevant to the fitted channel (its loading on
# A, D, V, F is 0 and never estimated, D04/D22 anchor-loading convention).
E2_OTHER_STATES_FIXED = 0.3
E2_GRID_POINTS = 21
E2_REPLICATES_PER_POINT = 120
E2_RICH_T_RANGE: tuple[float, float] = (0.0, 1.0)
E2_NARROW_T_RANGE: tuple[float, float] = (0.065, 0.50)

# E2_SEEDS is the PILOT/CALIBRATION seed set: it was used to probe candidate
# values of E2_REPLICATES_PER_POINT (40, 80, 100, 120, 150) before freezing
# the design at grid_points=21, replicates_per_point=120. It must never be
# used again to report pass/fail against the Part 5 criteria, since doing so
# would evaluate the design on the same data used to select it.
E2_SEEDS: tuple[int, ...] = tuple(range(20))

# E2_CONFIRMATORY_SEEDS is the held-out, disjoint seed set drawn only after
# grid_points, replicates_per_point, the rich/narrow T ranges, the initial
# thetas, the optimizer, and the Part 5 acceptance criteria were all frozen.
# All officially reported E2 pass/fail numbers (docs/decisions.md D23,
# docs/handoff.md, notebook 05) use this set, never E2_SEEDS.
E2_CONFIRMATORY_SEEDS: tuple[int, ...] = tuple(range(20, 40))

# Deterministic initial points for the unconstrained parametrization
# (alpha, gamma_1, delta_2, delta_3, delta_4); no random initialization.
E2_INITIAL_THETAS: tuple[tuple[float, float, float, float, float], ...] = (
    (0.0, -1.0, -1.0, -1.0, -1.0),
    (1.0, 0.0, 0.0, 0.0, 0.0),
    (1.5, 0.5, 0.5, 0.5, 0.5),
    (0.5, -2.0, 1.0, 1.0, 1.0),
)
