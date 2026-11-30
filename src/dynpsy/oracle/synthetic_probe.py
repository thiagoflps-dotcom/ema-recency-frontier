"""Apply the off-track oracle to controlled M2-core trajectories (Gate 3, G3-O2).

Thin bridge between the M2-core trajectory generator
(``dynpsy.m2.trajectory.run_trajectory``) and the off-track oracle
(``dynpsy.oracle.offtrack.classify_offtrack``): it runs a directed synthetic
trajectory through the *unmodified* M2-core dynamics ``x_{t+1} = M x_t + B u_t
+ E c_t`` and classifies the resulting true latent states. It exists so that
the oracle can be exercised over trajectories the M2-core actually produces —
not just hand-assembled state matrices — under known, controlled input
patterns.

This module introduces no new dynamics, no numeric ``M``/``B``/``E`` value, no
observation model, no estimation, no missingness, and no clipping or
correction of any kind. It only chains two existing, validated functions. The
scenario matrices and input sequences that drive it are synthetic design
choices supplied by the caller (see the G3-O2 tests); like every threshold in
``OffTrackConfig``, none of them is clinically validated.

If the M2-core reports a domain violation (the trajectory leaves ``[0,1]^5``,
D07), the directed scenario is ill-posed and ``OffTrackProbeError`` is raised
rather than passing an out-of-domain state to the classifier (D07, D17: no
automatic correction).
"""

from __future__ import annotations

from dataclasses import dataclass

from dynpsy.exceptions import OffTrackProbeError
from dynpsy.m2.trajectory import TrajectoryResult, run_trajectory
from dynpsy.m2.types import Matrix, Vector
from dynpsy.oracle.offtrack import OffTrackConfig, OffTrackResult, classify_offtrack


@dataclass(frozen=True)
class OffTrackProbe:
    """A controlled M2-core trajectory together with its off-track classification.

    Attributes:
        trajectory: The full ``TrajectoryResult`` produced by the M2-core
            generator (``run_trajectory``); always domain-admissible, since a
            violation raises ``OffTrackProbeError`` instead of being returned.
        result: The ``OffTrackResult`` obtained by applying the off-track
            oracle to ``trajectory.states``.
    """

    trajectory: TrajectoryResult
    result: OffTrackResult


def probe_offtrack(
    M: Matrix,
    B: Matrix,
    E: Matrix,
    x0: Vector,
    u_sequence: tuple[Vector, ...],
    c_sequence: tuple[Vector, ...],
    config: OffTrackConfig | None = None,
) -> OffTrackProbe:
    """Run one M2-core trajectory and classify its true latent states.

    Computes ``trajectory = run_trajectory(M, B, E, x0, u_sequence,
    c_sequence)`` (the unmodified M2-core dynamics, with the D19 domain-exit
    policy) and then ``classify_offtrack(trajectory.states, config)``. The
    oracle is applied directly to the true latent states — no observation
    model, filter, or estimator is involved (G3-O1 semantics are unchanged).

    Args:
        M: Candidate state transition matrix, shape (5, 5).
        B: Candidate intervention matrix, shape (5, 3).
        E: Candidate context matrix, shape (5, 3).
        x0: Initial state ``[T_0, A_0, D_0, V_0, F_0]``, length 5, in ``[0,1]^5``.
        u_sequence: Interventions, one length-3 vector per step.
        c_sequence: Contexts, one length-3 vector per step; same length as
            ``u_sequence``.
        config: Synthetic off-track configuration; defaults to
            ``OffTrackConfig()`` when omitted.

    Returns:
        An ``OffTrackProbe`` bundling the (domain-admissible) trajectory and
        its off-track classification.

    Raises:
        OffTrackProbeError: If the M2-core trajectory leaves ``[0,1]^5`` (the
            directed scenario is ill-posed).
        TrajectoryInputError: If ``len(u_sequence) != len(c_sequence)``.
        DimensionError: If a matrix, ``x0``, or an input vector has the wrong shape.
        DomainError: If ``x0`` or any ``u_t`` falls outside its admissible domain.
        MatrixCandidateError: If ``M``, ``B``, or ``E`` violates a DECIDED constraint.
        OffTrackConfigError: If ``config`` is internally incoherent.
        OffTrackInputError: If the trajectory has fewer rows than ``baseline_window``.
    """
    trajectory = run_trajectory(M, B, E, x0, u_sequence, c_sequence)
    if not trajectory.domain_admissible:
        raise OffTrackProbeError(trajectory.violation_step, trajectory.violation_state)
    result = classify_offtrack(trajectory.states, config)
    return OffTrackProbe(trajectory=trajectory, result=result)
