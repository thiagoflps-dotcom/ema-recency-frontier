"""Minimal deterministic M2-core trajectory runner (M2-P4).

Chains ``validated_transition`` (M2-P3) over a fixed sequence of
interventions and contexts and applies the D19 domain-exit policy at the
trajectory level: ``validated_transition`` itself imposes no domain on the
``x_next`` it returns (that remains a one-step, non-trajectory concern), and
this module adds no clipping, projection, saturation, or correction of any
kind. A trajectory is only inspected for admissibility in ``[0,1]^5`` (D07)
after each step, and the first violation halts the run and is recorded, not
masked (D19).

No process noise, no observation model, no estimation, no optimal control,
and no intervention policy are introduced here — this module only repeats
the existing one-step transition over an externally supplied, fixed
sequence of interventions and contexts.
"""

from __future__ import annotations

from dataclasses import dataclass

from dynpsy.exceptions import TrajectoryInputError
from dynpsy.m2.types import STATE_DIM, STATE_DOMAIN_MAX, STATE_DOMAIN_MIN, Matrix, Vector
from dynpsy.m2.validated_transition import validated_transition
from dynpsy.m2.validation import validate_unit_interval, validate_vector_dim


@dataclass(frozen=True)
class TrajectoryResult:
    """Result of a discrete M2-core trajectory run.

    Attributes:
        states: ``x0`` followed by every state computed by
            ``validated_transition`` up to and including the last step run.
            If a domain violation occurred, the last entry is the first
            violating state; the trajectory is not extended past it.
        domain_admissible: ``True`` iff every state in ``states`` lies in
            ``[0,1]^5``; ``False`` iff the trajectory was halted by a
            domain violation (D19).
        violation_step: Index into ``states`` (equivalently, the ``t`` of
            the first violating ``x_t``) of the first state outside
            ``[0,1]^5``, or ``None`` if no violation occurred.
        violation_state: The first state outside ``[0,1]^5``, returned
            exactly as computed, with no clipping, projection, or
            correction — or ``None`` if no violation occurred.
    """

    states: tuple[Vector, ...]
    domain_admissible: bool
    violation_step: int | None
    violation_state: Vector | None


def run_trajectory(
    M: Matrix,
    B: Matrix,
    E: Matrix,
    x0: Vector,
    u_sequence: tuple[Vector, ...],
    c_sequence: tuple[Vector, ...],
) -> TrajectoryResult:
    """Run a discrete M2-core trajectory by repeated ``validated_transition`` calls.

    The number of steps is defined entirely by ``len(u_sequence)`` (equal to
    ``len(c_sequence)``); no separate horizon argument is accepted. For each
    step ``t``, ``x_{t+1} = validated_transition(M, B, E, x_t, u_sequence[t],
    c_sequence[t])`` is computed and appended to the trajectory. After each
    step, the D19 domain-exit policy is applied: if any component of the
    newly computed state falls outside ``[0,1]^5`` (D07), the trajectory is
    marked as not domain-admissible, the violating state is recorded exactly
    as produced (no clipping, projection, or correction), and the run halts
    without computing further steps.

    ``x0`` is validated (dimension and domain) before any step is run, so
    that an invalid ``x0`` fails even for an empty sequence. Each ``u_t`` and
    ``c_t`` is validated indirectly by ``validated_transition`` (dimension
    and, for ``u_t``, domain), and ``M``, ``B``, ``E`` are validated by the
    same candidate checks ``validated_transition`` already applies (D12,
    D13, D18).

    Args:
        M: Candidate state transition matrix, shape (5, 5).
        B: Candidate intervention matrix, shape (5, 3).
        E: Candidate context matrix, shape (5, 3).
        x0: Initial state, ``[T_0, A_0, D_0, V_0, F_0]``, length 5, in ``[0,1]^5``.
        u_sequence: Interventions, one length-3 vector per step.
        c_sequence: Contexts, one length-3 vector per step. Must have the
            same length as ``u_sequence``.

    Returns:
        A ``TrajectoryResult`` containing every computed state (``x0``
        through the last step run), whether the trajectory is
        domain-admissible, and — if not — the step and state of the first
        violation.

    Raises:
        TrajectoryInputError: If ``len(u_sequence) != len(c_sequence)``.
        DimensionError: If ``x0`` does not have length 5, or (via
            ``validated_transition``) if any ``u_t`` or ``c_t`` has the
            wrong length.
        DomainError: If ``x0`` falls outside ``[0,1]^5``, or (via
            ``validated_transition``) if any ``u_t`` falls outside ``[0,1]^3``.
        MatrixCandidateError: If ``M``, ``B``, or ``E`` violates a DECIDED
            structural, sign, or diagonal-stability constraint.
    """
    if len(u_sequence) != len(c_sequence):
        raise TrajectoryInputError(len(u_sequence), len(c_sequence))

    validate_vector_dim("x0", x0, STATE_DIM)
    validate_unit_interval("x0", x0, STATE_DOMAIN_MIN, STATE_DOMAIN_MAX)

    states: list[Vector] = [x0]
    x_t = x0
    for u_t, c_t in zip(u_sequence, c_sequence, strict=True):
        x_next = validated_transition(M, B, E, x_t, u_t, c_t)
        states.append(x_next)
        if any(value < STATE_DOMAIN_MIN or value > STATE_DOMAIN_MAX for value in x_next):
            return TrajectoryResult(
                states=tuple(states),
                domain_admissible=False,
                violation_step=len(states) - 1,
                violation_state=x_next,
            )
        x_t = x_next

    return TrajectoryResult(
        states=tuple(states),
        domain_admissible=True,
        violation_step=None,
        violation_state=None,
    )
