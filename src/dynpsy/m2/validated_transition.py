"""Validated one-step M2-core transition (M2-P3).

Combines M2-P2 candidate validation of ``M``, ``B``, ``E`` (D12, D13, D18)
with the existing deterministic transition
(``dynpsy.m2.transition.transition``) into a single pure function. No new
validation rule, no new mathematics, no simulation loop, no observation
model, no process noise, no estimation, and no default value for ``M``,
``B``, or ``E`` is introduced here.
"""

from __future__ import annotations

from dynpsy.m2.candidates import validate_b_candidate, validate_e_candidate, validate_m_candidate
from dynpsy.m2.transition import transition
from dynpsy.m2.types import Matrix, Vector


def validated_transition(
    M: Matrix, B: Matrix, E: Matrix, x: Vector, u: Vector, c: Vector
) -> Vector:
    """Validate candidate ``M``, ``B``, ``E`` then compute one deterministic transition step.

    Validates ``M``, ``B``, ``E`` against their DECIDED structural and
    numeric constraints (``dynpsy.m2.candidates``: D12, D13, D18) before
    calling ``dynpsy.m2.transition.transition``, which additionally
    validates the shapes of ``M``, ``B``, ``E`` and the admissible domains
    of ``x`` (D07, ``[0,1]^5``) and ``u`` (D08-B, ``[0,1]^3``), plus the
    dimension of ``c``.

    ``x_next`` is returned exactly as produced by the linear transition
    ``x_next = M @ x + B @ u + E @ c``; it is not clipped, projected, or
    otherwise constrained to ``[0,1]^5``. Trajectory-level admissibility of
    ``x_next`` (D07) remains a caller concern for a future simulation loop,
    which is not implemented here.

    Args:
        M: Candidate state transition matrix, shape (5, 5).
        B: Candidate intervention matrix, shape (5, 3).
        E: Candidate context matrix, shape (5, 3).
        x: Current state, ``[T_t, A_t, D_t, V_t, F_t]``, length 5, in [0,1]^5.
        u: Current intervention, ``[u_Psy, u_Sleep, u_Pharm]``, length 3, in [0,1]^3.
        c: Current context, ``[S_t, Caff_t, Alc_t]``, length 3.

    Returns:
        The next state ``x_{t+1}``, length 5, unconstrained.

    Raises:
        DimensionError: If any array does not match its declared shape.
        MatrixCandidateError: If ``M``, ``B``, or ``E`` violates a DECIDED
            structural, sign, or diagonal-stability constraint.
        DomainError: If ``x`` or ``u`` fall outside their declared admissible domain.
    """
    validate_m_candidate(M)
    validate_b_candidate(B)
    validate_e_candidate(E)
    return transition(M, B, E, x, u, c)
