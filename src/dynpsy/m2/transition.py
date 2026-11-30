"""Deterministic one-step M2-core state transition.

Implements the linear baseline authorized by D09, D10, D12, D13, D16, D17:

    x_{t+1} = M x_t + B u_t + E c_t

No process noise (``w_t``) is added — D10 defines the M2-core baseline as
strictly deterministic; process noise is D05, OPEN, and belongs to M3. No
observation matrix ``H``, no ordinal model, no auxiliary state, memory,
hysteresis, switching, or non-linearity is introduced here (D03, D17).

This module contains no numeric matrix value. ``M``, ``B``, ``E`` must be
supplied by the caller; their magnitudes remain OPEN (D12, D13 defer numeric
values to a future decision).
"""

from __future__ import annotations

from dynpsy.m2.types import (
    CONTEXT_DIM,
    INTERVENTION_DIM,
    INTERVENTION_DOMAIN_MAX,
    INTERVENTION_DOMAIN_MIN,
    STATE_DIM,
    STATE_DOMAIN_MAX,
    STATE_DOMAIN_MIN,
    Matrix,
    Vector,
)
from dynpsy.m2.validation import validate_matrix_shape, validate_unit_interval, validate_vector_dim


def transition(M: Matrix, B: Matrix, E: Matrix, x: Vector, u: Vector, c: Vector) -> Vector:
    """Compute one deterministic M2-core transition step.

    ``x_next = M @ x + B @ u + E @ c``

    Validates the shapes of ``M`` (5x5), ``B`` (5x3), ``E`` (5x3), the
    dimensions of ``x`` (5), ``u`` (3), and ``c`` (3), and the admissible
    domains of ``x`` (``[0,1]^5``, D07) and ``u`` (``[0,1]^3``, D08-B). ``c``
    has no declared domain bound (D01, D02, D16) and is only dimension
    checked.

    This function does not validate that the returned ``x_next`` lies in
    ``[0,1]^5``. Trajectory-level admissibility (D07) is a caller concern
    for a future simulation loop, not enforced by this pure one-step
    function.

    Args:
        M: State transition matrix, shape (5, 5).
        B: Intervention matrix, shape (5, 3).
        E: Context matrix, shape (5, 3).
        x: Current state, ``[T_t, A_t, D_t, V_t, F_t]``, length 5, in [0,1]^5.
        u: Current intervention, ``[u_Psy, u_Sleep, u_Pharm]``, length 3, in [0,1]^3.
        c: Current context, ``[S_t, Caff_t, Alc_t]``, length 3.

    Returns:
        The next state ``x_{t+1}``, length 5.

    Raises:
        DimensionError: If any array does not match its declared shape.
        DomainError: If ``x`` or ``u`` fall outside their declared admissible domain.
    """
    validate_matrix_shape("M", M, STATE_DIM, STATE_DIM)
    validate_matrix_shape("B", B, STATE_DIM, INTERVENTION_DIM)
    validate_matrix_shape("E", E, STATE_DIM, CONTEXT_DIM)
    validate_vector_dim("x", x, STATE_DIM)
    validate_vector_dim("u", u, INTERVENTION_DIM)
    validate_vector_dim("c", c, CONTEXT_DIM)
    validate_unit_interval("x", x, STATE_DOMAIN_MIN, STATE_DOMAIN_MAX)
    validate_unit_interval("u", u, INTERVENTION_DOMAIN_MIN, INTERVENTION_DOMAIN_MAX)

    x_next: Vector = tuple(
        sum(M[i][j] * x[j] for j in range(STATE_DIM))
        + sum(B[i][j] * u[j] for j in range(INTERVENTION_DIM))
        + sum(E[i][j] * c[j] for j in range(CONTEXT_DIM))
        for i in range(STATE_DIM)
    )
    return x_next
