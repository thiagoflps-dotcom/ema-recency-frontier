"""M2-core: deterministic one-step transition skeleton.

Implements only the linear deterministic transition

    x_{t+1} = M x_t + B u_t + E c_t

authorized by D01, D02, D03, D07, D08-A, D08-B, D09, D10, D12, D13, D16,
D17, D18 (see docs/decisions.md). No process noise, no observation model,
no estimation, no simulation loop, and no numeric matrix value is defined
here.

See docs/handoff.md for M2 gate status.
"""

from __future__ import annotations

from dynpsy.m2.candidates import (
    validate_b_candidate,
    validate_e_candidate,
    validate_m_candidate,
    validate_matrix_candidates,
)
from dynpsy.m2.structure import (
    B_STRUCTURAL_MASK,
    E_STRUCTURAL_MASK,
    M_STRUCTURAL_MASK,
    admissible_count,
    free_entries,
    validate_structural_mask,
)
from dynpsy.m2.trajectory import TrajectoryResult, run_trajectory
from dynpsy.m2.transition import transition
from dynpsy.m2.types import (
    ADMISSIBLE_NEGATIVE,
    ADMISSIBLE_POSITIVE,
    ADMISSIBLE_UNRESTRICTED,
    CONTEXT_DIM,
    CONTEXT_LABELS,
    FROZEN_ZERO,
    INTERVENTION_DIM,
    INTERVENTION_DOMAIN_MAX,
    INTERVENTION_DOMAIN_MIN,
    INTERVENTION_LABELS,
    STATE_DIM,
    STATE_DOMAIN_MAX,
    STATE_DOMAIN_MIN,
    STATE_LABELS,
    VALID_SIGN_CODES,
    Matrix,
    SignMask,
    Vector,
)
from dynpsy.m2.validated_transition import validated_transition

__all__ = [
    "ADMISSIBLE_NEGATIVE",
    "ADMISSIBLE_POSITIVE",
    "ADMISSIBLE_UNRESTRICTED",
    "B_STRUCTURAL_MASK",
    "CONTEXT_DIM",
    "CONTEXT_LABELS",
    "E_STRUCTURAL_MASK",
    "FROZEN_ZERO",
    "INTERVENTION_DIM",
    "INTERVENTION_DOMAIN_MAX",
    "INTERVENTION_DOMAIN_MIN",
    "INTERVENTION_LABELS",
    "M_STRUCTURAL_MASK",
    "Matrix",
    "STATE_DIM",
    "STATE_DOMAIN_MAX",
    "STATE_DOMAIN_MIN",
    "STATE_LABELS",
    "SignMask",
    "TrajectoryResult",
    "VALID_SIGN_CODES",
    "Vector",
    "admissible_count",
    "free_entries",
    "run_trajectory",
    "transition",
    "validate_b_candidate",
    "validate_e_candidate",
    "validate_m_candidate",
    "validate_matrix_candidates",
    "validate_structural_mask",
    "validated_transition",
]
