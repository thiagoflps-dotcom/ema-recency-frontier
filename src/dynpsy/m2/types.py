"""Dimensional constants and structural type aliases for the M2-core skeleton.

Shapes, ordering, and domains are fixed by canonical decisions in
docs/decisions.md — no numeric matrix value is defined here:

- ``state_dim = 5``, ordering ``[T, A, D, V, F]`` (D12, D13).
- ``context_dim = 3``, ``c_t = [S_t, Caff_t, Alc_t]`` (D01, D16).
- ``intervention_dim = 3``, ``u_t = [u_Psy, u_Sleep, u_Pharm]`` (D08-A).
- ``x_t`` admissible domain ``[0,1]^5`` (D07).
- ``u_{j,t}`` admissible domain ``[0,1]`` (D08-B).

``c_t`` has no declared domain bound in docs/decisions.md, so none is
encoded here.

Structural admissibility masks for ``M``, ``B``, ``E`` (which entries are
free vs. frozen at zero, and their admissible sign) live in
``dynpsy.m2.structure``, per D12, D13, D18. No numeric matrix value is
defined here or there.
"""

from __future__ import annotations

Vector = tuple[float, ...]
Matrix = tuple[tuple[float, ...], ...]
SignMask = tuple[tuple[int, ...], ...]

STATE_DIM = 5
CONTEXT_DIM = 3
INTERVENTION_DIM = 3

STATE_LABELS: tuple[str, ...] = ("T", "A", "D", "V", "F")
CONTEXT_LABELS: tuple[str, ...] = ("S", "Caff", "Alc")
INTERVENTION_LABELS: tuple[str, ...] = ("u_Psy", "u_Sleep", "u_Pharm")

STATE_DOMAIN_MIN = 0.0
STATE_DOMAIN_MAX = 1.0
INTERVENTION_DOMAIN_MIN = 0.0
INTERVENTION_DOMAIN_MAX = 1.0

# Structural sign codes for admissibility masks of M, B, E (D12, D13, D18).
# These codes encode admissibility and admissible sign only — never a numeric
# magnitude.
FROZEN_ZERO = 0
ADMISSIBLE_NEGATIVE = -1
ADMISSIBLE_POSITIVE = 1
ADMISSIBLE_UNRESTRICTED = 2

VALID_SIGN_CODES: frozenset[int] = frozenset(
    {FROZEN_ZERO, ADMISSIBLE_NEGATIVE, ADMISSIBLE_POSITIVE, ADMISSIBLE_UNRESTRICTED}
)
