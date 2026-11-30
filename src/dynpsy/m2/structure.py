"""Structural admissibility schema for the M2-core matrices M, B, E.

Encodes only which entries of ``M``, ``B``, ``E`` are structurally admissible
(free) versus frozen at zero, and — where decided — their admissible sign, as
registered in D12 (``M``), D13 (``B``), and D18 (``E``) in docs/decisions.md.
No numeric magnitude for any entry is defined here; magnitudes remain OPEN.

Sign code convention (``dynpsy.m2.types``):
    FROZEN_ZERO (0): entry fixed at zero, not free.
    ADMISSIBLE_NEGATIVE (-1): entry free, restricted to negative values.
    ADMISSIBLE_POSITIVE (+1): entry free, restricted to positive values.
    ADMISSIBLE_UNRESTRICTED (2): entry free, no sign restriction decided.

Rows are ordered by ``STATE_LABELS`` (``[T, A, D, V, F]``); columns of ``M``
by ``STATE_LABELS``, of ``B`` by ``INTERVENTION_LABELS``, of ``E`` by
``CONTEXT_LABELS``.
"""

from __future__ import annotations

from dynpsy.exceptions import DimensionError, StructuralMaskError
from dynpsy.m2.types import (
    ADMISSIBLE_NEGATIVE,
    ADMISSIBLE_UNRESTRICTED,
    CONTEXT_DIM,
    FROZEN_ZERO,
    INTERVENTION_DIM,
    STATE_DIM,
    VALID_SIGN_CODES,
    SignMask,
)


def validate_structural_mask(
    name: str, mask: SignMask, expected_rows: int, expected_cols: int
) -> None:
    """Raise if ``mask`` does not match its expected shape or contains an undeclared code.

    Args:
        name: Name of the mask being validated (e.g. 'M', 'B', 'E').
        mask: The structural mask to validate.
        expected_rows: Required number of rows.
        expected_cols: Required number of columns.

    Raises:
        DimensionError: If ``mask`` shape does not match ``(expected_rows, expected_cols)``.
        StructuralMaskError: If any entry is not one of ``VALID_SIGN_CODES``.
    """
    expected_shape = (expected_rows, expected_cols)
    actual_rows = len(mask)
    if actual_rows != expected_rows:
        raise DimensionError(name, expected_shape=expected_shape, actual_shape=(actual_rows,))
    for row_index, row in enumerate(mask):
        if len(row) != expected_cols:
            raise DimensionError(
                f"{name}[row {row_index}]",
                expected_shape=expected_shape,
                actual_shape=(actual_rows, len(row)),
            )
        for col_index, code in enumerate(row):
            if code not in VALID_SIGN_CODES:
                raise StructuralMaskError(name, row_index, col_index, code)


def free_entries(mask: SignMask) -> frozenset[tuple[int, int]]:
    """Return the ``(row, col)`` indices where ``mask`` is not ``FROZEN_ZERO``."""
    return frozenset(
        (row_index, col_index)
        for row_index, row in enumerate(mask)
        for col_index, code in enumerate(row)
        if code != FROZEN_ZERO
    )


def admissible_count(mask: SignMask) -> int:
    """Return the number of structurally admissible (non-frozen) entries in ``mask``."""
    return len(free_entries(mask))


# M structural mask (D12): triangular lower, 12 of 25 entries free, sign not
# restricted by D12. Free diagonal: A_11, A_22, A_33, A_44, A_55
# (autopersistence). Free coupling: A_21 (T->A), A_32 (A->D), A_41 (T->V),
# A_51, A_52, A_53, A_54 (T,A,D,V->F). All other off-diagonal entries frozen.
M_STRUCTURAL_MASK: SignMask = (
    # T:  A_11
    (ADMISSIBLE_UNRESTRICTED, FROZEN_ZERO, FROZEN_ZERO, FROZEN_ZERO, FROZEN_ZERO),
    # A:  A_21, A_22
    (ADMISSIBLE_UNRESTRICTED, ADMISSIBLE_UNRESTRICTED, FROZEN_ZERO, FROZEN_ZERO, FROZEN_ZERO),
    # D:  A_32, A_33
    (FROZEN_ZERO, ADMISSIBLE_UNRESTRICTED, ADMISSIBLE_UNRESTRICTED, FROZEN_ZERO, FROZEN_ZERO),
    # V:  A_41, A_44
    (ADMISSIBLE_UNRESTRICTED, FROZEN_ZERO, FROZEN_ZERO, ADMISSIBLE_UNRESTRICTED, FROZEN_ZERO),
    # F:  A_51, A_52, A_53, A_54, A_55
    (
        ADMISSIBLE_UNRESTRICTED,
        ADMISSIBLE_UNRESTRICTED,
        ADMISSIBLE_UNRESTRICTED,
        ADMISSIBLE_UNRESTRICTED,
        ADMISSIBLE_UNRESTRICTED,
    ),
)

# B structural mask (D13): 5 of 15 entries free, all restricted negative
# (higher u_j = more intervention, states use "higher = worse"). Row F
# (index 4) is fully frozen — F improves only indirectly via M.
# Free: B_11 (Psy->T), B_41 (Psy->V), B_32 (Sleep->D), B_13 (Pharm->T),
# B_23 (Pharm->A).
B_STRUCTURAL_MASK: SignMask = (
    # T:  B_11 (Psy), B_13 (Pharm)
    (ADMISSIBLE_NEGATIVE, FROZEN_ZERO, ADMISSIBLE_NEGATIVE),
    # A:  B_23 (Pharm)
    (FROZEN_ZERO, FROZEN_ZERO, ADMISSIBLE_NEGATIVE),
    # D:  B_32 (Sleep)
    (FROZEN_ZERO, ADMISSIBLE_NEGATIVE, FROZEN_ZERO),
    # V:  B_41 (Psy)
    (ADMISSIBLE_NEGATIVE, FROZEN_ZERO, FROZEN_ZERO),
    # F:  fully frozen
    (FROZEN_ZERO, FROZEN_ZERO, FROZEN_ZERO),
)

# E structural mask (D18): all 15 entries structurally admissible, sign
# unrestricted. No numeric magnitude defined.
E_STRUCTURAL_MASK: SignMask = tuple(
    tuple(ADMISSIBLE_UNRESTRICTED for _ in range(CONTEXT_DIM)) for _ in range(STATE_DIM)
)

# Self-validate the canonical masks at import time so a future edit that
# breaks shape or sign-code compatibility fails immediately, not silently.
validate_structural_mask("M", M_STRUCTURAL_MASK, STATE_DIM, STATE_DIM)
validate_structural_mask("B", B_STRUCTURAL_MASK, STATE_DIM, INTERVENTION_DIM)
validate_structural_mask("E", E_STRUCTURAL_MASK, STATE_DIM, CONTEXT_DIM)
