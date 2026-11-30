"""Custom exceptions for the dynpsy package.

These exceptions enforce the epistemological rules established in CLAUDE.md:
- Open decisions must not be resolved implicitly.
- Scientific components not yet implemented must fail explicitly.
- Configuration errors must be loud, never silent.
- Structural array shape/domain violations must fail explicitly, never be
  silently corrected (D07, D08-B).
"""

from __future__ import annotations


class DynPsyError(Exception):
    """Base exception for all dynpsy errors."""


class OpenDecisionError(DynPsyError):
    """Raised when code attempts to use a component that depends on an OPEN decision.

    Each open decision (D01–D15 in docs/decisions.md) must be resolved by the
    researcher before the corresponding component can be implemented. This error
    prevents silent substitution of unresolved scientific choices.

    Attributes:
        decision_id: The decision identifier (e.g., 'D07').
        description: Short description of what is missing.
    """

    def __init__(self, decision_id: str, description: str) -> None:
        self.decision_id = decision_id
        self.description = description
        super().__init__(
            f"Decision {decision_id} is still OPEN and cannot be used implicitly. "
            f"Resolve it in docs/decisions.md first. Context: {description}"
        )


class NotImplementedMarcoError(DynPsyError):
    """Raised when a module belonging to a future marco is accessed.

    Scientific modules are gated by marco authorization. Accessing them before
    the corresponding marco is approved violates the sequential gate protocol.

    Attributes:
        module_name: Name of the module or component requested.
        required_marco: Minimum marco that must be completed first (e.g., 'M2').
    """

    def __init__(self, module_name: str, required_marco: str) -> None:
        self.module_name = module_name
        self.required_marco = required_marco
        super().__init__(
            f"'{module_name}' belongs to {required_marco} and is not yet implemented. "
            f"M1 provides only reproducible infrastructure — no scientific logic."
        )


class ConfigurationError(DynPsyError):
    """Raised when configuration is missing, malformed, or dimensionally inconsistent."""


class RunStateError(DynPsyError):
    """Raised when run state transitions are invalid (e.g., overwriting a completed run)."""


class SeedError(DynPsyError):
    """Raised when seed management is used incorrectly."""


class DimensionError(DynPsyError):
    """Raised when a vector or matrix does not match its declared shape.

    Structural shapes (state_dim=5, context_dim=3, intervention_dim=3) are
    fixed by canonical decisions in docs/decisions.md (D01, D08-A, D09, D10,
    D12, D13, D16). No array is resized, padded, or truncated to fit —
    shape mismatches fail loudly instead of being silently coerced.

    Attributes:
        name: Name of the array being validated (e.g. 'x', 'M').
        expected_shape: Shape required by the canonical decisions.
        actual_shape: Shape actually received.
    """

    def __init__(
        self, name: str, expected_shape: tuple[int, ...], actual_shape: tuple[int, ...]
    ) -> None:
        self.name = name
        self.expected_shape = expected_shape
        self.actual_shape = actual_shape
        super().__init__(f"'{name}' has shape {actual_shape}, expected {expected_shape}.")


class StructuralMaskError(DynPsyError):
    """Raised when a structural admissibility mask entry uses an undeclared sign code.

    Structural masks for M, B, E (D12, D13, D18) encode admissibility and, for
    B, admissible sign, using a fixed small set of integer codes (FROZEN_ZERO,
    ADMISSIBLE_NEGATIVE, ADMISSIBLE_POSITIVE, ADMISSIBLE_UNRESTRICTED). Any
    other value is neither a valid structural code nor a numeric magnitude
    and must fail explicitly rather than being interpreted silently.

    Attributes:
        name: Name of the mask being validated (e.g. 'M', 'B', 'E').
        row: Row index of the offending entry.
        col: Column index of the offending entry.
        code: The offending code.
    """

    def __init__(self, name: str, row: int, col: int, code: int) -> None:
        self.name = name
        self.row = row
        self.col = col
        self.code = code
        super().__init__(
            f"'{name}[{row}][{col}]' = {code} is not a declared structural sign code. "
            f"No numeric magnitude is admissible in a structural mask."
        )


class MatrixCandidateError(DynPsyError):
    """Raised when a candidate M2-core matrix entry violates a DECIDED numeric constraint.

    Candidate values for ``M``, ``B``, ``E`` (D12, D13, D18) must be finite,
    must be exactly 0.0 at structurally frozen entries, must respect the
    admissible sign of free entries, and (for ``M``) must satisfy the
    diagonal stability condition ``|M_ii| < 1`` (D12). No numeric magnitude
    is chosen, defaulted, or corrected here — a violation is detected and
    signalled, never clipped or projected (D07, D17).

    Attributes:
        name: Name of the matrix being validated (e.g. 'M', 'B', 'E').
        row: Row index of the offending entry.
        col: Column index of the offending entry.
        value: The offending value.
        reason: Short description of which constraint was violated.
    """

    def __init__(self, name: str, row: int, col: int, value: float, reason: str) -> None:
        self.name = name
        self.row = row
        self.col = col
        self.value = value
        self.reason = reason
        super().__init__(
            f"'{name}[{row}][{col}]' = {value} violates a candidate constraint: {reason}."
        )


class TrajectoryInputError(DynPsyError):
    """Raised when a trajectory's input sequences are structurally inconsistent.

    ``run_trajectory`` (M2-P4) requires ``u_sequence`` and ``c_sequence`` to
    have the same length, since together they define the number of steps in
    the trajectory — no separate horizon parameter is accepted. A length
    mismatch is a caller error and must fail explicitly, never be silently
    truncated, padded, or zero-filled.

    Attributes:
        u_length: Length of the supplied ``u_sequence``.
        c_length: Length of the supplied ``c_sequence``.
    """

    def __init__(self, u_length: int, c_length: int) -> None:
        self.u_length = u_length
        self.c_length = c_length
        super().__init__(
            f"len(u_sequence)={u_length} does not match len(c_sequence)={c_length}. "
            f"Both sequences must have equal length; no padding or truncation is applied."
        )


class DomainError(DynPsyError):
    """Raised when a value falls outside its declared admissible domain.

    D07 fixes the admissible region of x_t as [0,1]^5 and D08-B fixes
    u_{j,t} in [0,1]. Values outside the admissible region are detected and
    signalled, never clipped, projected, or otherwise auto-corrected
    (D07, D17: "sem correção automática... saída de X é detectada e
    sinalizada como inválida").

    Attributes:
        name: Name of the array being validated (e.g. 'x', 'u').
        index: Index of the offending entry.
        value: The offending value.
    """

    def __init__(self, name: str, index: int, value: float) -> None:
        self.name = name
        self.index = index
        self.value = value
        super().__init__(
            f"'{name}[{index}]' = {value} is outside the admissible domain [0, 1]. "
            f"No automatic correction is applied (D07, D08-B)."
        )


class NonFiniteInputError(DynPsyError):
    """Raised when a vector required to be finite contains a NaN or infinite entry.

    Unlike ``DomainError``, this carries no bounded-domain assumption — it
    only rejects non-finite floating-point values (NaN, +inf, -inf).

    Attributes:
        name: Name of the vector being validated (e.g. 'x', 'a').
        index: Index of the offending entry.
        value: The offending value.
    """

    def __init__(self, name: str, index: int, value: float) -> None:
        self.name = name
        self.index = index
        self.value = value
        super().__init__(f"'{name}[{index}]' = {value} is not finite. Finite input is required.")


class ThresholdError(DynPsyError):
    """Raised when ordinal-channel thresholds violate D04's ordering constraint.

    D04 requires at least one threshold (at least two ordinal categories)
    and strictly increasing, finite thresholds
    ``tau_1 < tau_2 < ... < tau_{J-1}``. A violation is detected and
    signalled, never silently reordered, deduplicated, or corrected.

    Attributes:
        name: Name of the threshold vector being validated (e.g. 'tau').
        thresholds: The offending threshold vector.
        reason: Short description of which constraint was violated.
    """

    def __init__(self, name: str, thresholds: tuple[float, ...], reason: str) -> None:
        self.name = name
        self.thresholds = thresholds
        self.reason = reason
        super().__init__(f"'{name}' = {thresholds} is invalid: {reason}.")


class ChannelSpecError(DynPsyError):
    """Raised when an ordinal observation-channel specification is structurally invalid.

    Covers constraints on ``OrdinalChannelSpec`` (D03, D04) that are not
    already covered by ``DimensionError`` (shape of ``a``/``b``),
    ``NonFiniteInputError`` (finiteness of ``a``/``b``), or ``ThresholdError``
    (finiteness/ordering of thresholds): non-empty ``channel_id`` and
    ``name``, and ``num_categories`` consistent with ``len(thresholds) + 1``
    and ``>= 2``. No numeric magnitude is chosen or corrected here — a
    violation is detected and signalled, never silently fixed.

    Attributes:
        field: Name of the offending field (e.g. 'channel_id', 'num_categories').
        value: The offending value.
        reason: Short description of which constraint was violated.
    """

    def __init__(self, field: str, value: object, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"channel spec field '{field}' = {value!r} is invalid: {reason}.")


class ObservabilityInputError(DynPsyError):
    """Raised when observability-matrix construction inputs are structurally invalid.

    Covers: neither or both of ``horizon``/``times`` supplied; a non-positive
    ``horizon``; an empty, negative, or non-strictly-increasing ``times``
    sequence (which also rejects repeated times); ``M`` not square; or ``C``
    with a number of columns that does not match the dimension of ``M``. No
    value is defaulted, reordered, deduplicated, or otherwise silently
    corrected — an invalid input is detected and signalled.

    Attributes:
        reason: Short description of which constraint was violated.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Invalid observability-matrix input: {reason}.")


class CategoryError(DynPsyError):
    """Raised when an observed ordinal category falls outside ``{1, ..., J}``.

    Ordinal channel responses (D04) are integer categories
    ``y in {1, ..., num_categories}``. A non-integer, out-of-range value is
    detected and signalled, never silently clamped, rounded, or wrapped.

    Attributes:
        category: The offending category value.
        num_categories: The channel's declared number of categories ``J``.
    """

    def __init__(self, category: object, num_categories: int) -> None:
        self.category = category
        self.num_categories = num_categories
        super().__init__(
            f"category = {category!r} is not a valid ordinal category in "
            f"{{1, ..., {num_categories}}}."
        )


class LikelihoodInputError(DynPsyError):
    """Raised when states/contexts/categories for a log-likelihood are misaligned.

    ``log_likelihood`` requires ``states``, ``contexts``, and ``categories``
    to have the same, positive number of entries — one aligned
    ``(x_n, c_n, y_n)`` observation per row. A length mismatch or empty input
    is a caller error and must fail explicitly, never be silently truncated,
    padded, or inferred.

    Attributes:
        states_length: Number of rows in ``states``.
        contexts_length: Number of rows in ``contexts``.
        categories_length: Number of entries in ``categories``.
    """

    def __init__(self, states_length: int, contexts_length: int, categories_length: int) -> None:
        self.states_length = states_length
        self.contexts_length = contexts_length
        self.categories_length = categories_length
        super().__init__(
            f"len(states)={states_length}, len(contexts)={contexts_length}, "
            f"len(categories)={categories_length} must all be equal and positive. "
            f"No padding, truncation, or inference is applied."
        )


class ExperimentDesignError(DynPsyError):
    """Raised when a Gate-2 recovery experiment's own design assumption is violated.

    E1/E2 (``dynpsy.experiments``) rely on design choices verified in advance
    (e.g. that the fixed synthetic trajectory stays inside ``[0,1]^5`` for
    every candidate value probed by the optimizer, or that an optimizer run
    converges). If a run nonetheless produces a domain violation or a
    non-converged optimization, that is a design or implementation defect,
    not a recoverable numeric edge case — it must fail explicitly rather
    than silently return a degraded or partial result.

    Attributes:
        reason: Short description of which design assumption failed.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Experiment design assumption violated: {reason}.")


class OffTrackInputError(DynPsyError):
    """Raised when an off-track classifier input matrix is structurally invalid.

    ``classify_offtrack`` (Gate 3, G3-O1) requires a latent-state matrix ``X``
    of shape ``n_times x 5`` with at least ``baseline_window`` rows, so that a
    baseline level can be formed at all. An empty ``X`` or one with fewer rows
    than the configured baseline window is a caller error and must fail
    explicitly, never be silently padded, truncated, or defaulted. Per-row
    shape, finiteness, and ``[0,1]`` domain are checked separately and raise
    ``DimensionError`` / ``NonFiniteInputError`` / ``DomainError``.

    Attributes:
        reason: Short description of which structural constraint was violated.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Invalid off-track classifier input: {reason}.")


class OffTrackConfigError(DynPsyError):
    """Raised when an off-track classifier configuration is internally invalid.

    ``OffTrackConfig`` (Gate 3, G3-O1) carries only synthetic, explicit
    thresholds, windows, persistences, and minimum-domain counts — none of
    them clinically validated. They must nonetheless be internally coherent
    (positive windows and persistences, minimum-domain counts in ``1..5``,
    finite thresholds). An incoherent configuration is detected and signalled,
    never silently repaired or defaulted.

    Attributes:
        field: Name of the offending configuration field.
        value: The offending value.
        reason: Short description of which constraint was violated.
    """

    def __init__(self, field: str, value: object, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"off-track config field '{field}' = {value!r} is invalid: {reason}.")


class ProcessNoiseError(DynPsyError):
    """Raised when a synthetic process-noise specification or draw is invalid.

    The Gate 3 incremental-gain experiment injects an explicit, synthetic
    Gaussian process noise into the M2-core recursion **without resolving
    D05**, which remains OPEN: every magnitude is a mandatory caller-supplied
    simulation parameter, swept over a grid, and no default is ever chosen.
    This error covers an incoherent specification (wrong length, non-finite or
    negative standard deviation) and the degenerate case in which the
    admissible interval ``[0,1]`` carries no numerically representable
    probability mass for a component, so no admissible draw exists. Nothing is
    clipped, projected, or corrected (D07, D17).

    Attributes:
        reason: Short description of which constraint was violated.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Invalid synthetic process noise: {reason}.")


class MissingnessSpecError(DynPsyError):
    """Raised when a synthetic MCAR missingness specification is invalid.

    The Gate 3 incremental-gain experiment applies planned, simulation-scope
    MCAR missingness (D15, registered for synthetic simulation only). The
    per-observation missing probability must be a finite value in ``[0,1]``;
    anything else is a caller error and fails explicitly rather than being
    clamped or defaulted.

    Attributes:
        reason: Short description of which constraint was violated.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Invalid missingness specification: {reason}.")


class ParticleFilterError(DynPsyError):
    """Raised when the bootstrap particle filter cannot produce a valid estimate.

    Covers an incoherent configuration (non-positive particle count or
    resampling threshold outside ``(0,1]``) and total weight collapse, in which
    every particle receives numerically zero likelihood at some step so no
    normalised posterior exists. A collapsed filter is signalled, never silently
    reset, jittered, or replaced by the prior.

    Attributes:
        reason: Short description of which constraint was violated.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Particle filter failure: {reason}.")


class MbcRomInputError(DynPsyError):
    """Raised when a simple MBC/ROM comparator input matrix is structurally invalid.

    ``classify_mbc_rom`` (Gate 3, G3-O3) requires a latent-state matrix ``X``
    of shape ``n_times x 5`` with at least ``baseline_window`` rows, so that a
    baseline severity can be formed at all. An empty ``X`` or one with fewer
    rows than the configured baseline window is a caller error and must fail
    explicitly, never be silently padded, truncated, or defaulted. Per-row
    shape, finiteness, and ``[0,1]`` domain are checked separately and raise
    ``DimensionError`` / ``NonFiniteInputError`` / ``DomainError``.

    Attributes:
        reason: Short description of which structural constraint was violated.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Invalid MBC/ROM comparator input: {reason}.")


class MbcRomConfigError(DynPsyError):
    """Raised when a simple MBC/ROM comparator configuration is internally invalid.

    ``MbcRomConfig`` (Gate 3, G3-O3) carries only synthetic, explicit response
    and deterioration fractions and window sizes — none of them clinically
    validated. They must nonetheless be internally coherent (positive windows,
    finite and positive fractions). An incoherent configuration is detected and
    signalled, never silently repaired or defaulted.

    Attributes:
        field: Name of the offending configuration field.
        value: The offending value.
        reason: Short description of which constraint was violated.
    """

    def __init__(self, field: str, value: object, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"MBC/ROM config field '{field}' = {value!r} is invalid: {reason}.")


class OffTrackProbeError(DynPsyError):
    """Raised when a controlled M2-core probe trajectory leaves ``[0,1]^5``.

    ``probe_offtrack`` (Gate 3, G3-O2) drives a *controlled synthetic*
    trajectory through the M2-core generator (``run_trajectory``) and then
    applies the off-track oracle to it. A directed scenario is expected to
    stay inside the admissible region ``[0,1]^5`` (D07) for its whole horizon;
    if ``run_trajectory`` reports a domain violation, the scenario itself is
    ill-posed, not a classifier edge case. Rather than feeding an
    out-of-domain state to the classifier (which would raise ``DomainError``
    at a confusing point) or silently truncating, the probe fails explicitly
    (D07, D17: no automatic correction).

    Attributes:
        violation_step: Index of the first state outside ``[0,1]^5``.
        violation_state: The first offending state, exactly as produced.
    """

    def __init__(self, violation_step: int | None, violation_state: object) -> None:
        self.violation_step = violation_step
        self.violation_state = violation_state
        super().__init__(
            f"Probe trajectory left [0,1]^5 at step {violation_step}: {violation_state!r}. "
            f"The directed scenario is ill-posed; no state is clipped or truncated (D07, D17)."
        )


class ChannelTrajectoryInputError(DynPsyError):
    """Raised when states/contexts rows for a channel-trajectory projection are misaligned.

    ``trajectory_channel_probabilities`` requires ``states`` and ``contexts``
    to have the same, positive number of rows — one aligned ``(x_t, c_t)``
    pair per timestep. It does not accept a ``T+1``-state / ``T``-context
    trajectory implicitly (e.g. the raw ``states`` of a
    ``TrajectoryResult``); the caller must align them explicitly first. A
    length mismatch or an empty pair of sequences is a caller error and must
    fail explicitly, never be silently truncated, padded, or inferred.

    Attributes:
        states_length: Number of rows in ``states``.
        contexts_length: Number of rows in ``contexts``.
    """

    def __init__(self, states_length: int, contexts_length: int) -> None:
        self.states_length = states_length
        self.contexts_length = contexts_length
        super().__init__(
            f"len(states)={states_length} does not match len(contexts)={contexts_length}, "
            f"or both are zero. Both sequences must have equal, positive length; no padding, "
            f"truncation, or inference is applied."
        )
