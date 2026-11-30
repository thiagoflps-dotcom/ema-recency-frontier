"""Log-likelihood of aligned ordinal observations under a single channel (D04).

Implements only ``log_likelihood = sum_n log P(y_n | x_n, c_n, spec)``, by
summing ``channel_log_probabilities`` at the observed category of each
aligned ``(x_n, c_n, y_n)`` row. No Ordered Logit mathematics is
reimplemented here, no RNG or global state is used, and no dynamics,
estimation, or optimization is introduced — this module only evaluates a
deterministic function of its explicit arguments.
"""

from __future__ import annotations

from dynpsy.exceptions import CategoryError, LikelihoodInputError
from dynpsy.m2.types import CONTEXT_DIM, STATE_DIM, Matrix, Vector
from dynpsy.m2.validation import validate_matrix_shape
from dynpsy.observation.channel import OrdinalChannelSpec, channel_log_probabilities


def _validate_category(category: int, num_categories: int) -> None:
    if not isinstance(category, int) or isinstance(category, bool):
        raise CategoryError(category, num_categories)
    if category < 1 or category > num_categories:
        raise CategoryError(category, num_categories)


def observation_log_likelihood(
    spec: OrdinalChannelSpec, x: Vector, c: Vector, category: int
) -> float:
    """Compute ``log P(y = category | x, c, spec)`` for a single observation.

    Args:
        spec: The channel specification.
        x: Latent state, length 5.
        c: Context, length 3.
        category: Observed ordinal category, an integer in
            ``{1, ..., spec.num_categories}``.

    Returns:
        The scalar log-probability of the observed category, non-positive
        and finite for valid input.

    Raises:
        DimensionError: If ``x`` or ``c`` does not match its declared length.
        NonFiniteInputError: If any entry of ``x`` or ``c`` is NaN or infinite.
        CategoryError: If ``category`` is not an integer in
            ``{1, ..., spec.num_categories}``.
    """
    _validate_category(category, spec.num_categories)
    log_probabilities = channel_log_probabilities(spec, x, c)
    return log_probabilities[category - 1]


def log_likelihood(
    spec: OrdinalChannelSpec,
    states: Matrix,
    contexts: Matrix,
    categories: tuple[int, ...],
) -> float:
    """Compute the total log-likelihood ``sum_n log P(y_n | x_n, c_n, spec)`` (D04).

    ``states``, ``contexts``, and ``categories`` must already be explicitly
    aligned by the caller: row ``n`` of each corresponds to the same
    observation. This function is pure and deterministic: no RNG, no global
    state, and no dependency on any object other than its arguments.

    Args:
        spec: The channel specification (shared across all observations).
        states: Latent states, shape ``(N, 5)``, one row ``x_n`` per observation.
        contexts: Contexts, shape ``(N, 3)``, one row ``c_n`` per observation,
            aligned by index with ``states`` and ``categories``.
        categories: Observed ordinal categories, one integer in
            ``{1, ..., spec.num_categories}`` per observation, aligned by
            index with ``states``/``contexts``.

    Returns:
        The total log-likelihood, a finite, non-positive float.

    Raises:
        LikelihoodInputError: If ``states``, ``contexts``, and ``categories``
            do not all have the same, positive length.
        DimensionError: If any row of ``states`` does not have length 5, or
            any row of ``contexts`` does not have length 3.
        NonFiniteInputError: If any entry of any ``x_n`` or ``c_n`` is NaN or
            infinite.
        CategoryError: If any entry of ``categories`` is not an integer in
            ``{1, ..., spec.num_categories}``.
    """
    return sum(log_likelihood_contributions(spec, states, contexts, categories))


def log_likelihood_contributions(
    spec: OrdinalChannelSpec,
    states: Matrix,
    contexts: Matrix,
    categories: tuple[int, ...],
) -> Vector:
    """Compute the per-observation log-likelihood contributions (D04).

    ``sum(log_likelihood_contributions(...)) == log_likelihood(...)`` exactly
    (both are computed from the same per-row terms).

    Args:
        spec: The channel specification (shared across all observations).
        states: Latent states, shape ``(N, 5)``, one row ``x_n`` per observation.
        contexts: Contexts, shape ``(N, 3)``, one row ``c_n`` per observation,
            aligned by index with ``states`` and ``categories``.
        categories: Observed ordinal categories, one integer in
            ``{1, ..., spec.num_categories}`` per observation, aligned by
            index with ``states``/``contexts``.

    Returns:
        A vector of length ``N`` of non-positive, finite per-observation
        log-likelihood contributions, ``log P(y_n | x_n, c_n, spec)``.

    Raises:
        LikelihoodInputError: If ``states``, ``contexts``, and ``categories``
            do not all have the same, positive length.
        DimensionError: If any row of ``states`` does not have length 5, or
            any row of ``contexts`` does not have length 3.
        NonFiniteInputError: If any entry of any ``x_n`` or ``c_n`` is NaN or
            infinite.
        CategoryError: If any entry of ``categories`` is not an integer in
            ``{1, ..., spec.num_categories}``.
    """
    n = len(states)
    if n != len(contexts) or n != len(categories) or n == 0:
        raise LikelihoodInputError(len(states), len(contexts), len(categories))
    validate_matrix_shape("states", states, n, STATE_DIM)
    validate_matrix_shape("contexts", contexts, n, CONTEXT_DIM)

    return tuple(
        observation_log_likelihood(spec, x_n, c_n, y_n)
        for x_n, c_n, y_n in zip(states, contexts, categories, strict=True)
    )
