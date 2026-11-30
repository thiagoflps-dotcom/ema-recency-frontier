"""Seeded categorical sampling for ordinal observation channels (D04).

Draws one categorical response per ``(x_t, c_t)`` pair from the existing
``channel_probabilities`` kernel via inverse-CDF sampling. Every function
here is pure in the sense of holding no hidden random state: the caller must
supply an explicitly constructed ``numpy.random.Generator``. No
``numpy.random.default_rng()`` is ever called internally, no global seed is
set, and ``random`` (the Python standard-library module) is never imported
or used — reproducibility is entirely the caller's responsibility, carried
through the supplied ``rng``.
"""

from __future__ import annotations

from numpy.random import Generator

from dynpsy.exceptions import ChannelTrajectoryInputError
from dynpsy.m2.types import CONTEXT_DIM, STATE_DIM, Matrix, Vector
from dynpsy.m2.validation import validate_matrix_shape
from dynpsy.observation.channel import OrdinalChannelSpec, channel_probabilities


def sample_ordered_logit(spec: OrdinalChannelSpec, x: Vector, c: Vector, rng: Generator) -> int:
    """Draw one categorical response from ``spec`` evaluated at ``(x, c)`` (D04).

    Uses inverse-CDF sampling over the category probabilities returned by
    ``channel_probabilities`` (no Ordered Logit mathematics is reimplemented
    here). The draw is made via ``rng.random()``; ``rng`` is never created,
    reseeded, or stored by this function.

    Args:
        spec: The channel specification.
        x: Latent state, length 5.
        c: Context, length 3.
        rng: An explicitly constructed ``numpy.random.Generator`` (e.g.
            ``numpy.random.default_rng(seed)``, constructed by the caller).

    Returns:
        A sampled ordinal category, an integer in ``{1, ..., spec.num_categories}``.
        The same ``rng`` state advances by exactly one draw per call, so
        repeated calls with the same seeded ``rng`` sequence are reproducible,
        while a different seed can produce a different sequence.

    Raises:
        DimensionError: If ``x`` or ``c`` does not match its declared length.
        NonFiniteInputError: If any entry of ``x`` or ``c`` is NaN or infinite.
    """
    probabilities = channel_probabilities(spec, x, c)
    u = rng.random()
    cumulative = 0.0
    for category_index, probability in enumerate(probabilities):
        cumulative += probability
        if u < cumulative:
            return category_index + 1
    # Floating-point cumulative sum can land marginally below 1.0; the last
    # category is the correct fallback rather than raising or looping forever.
    return len(probabilities)


def sample_ordered_logit_trajectory(
    spec: OrdinalChannelSpec, states: Matrix, contexts: Matrix, rng: Generator
) -> tuple[int, ...]:
    """Draw one categorical response per aligned ``(x_t, c_t)`` pair (D04).

    ``states`` and ``contexts`` must already be explicitly aligned by the
    caller, one row per timestep (the same convention as
    ``trajectory_channel_probabilities``). Draws are made sequentially from
    the single supplied ``rng``, advancing its state once per timestep, in
    row order.

    Args:
        spec: The channel specification.
        states: Latent states, shape ``(T, 5)``, one row ``x_t`` per timestep.
        contexts: Contexts, shape ``(T, 3)``, one row ``c_t`` per timestep,
            aligned by index with ``states``.
        rng: An explicitly constructed ``numpy.random.Generator``.

    Returns:
        A tuple of length ``T`` of sampled ordinal categories, one per
        timestep, each in ``{1, ..., spec.num_categories}``.

    Raises:
        ChannelTrajectoryInputError: If ``states`` and ``contexts`` have a
            different number of rows, or if both are empty.
        DimensionError: If any row of ``states`` does not have length 5, or
            any row of ``contexts`` does not have length 3.
        NonFiniteInputError: If any entry of any ``x_t`` or ``c_t`` is NaN or
            infinite.
    """
    if len(states) != len(contexts) or len(states) == 0:
        raise ChannelTrajectoryInputError(len(states), len(contexts))
    validate_matrix_shape("states", states, len(states), STATE_DIM)
    validate_matrix_shape("contexts", contexts, len(contexts), CONTEXT_DIM)

    return tuple(
        sample_ordered_logit(spec, x_t, c_t, rng)
        for x_t, c_t in zip(states, contexts, strict=True)
    )
