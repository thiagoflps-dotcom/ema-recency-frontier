"""Projection of a single ordinal channel over an aligned trajectory (D03, D04).

Applies one ``OrdinalChannelSpec`` to a sequence of aligned ``(x_t, c_t)``
pairs, one channel evaluation per timestep. No Ordered Logit mathematics is
implemented here — every row is computed by
``dynpsy.observation.channel.channel_probabilities``, which in turn
delegates to ``dynpsy.observation.ordinal_logit.ordered_logit_probabilities``.
No trajectory simulation, no state dynamics, no sampling, no RNG, no
multirate/``K_t`` channel scheduling, and no estimation are introduced here —
``states``/``contexts`` must already be supplied, aligned, by the caller
(e.g. derived from ``dynpsy.m2.trajectory.run_trajectory``).
"""

from __future__ import annotations

from dynpsy.exceptions import ChannelTrajectoryInputError
from dynpsy.m2.types import CONTEXT_DIM, STATE_DIM, Matrix
from dynpsy.m2.validation import validate_matrix_shape
from dynpsy.observation.channel import OrdinalChannelSpec, channel_probabilities


def trajectory_channel_probabilities(
    spec: OrdinalChannelSpec, states: Matrix, contexts: Matrix
) -> Matrix:
    """Evaluate ``spec`` against every aligned ``(x_t, c_t)`` pair of a trajectory.

    Requires explicit alignment from the caller: ``states`` and ``contexts``
    must already have the same number of rows, one entry per timestep. This
    function does not accept a ``T+1``-state / ``T``-context trajectory
    implicitly — if ``states`` includes a terminal state with no matching
    context (e.g. the last state of ``run_trajectory``'s ``TrajectoryResult``),
    the caller must drop it before calling this function.

    Args:
        spec: The channel specification.
        states: Latent states, shape ``(T, 5)``, one row ``x_t`` per timestep.
        contexts: Contexts, shape ``(T, 3)``, one row ``c_t`` per timestep,
            aligned by index with ``states``.

    Returns:
        A probability matrix of shape ``(T, spec.num_categories)``: row ``t``
        is ``channel_probabilities(spec, states[t], contexts[t])``.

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
        channel_probabilities(spec, x_t, c_t)
        for x_t, c_t in zip(states, contexts, strict=True)
    )
