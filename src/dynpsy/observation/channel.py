"""Minimal, immutable specification for a cumulative ordinal observation channel (D03, D04).

Represents only the typed, value-free structure of one channel of D04's
first implementable type (ordinal cumulative with a logistic link): channel
identity, category count, loading vectors ``a_k``/``b_k``, thresholds, and an
explicit flag marking whether the parametrization is clinically calibrated.
No concrete channel instance, item, or clinical meaning is defined here —
only the reusable structure and its evaluation against the existing kernel.

``channel_probabilities`` evaluates a spec against a given ``x_t``/``c_t`` by
delegating entirely to
``dynpsy.observation.ordinal_logit.ordered_logit_probabilities`` — the
Ordered Logit mathematics is implemented exactly once, in that module, and
is not duplicated here.
"""

from __future__ import annotations

from dataclasses import dataclass

from dynpsy.exceptions import ChannelSpecError
from dynpsy.m2.types import CONTEXT_DIM, STATE_DIM, Vector
from dynpsy.m2.validation import validate_vector_dim
from dynpsy.observation.ordinal_logit import (
    ordered_logit_log_probabilities,
    ordered_logit_probabilities,
)
from dynpsy.observation.validation import validate_finite_vector, validate_thresholds


@dataclass(frozen=True)
class OrdinalChannelSpec:
    """Immutable specification of one ordinal-cumulative observation channel (D04).

    Attributes:
        channel_id: Non-empty channel identifier (e.g. ``'SYN-OBS-001'``).
        name: Non-empty observational name (e.g. ``'Worry'``) — an indicator
            label, not a diagnosis (D03).
        num_categories: Number of ordinal response categories ``J``, ``>= 2``,
            equal to ``len(thresholds) + 1``.
        a: Loading of the channel on the latent state, ``a_k``, length 5.
        b: Loading of the channel on the context, ``b_k``, length 3.
        thresholds: Strictly increasing, finite thresholds
            ``tau_{k,1} < ... < tau_{k,J-1}``, length ``num_categories - 1``.
        clinically_calibrated: Explicit epistemic-status flag. ``False``
            marks the parametrization as synthetic and not clinically
            calibrated — no real instrument, item, or clinical population is
            represented. This module does not choose or imply either value;
            it only requires the flag to be stated explicitly.
    """

    channel_id: str
    name: str
    num_categories: int
    a: Vector
    b: Vector
    thresholds: Vector
    clinically_calibrated: bool

    def __post_init__(self) -> None:
        _validate_channel_spec(self)


def _validate_channel_spec(spec: OrdinalChannelSpec) -> None:
    """Validate structural constraints on ``spec`` not already covered by the kernel."""
    if spec.channel_id == "":
        raise ChannelSpecError("channel_id", spec.channel_id, "must not be empty")
    if spec.name == "":
        raise ChannelSpecError("name", spec.name, "must not be empty")
    validate_vector_dim("a", spec.a, STATE_DIM)
    validate_vector_dim("b", spec.b, CONTEXT_DIM)
    validate_finite_vector("a", spec.a)
    validate_finite_vector("b", spec.b)
    validate_thresholds("thresholds", spec.thresholds)
    # ``validate_thresholds`` already requires len(thresholds) >= 1, so this
    # equality check also guarantees num_categories >= 2 whenever it passes.
    if spec.num_categories != len(spec.thresholds) + 1:
        raise ChannelSpecError(
            "num_categories",
            spec.num_categories,
            f"must equal len(thresholds) + 1 = {len(spec.thresholds) + 1}",
        )


def channel_probabilities(spec: OrdinalChannelSpec, x: Vector, c: Vector) -> Vector:
    """Evaluate ``spec`` against ``x_t``/``c_t`` using the existing Ordered Logit kernel.

    Delegates entirely to
    ``dynpsy.observation.ordinal_logit.ordered_logit_probabilities`` — no
    Ordered Logit mathematics is reimplemented here.

    Args:
        spec: The channel specification.
        x: Latent state, length 5.
        c: Context, length 3.

    Returns:
        A probability vector of length ``spec.num_categories``.

    Raises:
        DimensionError: If ``x`` or ``c`` does not match its declared length.
        NonFiniteInputError: If any entry of ``x`` or ``c`` is NaN or infinite.
    """
    return ordered_logit_probabilities(x, c, spec.a, spec.b, spec.thresholds)


def channel_log_probabilities(spec: OrdinalChannelSpec, x: Vector, c: Vector) -> Vector:
    """Evaluate log-probabilities of ``spec`` against ``x_t``/``c_t`` (D04).

    Delegates entirely to
    ``dynpsy.observation.ordinal_logit.ordered_logit_log_probabilities`` — no
    Ordered Logit mathematics is reimplemented here.

    Args:
        spec: The channel specification.
        x: Latent state, length 5.
        c: Context, length 3.

    Returns:
        A vector of length ``spec.num_categories`` of non-positive
        log-probabilities, one per ordinal category ``y in {1, ..., J}``.

    Raises:
        DimensionError: If ``x`` or ``c`` does not match its declared length.
        NonFiniteInputError: If any entry of ``x`` or ``c`` is NaN or infinite.
    """
    return ordered_logit_log_probabilities(x, c, spec.a, spec.b, spec.thresholds)
