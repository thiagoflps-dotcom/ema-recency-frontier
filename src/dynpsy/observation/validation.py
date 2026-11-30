"""Structural validation for observation-channel inputs (D03, D04).

Validates only finiteness of vector entries and the ordering constraint on
ordinal-channel thresholds. Never corrects, reorders, or silently coerces a
value — an invalid input is detected and signalled by raising an exception,
matching the "sem correção automática" rule registered in D07 and D17.
"""

from __future__ import annotations

import math

from dynpsy.exceptions import NonFiniteInputError, ThresholdError
from dynpsy.m2.types import Vector


def validate_finite_vector(name: str, vector: Vector) -> None:
    """Raise ``NonFiniteInputError`` if any entry of ``vector`` is NaN or infinite."""
    for index, value in enumerate(vector):
        if math.isnan(value) or math.isinf(value):
            raise NonFiniteInputError(name, index, value)


def validate_thresholds(name: str, thresholds: Vector) -> None:
    """Raise ``ThresholdError`` if ``thresholds`` is empty, non-finite, or not strictly increasing.

    D04 requires at least one threshold (at least two ordinal categories) and
    ``tau_1 < tau_2 < ... < tau_{J-1}``.
    """
    if len(thresholds) < 1:
        raise ThresholdError(name, thresholds, "at least one threshold is required")
    for index, value in enumerate(thresholds):
        if math.isnan(value) or math.isinf(value):
            raise ThresholdError(name, thresholds, f"threshold at index {index} is not finite")
    for index in range(len(thresholds) - 1):
        if not thresholds[index] < thresholds[index + 1]:
            raise ThresholdError(
                name, thresholds, f"thresholds must be strictly increasing at index {index}"
            )
