"""Discrete observability matrix, rank/conditioning metrics, and PBH test.

Implements only generic numerical linear algebra over a caller-supplied
dynamics matrix ``M`` and observation matrix ``C``:

    O = [C; C M; C M^2; ...]                  (consecutive horizon)
    O = [C M^{t_1}; C M^{t_2}; ...]            (explicit observation times)

``M`` and ``C`` are never constructed, defaulted, or corrected here — they
must already be a validated M2-core candidate (``M``, D12/D20) and a
caller-chosen synthetic loading pattern (``C``), respectively. Uses
``numpy``/``numpy.linalg`` only; no estimation, likelihood, sampling, or RNG
is introduced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from dynpsy.exceptions import ObservabilityInputError
from dynpsy.m2.types import Matrix

FloatArray = npt.NDArray[np.float64]


def _as_float_array(matrix: Matrix) -> FloatArray:
    return np.array(matrix, dtype=np.float64)


def _validate_dynamics_and_observation(m_arr: FloatArray, c_arr: FloatArray) -> int:
    if m_arr.ndim != 2 or m_arr.shape[0] != m_arr.shape[1]:
        raise ObservabilityInputError(f"M must be square, got shape {m_arr.shape}")
    n = int(m_arr.shape[0])
    if c_arr.ndim != 2 or c_arr.shape[1] != n:
        raise ObservabilityInputError(
            f"C must have {n} columns to match M's dimension, got shape {c_arr.shape}"
        )
    return n


def _resolve_times(horizon: int | None, times: tuple[int, ...] | None) -> tuple[int, ...]:
    if (horizon is None) == (times is None):
        raise ObservabilityInputError("exactly one of horizon or times must be supplied")
    if horizon is not None:
        if horizon < 1:
            raise ObservabilityInputError(f"horizon must be >= 1, got {horizon}")
        return tuple(range(horizon))
    resolved = tuple(times) if times is not None else ()
    if len(resolved) < 1:
        raise ObservabilityInputError("times must contain at least one entry")
    if resolved[0] < 0:
        raise ObservabilityInputError(f"times must be non-negative, got {resolved[0]}")
    for index in range(len(resolved) - 1):
        if not resolved[index] < resolved[index + 1]:
            raise ObservabilityInputError(
                "times must be strictly increasing (negative or repeated times are not "
                f"supported): {resolved[index]} is not < {resolved[index + 1]}"
            )
    return resolved


def observability_matrix(
    M: Matrix,
    C: Matrix,
    *,
    horizon: int | None = None,
    times: tuple[int, ...] | None = None,
) -> FloatArray:
    """Build the discrete observability matrix ``O`` for ``(M, C)``.

    Exactly one of ``horizon`` or ``times`` must be supplied:

    - ``horizon``: consecutive observation times ``0, 1, ..., horizon - 1``.
    - ``times``: explicit, strictly increasing, non-negative observation
      times, e.g. ``(0, 7, 14, 21, 28)``.

    Args:
        M: Square dynamics matrix, shape ``(n, n)``.
        C: Observation matrix, shape ``(m, n)``.
        horizon: Number of consecutive observation times, ``>= 1``.
        times: Explicit observation times, strictly increasing and
            non-negative.

    Returns:
        The stacked observability matrix, shape ``(m * len(times), n)``,
        with block ``k`` equal to ``C @ M^{times[k]}``.

    Raises:
        ObservabilityInputError: If both or neither of ``horizon``/``times``
            are supplied, if ``horizon < 1``, if ``times`` is empty,
            contains a negative entry, or is not strictly increasing
            (rejecting negative and repeated times), or if ``M``/``C`` have
            incompatible shapes.
    """
    m_arr = _as_float_array(M)
    c_arr = _as_float_array(C)
    _validate_dynamics_and_observation(m_arr, c_arr)
    resolved_times = _resolve_times(horizon, times)

    blocks = [c_arr @ np.linalg.matrix_power(m_arr, t) for t in resolved_times]
    return np.vstack(blocks)


@dataclass(frozen=True)
class ObservabilityMetrics:
    """Numerical rank and conditioning summary of an observability matrix.

    Attributes:
        shape: Shape of the observability matrix ``O``.
        rank: Numerical rank of ``O`` (``numpy.linalg.matrix_rank`` default
            tolerance).
        singular_values: Singular values of ``O`` in descending order.
        min_singular_value: Smallest singular value of ``O``.
        condition_number: ``sigma_max / sigma_min``; ``inf`` if
            ``min_singular_value == 0``.
    """

    shape: tuple[int, int]
    rank: int
    singular_values: tuple[float, ...]
    min_singular_value: float
    condition_number: float


def observability_metrics(obs_matrix: FloatArray) -> ObservabilityMetrics:
    """Compute numerical rank, singular values, and conditioning of ``obs_matrix``.

    Args:
        obs_matrix: Any real matrix (typically the output of
            ``observability_matrix``).

    Returns:
        An ``ObservabilityMetrics`` instance.
    """
    singular_values = np.linalg.svd(obs_matrix, compute_uv=False)
    rank = int(np.linalg.matrix_rank(obs_matrix))
    min_sv = float(singular_values[-1]) if singular_values.size else 0.0
    max_sv = float(singular_values[0]) if singular_values.size else 0.0
    condition_number = math.inf if min_sv == 0.0 else max_sv / min_sv
    return ObservabilityMetrics(
        shape=(int(obs_matrix.shape[0]), int(obs_matrix.shape[1])),
        rank=rank,
        singular_values=tuple(float(s) for s in singular_values),
        min_singular_value=min_sv,
        condition_number=condition_number,
    )


def pbh_observable(M: Matrix, C: Matrix, *, tol: float | None = None) -> bool:
    """Popov-Belevitch-Hautus observability test for ``(M, C)``.

    ``(M, C)`` is PBH-observable iff, for every eigenvalue ``lambda`` of
    ``M``, ``rank([M - lambda*I; C]) == n``. This is a structural (generic)
    necessary-and-sufficient condition; it does not replace the numerical
    conditioning reported by ``observability_metrics`` (a system may be
    exactly PBH-observable yet numerically ill-conditioned).

    Args:
        M: Square dynamics matrix, shape ``(n, n)``.
        C: Observation matrix, shape ``(m, n)``.
        tol: Optional rank tolerance passed to ``numpy.linalg.matrix_rank``.

    Returns:
        ``True`` if ``(M, C)`` is PBH-observable, ``False`` otherwise.

    Raises:
        ObservabilityInputError: If ``M``/``C`` have incompatible shapes.
    """
    m_arr = _as_float_array(M)
    c_arr = _as_float_array(C)
    n = _validate_dynamics_and_observation(m_arr, c_arr)

    eigenvalues = np.linalg.eigvals(m_arr)
    identity = np.eye(n)
    for lam in eigenvalues:
        stacked = np.vstack([m_arr - lam * identity, c_arr])
        rank = np.linalg.matrix_rank(stacked, tol=tol)
        if rank < n:
            return False
    return True
