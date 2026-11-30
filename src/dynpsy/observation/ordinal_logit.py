"""Ordered-logit kernel for the first D04 observation-channel type.

Implements the deterministic ordinal-cumulative link with a logistic ``G_k``
(D04 defers the choice between OrderedLogit and OrderedProbit; this module
resolves it to OrderedLogit only, for a single reusable channel kernel):

    eta = a_k^T x_t + b_k^T c_t
    F_j = sigmoid(tau_j - eta),  j = 1, ..., J-1
    P(y=1) = F_1
    P(y=j) = F_j - F_{j-1},      j = 2, ..., J-1
    P(y=J) = 1 - F_{J-1}

No separate intercept is added: the location of the response is represented
entirely by the thresholds ``tau_1 < ... < tau_{J-1}`` (D04). No categorical
sampling, no RNG, no log-likelihood, no estimation, and no process noise are
implemented here. This is a reusable mathematical component, not yet bound
to any concrete instrument, item, or clinical channel (D04 scope).
"""

from __future__ import annotations

import math

from dynpsy.m2.types import CONTEXT_DIM, STATE_DIM, Vector
from dynpsy.m2.validation import validate_vector_dim
from dynpsy.observation.validation import validate_finite_vector, validate_thresholds


def _sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid, safe for large-magnitude ``z``."""
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _softplus(z: float) -> float:
    """Numerically stable ``log(1 + exp(z))``, safe for large-magnitude ``z``."""
    if z > 0.0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def _log_sigmoid(z: float) -> float:
    """Numerically stable ``log(sigmoid(z)) = z - softplus(z) = -softplus(-z)``."""
    return -_softplus(-z)


def _log1mexp(x: float) -> float:
    """Numerically stable ``log(1 - exp(-x))`` for ``x > 0`` (Mächler's method)."""
    if x <= math.log(2.0):
        return math.log(-math.expm1(-x))
    return math.log1p(-math.exp(-x))


def _validate_state_context_loadings(x: Vector, c: Vector, a: Vector, b: Vector) -> None:
    validate_vector_dim("x", x, STATE_DIM)
    validate_vector_dim("c", c, CONTEXT_DIM)
    validate_vector_dim("a", a, STATE_DIM)
    validate_vector_dim("b", b, CONTEXT_DIM)
    validate_finite_vector("x", x)
    validate_finite_vector("c", c)
    validate_finite_vector("a", a)
    validate_finite_vector("b", b)


def channel_eta(x: Vector, c: Vector, a: Vector, b: Vector) -> float:
    """Compute the linear predictor ``eta = a_k^T x_t + b_k^T c_t`` (D04).

    Args:
        x: Latent state ``[T_t, A_t, D_t, V_t, F_t]``, length 5.
        c: Context ``[S_t, Caff_t, Alc_t]``, length 3.
        a: Channel loading on the state, ``a_k``, length 5.
        b: Channel loading on the context, ``b_k``, length 3.

    Returns:
        The scalar linear predictor ``eta``.

    Raises:
        DimensionError: If ``x``, ``c``, ``a``, or ``b`` does not match its
            declared length.
        NonFiniteInputError: If any entry of ``x``, ``c``, ``a``, or ``b`` is
            NaN or infinite.
    """
    _validate_state_context_loadings(x, c, a, b)
    return sum(a[i] * x[i] for i in range(STATE_DIM)) + sum(
        b[j] * c[j] for j in range(CONTEXT_DIM)
    )


def ordered_logit_probabilities(
    x: Vector, c: Vector, a: Vector, b: Vector, thresholds: Vector
) -> Vector:
    """Compute the ordinal-cumulative response distribution for one channel (D04).

    Args:
        x: Latent state ``[T_t, A_t, D_t, V_t, F_t]``, length 5.
        c: Context ``[S_t, Caff_t, Alc_t]``, length 3.
        a: Channel loading on the state, ``a_k``, length 5.
        b: Channel loading on the context, ``b_k``, length 3.
        thresholds: Strictly increasing, finite thresholds
            ``tau_{k,1} < ... < tau_{k,J-1}``, length >= 1 (at least two
            ordinal categories).

    Returns:
        A probability vector of length ``len(thresholds) + 1``, summing to 1
        within floating-point tolerance, one entry per ordinal category
        ``y in {1, ..., J}``.

    Raises:
        DimensionError: If ``x``, ``c``, ``a``, or ``b`` does not match its
            declared length.
        NonFiniteInputError: If any entry of ``x``, ``c``, ``a``, or ``b`` is
            NaN or infinite.
        ThresholdError: If ``thresholds`` is empty, non-finite, or not
            strictly increasing.
    """
    validate_thresholds("tau", thresholds)
    eta = channel_eta(x, c, a, b)
    cumulative: Vector = tuple(_sigmoid(tau_j - eta) for tau_j in thresholds)

    probabilities = [cumulative[0]]
    probabilities.extend(cumulative[j] - cumulative[j - 1] for j in range(1, len(cumulative)))
    probabilities.append(1.0 - cumulative[-1])
    return tuple(probabilities)


def ordered_logit_log_probabilities(
    x: Vector, c: Vector, a: Vector, b: Vector, thresholds: Vector
) -> Vector:
    """Compute log ``P(y=j | x_t, c_t)`` for every ordinal category, numerically stably.

    Uses the same parametrization as ``ordered_logit_probabilities`` (D04):
    ``eta = a_k^T x_t + b_k^T c_t``, ``F_j = sigmoid(tau_j - eta)``. Each
    category log-probability is computed via the log-sigmoid and
    log-1-minus-exp identities rather than by taking ``log`` of the
    already-exponentiated probabilities, so extreme (very positive or very
    negative) ``eta`` does not produce ``0 * log(0)`` or cancellation error:

        log P(y=1) = log_sigmoid(tau_1 - eta)
        log P(y=J) = log_sigmoid(eta - tau_{J-1})
        log P(y=j) = log_sigmoid(s_j) - softplus(s_{j-1}) + log1mexp(tau_j - tau_{j-1}),
                     j = 2, ..., J-1, with s_j = tau_j - eta

    No probabilistic clipping is applied anywhere in this derivation; the
    only floor is the analytic saturation of the sigmoid/softplus link
    itself. Category order is preserved: entry ``j`` (0-indexed) is
    ``log P(y=j+1)``.

    Args:
        x: Latent state ``[T_t, A_t, D_t, V_t, F_t]``, length 5.
        c: Context ``[S_t, Caff_t, Alc_t]``, length 3.
        a: Channel loading on the state, ``a_k``, length 5.
        b: Channel loading on the context, ``b_k``, length 3.
        thresholds: Strictly increasing, finite thresholds
            ``tau_{k,1} < ... < tau_{k,J-1}``, length >= 1.

    Returns:
        A vector of length ``len(thresholds) + 1`` of non-positive
        log-probabilities, one entry per ordinal category ``y in {1, ..., J}``,
        such that ``log(sum(exp(log_probabilities)))`` is approximately zero
        (the categories still form a simplex). Entries can be very negative
        in saturated regions, but never NaN for finite, valid input.

    Raises:
        DimensionError: If ``x``, ``c``, ``a``, or ``b`` does not match its
            declared length.
        NonFiniteInputError: If any entry of ``x``, ``c``, ``a``, or ``b`` is
            NaN or infinite.
        ThresholdError: If ``thresholds`` is empty, non-finite, or not
            strictly increasing.
    """
    validate_thresholds("tau", thresholds)
    eta = channel_eta(x, c, a, b)
    s: Vector = tuple(tau_j - eta for tau_j in thresholds)

    log_probabilities = [_log_sigmoid(s[0])]
    for j in range(1, len(s)):
        delta = thresholds[j] - thresholds[j - 1]
        log_probabilities.append(_log_sigmoid(s[j]) - _softplus(s[j - 1]) + _log1mexp(delta))
    log_probabilities.append(_log_sigmoid(-s[-1]))
    return tuple(log_probabilities)


def ordered_logit_fisher_information(
    x: Vector, c: Vector, a: Vector, b: Vector, thresholds: Vector
) -> float:
    """Scalar Fisher information of the Ordered Logit channel w.r.t. ``eta``.

    For category probabilities ``p_j(eta)``:

        I(eta) = sum_j [ (dp_j/deta)^2 / p_j ]

    Derivatives are analytic, from the same logistic cumulative link as
    ``ordered_logit_probabilities`` (``F_j = sigmoid(tau_j - eta)``,
    ``dF_j/deta = -F_j (1 - F_j)``): no finite differences are used. No
    sampling, RNG, log-likelihood, or estimation is introduced — this is a
    pure, deterministic function of ``eta`` (via ``channel_eta``) and
    ``thresholds`` only.

    Args:
        x: Latent state ``[T_t, A_t, D_t, V_t, F_t]``, length 5.
        c: Context ``[S_t, Caff_t, Alc_t]``, length 3.
        a: Channel loading on the state, ``a_k``, length 5.
        b: Channel loading on the context, ``b_k``, length 3.
        thresholds: Strictly increasing, finite thresholds
            ``tau_{k,1} < ... < tau_{k,J-1}``, length >= 1.

    Returns:
        The scalar Fisher information ``I(eta) >= 0``, finite for valid
        (finite ``x``, ``c``, ``a``, ``b``, strictly increasing finite
        ``thresholds``) input.

    Raises:
        DimensionError: If ``x``, ``c``, ``a``, or ``b`` does not match its
            declared length.
        NonFiniteInputError: If any entry of ``x``, ``c``, ``a``, or ``b`` is
            NaN or infinite.
        ThresholdError: If ``thresholds`` is empty, non-finite, or not
            strictly increasing.
    """
    validate_thresholds("tau", thresholds)
    eta = channel_eta(x, c, a, b)

    cumulative = [_sigmoid(tau_j - eta) for tau_j in thresholds]
    d_cumulative = [-f * (1.0 - f) for f in cumulative]

    probabilities = [cumulative[0]]
    probabilities.extend(cumulative[j] - cumulative[j - 1] for j in range(1, len(cumulative)))
    probabilities.append(1.0 - cumulative[-1])

    d_probabilities = [d_cumulative[0]]
    d_probabilities.extend(
        d_cumulative[j] - d_cumulative[j - 1] for j in range(1, len(d_cumulative))
    )
    d_probabilities.append(-d_cumulative[-1])

    # A term with p_j == 0 only occurs where the sigmoid link has saturated,
    # in which case dp_j == 0 at the same point too; its analytic limit is 0,
    # so it is safe to omit rather than evaluate a 0/0 division.
    return sum(
        (dp * dp) / p for dp, p in zip(d_probabilities, probabilities, strict=True) if p > 0.0
    )
