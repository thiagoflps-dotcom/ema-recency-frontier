"""Tests for the H1 regime experiment (spec M6)."""

import numpy as np
from scipy.optimize import check_grad

from dynpsy.experiments.h1_regimes import (
    H1Design,
    OrderedLogit,
    _nll_grad,
    build_features,
    lowpersist_m,
    simulate_case,
)


def test_ordered_logit_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = rng.integers(1, 6, 200).astype(float)
    theta = np.concatenate([[0.2, -0.1, 0.3], [-1.0], np.log([0.7, 0.8, 0.9])])
    err = check_grad(
        lambda t: _nll_grad(t, x, y, 0.5)[0], lambda t: _nll_grad(t, x, y, 0.5)[1], theta
    )
    assert err < 1e-3


def test_ordered_logit_recovers_signal_direction() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, 1))
    latent = 2.0 * x[:, 0] + rng.logistic(size=3000)
    y = np.digitize(latent, [-2, -0.5, 0.5, 2]) + 1.0
    model = OrderedLogit(l2=1.0).fit(x, y)
    assert model.theta is not None and model.theta[0] > 0


def test_simulation_is_deterministic_and_in_domain() -> None:
    d = H1Design()
    a = simulate_case("R2_partial", d, 0.03, 0.1, 123)
    b = simulate_case("R2_partial", d, 0.03, 0.1, 123)
    np.testing.assert_array_equal(np.nan_to_num(a[1], nan=-1), np.nan_to_num(b[1], nan=-1))
    s, _ = simulate_case("R4_memory_state", d, 0.03, 0.1, 5)
    assert np.all((s >= 0) & (s <= 1))


def test_features_do_not_use_future() -> None:
    signal = np.arange(30 * 5, dtype=float).reshape(30, 5)
    origins = np.array([10, 20])
    rng = np.random.default_rng(0)
    for name in ("inst", "win3", "mean3", "nolast3", "shuf3"):
        feats = build_features(name, signal, origins, rng)
        values = feats[:, : feats.shape[1] // 2] if name != "mean3" else feats[:, :5]
        for row, t in zip(values, origins, strict=True):
            assert row.max() <= signal[t].max()


def test_lowpersist_matrix_is_valid() -> None:
    m = lowpersist_m(0.5)
    assert m[0][0] == 0.35
