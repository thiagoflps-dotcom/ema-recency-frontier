"""Tests for the H1 empirical Kuczynski frontier test."""

import numpy as np

from dynpsy.experiments.h1_empirical_kuczynski import (
    decompose,
    forecasts,
    person_moments,
    theory_gain,
)


def _sim(n_p: int, n_t: int, a: float, sw2: float, r: float, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_p):
        x = np.zeros(n_t)
        x[0] = rng.normal(0, np.sqrt(sw2))
        for t in range(1, n_t):
            x[t] = a * x[t - 1] + rng.normal(0, np.sqrt((1 - a * a) * sw2))
        y = 3 + rng.normal(0, 1) + x + rng.normal(0, np.sqrt(r), n_t)
        y[rng.random(n_t) < 0.2] = np.nan
        out.append(y)
    return out


def test_decompose_recovers_arma11() -> None:
    ys = _sim(300, 200, 0.5, 1.0, 1.0, 1)
    p = decompose(np.array([person_moments(y) for y in ys]))
    assert abs(p["a"] - 0.5) < 0.05 and abs(p["sw2"] - 1) < 0.1 and abs(p["R"] - 1) < 0.1


def test_forecasts_causal() -> None:
    y = _sim(1, 80, 0.5, 1.0, 1.0, 2)[0]
    p = {"a": 0.5, "sw2": 1.0, "R": 1.0, "g0": 2.0, "mu": 3.0, "Sb": 1.0}
    f1 = forecasts(y, p)
    y2 = y.copy()
    y2[50:] = 9.0
    f2 = forecasts(y2, p)
    for k in f1:
        np.testing.assert_allclose(f1[k][:50], f2[k][:50])


def test_theory_gain_limits_and_simulation() -> None:
    p = {"a": 0.5, "sw2": 1.0, "R": 1.0}
    assert theory_gain({"a": 1e-4, "sw2": 1.0, "R": 1.0}, 0.0, 2000, 0) < 1e-6
    g = theory_gain(p, 0.2, 5000, 0)
    ys = _sim(200, 300, 0.5, 1.0, 1.0, 3)
    pp = p | {"g0": 2.0, "mu": 3.0, "Sb": 1.0}
    d = []
    for y in ys:
        f = forecasts(y, pp)
        for t in range(150, len(y) - 1):
            if np.isnan(y[t + 1]):
                continue
            ll = [-0.5 * (np.log(2 * np.pi * v) + (y[t + 1] - m) ** 2 / v) for m, v in
                  (f["kf"][t], f["level"][t])]
            d.append(ll[0] - ll[1])
    assert abs(np.mean(d) - g) < 0.2 * g
