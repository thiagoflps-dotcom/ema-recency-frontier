"""Tests for the H2 Hasselhorn frequency pipeline (synthetic data only)."""
import math

import numpy as np

from dynpsy.experiments import h2_hasselhorn as h

P = {"rho_s": 0.95, "rho_f": 0.6, "v_s": 0.3, "v_f": 0.5, "R": 0.4, "Sb": 0.5, "tau": 4.0, "q": 0.02, "mu": 5.0}


def test_subsample_keeps_q1_q5_q9() -> None:
    y = np.arange(h.T, dtype=float)
    z = h.subsample(y)
    assert np.isnan(z).sum() == h.T - 3 * h.DAYS
    assert list(np.flatnonzero(~np.isnan(z))[:3]) == [0, 4, 8]


def test_kalman_matches_marginal_loglik_first_point() -> None:
    y = np.full((1, h.T), np.nan)
    y[0, 0] = 6.0
    _, v, nll = h.kalman(y, P)
    s = P["Sb"] + P["v_s"] + P["v_f"] + P["R"]
    assert math.isclose(v[0, 0], s)
    assert math.isclose(nll, 0.5 * (math.log(2 * math.pi * s) + 1.0 / s))


def test_level_filter_prior_variance() -> None:
    y = np.full((2, h.T), np.nan)
    lev = {"mu": 5.0, "Sb": 0.5, "g0": 1.0}
    m, v = h.level_filter(y, lev)
    assert np.allclose(m, 5.0) and np.allclose(v, 1.5)


def test_split_is_deterministic_and_disjoint() -> None:
    data = {str(i): {"order": "3-9" if i % 2 else "9-3"} for i in range(40)}
    a1, b1 = h.split(list(data), data, 0.5, 1)
    a2, b2 = h.split(list(data), data, 0.5, 1)
    assert a1 == a2 and b1 == b2 and not set(a1) & set(b1) and len(a1) + len(b1) == 40


def test_fit_recovers_fast_ar_under_ar1slot() -> None:
    p = {**P, "v_s": 0.0, "rho_s": 0.0, "tau": 0.0, "q": 0.0}
    y = h.simulate(p, 200, np.random.default_rng(3))
    f = h.fit(y, "ar1slot")
    assert abs(f["params"]["rho_f"] - 0.6) < 0.08


def test_gain_positive_under_true_model() -> None:
    rng = np.random.default_rng(5)
    y = h.simulate(P, 200, rng)
    lev = h.fit_level(y)
    g = h.person_gains(y, P, lev, h.H2Design())
    assert np.nanmean(g) > 0
