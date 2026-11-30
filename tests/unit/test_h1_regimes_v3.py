"""Tests for the H1 v3 frontier campaign."""

import numpy as np

from dynpsy.experiments.h1_regimes_v3 import (
    H1v3Design,
    category_probs,
    fisher_info,
    kalman_forecast,
    riccati_gain,
    simulate_v3,
    taus,
)
from dynpsy.experiments.synthetic_design import SYN_001_M


def test_fisher_matches_registered_battery_values() -> None:
    i = fisher_info(np.array([0.0, 0.5, 1.0]), 4.0, taus(4.0, "fixed"))
    np.testing.assert_allclose(i, [4.00, 5.11, 4.00], atol=0.02)


def test_rescaled_lambda4_equals_registered() -> None:
    np.testing.assert_allclose(taus(4.0, "rescaled"), taus(4.0, "fixed"))
    p = category_probs(np.array([0.3]), 4.0, taus(4.0, "fixed"))
    assert abs(p.sum() - 1) < 1e-12


def test_riccati_gain_limits() -> None:
    assert riccati_gain(0.7, 0.01, 1e9, 1e9, 0.0, 1) < 1e-8
    assert abs(riccati_gain(0.7, 1.0, 1e-9, 1e-9, 0.0, 1) + 0.5 * np.log(1 - 0.49)) < 1e-6


def test_simulation_shapes_and_missing_alignment() -> None:
    s, sc, tg = simulate_v3("high", 8.0, "rescaled", 3, 0.03, H1v3Design(), 5)
    assert s.shape == sc.shape == tg.shape == (121, 5)
    np.testing.assert_array_equal(np.isnan(sc), np.isnan(tg))


def test_kalman_is_causal() -> None:
    d = H1v3Design()
    _, sc, _ = simulate_v3("high", 4.0, "rescaled", 1, 0.03, d, 7)
    prior = (np.full(10, 0.3), np.eye(10) * 0.01)
    m = np.asarray(SYN_001_M)
    q = np.full(5, 0.03**2)
    a = kalman_forecast(sc, m, q, 1.0, 4.0, 0.5, prior, (1,))
    sc2 = sc.copy()
    sc2[60:] = 3.0
    b = kalman_forecast(sc2, m, q, 1.0, 4.0, 0.5, prior, (1,))
    np.testing.assert_allclose(a[1][:60], b[1][:60])
