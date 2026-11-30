"""Tests for the H1 v2 factorial design."""

import numpy as np

from dynpsy.experiments.h1_regimes import lowpersist_m
from dynpsy.experiments.h1_regimes_v2 import (
    FEATURE_SETS,
    H1v2Design,
    _variance_map,
    build_features_v2,
    matched_low_noise_std,
    simulate_case_v2,
)
from dynpsy.experiments.synthetic_design import SYN_001_M


def test_matched_noise_equalises_stationary_variance() -> None:
    std_l = matched_low_noise_std(0.03, 0.5)
    v_h = _variance_map(np.asarray(SYN_001_M)) @ np.full(5, 0.03**2)
    v_l = _variance_map(np.asarray(lowpersist_m(0.5))) @ std_l**2
    np.testing.assert_allclose(v_l, v_h, rtol=1e-8)


def test_fixed_points_match_across_persistence() -> None:
    d = H1v2Design(horizon_days=400)
    hi, _ = simulate_case_v2("high", "individual", d, 0.0, 11)
    lo, _ = simulate_case_v2("low", "individual", d, 0.0, 11)
    np.testing.assert_allclose(hi[-1], lo[-1], atol=1e-6)
    np.testing.assert_allclose(hi[0], hi[-1], atol=1e-6)  # x0 = x*: no transient


def test_fixed_level_is_identical_across_trajectories() -> None:
    d = H1v2Design()
    a, _ = simulate_case_v2("high", "fixed", d, 0.0, 1)
    b, _ = simulate_case_v2("high", "fixed", d, 0.0, 2)
    np.testing.assert_allclose(a, b)


def test_features_are_causal() -> None:
    rng = np.random.default_rng(0)
    signal = rng.integers(1, 6, (60, 5)).astype(float)
    signal[rng.random((60, 5)) < 0.2] = np.nan
    origins = np.arange(21, 40)
    for name in FEATURE_SETS:
        base = build_features_v2(name, signal, origins, np.random.default_rng(1))
        for t_idx, t in enumerate(origins):
            altered = signal.copy()
            altered[t + 1 :] = 3.0
            feats = build_features_v2(name, altered, origins, np.random.default_rng(1))
            np.testing.assert_allclose(feats[t_idx], base[t_idx], err_msg=name)


def test_shuf_keeps_current_observation_in_place() -> None:
    signal = np.arange(60 * 5, dtype=float).reshape(60, 5)
    origins = np.arange(21, 30)
    win = build_features_v2("win21", signal, origins, np.random.default_rng(0))
    shuf = build_features_v2("shuf21", signal, origins, np.random.default_rng(0))
    np.testing.assert_allclose(shuf[:, :5], win[:, :5])
    np.testing.assert_allclose(np.sort(shuf[:, :105], axis=1), np.sort(win[:, :105], axis=1))
