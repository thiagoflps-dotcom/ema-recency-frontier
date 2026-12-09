"""Tests for the atlas pipeline and the 4b-i simulator."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dynpsy.atlas import oc_sim as O
from dynpsy.atlas import pipeline as P
from dynpsy.experiments import h1_empirical_kuczynski as k


def test_forecasts_batch_matches_reference() -> None:
    rng = np.random.default_rng(1)
    p = {"a": 0.6, "sw2": 1.0, "R": 0.8, "g0": 2.5, "mu": 3.0, "Sb": 0.7}
    ys = [rng.normal(3, 1, n) for n in (40, 55)]
    ys[0][[3, 10, 11]] = np.nan
    ys[1][[0, 20]] = np.nan
    s_kf, s_lv = P.forecasts_batch(P.pad(ys), p)
    for i, y in enumerate(ys):
        f = k.forecasts(y, p)
        for t in range(len(y) - 1):
            if np.isnan(y[t + 1]):
                assert np.isnan(s_kf[i, t])
                continue
            assert abs(k._gauss(y[t + 1], *f["kf"][t]) - s_kf[i, t]) < 1e-9
            assert abs(k._gauss(y[t + 1], *f["level"][t]) - s_lv[i, t]) < 1e-9


def test_slot_grid_and_duplicates(tmp_path: Path) -> None:
    f = tmp_path / "x.tsv"
    f.write_text(
        "id\tday\tbeep\tsad\n"
        "a\t2\t1\t1\na\t2\t3\t2\na\t3\t2\tNA\na\t3\t2\t4\nb\t1\t1\t5\n"
    )
    ser, audit = P.load_series(f, P.GridSpec("t", "x.tsv", "sad", "g", "slot"))
    assert audit["beeps_per_day"] == 3
    np.testing.assert_array_equal(ser["a"], [1, np.nan, 2, np.nan, np.nan])
    assert audit["duplicated_slots"] == 1


def test_order_grid_sorts_by_key(tmp_path: Path) -> None:
    f = tmp_path / "x.tsv"
    f.write_text("id\tcounter\tsad\na\t3\t30\na\t1\t10\na\tNA\t99\na\t2\t20\n")
    ser, audit = P.load_series(f, P.GridSpec("t", "x.tsv", "sad", "g", "order", "counter"))
    np.testing.assert_array_equal(ser["a"], [10, 20, 30])
    assert audit["dropped_no_index"] == 1


def test_eligibility_thresholds() -> None:
    y_ok = np.arange(60.0)
    y_short = np.arange(25.0)
    assert P.eligible_ids({"ok": y_ok, "short": y_short}) == ["ok"]


def test_simulate_respects_mask_and_seed() -> None:
    obs = np.ones((5, 50), bool)
    obs[:, ::7] = False
    m = O.Mask("t", obs, np.full(5, 50), 0.1)
    y1 = O.simulate(m, 0.5, 0.5, True, np.random.default_rng(3))
    y2 = O.simulate(m, 0.5, 0.5, True, np.random.default_rng(3))
    np.testing.assert_array_equal(np.isnan(y1), ~obs)
    np.testing.assert_array_equal(y1, y2)


def test_pipeline_recovers_gain_on_long_series() -> None:
    rng = np.random.default_rng(7)
    m = O.Mask("t", np.ones((300, 200), bool), np.full(300, 200), 0.0)
    ys = O.simulate(m, 0.7, 0.5, False, rng)
    p = P.predict_params(ys, m.lens)
    assert k.valid(p) and abs(p["a"] - 0.7) < 0.1
    g = P.person_gain(ys, m.lens, p).mean()
    g_true = k.theory_gain({"a": 0.7, "sw2": 0.5, "R": 0.5}, 0.0, 20000, 1)
    assert abs(g - g_true) < 0.5 * g_true


def test_batch_decompose_and_gain_match_reference() -> None:
    rng = np.random.default_rng(2)
    m = O.Mask("t", np.ones((60, 80), bool), np.full(60, 80), 0.1)
    ys = O.simulate(m, 0.5, 0.3, False, rng)
    mom = P.train_moments(ys, m.lens)
    idx = rng.integers(0, 60, (5, 60))
    d = P.decompose_batch(mom, idx)
    for b in range(5):
        r = k.decompose(mom[idx[b]])
        np.testing.assert_allclose([r["a"], r["sw2"], r["R"]], [d["a"][b], d["sw2"][b], d["R"][b]])
        if k.valid(r):
            gb = P.theory_gain_batch(
                np.array([r["a"]]), np.array([r["sw2"]]), np.array([r["R"]]), 0.1, 3000, 5
            )[0]
            assert abs(gb - k.theory_gain(r, 0.1, 3000, 5)) < 1e-12


def test_gate_passes_high_signal_and_fails_low_signal() -> None:
    rng = np.random.default_rng(4)
    m = O.Mask("t", np.ones((150, 120), bool), np.full(150, 120), 0.0)
    hi = P.applicability_gate(P.train_moments(O.simulate(m, 0.7, 0.5, False, rng), m.lens), 0.0, 1)
    lo = P.applicability_gate(P.train_moments(O.simulate(m, 0.2, 0.15, False, rng), m.lens), 0.0, 1)
    assert hi["pass"] and not lo["pass"]
