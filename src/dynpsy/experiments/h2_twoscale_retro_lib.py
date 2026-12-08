"""Shared helpers for H2 exploratory retrodictions (article-1 pipeline applied to simulated data)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from dynpsy.experiments import h1_empirical_kuczynski as k, h1_empirical_replication as rp
from dynpsy.experiments import h1_counterfactual_design as cfd

DESIGNS = {"6pd": (rp.DESIGNS["0006_rowland"], [1, 2, 3, 4, 5, 6]),
           "C2": (cfd.DES["C2_3_per_day"], [2, 4, 6]), "C3": (cfd.DES["C3_2_per_day"], [3, 6])}


def eligible_ids(key: str, ids: list[str]) -> list[str]:
    """Eligible ids frozen in article 1 for each design."""
    if key == "6pd":
        return ids
    name = {"C2": "C2_3_per_day", "C3": "C3_2_per_day"}[key]
    return json.loads(Path(f"reports/h1_counterfactual_design/{name}/prediction.json").read_text())["ids"]


def pipeline(series: dict[str, np.ndarray], des: k.EmpDesign, ids: list[str]) -> tuple[float, float]:
    """Moment refit on train + mean per-person KF-vs-level Gaussian log-score gain on test."""
    mom = np.array([k.person_moments(series[i][k.segments(len(series[i]), des.split)[0]]) for i in ids])
    q = k.decompose(mom)
    if not k.valid(q):
        return q["a"], float("nan")
    gains = []
    for i in ids:
        y = series[i]; te = k.segments(len(y), des.split)[2]; fc = k.forecasts(y, q); g = []
        for t in range(te.start, len(y) - 1):
            if not np.isnan(y[t + 1]):
                g.append(k._gauss(y[t + 1], *fc["kf"][t]) - k._gauss(y[t + 1], *fc["level"][t]))
        gains.append(np.mean(g))
    return q["a"], float(np.mean(gains))


def summarize(out: dict[str, list[tuple[float, float]]]) -> dict[str, dict]:
    """Mean/quantiles of refit a and gain; median gain (robust to near-boundary fits)."""
    res = {}
    for kk, v in out.items():
        a = np.array([x[0] for x in v]); g = np.array([x[1] for x in v])
        res[kk] = {"a_mean": float(np.nanmean(a)), "a_q": np.nanquantile(a, [.025, .975]).tolist(),
                   "gain_median": float(np.nanmedian(g)), "gain_q": np.nanquantile(g, [.025, .975]).tolist(),
                   "frac_inadmissible": float(np.mean(np.isnan(g)))}
    return res
