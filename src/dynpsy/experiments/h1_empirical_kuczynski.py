"""H1 empirical frontier test on Kuczynski (openESM 0039), target ``depressed``.

Two stages, run in order and committed separately:

1. ``predict``: train segments only. Pooled within-person autocovariances give
   an AR(1)+noise (ARMA(1,1)) decomposition a, s_w^2, R and a level prior.
   The scalar frontier then predicts the one-step log-score gain of the
   AR(1)+level Kalman (B) over the level-only Bayesian filter (A).
2. ``score``: reads the frozen prediction, filters every eligible person with
   fixed parameters and scores one-step forecasts at test origins only.

The test segment is never used to choose anything.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

OUT = Path("reports/h1_empirical_kuczynski")


@dataclass(frozen=True)
class EmpDesign:
    """Frozen design of the empirical test."""

    target: str = "depressed"
    min_days: int = 40
    min_train_pairs: int = 20
    min_test_pairs: int = 10
    split: tuple[float, float] = (0.6, 0.8)
    y_min: int = 0
    y_max: int = 10
    min_relevant_gain: float = 1e-3
    rel_tolerance: float = 0.5
    boot: int = 2000
    riccati_len: int = 20000
    seed: int = 20261129


def load_series(path: Path, target: str) -> dict[str, np.ndarray]:
    """Daily grid per person (NaN = missing day); duplicated (id, date) dropped."""
    rows = list(csv.DictReader(path.open(), delimiter="\t"))
    dup = Counter((r["id"], r["date"]) for r in rows)
    per: dict[str, dict[int, float]] = {}
    for r in rows:
        if dup[(r["id"], r["date"])] > 1:
            continue
        v = r[target]
        val = math.nan if v in ("NA", "") else float(v)
        per.setdefault(r["id"], {})[date.fromisoformat(r["date"]).toordinal()] = val
    out = {}
    for pid, d in per.items():
        t0, t1 = min(d), max(d)
        y = np.full(t1 - t0 + 1, np.nan)
        for t, v in d.items():
            y[t - t0] = v
        out[pid] = y
    return out


def segments(n: int, split: tuple[float, float]) -> tuple[slice, slice, slice]:
    """Chronological train/validation/test slices of a length-n grid."""
    a, b = int(n * split[0]), int(n * split[1])
    return slice(0, a), slice(a, b), slice(b, n)


def n_pairs(y: np.ndarray) -> int:
    """Number of consecutive observed pairs."""
    o = ~np.isnan(y)
    return int((o[1:] & o[:-1]).sum())


def eligible(series: dict[str, np.ndarray], d: EmpDesign) -> list[str]:
    """Ids meeting the length and pair criteria."""
    ids = []
    for pid, y in sorted(series.items()):
        tr, _, te = segments(len(y), d.split)
        if (
            len(y) >= d.min_days
            and n_pairs(y[tr]) >= d.min_train_pairs
            and n_pairs(y[te]) >= d.min_test_pairs
        ):
            ids.append(pid)
    return ids


def person_moments(y: np.ndarray) -> np.ndarray:
    """Sums and counts of demeaned lag-0/1/2 products: [s0, n0, s1, n1, s2, n2, mean, nobs]."""
    o = ~np.isnan(y)
    m = float(np.nanmean(y))
    z = np.where(o, y - m, 0.0)
    res = []
    for k in (0, 1, 2):
        ok = o[k:] & o[: len(y) - k]
        res += [float((z[k:] * z[: len(y) - k])[ok].sum()), float(ok.sum())]
    return np.array(res + [m, float(o.sum())])


def decompose(mom: np.ndarray) -> dict[str, float]:
    """Pooled ARMA(1,1) moment decomposition and level prior from person moments."""
    g_raw = np.array([mom[:, 2 * k].sum() / mom[:, 2 * k + 1].sum() for k in range(3)])
    means, nobs = mom[:, 6], mom[:, 7]
    inv_n = float(np.sum(mom[:, 1] / nobs) / mom[:, 1].sum())  # pair-weighted 1/n
    g = g_raw + g_raw[0] * inv_n  # start: white-noise long-run variance
    a, sw2, r = 0.0, 0.0, 0.0
    for _ in range(200):  # within-person demeaning bias: E[g_raw] ~ g - Var(mean)
        a = g[2] / g[1]
        sw2 = g[1] / a
        r = g[0] - sw2
        lrv = sw2 * (1 + a) / (1 - a) + r if 0 < a < 1 else g[0]
        g = g_raw + lrv * inv_n
    g = list(map(float, g))
    var_mean = (sw2 * (1 + a) / (1 - a) + r) / nobs if 0 < a < 1 else g[0] / nobs
    sb = float(np.var(means, ddof=1) - np.mean(var_mean))
    return {
        "g0": g[0], "g_raw": g_raw.tolist(), "g1": g[1], "g2": g[2], "a": a, "sw2": sw2, "R": r,
        "mu": float(means.mean()), "Sb": max(sb, 1e-6), "Sb_raw": sb,
    }


def valid(p: dict[str, float]) -> bool:
    """Admissible AR(1)+noise decomposition."""
    return 0 < p["a"] < 1 and p["sw2"] > 0 and p["R"] > 0


def theory_gain(p: dict[str, float], miss: float, n: int, seed: int) -> float:
    """Expected Gaussian log-score gain of known-level AR(1) filter over level, MCAR."""
    a, sw2, r = p["a"], p["sw2"], p["R"]
    q = (1 - a * a) * sw2
    obs = np.random.default_rng(seed).random(n) >= miss
    pf, acc = sw2, 0.0
    for t in range(n):
        pp = a * a * pf + q
        pf = pp * r / (pp + r) if obs[t] else pp
        if t >= 200:
            acc += 0.5 * math.log((sw2 + r) / (a * a * pf + q + r))
    return acc / (n - 200)


def stage_predict(data: Path, d: EmpDesign) -> dict[str, Any]:
    """Train-only estimation and frozen frontier prediction."""
    series = load_series(data, d.target)
    ids = eligible(series, d)
    mom, miss_n, miss_d, a_ind = [], 0, 0, {}
    for pid in ids:
        y = series[pid]
        tr, _, te = segments(len(y), d.split)
        mom.append(person_moments(y[tr]))
        miss_n += int(np.isnan(y[te]).sum())  # missing *rate* only, no values
        miss_d += len(y[te])
        m = mom[-1]
        a_ind[pid] = m[2] / m[3] / (m[0] / m[1]) if m[0] > 0 and m[3] > 0 else 0.0
    mom_a = np.array(mom)
    p = decompose(mom_a)
    miss = miss_n / miss_d
    rng = np.random.default_rng(d.seed)
    boot_g, bad = [], 0
    for b in range(d.boot):
        pb = decompose(mom_a[rng.integers(0, len(ids), len(ids))])
        if not valid(pb):
            bad += 1
            continue
        boot_g.append(theory_gain(pb, miss, 3000, d.seed + b))
    q = np.quantile(a_ind_vals := np.array(list(a_ind.values())), [1 / 3, 2 / 3])
    strata = {}
    for k, (lo, hi) in enumerate([(-9, q[0]), (q[0], q[1]), (q[1], 9)]):
        sel = (a_ind_vals > lo) & (a_ind_vals <= hi)
        ps = decompose(mom_a[sel])
        strata[f"T{k + 1}"] = {
            "n": int(sel.sum()), "params": ps,
            "pred": theory_gain(ps, miss, d.riccati_len, d.seed) if valid(ps) else None,
        }
    pred = theory_gain(p, miss, d.riccati_len, d.seed) if valid(p) else None
    return {
        "design": asdict(d), "n_eligible": len(ids), "ids": ids,
        "test_missing_rate": miss, "params": p, "valid": bool(valid(p)),
        "pred_gain": pred,
        "pred_ci": [float(np.quantile(boot_g, 0.025)), float(np.quantile(boot_g, 0.975))],
        "boot_invalid_frac": bad / d.boot,
        "a_ind_tertile_cuts": q.tolist(),
        "a_ind": a_ind, "strata": strata,
        "decision_rule": (
            "consistent if |obs-pred| <= max(min_relevant_gain, rel_tolerance*|pred|); "
            "observed relevant if CI95 low > min_relevant_gain, null if CI95 high < "
            "min_relevant_gain, else inconclusive"
        ),
    }


def _gauss(y: float, m: float, v: float) -> float:
    return -0.5 * (math.log(2 * math.pi * v) + (y - m) ** 2 / v)


def _disc(y: float, m: float, v: float, lo: int, hi: int) -> float:
    s = math.sqrt(v)
    up = 1.0 if y >= hi else norm.cdf((y + 0.5 - m) / s)
    dn = 0.0 if y <= lo else norm.cdf((y - 0.5 - m) / s)
    return math.log(max(up - dn, 1e-12))


def forecasts(y: np.ndarray, p: dict[str, float]) -> dict[str, np.ndarray]:
    """One-step predictive (mean, var) for every t -> t+1, causal, fixed parameters.

    Row t predicts y[t+1] from y[0..t]. Models: ``level`` (A), ``kf`` (B), ``cummean``.
    """
    a, sw2, r, g0 = p["a"], p["sw2"], p["R"], p["g0"]
    q = (1 - a * a) * sw2
    n = len(y)
    out = {k: np.full((n - 1, 2), np.nan) for k in ("level", "kf", "cummean")}
    md, pd_ = p["mu"], p["Sb"]  # level-only
    xs = np.array([0.0, p["mu"]])
    ps = np.diag([sw2, p["Sb"]])
    f = np.diag([a, 1.0])
    qm = np.diag([q, 0.0])
    h = np.array([1.0, 1.0])
    s, c = 0.0, 0
    for t in range(n - 1):
        if not np.isnan(y[t]):  # update with y[t]
            k = pd_ / (pd_ + g0)
            md, pd_ = md + k * (y[t] - md), pd_ * (1 - k)
            sv = h @ ps @ h + r
            kg = ps @ h / sv
            xs = xs + kg * (y[t] - h @ xs)
            ps = ps - np.outer(kg, h @ ps)
            s, c = s + y[t], c + 1
        out["level"][t] = (md, pd_ + g0)
        xs, ps = f @ xs, f @ ps @ f.T + qm
        out["kf"][t] = (h @ xs, h @ ps @ h + r)
        if c:
            out["cummean"][t] = (s / c, g0 * (1 + 1 / c))
    return out


def stage_score(data: Path, pred: dict[str, Any]) -> dict[str, Any]:
    """Score the frozen models on test origins; bootstrap over persons."""
    d = EmpDesign(**{k: tuple(v) if k == "split" else v for k, v in pred["design"].items()})
    series = load_series(data, d.target)
    p = pred["params"]
    per: dict[str, dict[str, float]] = {}
    for pid in pred["ids"]:
        y = series[pid]
        _, _, te = segments(len(y), d.split)
        fc = forecasts(y, p)
        sc: dict[str, list[float]] = {}
        for t in range(te.start, len(y) - 1):
            if np.isnan(y[t + 1]):
                continue
            for mdl, arr in fc.items():
                m, v = arr[t]
                sc.setdefault(f"{mdl}_g", []).append(_gauss(y[t + 1], m, v))
                sc.setdefault(f"{mdl}_d", []).append(_disc(y[t + 1], m, v, d.y_min, d.y_max))
        per[pid] = {k: float(np.mean(v)) for k, v in sc.items()} | {"n": len(sc["kf_g"])}
    ids = pred["ids"]
    rng = np.random.default_rng(d.seed + 1)
    bidx = rng.integers(0, len(ids), (d.boot, len(ids)))

    def contrast(x: str, z: str, sel: list[str]) -> dict[str, float]:
        delta = np.array([per[i][x] - per[i][z] for i in sel])
        idx = bidx[:, : len(sel)] % len(sel)
        bm = delta[idx].mean(axis=1)
        return {"mean": float(delta.mean()), "lo": float(np.quantile(bm, 0.025)),
                "hi": float(np.quantile(bm, 0.975)), "n": len(sel)}

    res: dict[str, Any] = {}
    for sfx in ("g", "d"):
        res[f"kf_vs_level_{sfx}"] = contrast(f"kf_{sfx}", f"level_{sfx}", ids)
        res[f"kf_vs_cummean_{sfx}"] = contrast(f"kf_{sfx}", f"cummean_{sfx}", ids)
        res[f"level_vs_cummean_{sfx}"] = contrast(f"level_{sfx}", f"cummean_{sfx}", ids)
    cuts = pred["a_ind_tertile_cuts"]
    strata = {}
    for k, (lo, hi) in enumerate([(-9, cuts[0]), (cuts[0], cuts[1]), (cuts[1], 9)]):
        sel = [i for i in ids if lo < pred["a_ind"][i] <= hi]
        strata[f"T{k + 1}"] = {
            "obs_g": contrast("kf_g", "level_g", sel),
            "pred": pred["strata"][f"T{k + 1}"]["pred"],
        }
    res["strata"] = strata
    obs = res["kf_vs_level_g"]
    pg = pred["pred_gain"]
    tol = max(d.min_relevant_gain, d.rel_tolerance * abs(pg))
    res["verdict"] = {
        "pred": pg, "obs": obs["mean"], "tolerance": tol,
        "consistent": bool(abs(obs["mean"] - pg) <= tol),
        "obs_class": "relevant" if obs["lo"] > d.min_relevant_gain
        else "null" if obs["hi"] < d.min_relevant_gain else "inconclusive",
        "pred_class": "relevant" if pg > d.min_relevant_gain else "below_threshold",
    }
    res["per_person"] = per
    return res


def main(argv: list[str]) -> None:
    """CLI: ``predict DATA`` or ``score DATA``; never overwrites completed outputs."""
    stage, data = argv[0], Path(argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / ("prediction.json" if stage == "predict" else "results.json")
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    if stage == "predict":
        out = stage_predict(data, EmpDesign())
    else:
        out = stage_score(data, json.loads((OUT / "prediction.json").read_text()))
    out["status"] = "completed"
    target.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
