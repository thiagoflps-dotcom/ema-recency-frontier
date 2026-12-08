"""H2 operating characteristics of the revised criteria (no Test A/B outcome values used).

For each true generator (the 4 frozen calibration fits + a heterogeneous-AR generator whose per-person
AR(1)-clock parameters are ML fits on the calibration persons' 9/day week), simulate Test A datasets with the
real validation masks, score the 4 frozen filters against the shared level comparator, and compute
  P1 = [D2 = G_clock - G_slot > 0] and [G_clock > 0]   (primary)      D1 = G_drift - G_clock   (secondary)
with one-sided 95% lower bounds from a paired person bootstrap. Reports P(LB > 0) per generator.
Usage: python -m dynpsy.experiments.h2_hasselhorn_power DATA REPS"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from dynpsy.experiments import h2_hasselhorn as h


def person_clock_fit(y: np.ndarray, base: dict[str, float]) -> dict[str, float]:
    """Per-person ML of AR(1)-clock (rho_f, v_f, R, own mean); tau fixed at the pooled value."""
    def obj(z: np.ndarray) -> float:
        p = {**base, "rho_f": 1 / (1 + math.exp(-z[0])), "v_f": math.exp(z[1]), "R": math.exp(z[2]),
             "mu": float(np.nanmean(y)), "Sb": 1e-6}
        return h.kalman(y[None, :], p)[2]
    r = minimize(obj, np.array([1.5, math.log(base["v_f"]), math.log(base["R"])]), method="Nelder-Mead",
                 options={"maxiter": 800})
    return {**base, "rho_f": 1 / (1 + math.exp(-r.x[0])), "v_f": math.exp(r.x[1]), "R": math.exp(r.x[2]),
            "mu": float(np.nanmean(y)), "Sb": 1e-6}


def lb(diff: np.ndarray, rng: np.random.Generator, boot: int = 500) -> float:
    """One-sided 95% lower bound of the mean (paired person bootstrap)."""
    diff = diff[~np.isnan(diff)]
    idx = rng.integers(0, len(diff), (boot, len(diff)))
    return float(np.quantile(diff[idx].mean(1), 0.05))


def main(path: Path, reps: int) -> None:
    """Write reports/h2_hasselhorn/operating_characteristics.json."""
    pred = json.loads((h.OUT / "prediction.json").read_text())
    d = h.H2Design()
    data = h.load(path, d.items)
    mask = ~np.isnan(np.array([h.subsample(data[i]["w9"]) for i in pred["ids_A"]]))
    lev = pred["level"]
    filt = {m: pred["models"][m]["params"] for m in h.MODELS}
    clock = filt["ar1clock"]
    het = [person_clock_fit(data[i]["w9"], clock) for i in pred["ids_cal"]]
    rng = np.random.default_rng(d.seed + 4242)
    res: dict = {}
    null = {**clock, "rho_f": 0.0, "v_f": lev["g0"], "R": 0.0, "v_s": 0.0, "q": 0.0, "mu": lev["mu"], "Sb": lev["Sb"]}
    acd = None
    if len(sys.argv) > 3 and "ar1clock_drift" in sys.argv[3]:
        ycal = np.array([data[i]["w9"] for i in pred["ids_cal"]])
        fa = h.fit(ycal, "ar1clock_drift", np.array(pred["models"]["ar1clock"]["theta"]))
        acd = fa["params"]
        res["_ar1clock_drift_fit"] = fa
        print("fit", json.dumps({k: fa[k] for k in ("aic", "params")}), flush=True)
    truths = sys.argv[3].split(",") if len(sys.argv) > 3 else list(h.MODELS) + ["hetero_ar1clock", "level_null"]
    for truth in truths:
        hits = {"D2": 0, "D1": 0, "both": 0}
        means = {m: [] for m in h.MODELS}
        for _ in range(reps):
            if truth == "hetero_ar1clock":
                pick = rng.integers(0, len(het), mask.shape[0])
                y = np.vstack([h.simulate({**het[j], "Sb": clock["Sb"], "mu": clock["mu"]}, 1, rng) for j in pick])
            elif truth == "ar1clock_drift":
                y = h.simulate(acd, mask.shape[0], rng)
            elif truth == "level_null":
                y = h.simulate(null, mask.shape[0], rng)
            else:
                y = h.simulate(filt[truth], mask.shape[0], rng)
            y[~mask] = np.nan
            g = {m: h.person_gains(y, filt[m], lev, d) for m in h.MODELS}
            for m in h.MODELS:
                means[m].append(float(np.nanmean(g[m])))
            d2 = lb(g["ar1clock"] - g["ar1slot"], rng) > 0 and lb(g["ar1clock"].copy(), rng) > 0
            d1 = lb(g["twoscale_drift"] - g["ar1clock"], rng) > 0
            hits["D2"] += d2
            hits["D1"] += d1
            hits["both"] += d2 and d1
        res[truth] = {"P_D2": hits["D2"] / reps, "P_D1": hits["D1"] / reps, "P_both": hits["both"] / reps,
                      "mean_gain": {m: float(np.mean(v)) for m, v in means.items()}}
        print(truth, json.dumps(res[truth]), flush=True)
    out = {"status": "completed", "reps": reps, "seed": d.seed + 4242, "test": "A", "results": res}
    tgt = h.OUT / ("operating_characteristics.json" if len(sys.argv) <= 3 else "operating_characteristics_extra.json")
    tgt.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
