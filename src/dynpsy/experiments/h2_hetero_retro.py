"""H2 EXPLORATORY (burned data, Rowland 0006): competitor (a) = between-person heterogeneity of inertia.
Per-person Gaussian ML of AR(1)-by-slot + noise (level fixed at the person's train mean) on train segments;
then simulate each person with *their own* (a, v, R), real masks, and run the article-1 pipeline at
6/day, C2 (beeps 2,4,6), C3 (3,6). Question: does Granger-type aggregation alone reproduce C2?
Usage: python -m dynpsy.experiments.h2_hetero_retro DATA_0006_TSV REPS"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from dynpsy.experiments import h1_empirical_kuczynski as k, h1_empirical_replication as rp
from dynpsy.experiments import h2_twoscale_retro_lib as L


def person_fit(y: np.ndarray) -> tuple[float, float, float]:
    """ML (a, v, R) of AR(1)+noise around the person's mean; missing handled by Kalman."""
    m = float(np.nanmean(y)); z = y - m

    def nll(th: np.ndarray) -> float:
        a = 1 / (1 + math.exp(-th[0])); v, r = math.exp(th[1]), math.exp(th[2])
        x, p, tot = 0.0, v, 0.0
        for t in range(len(z)):
            if t:
                x, p = a * x, a * a * p + v * (1 - a * a)
            if not np.isnan(z[t]):
                s = p + r; e = z[t] - x; tot += 0.5 * (math.log(s) + e * e / s)
                kg = p / s; x += kg * e; p *= 1 - kg
        return tot
    v0 = float(np.nanvar(z)) / 2 + 1e-3
    r_ = minimize(nll, np.array([0.5, math.log(v0), math.log(v0)]), method="Nelder-Mead",
                  options={"maxiter": 600})
    return 1 / (1 + math.exp(-r_.x[0])), math.exp(r_.x[1]), math.exp(r_.x[2])


def main(data: Path, reps: int) -> None:
    """Fit per person, simulate, run pipeline; write reports/h2_frequency/retro_hetero_ar1slot.json."""
    S = rp.load_series(data, "0006_rowland")
    ids = json.loads(Path("reports/h1_empirical_replication/0006_rowland/prediction.json").read_text())["ids"]
    d = rp.DESIGNS["0006_rowland"]
    par = {i: person_fit(S[i][k.segments(len(S[i]), d.split)[0]]) for i in ids}
    means = {i: float(np.nanmean(S[i][k.segments(len(S[i]), d.split)[0]])) for i in ids}
    rng = np.random.default_rng(20261207)
    out = {kk: [] for kk in L.DESIGNS}
    for _ in range(reps):
        full = {}
        for i in ids:
            a, v, r = par[i]; y = S[i]; n = len(y); x = np.empty(n)
            x[0] = rng.normal(0, math.sqrt(v)); e = rng.normal(0, math.sqrt(v * (1 - a * a)), n)
            for t in range(1, n):
                x[t] = a * x[t - 1] + e[t]
            ys = means[i] + x + rng.normal(0, math.sqrt(r), n); ys[np.isnan(y)] = np.nan; full[i] = ys
        for kk, (des, keep) in L.DESIGNS.items():
            ser = {i: full[i][np.isin(np.arange(len(full[i])) % 6 + 1, keep)] for i in ids}
            out[kk].append(L.pipeline(ser, des, L.eligible_ids(kk, ids)))
    a_all = np.array([par[i][0] for i in ids])
    res = {"status": "completed", "label": "exploratory_retrodiction_burned_data", "seed": 20261207,
           "reps": reps, "model": "hetero_ar1slot",
           "person_a_quantiles": np.quantile(a_all, [.1, .25, .5, .75, .9]).tolist(), **L.summarize(out)}
    Path("reports/h2_frequency/retro_hetero_ar1slot.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
