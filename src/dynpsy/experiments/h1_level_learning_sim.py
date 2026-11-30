"""EXPLORATORY (post hoc, requested in critical review): how far does finite-series learning of the
person level move the observed gain (B - A) away from the known-level theory G?
Simulates AR(1)+noise+level with each dataset's frozen TRAINING params, the real per-person series
lengths and missingness masks, and scores test segments exactly as stage_score (Gaussian score).
Variants: oracle (true person level known, true dynamics), learned (true dynamics, level learned
from data as in A/B), refit (all params re-estimated from simulated training data = full pipeline)."""
import json, sys
from pathlib import Path
import numpy as np
from dynpsy.experiments import h1_empirical_kuczynski as k
from dynpsy.experiments import h1_empirical_replication as rp

def person_gain(y, p, te_start):
    fc = k.forecasts(y, p)
    t = np.arange(te_start, len(y) - 1)
    t = t[~np.isnan(y[t + 1])]
    if len(t) == 0:
        return np.nan
    out = []
    for mdl in ("kf", "level"):
        m, v = fc[mdl][t, 0], fc[mdl][t, 1]
        out.append(np.mean(-0.5 * (np.log(2 * np.pi * v) + (y[t + 1] - m) ** 2 / v)))
    return out[0] - out[1]

def run(key, data, reps, seed):
    if key == "0039_kuczynski":
        pred = json.loads(Path("reports/h1_empirical_kuczynski/prediction.json").read_text())
        series = k.load_series(data, "depressed"); split = (0.6, 0.8)
    else:
        pred = json.loads((rp.OUT / key / "prediction.json").read_text())
        series = rp.load_series(data, key); split = tuple(rp.DESIGNS[key].split)
    p, ids = pred["params"], pred["ids"]
    a, sw2, R, mu, Sb = p["a"], p["sw2"], p["R"], p["mu"], p["Sb"]
    rng = np.random.default_rng(seed)
    res = {"oracle": [], "learned": [], "refit": []}
    for _ in range(reps):
        sims, lv = {}, {}
        for i in ids:
            mask = ~np.isnan(series[i]); n = len(mask)
            x = np.empty(n); x[0] = rng.normal(0, np.sqrt(sw2))
            e = rng.normal(0, np.sqrt((1 - a * a) * sw2), n)
            for t in range(1, n):
                x[t] = a * x[t - 1] + e[t]
            lv[i] = mu + rng.normal(0, np.sqrt(Sb))
            y = lv[i] + x + rng.normal(0, np.sqrt(R), n); y[~mask] = np.nan
            sims[i] = y
        mom = np.array([k.person_moments(sims[i][k.segments(len(sims[i]), split)[0]]) for i in ids])
        ph = k.decompose(mom)
        g = {"oracle": [], "learned": [], "refit": []}
        for i in ids:
            y = sims[i]; ts = k.segments(len(y), split)[2].start
            g["oracle"].append(person_gain(y, {**p, "mu": lv[i], "Sb": 1e-9}, ts))
            g["learned"].append(person_gain(y, p, ts))
            if k.valid(ph):
                g["refit"].append(person_gain(y, ph, ts))
        for kk in res:
            if g[kk]:
                res[kk].append(float(np.nanmean(g[kk])))
    G = pred["pred_gain"]
    out = {"dataset": key, "reps": reps, "theory_G": G}
    for kk, v in res.items():
        v = np.array(v)
        out[kk] = {"mean": float(v.mean()), "median": float(np.median(v)), "n_gt_3G": int((v > 3 * G).sum()), "q025": float(np.quantile(v, .025)), "q975": float(np.quantile(v, .975)),
                   "ratio_to_G": float(v.mean() / G), "n_reps": int(len(v))}
    return out

if __name__ == "__main__":
    key, data, reps = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    r = run(key, data, reps, 20261206)
    od = Path("reports/h1_level_learning_sim"); od.mkdir(parents=True, exist_ok=True)
    (od / f"{key}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
