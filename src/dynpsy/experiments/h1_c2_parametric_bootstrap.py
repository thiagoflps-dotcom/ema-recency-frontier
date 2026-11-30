"""EXPLORATORY (post-hoc, not pre-registered): parametric bootstrap for C2 (3/day).
Simulates AR(1)+noise+person level at 6/day with the single-item TRAINING params, imposes each
person's real missingness mask, subsamples beeps 2,4,6 exactly as C2, and re-runs the moment
decomposition on the C2 training segment. Question: can short-series/missingness estimator bias
alone turn true a^2 into the observed refit a_C2 = 0.646?"""
import json, sys
from pathlib import Path
import numpy as np
from dynpsy.experiments import h1_empirical_kuczynski as k
from dynpsy.experiments import h1_empirical_replication as rp
from dynpsy.experiments import h1_counterfactual_design as cfd

def main(data: Path, reps: int = 300):
    pred = json.loads((cfd.OUT / "C2_3_per_day" / "prediction.json").read_text())
    res_c2 = json.loads((cfd.OUT / "C2_3_per_day" / "results.json").read_text())
    p = pred["source_params_single_item_6pd"]; ids = pred["ids"]
    single = rp.load_series(data, "0006_rowland")
    d6, d3 = rp.DESIGNS["0006_rowland"], cfd.DES["C2_3_per_day"]
    a, sw2, R, mu, Sb = p["a"], p["sw2"], p["R"], p["mu"], p["Sb"]
    rng = np.random.default_rng(20261205)
    out6, out3 = [], []
    for _ in range(reps):
        m6, m3 = [], []
        for i in ids:
            y = single[i]; n = len(y); mask = ~np.isnan(y)
            x = np.empty(n); x[0] = rng.normal(0, np.sqrt(sw2))
            e = rng.normal(0, np.sqrt((1 - a * a) * sw2), n)
            for t in range(1, n): x[t] = a * x[t - 1] + e[t]
            ys = mu + rng.normal(0, np.sqrt(Sb)) + x + rng.normal(0, np.sqrt(R), n)
            ys[~mask] = np.nan
            m6.append(k.person_moments(ys[k.segments(n, d6.split)[0]]))
            beep = np.arange(n) % 6 + 1
            y3 = ys[np.isin(beep, [2, 4, 6])]
            m3.append(k.person_moments(y3[k.segments(len(y3), d3.split)[0]]))
        out6.append(k.decompose(np.array(m6))["a"]); out3.append(k.decompose(np.array(m3))["a"])
    out6, out3 = np.array(out6), np.array(out3)
    obs = res_c2["refit_params"]["a"]
    r = {"status": "exploratory_posthoc", "reps": reps, "true_a_6pd": a, "true_a2": a * a,
         "a6_hat_mean": float(np.nanmean(out6)), "a6_hat_q": np.nanquantile(out6, [.025, .975]).tolist(),
         "a3_hat_mean": float(np.nanmean(out3)), "a3_hat_q": np.nanquantile(out3, [.025, .975]).tolist(),
         "a3_obs_refit": obs, "p_sim_ge_obs": float(np.mean(out3 >= obs))}
    Path("reports/h1_c2_parametric_bootstrap.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))

if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 300)
