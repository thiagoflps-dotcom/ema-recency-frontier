"""H2 EXPLORATORY (burned data, Rowland 0006): retrodiction of C2/C3 under the two-scale model with a
random-walk person level (twoscale_drift; fitted by h2_drift_fit). Same pipeline as h2_twoscale_retro.
Usage: python -m dynpsy.experiments.h2_drift_retro DATA_0006_TSV MODEL REPS"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
from dynpsy.experiments import h1_empirical_replication as rp
from dynpsy.experiments import h2_twoscale_retro_lib as L


def simulate(n: int, p: dict, rng: np.random.Generator) -> np.ndarray:
    """Slow + fast AR (clock time, night gap tau) + random-walk level (per night) + noise; level starts at 0."""
    rs, rf, vs, vf, R, tau, q = (p[x] for x in ("rho_s", "rho_f", "v_s", "v_f", "R", "tau", "q_mu_per_night"))
    s = rng.normal(0, math.sqrt(vs)) if vs > 0 else 0.0
    f = rng.normal(0, math.sqrt(vf)); mu = 0.0; y = np.empty(n)
    for t in range(n):
        if t:
            g = (1 + tau) if t % 6 == 0 else 1.0
            a1, a2 = rs ** g, rf ** g
            s = a1 * s + (rng.normal(0, math.sqrt(vs * (1 - a1 * a1))) if vs > 0 else 0.0)
            f = a2 * f + rng.normal(0, math.sqrt(vf * (1 - a2 * a2)))
            if t % 6 == 0:
                mu += rng.normal(0, math.sqrt(q))
        y[t] = mu + s + f + rng.normal(0, math.sqrt(R))
    return y


def main(data: Path, model: str, reps: int) -> None:
    """Simulate with real masks and run the article-1 pipeline at 6/day, C2, C3."""
    p = json.loads(Path("reports/h2_frequency/fit_rowland_train_drift.json").read_text())["fits"][model]
    S = rp.load_series(data, "0006_rowland")
    ids = json.loads(Path("reports/h1_empirical_replication/0006_rowland/prediction.json").read_text())["ids"]
    mu0 = float(np.mean([np.nanmean(S[i]) for i in ids]))
    rng = np.random.default_rng(20261208)
    out = {kk: [] for kk in L.DESIGNS}
    for _ in range(reps):
        full = {}
        for i in ids:
            y = S[i]; ys = mu0 + rng.normal(0, math.sqrt(p["Sb"])) + simulate(len(y), p, rng)
            ys[np.isnan(y)] = np.nan; full[i] = ys
        for kk, (des, keep) in L.DESIGNS.items():
            ser = {i: full[i][np.isin(np.arange(len(full[i])) % 6 + 1, keep)] for i in ids}
            out[kk].append(L.pipeline(ser, des, L.eligible_ids(kk, ids)))
    res = {"status": "completed", "label": "exploratory_retrodiction_burned_data", "seed": 20261208,
           "reps": reps, "model": model, **L.summarize(out)}
    Path(f"reports/h2_frequency/retro_{model}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({kk: v for kk, v in res.items() if kk in L.DESIGNS}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
