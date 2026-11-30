"""POST HOC (not pre-registered): frontier vs naive heuristics, training data only.

naive_r1: G = -1/2 ln(1 - r1^2), r1 = pooled within-person lag-1 autocorrelation (raw, no
noise decomposition, no demeaning-bias correction). This is the gain an AR(1) on the
observed series would give if observations were noise-free.
naive_r1c: same, with the demeaning-bias-corrected autocovariances (g1/g0).
"""
import json, math, sys
from pathlib import Path
import numpy as np
from dynpsy.experiments import h1_empirical_kuczynski as k
from dynpsy.experiments import h1_empirical_replication as rp

OBS = {"0039_kuczynski": 0.069, "0006_rowland": 0.0916, "0060_beck": 0.0330}
out = {}
for key, path in [("0039_kuczynski", sys.argv[1]), ("0006_rowland", sys.argv[2]), ("0060_beck", sys.argv[3])]:
    if key == "0039_kuczynski":
        d = k.EmpDesign(); series = k.load_series(Path(path), d.target)
    else:
        d = rp.DESIGNS[key]; series = rp.load_series(Path(path), key)
    ids = k.eligible(series, d)
    mom = np.array([k.person_moments(series[i][k.segments(len(series[i]), d.split)[0]]) for i in ids])
    p = k.decompose(mom)
    r1 = p["g_raw"][1] / p["g_raw"][0]
    r1c = p["g1"] / p["g0"]
    out[key] = {"n": len(ids), "obs": OBS[key], "frontier_a_sw2_R": [p["a"], p["sw2"], p["R"]],
                "r1_raw": r1, "naive_r1": -0.5 * math.log(1 - r1 ** 2),
                "r1_corr": r1c, "naive_r1c": -0.5 * math.log(1 - r1c ** 2)}
    print(key, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in out[key].items()})
Path("reports/h1_naive_heuristic.json").write_text(json.dumps(out, indent=1))
