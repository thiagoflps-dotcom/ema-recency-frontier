"""Pre-specified secondary: joint person-bootstrap CI95 of obs - pred (replication)."""
import json, sys
from pathlib import Path
import numpy as np
from dynpsy.experiments import h1_empirical_kuczynski as k
from dynpsy.experiments import h1_empirical_replication as rp

key, data = sys.argv[1], Path(sys.argv[2])
base = rp.OUT / key
pred = json.loads((base / "prediction.json").read_text())
res = json.loads((base / "results.json").read_text())
d = rp.DESIGNS[key]
series = rp.load_series(data, key)
ids = pred["ids"]
mom = np.array([k.person_moments(series[i][k.segments(len(series[i]), d.split)[0]]) for i in ids])
delta = np.array([res["per_person"][i]["kf_g"] - res["per_person"][i]["level_g"] for i in ids])
rng = np.random.default_rng(d.seed + 2)
diffs = []
for b in range(1000):
    idx = rng.integers(0, len(ids), len(ids))
    pb = k.decompose(mom[idx])
    if not k.valid(pb):
        continue
    diffs.append(delta[idx].mean() - k.theory_gain(pb, pred["test_missing_rate"], 3000, d.seed + b))
out = {"obs_minus_pred": float(delta.mean() - pred["pred_gain"]),
       "ci95": [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))], "n_boot_valid": len(diffs),
       "tol25": bool(abs(delta.mean() - pred["pred_gain"]) <= max(1e-3, .25 * pred["pred_gain"])),
       "tol35": bool(abs(delta.mean() - pred["pred_gain"]) <= max(1e-3, .35 * pred["pred_gain"]))}
(base / "secondary.json").write_text(json.dumps(out, indent=1))
print(key, out)
