"""H1 design counterfactuals on openESM 0006 (Rowland): predict, from the single-item
6-beeps/day TRAINING parameters only, the gain that a re-fitted model would achieve under
an altered design; then (after registration) re-fit on the altered design's training
segment and score its test segment.

Designs (persons = the 103 eligible in the main replication):
- C1 two items: composite = mean of 'depressed' and 'sad' (both observed, else missing),
  6/day. Counterfactual assumption: parallel items -> same a, s_w^2; R_c = R/2.
- C2 3/day: beeps 2,4,6 only (step = 2 slots, uniform incl. overnight). a_c = a^2.
- C3 2/day: beeps 3,6 only (step = 3 slots, uniform). a_c = a^3.
In all cases s_w^2 (stationary latent variance) and R are unchanged except as stated.
"""
from __future__ import annotations
import csv, json, math, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from dynpsy.experiments import h1_empirical_kuczynski as k
from dynpsy.experiments import h1_empirical_replication as rp

OUT = Path("reports/h1_counterfactual_design")
BASE = rp.DESIGNS["0006_rowland"]
DES = {
    "C1_two_items": replace(BASE, min_test_pairs=15, seed=20261201),
    "C2_3_per_day": replace(BASE, min_days=60, min_train_pairs=20, min_test_pairs=8, seed=20261202),
    "C3_2_per_day": replace(BASE, min_days=40, min_train_pairs=12, min_test_pairs=5, seed=20261203),
}


def series_for(path: Path, design: str) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(path.open(), delimiter="\t"))
    per: dict[str, dict[int, float]] = {}
    keep = {"C1_two_items": {1, 2, 3, 4, 5, 6}, "C2_3_per_day": {2, 4, 6}, "C3_2_per_day": {3, 6}}[design]
    for r in rows:
        if r["day"] in ("NA", "") or r["beep"] in ("NA", ""):
            continue
        day, beep = int(float(r["day"])), int(float(r["beep"]))
        if beep not in keep:
            continue
        if design == "C1_two_items":
            a, b = rp._val(r["depressed"]), rp._val(r["sad"])
            v = (a + b) / 2 if not (math.isnan(a) or math.isnan(b)) else math.nan
            i = (day - 1) * 6 + beep - 1
        else:
            v = rp._val(r["depressed"])
            i = (day - 1) * len(keep) + sorted(keep).index(beep)
        per.setdefault(r["id"], {})[i] = v
    out = {}
    for pid, d in per.items():
        y = np.full(max(d) + 1, np.nan)
        for i, v in d.items():
            y[i] = v
        out[pid] = y
    return out


def transform(p: dict[str, float], design: str) -> dict[str, float]:
    q = dict(p)
    if design == "C1_two_items":
        q["R"] = p["R"] / 2
    elif design == "C2_3_per_day":
        q["a"] = p["a"] ** 2
    else:
        q["a"] = p["a"] ** 3
    return q


def predict(data: Path, design: str) -> dict:
    d = DES[design]
    base_pred = json.loads((rp.OUT / "0006_rowland" / "prediction.json").read_text())
    ids = base_pred["ids"]
    single = rp.load_series(data, "0006_rowland")
    mom = np.array([k.person_moments(single[i][k.segments(len(single[i]), BASE.split)[0]]) for i in ids])
    cf = series_for(data, design)
    elig = [i for i in ids if i in cf and len(cf[i]) >= d.min_days
            and k.n_pairs(cf[i][k.segments(len(cf[i]), d.split)[0]]) >= d.min_train_pairs
            and k.n_pairs(cf[i][k.segments(len(cf[i]), d.split)[2]]) >= d.min_test_pairs]
    miss_n = sum(int(np.isnan(cf[i][k.segments(len(cf[i]), d.split)[2]]).sum()) for i in elig)
    miss_d = sum(len(cf[i][k.segments(len(cf[i]), d.split)[2]]) for i in elig)
    miss = miss_n / miss_d
    p = transform(k.decompose(mom), design)
    rng = np.random.default_rng(d.seed)
    boot = []
    for b in range(d.boot):
        pb = k.decompose(mom[rng.integers(0, len(ids), len(ids))])
        if k.valid(pb):
            boot.append(k.theory_gain(transform(pb, design), miss, 3000, d.seed + b))
    return {"design": design, "ids": elig, "n_eligible": len(elig), "test_missing_rate": miss,
            "source_params_single_item_6pd": k.decompose(mom), "counterfactual_params": p,
            "pred_gain": k.theory_gain(p, miss, d.riccati_len, d.seed),
            "pred_ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "decision_rule": "consistent if |obs-pred| <= max(1e-3, 0.5*pred); obs = gain of B over A "
                             "re-fitted on this design's training segment (same pipeline)"}


def score(data: Path, design: str) -> dict:
    d = DES[design]
    pred = json.loads((OUT / design / "prediction.json").read_text())
    cf = series_for(data, design)
    ids = pred["ids"]
    mom = np.array([k.person_moments(cf[i][k.segments(len(cf[i]), d.split)[0]]) for i in ids])
    p = k.decompose(mom)
    fake = {"design": {**{kk: (list(v) if isinstance(v, tuple) else v) for kk, v in d.__dict__.items()}},
            "params": p, "ids": ids, "pred_gain": pred["pred_gain"],
            "a_ind_tertile_cuts": [-1, 1], "a_ind": {i: 0.0 for i in ids},
            "strata": {f"T{j}": {"pred": None} for j in (1, 2, 3)}}
    k.load_series = lambda _p, _t: cf
    res = k.stage_score(data, fake)
    res.pop("strata", None)
    res["refit_params"] = p
    return res


def main(argv):
    stage, design, data = argv[0], argv[1], Path(argv[2])
    od = OUT / design
    od.mkdir(parents=True, exist_ok=True)
    tgt = od / ("prediction.json" if stage == "predict" else "results.json")
    if tgt.exists():
        raise SystemExit(f"{tgt} exists")
    res = predict(data, design) if stage == "predict" else score(data, design)
    res["status"] = "completed"
    tgt.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
