"""Atlas exploratory E1–E3 (pre-registered, descriptive; after both scores).

E1: univariate Spearman of the per-dataset error e = G_obs - G_pred (and |e|/G_pred)
against beeps/day, mean series length, test missing rate, grid type and number of
categories. E2: domain (sadness vs anxiety) reported apart. E3: |e|/G_pred in items with
<=5 categories vs the rest. Dataset level, estimable confirmatory datasets (dev+reserve,
Dartmouth excluded). Writes reports/atlas/explore/e1e3.json; never overwrites.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from dynpsy.atlas import pipeline as P
from dynpsy.atlas.score_disc import BOUNDS

OUT = Path("reports/atlas/explore/e1e3.json")
ANX = {"0001", "0059"}


def rows() -> list[dict]:
    """Per-dataset error and moderators from frozen predictions and scores."""
    out = []
    for split in ("dev", "reserve"):
        root = P.out_root(split)
        pred = json.loads((root / "predict" / "prediction.json").read_text())
        ds = json.loads((root / "score" / "results.json").read_text())["primary"]["datasets"]
        for r in pred["datasets"]:
            i = r["dataset_id"]
            if i not in ds or r["group"] in P.EXTRAPOLATION_GROUPS:
                continue
            s = ds[i]
            lo, hi = BOUNDS[i]
            out.append({
                "dataset": i, "split": split, "e": s["e"], "rel_abs_e": abs(s["e"]) / s["g_pred"],
                "beeps_per_day": r["audit"].get("beeps_per_day"),
                "mean_len": float(np.mean(r["lens"])), "test_missing": r["test_missing_rate"],
                "grid_slot": int(r["grid"] == "slot"), "n_categories": int(hi - lo + 1),
                "domain": "anxiety" if i in ANX else "sadness",
            })
    return out


def main() -> None:
    """Compute E1–E3 and write the JSON."""
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    rs = rows()
    e1 = {}
    for m in ("beeps_per_day", "mean_len", "test_missing", "grid_slot", "n_categories"):
        sub = [r for r in rs if r[m] is not None]  # beeps/day: slot-grid datasets only
        x = [r[m] for r in sub]
        e1[m] = {"n": len(sub)} | {
            t: float(spearmanr(x, [r[t] for r in sub]).statistic) for t in ("e", "rel_abs_e")
        }
    e2 = {d: [r["e"] for r in rs if r["domain"] == d] for d in ("sadness", "anxiety")}
    few = [r["rel_abs_e"] for r in rs if r["n_categories"] <= 5]
    many = [r["rel_abs_e"] for r in rs if r["n_categories"] > 5]
    res = {"rows": rs, "E1_spearman": e1,
           "E2_error_by_domain": {
               d: {"n": len(v), "median_e": float(np.median(v))} for d, v in e2.items()
           },
           "E3_rel_abs_e": {"le5": {"n": len(few), "median": float(np.median(few))},
                            "gt5": {"n": len(many), "median": float(np.median(many))}},
           "note": "descriptive; dataset level; n small", "status": "completed"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
