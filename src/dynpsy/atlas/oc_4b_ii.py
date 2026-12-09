"""Atlas stage 4b-ii: reference distributions at the frozen predicted parameters.

For each estimable group (fixed by ``predict``), its estimable datasets are simulated
on their real masks with their own predicted (a, sw2, R, mu, Sb); the pipeline then
re-estimates on train, predicts and scores exactly as ``score`` will. Per replicate,
H1 (fraction consistent), H2 (fraction observed relevant among predicted relevant)
and H3-D testability are recorded; their 5th percentiles are the frozen references.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from dynpsy.atlas import oc_sim as O
from dynpsy.atlas import pipeline as P
from dynpsy.experiments import h1_empirical_kuczynski as k

OUT = Path("reports/atlas/oc_4b_ii")
PRED = Path("reports/atlas/predict/prediction.json")


def simulate_params(m: O.Mask, p: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """AR(1)+level+noise with the given parameters on mask ``m``."""
    n, tt = m.obs.shape
    a, sw2 = p["a"], p["sw2"]
    x = np.empty((n, tt))
    x[:, 0] = rng.normal(0, math.sqrt(sw2), n)
    e = rng.normal(0, math.sqrt((1 - a * a) * sw2), (n, tt))
    for t in range(1, tt):
        x[:, t] = a * x[:, t - 1] + e[:, t]
    lvl = rng.normal(p["mu"], math.sqrt(p["Sb"]), n)[:, None]
    y = lvl + x + rng.normal(0, math.sqrt(p["R"]), (n, tt))
    return np.where(m.obs, y, np.nan)


Groups = dict[str, list[tuple[O.Mask, dict[str, float]]]]


def run_rep(groups: Groups, seed: int) -> dict[str, object]:
    """One replicate over all estimable groups."""
    rng = np.random.default_rng(seed)
    res: dict[str, dict[str, object]] = {}
    for g, items in sorted(groups.items()):
        gains, preds, w = [], [], []
        for m, p in items:
            ys = simulate_params(m, p, rng)
            ph = P.predict_params(ys, m.lens)
            if not k.valid(ph):
                continue
            preds.append(k.theory_gain(ph, m.test_miss, O.RICCATI, seed))
            gains.append(P.person_gain(ys, m.lens, ph))
            w.append(len(m.lens))
        if not w:
            res[g] = {"valid": False}
            continue
        ww = np.array(w, float) / sum(w)
        gp = float(np.dot(ww, preds))
        go = float(sum(wi * x.mean() for wi, x in zip(ww, gains, strict=True)))
        bm = np.zeros(O.BOOT)
        for wi, x in zip(ww, gains, strict=True):
            bm += wi * x[rng.integers(0, len(x), (O.BOOT, len(x)))].mean(1)
        lo, hi = (float(v) for v in np.quantile(bm, [0.025, 0.975]))
        res[g] = {
            "valid": True, "g_pred": gp, "g_obs": go, "lo": lo, "hi": hi,
            "consistent": bool(lo <= gp <= hi or abs(go - gp) <= 0.5 * abs(gp)),
            "obs_class": (
                "relevant" if lo > P.RELEVANT else "null" if hi < P.RELEVANT else "inconclusive"
            ),
            "pred_class": "relevant" if gp >= P.RELEVANT else "below",
        }
    v = [r for r in res.values() if r["valid"]]
    pr = [r for r in v if r["pred_class"] == "relevant"]
    dec = [r for r in v if r["obs_class"] != "inconclusive"]
    testable = (
        len({r["pred_class"] for r in dec}) > 1 and len({r["obs_class"] for r in dec}) > 1
    )
    return {
        "seed": seed, "groups": res, "n_valid": len(v),
        "h1_frac": float(np.mean([r["consistent"] for r in v])) if v else None,
        "h2_frac": float(np.mean([r["obs_class"] == "relevant" for r in pr])) if pr else None,
        "h3d_testable": bool(testable),
    }


def main(argv: list[str]) -> None:
    """CLI: ``DATA_DIR REPS [dev|reserve]``; resumable, writes summary at the end."""
    data, reps = Path(argv[0]), int(argv[1])
    split = argv[2] if len(argv) > 2 else "dev"
    root = P.out_root(split)
    pred = json.loads((root / "predict" / "prediction.json").read_text())
    out_dir = root / "oc_4b_ii"
    specs = P.SPLITS[split]
    masks = {m.dataset_id: m for ms in O.load_masks(data, specs).values() for m in ms}
    groups: Groups = {}
    for r in pred["datasets"]:
        if r["estimable"] and r["group"] not in P.EXTRAPOLATION_GROUPS:
            assert masks[r["dataset_id"]].lens.tolist() == r["lens"], "mask/predict mismatch"
            groups.setdefault(r["group"], []).append((masks[r["dataset_id"]], r["params"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "records.jsonl"
    lines = path.read_text().splitlines() if path.exists() else []
    done = {json.loads(x)["seed"] for x in lines}
    with path.open("a") as fh:
        for rep in range(reps):
            seed = P.SEED_BASE + (50_000_000 if split == "dev" else 60_000_000) + rep
            if seed in done:
                continue
            fh.write(json.dumps(run_rep(groups, seed)) + "\n")
            fh.flush()
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    h1 = np.array([r["h1_frac"] for r in recs if r["h1_frac"] is not None])
    h2 = np.array([r["h2_frac"] for r in recs if r["h2_frac"] is not None])
    summ = {
        "reps": len(recs), "n_groups_estimable": len(groups),
        "h1_frac_mean": float(h1.mean()), "h1_frac_p05": float(np.quantile(h1, 0.05)),
        "h2_frac_mean": float(h2.mean()), "h2_frac_p05": float(np.quantile(h2, 0.05)),
        "h3d_testable_frac": float(np.mean([r["h3d_testable"] for r in recs])),
        "per_group_consistent": {
            g: float(np.mean([r["groups"][g].get("consistent", False) for r in recs]))
            for g in sorted(groups)
        },
        "per_group_relevant": {
            g: float(np.mean([r["groups"][g].get("obs_class") == "relevant" for r in recs]))
            for g in sorted(groups)
        },
        "status": "completed",
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
