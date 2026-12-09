"""Atlas stage 4b-i (gate): operating characteristics of the applicability gate.

Same generators, masks and pipeline as ``oc_sim``; each dataset additionally runs
``pipeline.applicability_gate`` on its train moments. A group is aggregated over its
datasets that pass the gate (person-weighted); a group with none is "not estimable".
Records go to ``OUT/records_<cell>.jsonl`` (incremental, resumable).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from dynpsy.atlas import oc_sim as O
from dynpsy.atlas import pipeline as P
from dynpsy.experiments import h1_empirical_kuczynski as k

OUT = Path("reports/atlas/oc_4b_i_gate")


def run_group(masks: list[O.Mask], cell: str, rep: int, seed: int) -> dict[str, object]:
    """One replicate: gate per dataset, then the H1 pipeline on passing datasets."""
    a, s, slow = O.CELLS[cell]
    rng = np.random.default_rng(seed)
    per_ds, gains, preds, w, truths = [], [], [], [], []
    for j, m in enumerate(masks):
        ys = O.simulate(m, a, s, slow, rng)
        mom = P.train_moments(ys, m.lens)
        gate = P.applicability_gate(mom, m.test_miss, seed + 7919 * (j + 1))
        g_true = k.theory_gain({"a": a, "sw2": s, "R": 1 - s}, m.test_miss, O.RICCATI, seed)
        rec = {"dataset": m.dataset_id, **gate, "g_true_scalar": g_true}
        p = k.decompose(mom)
        rec["valid"] = bool(k.valid(p))
        if gate["pass"] and rec["valid"]:
            rec["g_pred"] = k.theory_gain(p, m.test_miss, O.RICCATI, seed)
            gains.append(P.person_gain(ys, m.lens, p))
            preds.append(rec["g_pred"])
            w.append(len(m.lens))
            truths.append(g_true)
        per_ds.append(rec)
    out: dict[str, object] = {"cell": cell, "rep": rep, "datasets": per_ds,
                              "estimable": bool(w)}
    if not w:
        return out
    ww = np.array(w, float) / sum(w)
    g_pred = float(np.dot(ww, preds))
    g_obs = float(sum(wi * g.mean() for wi, g in zip(ww, gains, strict=True)))
    bm = np.zeros(O.BOOT)
    for wi, g in zip(ww, gains, strict=True):
        bm += wi * g[rng.integers(0, len(g), (O.BOOT, len(g)))].mean(1)
    lo, hi = (float(x) for x in np.quantile(bm, [0.025, 0.975]))
    g_true = float(np.dot(ww, truths))
    out |= {
        "g_pred": g_pred, "g_obs": g_obs, "lo": lo, "hi": hi, "g_true_scalar": g_true,
        "consistent": bool(lo <= g_pred <= hi or abs(g_obs - g_pred) <= 0.5 * abs(g_pred)),
        "obs_covers_truth": bool(lo <= g_true <= hi),
        "obs_class": (
            "relevant" if lo > P.RELEVANT else "null" if hi < P.RELEVANT else "inconclusive"
        ),
        "pred_class": "relevant" if g_pred >= P.RELEVANT else "below",
    }
    return out


def main(argv: list[str]) -> None:
    """CLI: ``DATA_DIR REPS [CELL ...]``; resumable."""
    data, reps = Path(argv[0]), int(argv[1])
    cells = argv[2:] or list(O.CELLS)
    OUT.mkdir(parents=True, exist_ok=True)
    groups = O.load_masks(data)
    gnames = sorted(groups)
    for cell in cells:
        path = OUT / f"records_{cell}.jsonl"
        done = set()
        if path.exists():
            done = {(r["group"], r["rep"]) for r in map(json.loads, path.read_text().splitlines())}
        with path.open("a") as fh:
            for rep in range(reps):
                for gi, g in enumerate(gnames):
                    if (g, rep) in done:
                        continue
                    seed = P.SEED_BASE + 1_000_000 * list(O.CELLS).index(cell) + 1000 * rep + gi
                    rec = run_group(groups[g], cell, rep, seed) | {"group": g, "seed": seed}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
        print(f"cell {cell} done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
