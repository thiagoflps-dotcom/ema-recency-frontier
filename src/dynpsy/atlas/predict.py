"""Atlas ``predict`` stage: train-only frozen predictions per development dataset.

Reads only train segments' values (and the test segment's missingness rate, as in H1).
Writes ``reports/atlas/predict/prediction.json``; refuses to overwrite.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from dynpsy.atlas import pipeline as P
from dynpsy.experiments import h1_empirical_kuczynski as k

OUT = Path("reports/atlas/predict")
BOOT, RICCATI = 2000, 20000


def predict_dataset(path: Path, spec: P.GridSpec, seed: int) -> dict[str, Any]:
    """Frozen train-only prediction and applicability gate for one dataset."""
    ser, audit = P.load_series(path, spec)
    ids = P.eligible_ids(ser)
    if len(ids) < P.MIN_PERSONS:  # pre-registered: dataset needs >= 40 eligible persons
        return {
            "dataset_id": spec.dataset_id, "group": spec.group, "item": spec.item,
            "grid": spec.grid, "seed": seed, "audit": audit, "n_eligible": len(ids),
            "valid": False, "estimable": False, "excluded": "fewer than 40 eligible persons",
            "gate": {"pass": False},
        }
    ys = [ser[i] for i in ids]
    lens = np.array([len(y) for y in ys])
    mom = np.array([k.person_moments(y[k.segments(len(y), P.SPLIT)[0]]) for y in ys])
    nm = sum(int(np.isnan(y[k.segments(len(y), P.SPLIT)[2]]).sum()) for y in ys)
    nd = sum(len(y[k.segments(len(y), P.SPLIT)[2]]) for y in ys)
    miss = nm / nd
    p = k.decompose(mom)
    gate = P.applicability_gate(mom, miss, seed)
    rec: dict[str, Any] = {
        "dataset_id": spec.dataset_id, "group": spec.group, "item": spec.item,
        "grid": spec.grid, "seed": seed, "audit": audit, "n_eligible": len(ids),
        "ids": ids, "lens": lens.tolist(), "test_missing_rate": miss,
        "params": p, "valid": bool(k.valid(p)), "gate": gate,
    }
    if rec["valid"]:
        rec["pred_gain"] = k.theory_gain(p, miss, RICCATI, seed)
        idx = np.random.default_rng(seed).integers(0, len(ids), (BOOT, len(ids)))
        d = P.decompose_batch(mom, idx)
        ok = (d["a"] > 0) & (d["a"] < 1) & (d["sw2"] > 0) & (d["R"] > 0)
        g = P.theory_gain_batch(d["a"][ok], d["sw2"][ok], d["R"][ok], miss, 3000, seed)
        rec["pred_ci"] = [float(np.quantile(g, 0.025)), float(np.quantile(g, 0.975))]
        rec["boot_invalid_frac"] = float(1 - ok.mean())
    rec["estimable"] = bool(rec["valid"] and gate["pass"])
    return rec


def main(argv: list[str]) -> None:
    """CLI: ``DATA_DIR [dev|reserve]``."""
    data = Path(argv[0])
    split = argv[1] if len(argv) > 1 else "dev"
    out = P.out_root(split) / "predict" if split != "dev" else OUT
    out.mkdir(parents=True, exist_ok=True)
    target = out / "prediction.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    (out / "status.json").write_text(json.dumps({"status": "running"}))
    off = 0 if split == "dev" else 100
    recs = [
        predict_dataset(data / s.file, s, P.SEED_BASE + off + i)
        for i, s in enumerate(P.SPLITS[split])
    ]
    groups: dict[str, Any] = {}
    for r in recs:
        groups.setdefault(r["group"], []).append(r)
    gsum = {}
    for g, rs in sorted(groups.items()):
        est = [r for r in rs if r["estimable"]]
        w = np.array([r["n_eligible"] for r in est], float)
        gsum[g] = {
            "datasets": [r["dataset_id"] for r in rs],
            "estimable_datasets": [r["dataset_id"] for r in est],
            "estimable": bool(est),
            "pred_gain": float(np.dot(w / w.sum(), [r["pred_gain"] for r in est])) if est else None,
        }
    res = {
        "stage": "predict", "split": split, "status": "completed",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        "datasets": recs, "groups": gsum,
        "n_groups_estimable": sum(v["estimable"] for v in gsum.values()), "n_groups": len(gsum),
    }
    target.write_text(json.dumps(res, indent=1, default=float))
    (out / "status.json").write_text(json.dumps({"status": "completed"}))


if __name__ == "__main__":
    main(sys.argv[1:])
