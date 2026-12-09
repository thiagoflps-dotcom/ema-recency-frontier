"""Atlas ``score`` stage (run only after OSF registration 10.17605/OSF.IO/XV6K4).

Reads the frozen ``predict/prediction.json`` and the 4b-ii thresholds; scores the
estimable datasets on test origins (Gaussian log score, primary) and applies the
pre-registered rules. Writes ``reports/atlas/score/results.json``; never overwrites.
The discretized-score sensitivity is not run here (item scale bounds not yet frozen).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from dynpsy.atlas import pipeline as P

OUT = Path("reports/atlas/score")
BOOT = 2000
MIN_GROUPS = 3


def dataset_gains(data: Path, rec: dict[str, Any], split: str = "dev") -> np.ndarray:
    """Per-person mean test gain for one estimable dataset, frozen parameters."""
    spec = next(s for s in P.SPLITS[split] if s.dataset_id == rec["dataset_id"])
    ser, _ = P.load_series(data / spec.file, spec)
    ys = [ser[i] for i in rec["ids"]]
    lens = np.array([len(y) for y in ys])
    assert lens.tolist() == rec["lens"], "grid differs from predict"
    return P.person_gain(P.pad(ys), lens, rec["params"])


Parts = list[tuple[np.ndarray, float, int]]


def group_stats(parts: Parts, rng: np.random.Generator) -> dict[str, Any]:
    """Person-weighted pooling over datasets: (gains, g_pred, n)."""
    w = np.array([n for _, _, n in parts], float)
    w /= w.sum()
    g_pred = float(np.dot(w, [p for _, p, _ in parts]))
    g_obs = float(sum(wi * g.mean() for wi, (g, _, _) in zip(w, parts, strict=True)))
    bm = np.zeros(BOOT)
    for wi, (g, _, _) in zip(w, parts, strict=True):
        bm += wi * g[rng.integers(0, len(g), (BOOT, len(g)))].mean(1)
    lo, hi = (float(x) for x in np.quantile(bm, [0.025, 0.975]))
    return {
        "g_pred": g_pred, "g_obs": g_obs, "lo": lo, "hi": hi, "e": g_obs - g_pred,
        "consistent": bool(lo <= g_pred <= hi or abs(g_obs - g_pred) <= 0.5 * abs(g_pred)),
        "obs_class": (
            "relevant" if lo > P.RELEVANT else "null" if hi < P.RELEVANT else "inconclusive"
        ),
        "n_persons": int(sum(n for _, _, n in parts)),
    }


def score(
    data: Path, drop: tuple[str, ...] = (), split: str = "dev", thresholds: tuple[int, int] = (6, 6)
) -> dict[str, Any]:
    """Score estimable groups (extrapolation groups reported apart, not counted)."""
    pred = json.loads((P.out_root(split) / "predict" / "prediction.json").read_text())
    rng = np.random.default_rng(P.SEED_BASE + (777 if split == "dev" else 877))
    per_ds, groups = {}, {}
    for rec in pred["datasets"]:
        if not rec["estimable"] or rec["dataset_id"] in drop:
            continue
        g = dataset_gains(data, rec, split)
        per_ds[rec["dataset_id"]] = (g, rec["pred_gain"], len(g), rec["group"])
    for gname in sorted({v[3] for v in per_ds.values()}):
        parts = [(g, p, n) for g, p, n, gg in per_ds.values() if gg == gname]
        groups[gname] = group_stats(parts, rng)
    ds_stats = {
        k: group_stats([(g, p, n)], rng) for k, (g, p, n, _) in sorted(per_ds.items())
    }
    extrap = {g: groups.pop(g) for g in list(groups) if g in P.EXTRAPOLATION_GROUPS}
    h1_min, h2_min = thresholds
    k = len(groups)
    n_cons = sum(v["consistent"] for v in groups.values())
    n_rel = sum(v["obs_class"] == "relevant" for v in groups.values())
    gp = [v["g_pred"] for v in groups.values()]
    go = [v["g_obs"] for v in groups.values()]
    rho = float(spearmanr(gp, go).statistic) if k > 2 else float("nan")
    perm = np.random.default_rng(P.SEED_BASE + 778)
    null = [spearmanr(gp, perm.permutation(go)).statistic for _ in range(5000)] if k > 2 else []
    return {
        "groups": groups, "datasets": ds_stats, "n_groups_scored": k,
        "n_groups_total": pred["n_groups"],
        "H1": {"consistent": n_cons, "of": k, "supported": k >= MIN_GROUPS and n_cons >= h1_min},
        "H2": {"relevant": n_rel, "of": k, "supported": k >= MIN_GROUPS and n_rel >= h2_min},
        "H3D": "not testable (declared before scoring)",
        "extrapolation_groups": extrap, "thresholds": [h1_min, h2_min],
        "E0_spearman": {
            "rho": rho, "p_perm": float(np.mean(np.abs(null) >= abs(rho))) if null else None,
        },
    }


def main(argv: list[str]) -> None:
    """CLI: ``DATA_DIR [dev | reserve H1_MIN H2_MIN]``."""
    data = Path(argv[0])
    split = argv[1] if len(argv) > 1 else "dev"
    out = OUT if split == "dev" else P.out_root(split) / "score"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "results.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    if split != "dev":
        th = (int(argv[2]), int(argv[3]))
        res = {
            "primary": score(data, split=split, thresholds=th),
            "registration": "https://doi.org/10.17605/OSF.IO/XV6K4 (section 6, reserve)",
            "status": "completed",
        }
        target.write_text(json.dumps(res, indent=1, default=float))
        return
    res = {
        "primary": score(data),
        "sens_kuppens_without_0032": score(data, ("0032",)),
        "sens_without_0011_0071": score(data, ("0011", "0071")),
        "registration": "https://doi.org/10.17605/OSF.IO/XV6K4",
        "status": "completed",
    }
    target.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
