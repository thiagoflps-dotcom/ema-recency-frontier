"""Summarise stage 4b-i records: per cell x group operating characteristics."""

from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("reports/atlas/oc_4b_i")


def _read(f: Path) -> str:
    return gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()


def load(out: Path = OUT) -> list[dict[str, object]]:
    """All records from every ``records_*.jsonl``."""
    recs = []
    for f in sorted(out.glob("records_*.jsonl*")):
        recs += [json.loads(x) for x in _read(f).splitlines()]
    return recs


def summarise(recs: list[dict[str, object]]) -> dict[str, dict[str, dict[str, float]]]:
    """Rates per (cell, group). Inadmissible replicates count as inconsistent."""
    by: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for r in recs:
        by[(str(r["cell"]), str(r["group"]))].append(r)
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for (cell, g), rs in sorted(by.items()):
        v = [r for r in rs if r["valid"]]
        e = np.array([float(r["g_obs"]) - float(r["g_pred"]) for r in v]) if v else np.array([])
        out[cell][g] = {
            "n": len(rs),
            "inadmissible": 1 - len(v) / len(rs),
            "consistent": sum(bool(r["consistent"]) for r in v) / len(rs),
            "relevant": sum(r["obs_class"] == "relevant" for r in v) / len(rs),
            "null": sum(r["obs_class"] == "null" for r in v) / len(rs),
            "inconclusive": sum(r["obs_class"] == "inconclusive" for r in v) / len(rs),
            "pred_relevant": sum(r["pred_class"] == "relevant" for r in v) / max(len(v), 1),
            "g_pred_mean": float(np.mean([float(r["g_pred"]) for r in v])) if v else float("nan"),
            "g_true_scalar": float(v[0]["g_true_scalar"]) if v else float("nan"),
            "e_mean": float(e.mean()) if len(e) else float("nan"),
            "e_sd": float(e.std()) if len(e) else float("nan"),
        }
    return dict(out)


def h1_fraction(recs: list[dict[str, object]], cell: str) -> dict[str, float]:
    """Distribution over replicates of the fraction of consistent groups (H1)."""
    reps: dict[int, list[bool]] = defaultdict(list)
    for r in recs:
        if r["cell"] == cell:
            reps[int(r["rep"])].append(bool(r["valid"] and r["consistent"]))
    f = np.array([np.mean(v) for v in reps.values()])
    return {"mean": float(f.mean()), "p05": float(np.quantile(f, 0.05)), "n_reps": len(f)}


def h3d_mixed(recs: list[dict[str, object]], low: str, high: str, seed: int) -> dict[str, float]:
    """H3-D under a mixed world: half the groups drawn from ``low``, half from ``high``.

    Accuracy over decided groups (obs relevant/null) of the criterion rule
    (G_pred >= 1e-3) vs the best constant rule, per replicate.
    """
    idx: dict[tuple[str, int, str], dict[str, object]] = {
        (str(r["cell"]), int(r["rep"]), str(r["group"])): r for r in recs
    }
    groups = sorted({str(r["group"]) for r in recs})
    reps = sorted({int(r["rep"]) for r in recs if r["cell"] == low})
    rng = np.random.default_rng(seed)
    wins, testable, margin = 0, 0, []
    for rep in reps:
        hi_g = set(rng.choice(groups, len(groups) // 2, replace=False).tolist())
        rule, truth = [], []
        for g in groups:
            r = idx.get((high if g in hi_g else low, rep, g))
            if r is None or not r["valid"] or r["obs_class"] == "inconclusive":
                continue
            rule.append(r["pred_class"] == "relevant")
            truth.append(r["obs_class"] == "relevant")
        if not truth or len(set(rule)) < 2:
            continue
        testable += 1
        acc = np.mean(np.array(rule) == np.array(truth))
        const = max(np.mean(truth), 1 - np.mean(truth))
        margin.append(acc - const)
        wins += acc > const
    return {
        "testable_frac": testable / len(reps), "win_frac_given_testable": wins / max(testable, 1),
        "mean_margin": float(np.mean(margin)) if margin else float("nan"),
    }


if __name__ == "__main__":
    recs = load()
    res = {"by_cell_group": summarise(recs)}
    cells = sorted({str(r["cell"]) for r in recs})
    res["h1_fraction"] = {c: h1_fraction(recs, c) for c in cells}
    res["h3d_mixed"] = {
        f"{lo}|{hi}": h3d_mixed(recs, lo, hi, 20261208)
        for lo in ("ar_a0.2_s0.15", "ar_a0.5_s0.15") for hi in ("ar_a0.7_s0.5", "ar_a0.5_s0.5")
    }
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[: int(sys.argv[1]) if len(sys.argv) > 1 else 4000])
