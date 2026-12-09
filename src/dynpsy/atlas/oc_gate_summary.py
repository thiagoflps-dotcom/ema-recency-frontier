"""Summarise the gate operating characteristics (stage 4b-i gate)."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("reports/atlas/oc_4b_i_gate")


def _read(f: Path) -> str:
    return gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()


def load() -> list[dict[str, object]]:
    """All gate records."""
    recs: list[dict[str, object]] = []
    for f in sorted(OUT.glob("records_*.jsonl*")):
        recs += [json.loads(x) for x in _read(f).splitlines()]
    return recs


def summarise(recs: list[dict[str, object]]) -> dict[str, object]:
    """Per cell: dataset pass rates, group estimability, conditional consistency/coverage."""
    out: dict[str, object] = {}
    cells = sorted({str(r["cell"]) for r in recs})
    for c in cells:
        rs = [r for r in recs if r["cell"] == c]
        ds_pass: dict[str, list[bool]] = defaultdict(list)
        for r in rs:
            for d in r["datasets"]:  # type: ignore[union-attr]
                ds_pass[d["dataset"]].append(bool(d["pass"]))
        est = [r for r in rs if r["estimable"]]
        by_rep: dict[int, list[bool]] = defaultdict(list)
        for r in rs:
            by_rep[int(r["rep"])].append(bool(r["estimable"]))
        def mean_of(key: str, rows: list[dict[str, object]] = est) -> float | None:
            return float(np.mean([bool(r[key]) for r in rows])) if rows else None

        e = [float(r["g_obs"]) - float(r["g_pred"]) for r in est]
        ratio = [float(r["g_pred"]) / float(r["g_true_scalar"]) for r in est]
        out[c] = {
            "dataset_pass": {k: float(np.mean(v)) for k, v in sorted(ds_pass.items())},
            "group_estimable": float(np.mean([r["estimable"] for r in rs])),
            "groups_estimable_per_rep_mean": float(np.mean([sum(v) for v in by_rep.values()])),
            "consistent_given_estimable": mean_of("consistent"),
            "coverage_truth_given_estimable": mean_of("obs_covers_truth"),
            "obs_class_given_estimable": {
                k: float(np.mean([r["obs_class"] == k for r in est])) if est else None
                for k in ("relevant", "null", "inconclusive")
            },
            "e_median": float(np.median(e)) if e else None,
            "g_pred_p95_over_true": float(np.quantile(ratio, 0.95)) if ratio else None,
        }
    return out


if __name__ == "__main__":
    res = summarise(load())
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
