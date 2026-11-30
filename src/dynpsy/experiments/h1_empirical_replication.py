"""H1 empirical frontier: pre-registered replication on openESM 0006 (Rowland) and 0060 (Beck).

Same estimator, models, scores and decision rule as ``h1_empirical_kuczynski``;
only the time grid and the eligibility thresholds are dataset specific (fixed here,
before any test-segment value is scored).

- 0006 Rowland: ``depressed`` 0-100, 6 beeps/day x 40 days; step = beep slot
  (index (day-1)*6 + beep-1); the overnight transition counts as one step.
- 0060 Beck: ``sad`` 1-5 (BFI-2 item), irregular signal-contingent surveys without
  beep index; step = consecutive completed survey ordered by date, hour, minute.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from dynpsy.experiments import h1_empirical_kuczynski as k

OUT = Path("reports/h1_empirical_replication")

DESIGNS = {
    "0006_rowland": replace(
        k.EmpDesign(), target="depressed", min_days=120, min_train_pairs=40,
        min_test_pairs=15, y_min=0, y_max=100, seed=20261130,
    ),
    "0060_beck": replace(
        k.EmpDesign(), target="sad", min_days=30, min_train_pairs=10,
        min_test_pairs=5, y_min=1, y_max=5, seed=20261131,
    ),
}


def _val(v: str) -> float:
    return math.nan if v in ("NA", "") else float(v)


def load_series(path: Path, key: str) -> dict[str, np.ndarray]:
    """Per-person series on the dataset's pre-registered step grid (NaN = missing)."""
    rows = list(csv.DictReader(path.open(), delimiter="\t"))
    tgt = DESIGNS[key].target
    out: dict[str, list] = {}
    if key == "0006_rowland":
        per: dict[str, dict[int, float]] = {}
        for r in rows:
            if r["day"] in ("NA", "") or r["beep"] in ("NA", ""):
                continue
            i = (int(float(r["day"])) - 1) * 6 + int(float(r["beep"])) - 1
            per.setdefault(r["id"], {})[i] = _val(r[tgt])
        res = {}
        for pid, d in per.items():
            y = np.full(max(d) + 1, np.nan)
            for i, v in d.items():
                y[i] = v
            res[pid] = y
        return res
    for r in rows:
        t = (r["date"], int(float(r["hour"])), int(float(r["minute"])))
        out.setdefault(r["id"], []).append((t, _val(r[tgt])))
    return {pid: np.array([v for _, v in sorted(lst, key=lambda z: z[0])]) for pid, lst in out.items()}


def main(argv: list[str]) -> None:
    """CLI: ``predict KEY DATA`` or ``score KEY DATA``; never overwrites outputs."""
    stage, key, data = argv[0], argv[1], Path(argv[2])
    d = DESIGNS[key]
    out_dir = OUT / key
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / ("prediction.json" if stage == "predict" else "results.json")
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    k.load_series = lambda _p, _t: load_series(data, key)  # same pipeline, new grid
    if stage == "predict":
        res = k.stage_predict(data, d)
    else:
        res = k.stage_score(data, json.loads((out_dir / "prediction.json").read_text()))
    res["dataset"] = key
    res["status"] = "completed"
    target.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
