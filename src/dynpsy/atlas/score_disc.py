"""Atlas secondary score: discretized log score on the item scale (sensitivity).

Same frozen parameters, groups and rules as ``score``; only the scoring rule changes
(unit bins, open end bins, as in the H1 secondary score). Item bounds are the response
format of each item (integer range of the recorded values), fixed here on 2026-12-08,
after the primary score; this analysis is therefore a sensitivity check, not confirmatory.
Writes ``score_disc/results.json`` under each split root; never overwrites.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from dynpsy.atlas import pipeline as P
from dynpsy.atlas import score as S

BOUNDS: dict[str, tuple[float, float]] = {
    "0001": (1, 5), "0008": (0, 100), "0011": (1, 100), "0012": (0, 100), "0032": (0, 100),
    "0042": (0, 100), "0043": (0, 100), "0044": (0, 100), "0052": (1, 4), "0059": (0, 6),
    "0063": (1, 7), "0071": (1, 6), "0005": (0, 3), "0037": (0, 100), "0045": (1, 7),
    "0053": (0, 100), "0055": (1, 100), "0062": (1, 7),
}


def dataset_gains_disc(data: Path, rec: dict[str, Any], split: str = "dev") -> np.ndarray:
    """Per-person mean discretized test gain for one estimable dataset."""
    spec = next(s for s in P.SPLITS[split] if s.dataset_id == rec["dataset_id"])
    ser, _ = P.load_series(data / spec.file, spec)
    ys = [ser[i] for i in rec["ids"]]
    lens = np.array([len(y) for y in ys])
    assert lens.tolist() == rec["lens"], "grid differs from predict"
    return P.person_gain(P.pad(ys), lens, rec["params"], BOUNDS[rec["dataset_id"]])


def main(argv: list[str]) -> None:
    """CLI: ``DATA_DIR [dev | reserve H1_MIN H2_MIN]``."""
    data, split = Path(argv[0]), (argv[1] if len(argv) > 1 else "dev")
    th = (int(argv[2]), int(argv[3])) if split != "dev" else (6, 6)
    out = P.out_root(split) / "score_disc"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "results.json"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")
    S.dataset_gains = dataset_gains_disc
    res = {"secondary_discretized": S.score(data, split=split, thresholds=th),
           "bounds": BOUNDS, "status": "completed"}
    target.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
