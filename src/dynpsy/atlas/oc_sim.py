"""Atlas stage 4b-i: operating characteristics of the full pipeline on real masks.

For every development group, the real eligibility masks (which responses exist,
never their values) are filled with simulated data and the whole pipeline runs:
train-only decomposition -> G_pred (Riccati, MCAR) -> test-segment scoring ->
person bootstrap. Groups pool their datasets weighted by eligible persons.

Generators (standardised: sw2 + R = 1, Sb = 0.7, mu = 0):
- ``ar`` cells: AR(1)+level+noise, a in {0.2, 0.5, 0.7}, signal share s in {0.15, 0.5};
- ``slow`` (positive control): a=0.5, s=0.5 plus a slow AR(1) (a_s=0.98) carrying
  30% of the state variance; the scalar frontier is misspecified there.

Output: one JSON line per (cell, group, replicate) in ``OUT/records_<cell>.jsonl``,
appended incrementally; reruns skip completed keys (idempotent resume).
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dynpsy.atlas import pipeline as P
from dynpsy.experiments import h1_empirical_kuczynski as k

OUT = Path("reports/atlas/oc_4b_i")
SB, SLOW_A, SLOW_SHARE = 0.7, 0.98, 0.3
CELLS: dict[str, tuple[float, float, bool]] = {
    f"ar_a{a}_s{s}": (a, s, False) for a in (0.2, 0.5, 0.7) for s in (0.15, 0.5)
} | {"slow_a0.5_s0.5": (0.5, 0.5, True)}
BOOT = 2000
RICCATI = 20000


@dataclass
class Mask:
    """Observation structure of one dataset: eligible persons' masks and lengths."""

    dataset_id: str
    obs: np.ndarray  # (persons, T) bool, padded False
    lens: np.ndarray
    test_miss: float


def load_masks(data_dir: Path, specs: tuple[P.GridSpec, ...] = P.DEV) -> dict[str, list[Mask]]:
    """Real masks per group (values are read only to build the missingness mask)."""
    out: dict[str, list[Mask]] = {}
    for spec in specs:
        ser, _ = P.load_series(data_dir / spec.file, spec)
        ids = P.eligible_ids(ser)
        if len(ids) < P.MIN_PERSONS:
            continue
        ys = [ser[i] for i in ids]
        obs = ~np.isnan(P.pad(ys))
        lens = np.array([len(y) for y in ys])
        nm, nd = 0, 0
        for y in ys:
            te = k.segments(len(y), P.SPLIT)[2]
            nm += int(np.isnan(y[te]).sum())
            nd += len(y[te])
        out.setdefault(spec.group, []).append(Mask(spec.dataset_id, obs, lens, nm / nd))
    return out


def simulate(m: Mask, a: float, s: float, slow: bool, rng: np.random.Generator) -> np.ndarray:
    """Simulated series on mask ``m`` (NaN where the real response is missing)."""
    n, tt = m.obs.shape
    sw2, r = s, 1.0 - s
    fast_var = sw2 * (1 - SLOW_SHARE) if slow else sw2
    x = np.empty((n, tt))
    x[:, 0] = rng.normal(0, math.sqrt(fast_var), n)
    e = rng.normal(0, math.sqrt((1 - a * a) * fast_var), (n, tt))
    for t in range(1, tt):
        x[:, t] = a * x[:, t - 1] + e[:, t]
    if slow:
        sv = sw2 * SLOW_SHARE
        z = np.empty((n, tt))
        z[:, 0] = rng.normal(0, math.sqrt(sv), n)
        es = rng.normal(0, math.sqrt((1 - SLOW_A**2) * sv), (n, tt))
        for t in range(1, tt):
            z[:, t] = SLOW_A * z[:, t - 1] + es[:, t]
        x = x + z
    y = rng.normal(0, math.sqrt(SB), n)[:, None] + x + rng.normal(0, math.sqrt(r), (n, tt))
    return np.where(m.obs, y, np.nan)


def run_group(masks: list[Mask], cell: str, rep: int, seed: int) -> dict[str, object]:
    """One replicate of the full pipeline for one group."""
    a, s, slow = CELLS[cell]
    rng = np.random.default_rng(seed)
    gains, preds, w, valid = [], [], [], True
    for m in masks:
        ys = simulate(m, a, s, slow, rng)
        p = P.predict_params(ys, m.lens)
        if not k.valid(p):
            valid = False
            break
        g_pred = k.theory_gain(p, m.test_miss, RICCATI, seed)
        gains.append(P.person_gain(ys, m.lens, p))
        preds.append(g_pred)
        w.append(len(m.lens))
    rec: dict[str, object] = {"cell": cell, "rep": rep, "valid": valid}
    if not valid:
        return rec
    ww = np.array(w, float) / sum(w)
    g_pred = float(np.dot(ww, preds))
    g_obs = float(sum(wi * g.mean() for wi, g in zip(ww, gains, strict=True)))
    bm = np.zeros(BOOT)
    for wi, g in zip(ww, gains, strict=True):
        bm += wi * g[rng.integers(0, len(g), (BOOT, len(g)))].mean(1)
    lo, hi = (float(x) for x in np.quantile(bm, [0.025, 0.975]))
    true_p = {"a": a, "sw2": s, "R": 1 - s}
    g_true = k.theory_gain(true_p, float(np.dot(ww, [m.test_miss for m in masks])), RICCATI, seed)
    rec |= {
        "g_pred": g_pred, "g_obs": g_obs, "lo": lo, "hi": hi, "g_true_scalar": g_true,
        "consistent": bool(lo <= g_pred <= hi or abs(g_obs - g_pred) <= 0.5 * abs(g_pred)),
        "obs_class": (
            "relevant" if lo > P.RELEVANT else "null" if hi < P.RELEVANT else "inconclusive"
        ),
        "pred_class": "relevant" if g_pred >= P.RELEVANT else "below",
    }
    return rec


def main(argv: list[str]) -> None:
    """CLI: ``DATA_DIR REPS [CELL ...]``; appends to records.jsonl, resumes."""
    data, reps = Path(argv[0]), int(argv[1])
    cells = argv[2:] or list(CELLS)
    OUT.mkdir(parents=True, exist_ok=True)
    groups = load_masks(data)
    gnames = sorted(groups)
    for ci, cell in enumerate(cells):
        rec_path = OUT / f"records_{cell}.jsonl"
        done = set()
        if rec_path.exists():
            for line in rec_path.read_text().splitlines():
                r = json.loads(line)
                done.add((r["cell"], r["group"], r["rep"]))
        with rec_path.open("a") as fh:
            for rep in range(reps):
                for gi, g in enumerate(gnames):
                    if (cell, g, rep) in done:
                        continue
                    seed = P.SEED_BASE + 1_000_000 * list(CELLS).index(cell) + 1000 * rep + gi
                    rec = run_group(groups[g], cell, rep, seed) | {"group": g, "seed": seed}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
        print(f"cell {cell} done ({ci + 1}/{len(cells)})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
