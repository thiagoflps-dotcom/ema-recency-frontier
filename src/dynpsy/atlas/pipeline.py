"""Atlas pipeline: pre-registered grids, eligibility and a vectorised H1 scorer.

Grids and eligibility follow reports/atlas/PREREGISTRO_ATLAS_rascunho.md sections 3-4.
The estimator (``decompose``, ``theory_gain``) and the models (AR(1)+level Kalman vs
level-only Bayesian filter) are those of ``h1_empirical_kuczynski``, unchanged;
``forecasts_batch`` is a person-vectorised copy of ``forecasts`` (tested equal).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

from dynpsy.experiments import h1_empirical_kuczynski as k

MIN_OBS, MIN_TRAIN_PAIRS, MIN_TEST_PAIRS, MIN_PERSONS = 30, 15, 5, 40
SPLIT = (0.6, 0.8)
SEED_BASE = 20261205
RELEVANT = 1e-3


@dataclass(frozen=True)
class GridSpec:
    """Pre-registered time grid of one development dataset."""

    dataset_id: str
    file: str
    item: str
    group: str
    grid: str  # "slot" or "order"
    order_key: str = ""  # column for "order"; "" = file order
    max_beep: int = 0  # slot grid: drop rows with beep > max_beep (0 = keep all)


DEV: tuple[GridSpec, ...] = (
    GridSpec("0001", "0001_fried_ts.tsv", "nervous", "fried", "slot"),
    GridSpec("0008", "0008_westhoff_ts.tsv", "depressed", "westhoff", "slot"),
    GridSpec("0011", "0011_kuppens_ts.tsv", "sad", "kuppens", "order"),
    GridSpec("0012", "0012_dejonckheere_ts.tsv", "sad", "kuppens", "slot"),
    GridSpec("0032", "0032_grommisch_ts.tsv", "sad", "kuppens", "order", "counter"),
    GridSpec("0042", "0042_mostajabi_ts.tsv", "sad", "mostajabi", "order", "begin_time_ema"),
    GridSpec("0043", "0043_mostajabi_ts.tsv", "sad", "mostajabi", "order", "begin_time_ema"),
    GridSpec("0044", "0044_mostajabi_ts.tsv", "sad", "mostajabi", "order", "begin_time_ema"),
    GridSpec("0052", "0052_marian_ts.tsv", "depressed", "marian", "slot"),
    GridSpec("0058", "0058_gainey_ts.tsv", "sad", "gainey", "slot"),
    GridSpec("0059", "0059_blanke_ts.tsv", "nervous", "blanke", "slot"),
    GridSpec("0063", "0063_vanwoerkom_ts.tsv", "down", "vanwoerkom", "slot"),
    GridSpec("0071", "0071_scharbert_ts.tsv", "sad", "muenster", "order"),
)

#: Reserve grids, frozen from file structure only (no item values) before predict.
#: 0055 beep 7 and 0062 beep 6 are daily-diary rows where the item is never asked.
#: 0053 has no day/beep; ``counter`` enumerates all prompts (missed ones included).
#: Dartmouth (0004 1/day irregular, 0005 3/week): consecutive responses by day.
RESERVE: tuple[GridSpec, ...] = (
    GridSpec("0004", "0004_wang_ts.tsv", "anxious", "dartmouth", "order", "day"),
    GridSpec("0005", "0005_wang_ts.tsv", "depressed", "dartmouth", "order", "day"),
    GridSpec("0037", "0037_fisher_ts.tsv", "down", "fisher", "slot"),
    GridSpec("0045", "0045_kullar_ts.tsv", "sad", "kullar", "slot"),
    GridSpec("0053", "0053_stevens_ts.tsv", "depressed", "stevens", "order", "counter"),
    GridSpec("0055", "0055_wang_ts.tsv", "sad", "lydonstaley", "slot", max_beep=6),
    GridSpec("0062", "0062_neubauer_ts.tsv", "sad", "neubauer", "slot", max_beep=5),
)
SPLITS: dict[str, tuple[GridSpec, ...]] = {"dev": DEV, "reserve": RESERVE}
#: Groups reported apart from the confirmatory reserve test (temporal extrapolation).
EXTRAPOLATION_GROUPS = ("dartmouth",)


def out_root(split: str) -> Path:
    """Report root for a split."""
    return Path("reports/atlas") if split == "dev" else Path("reports/atlas") / split


def _num(v: str) -> float:
    return math.nan if v in ("NA", "", "NaN") else float(v)


def load_series(path: Path, spec: GridSpec) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Per-person series on the pre-registered grid (NaN = missing) and audit counts.

    Slot grid: index (day - d0) * B + beep - 1, with B the maximum beep index in the
    file and d0 the person's first day; duplicated slots are set missing. Order grid:
    rows sorted (stably) by ``order_key`` within person; rows without a key dropped.
    """
    with path.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    audit = {"rows": len(rows), "dropped_no_index": 0, "duplicated_slots": 0}
    out: dict[str, np.ndarray] = {}
    if spec.grid == "slot":
        if spec.max_beep:
            rows = [r for r in rows if not _num(r["beep"]) > spec.max_beep]
        b = int(max(_num(r["beep"]) for r in rows if not math.isnan(_num(r["beep"]))))
        audit["beeps_per_day"] = b
        per: dict[str, list[tuple[int, int, float]]] = {}
        for r in rows:
            d, bp = _num(r["day"]), _num(r["beep"])
            if math.isnan(d) or math.isnan(bp):
                audit["dropped_no_index"] += 1
                continue
            per.setdefault(r["id"], []).append((int(d), int(bp), _num(r[spec.item])))
        for pid, lst in per.items():
            d0 = min(x[0] for x in lst)
            idx = [(d - d0) * b + bp - 1 for d, bp, _ in lst]
            y = np.full(max(idx) + 1, np.nan)
            seen: dict[int, int] = {}
            for i, (_, _, v) in zip(idx, lst, strict=True):
                seen[i] = seen.get(i, 0) + 1
                y[i] = v
            for i, c in seen.items():
                if c > 1:
                    y[i] = np.nan
                    audit["duplicated_slots"] += 1
            out[pid] = y
        return out, audit
    seq: dict[str, list[tuple[object, int, float]]] = {}
    for j, r in enumerate(rows):
        if spec.order_key:
            key = r[spec.order_key]
            if key in ("NA", ""):
                audit["dropped_no_index"] += 1
                continue
            kv: object = float(key) if spec.order_key in ("counter", "day") else key
        else:
            kv = j
        seq.setdefault(r["id"], []).append((kv, j, _num(r[spec.item])))
    for pid, lst in seq.items():
        out[pid] = np.array([v for *_, v in sorted(lst, key=lambda z: (z[0], z[1]))])
    return out, audit


def eligible_ids(series: dict[str, np.ndarray]) -> list[str]:
    """Persons with >= MIN_OBS valid responses and enough train/test pairs."""
    ids = []
    for pid, y in sorted(series.items()):
        tr, _, te = k.segments(len(y), SPLIT)
        if (
            int((~np.isnan(y)).sum()) >= MIN_OBS
            and k.n_pairs(y[tr]) >= MIN_TRAIN_PAIRS
            and k.n_pairs(y[te]) >= MIN_TEST_PAIRS
        ):
            ids.append(pid)
    return ids


def pad(series: list[np.ndarray]) -> np.ndarray:
    """Stack series into an (n_persons, max_len) array padded with NaN."""
    m = max(len(y) for y in series)
    out = np.full((len(series), m), np.nan)
    for i, y in enumerate(series):
        out[i, : len(y)] = y
    return out


def forecasts_batch(
    ys: np.ndarray, p: dict[str, float], bounds: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian one-step log scores of ``kf`` and ``level`` for every origin t -> t+1.

    With ``bounds=(lo, hi)`` the score is discretized on unit bins of the item scale
    (end bins open), as in the H1 secondary score.

    ``ys`` is (persons, T) with NaN for missing/padding. Returns two (persons, T-1)
    arrays, NaN where y[t+1] is missing. Same recursions as ``k.forecasts``.
    """
    a, sw2, r, g0 = p["a"], p["sw2"], p["R"], p["g0"]
    q = (1 - a * a) * sw2
    n, tt = ys.shape
    md, pdv = np.full(n, p["mu"]), np.full(n, p["Sb"])
    x0, x1 = np.zeros(n), np.full(n, p["mu"])
    p00, p01, p11 = np.full(n, sw2), np.zeros(n), np.full(n, p["Sb"])
    s_kf = np.full((n, tt - 1), np.nan)
    s_lv = np.full((n, tt - 1), np.nan)
    for t in range(tt - 1):
        y = ys[:, t]
        o = ~np.isnan(y)
        yo = np.where(o, y, 0.0)
        kk = pdv / (pdv + g0)
        md = np.where(o, md + kk * (yo - md), md)
        pdv = np.where(o, pdv * (1 - kk), pdv)
        sv = p00 + 2 * p01 + p11 + r
        k0, k1 = (p00 + p01) / sv, (p01 + p11) / sv
        innov = yo - x0 - x1
        hp0, hp1 = p00 + p01, p01 + p11
        x0 = np.where(o, x0 + k0 * innov, x0)
        x1 = np.where(o, x1 + k1 * innov, x1)
        n00, n01, n11 = p00 - k0 * hp0, p01 - k0 * hp1, p11 - k1 * hp1
        p00, p01, p11 = np.where(o, n00, p00), np.where(o, n01, p01), np.where(o, n11, p11)
        lv_m, lv_v = md, pdv + g0
        x0 = a * x0
        p00, p01 = a * a * p00 + q, a * p01
        kf_m, kf_v = x0 + x1, p00 + 2 * p01 + p11 + r
        yn = ys[:, t + 1]
        on = ~np.isnan(yn)
        ynn = np.where(on, yn, 0.0)
        if bounds is None:
            lk = -0.5 * (np.log(2 * np.pi * kf_v) + (ynn - kf_m) ** 2 / kf_v)
            ll = -0.5 * (np.log(2 * np.pi * lv_v) + (ynn - lv_m) ** 2 / lv_v)
        else:
            lk, ll = _disc(ynn, kf_m, kf_v, bounds), _disc(ynn, lv_m, lv_v, bounds)
        s_kf[:, t] = np.where(on, lk, np.nan)
        s_lv[:, t] = np.where(on, ll, np.nan)
    return s_kf, s_lv


def _disc(y: np.ndarray, m: np.ndarray, v: np.ndarray, b: tuple[float, float]) -> np.ndarray:
    """Log probability of the unit bin containing ``y`` under N(m, v); end bins open."""
    s = np.sqrt(v)
    up = np.where(y >= b[1], 1.0, norm.cdf((y + 0.5 - m) / s))
    dn = np.where(y <= b[0], 0.0, norm.cdf((y - 0.5 - m) / s))
    return np.log(np.maximum(up - dn, 1e-12))


def person_gain(
    ys: np.ndarray, lens: np.ndarray, p: dict[str, float],
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Per-person mean log-score gain (kf - level) over test origins (Gaussian or discretized)."""
    s_kf, s_lv = forecasts_batch(ys, p, bounds)
    d = s_kf - s_lv
    starts = np.array([k.segments(int(n), SPLIT)[2].start for n in lens])
    cols = np.arange(d.shape[1])[None, :]
    keep = (cols >= starts[:, None]) & (cols < (lens - 1)[:, None]) & ~np.isnan(d)
    return np.where(keep, d, 0.0).sum(1) / keep.sum(1)


def predict_params(ys: np.ndarray, lens: np.ndarray) -> dict[str, float]:
    """Train-only pooled decomposition (same estimator as H1)."""
    mom = []
    for y, n in zip(ys, lens, strict=True):
        tr, _, _ = k.segments(int(n), SPLIT)
        mom.append(k.person_moments(y[: int(n)][tr]))
    return k.decompose(np.array(mom))


GATE_BOOT, GATE_MAX_INVALID, GATE_MAX_RATIO, GATE_RICCATI = 200, 0.10, 3.0, 3000


def decompose_batch(mom: np.ndarray, idx: np.ndarray) -> dict[str, np.ndarray]:
    """``k.decompose`` (a, sw2, R) for many person resamples at once.

    ``mom`` is (persons, 8) from ``k.person_moments``; ``idx`` is (B, persons) indices.
    """
    m = mom[idx]  # (B, n, 8)
    g_raw = np.stack([m[..., 2 * j].sum(1) / m[..., 2 * j + 1].sum(1) for j in range(3)], 1)
    inv_n = (m[..., 1] / m[..., 7]).sum(1) / m[..., 1].sum(1)
    g = g_raw + g_raw[:, :1] * inv_n[:, None]
    a = sw2 = r = np.zeros(len(idx))
    for _ in range(200):
        with np.errstate(divide="ignore", invalid="ignore"):
            a = g[:, 2] / g[:, 1]
            sw2 = g[:, 1] / a
            r = g[:, 0] - sw2
            ok = (a > 0) & (a < 1)
            lrv = np.where(ok, sw2 * (1 + a) / (1 - a) + r, g[:, 0])
        g = g_raw + lrv[:, None] * inv_n[:, None]
    return {"a": a, "sw2": sw2, "R": r}


def theory_gain_batch(a: np.ndarray, sw2: np.ndarray, r: np.ndarray, miss: float,
                      n: int, seed: int) -> np.ndarray:
    """``k.theory_gain`` for many parameter sets at once (same MCAR draw per seed)."""
    q = (1 - a * a) * sw2
    obs = np.random.default_rng(seed).random(n) >= miss
    pf, acc = sw2.copy(), np.zeros_like(a)
    for t in range(n):
        pp = a * a * pf + q
        pf = pp * r / (pp + r) if obs[t] else pp
        if t >= 200:
            acc += 0.5 * np.log((sw2 + r) / (a * a * pf + q + r))
    return acc / (n - 200)


def applicability_gate(mom: np.ndarray, miss: float, seed: int) -> dict[str, float | bool]:
    """Train-only applicability gate (pre-registration v3, section 4c).

    Person bootstrap of the frozen prediction: passes if at most GATE_MAX_INVALID of
    the resamples are inadmissible and the 97.5% quantile of G_pred over the
    admissible resamples is at most GATE_MAX_RATIO times their median.
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(mom), (GATE_BOOT, len(mom)))
    d = decompose_batch(mom, idx)
    ok = (d["a"] > 0) & (d["a"] < 1) & (d["sw2"] > 0) & (d["R"] > 0)
    inv = 1 - ok.mean()
    if ok.sum() < 10:
        return {"pass": False, "invalid_frac": float(inv), "ratio": float("inf")}
    g = theory_gain_batch(d["a"][ok], d["sw2"][ok], d["R"][ok], miss, GATE_RICCATI, seed)
    med = float(np.median(g))
    ratio = float(np.quantile(g, 0.975) / med) if med > 0 else float("inf")
    return {
        "pass": bool(inv <= GATE_MAX_INVALID and ratio <= GATE_MAX_RATIO),
        "invalid_frac": float(inv), "ratio": ratio, "g_median": med,
        "g_lo": float(np.quantile(g, 0.025)), "g_hi": float(np.quantile(g, 0.975)),
    }


def train_moments(ys: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """Person moments on train segments."""
    return np.array([
        k.person_moments(y[: int(n)][k.segments(int(n), SPLIT)[0]])
        for y, n in zip(ys, lens, strict=True)
    ])
