"""H2 (article 2): sampling-frequency test on openESM 0024 (Hasselhorn et al., 2021, Study 1).

Design (randomized crossover, 7 days at 9 prompts/day and 7 days at 3 prompts/day; the 3/day prompts are
at the clock times of 9/day prompts Q1, Q5, Q9 and use the same questionnaire forms). Every week is put on
a common grid of 9 slots/day (63 slots); a 3/day week is observed only at slots 0, 4, 8.

Generators (nested; clock time in 9/day slots; the night step = 1 + tau slots):
- ``ar1slot``      AR(1)+noise+static level, night = 1 slot (the article-1 model);
- ``ar1clock``     same, with a night gap tau;
- ``twoscale``     slow AR + fast AR + noise + static level, night gap tau;
- ``twoscale_drift`` twoscale + random-walk level (variance q per night).

Stages: ``predict`` uses ONLY the 9/day week of calibration persons (parameters) plus the missingness masks
of the target designs (no outcome values); ``score`` reads the frozen prediction and scores
Test A (9/day week of validation persons, subsampled at Q1/Q5/Q9) and Test B (real 3/day week, all persons).
"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

SLOTS = 9
DAYS = 7
T = SLOTS * DAYS
SUB = (0, 4, 8)
ITEMS = ("good", "well", "pleased", "happy")
MODELS = ("ar1slot", "ar1clock", "twoscale", "twoscale_drift")
OUT = Path("reports/h2_hasselhorn")


@dataclass(frozen=True)
class H2Design:
    """Frozen analysis design."""

    items: tuple[str, ...] = ITEMS
    burn_days: int = 2
    min_scored: int = 5
    min_obs_calib: int = 20
    calib_frac: float = 0.5
    sim_reps: int = 200
    boot: int = 2000
    param_boot: int = 50
    min_relevant_gain: float = 1e-3
    rel_tolerance: float = 0.5
    seed: int = 20261210


# ---------------------------------------------------------------- data


def _num(v: str) -> float:
    return math.nan if v in ("NA", "") else float(v)


def load(path: Path, items: tuple[str, ...] = ITEMS) -> dict[str, dict[str, Any]]:
    """Per person: order ('3-9'/'9-3') and two 63-slot grids ('w9', 'w3') of the item mean (NaN = missing).

    Beep position = row order within (id, day); a day is used only when its row count equals the scheduled
    number of prompts (3 or 9), else the whole day is set missing (no beep information in openESM 0024).
    """
    rows = list(csv.DictReader(path.open(), delimiter="\t"))
    per: dict[str, dict[int, list[float]]] = {}
    order: dict[str, str] = {}
    for r in rows:
        vals = [_num(r[i]) for i in items]
        v = float(np.mean(vals)) if not any(math.isnan(x) for x in vals) else math.nan
        per.setdefault(r["id"], {}).setdefault(int(float(r["day"])), []).append(v)
        order[r["id"]] = r["treatment"]
    out = {}
    for pid, days in per.items():
        g = {"w9": np.full(T, np.nan), "w3": np.full(T, np.nan)}
        for day, vals in days.items():
            week = 1 if day <= 7 else 2
            freq = 3 if (order[pid] == "3-9") == (week == 1) else 9
            key = "w3" if freq == 3 else "w9"
            if len(vals) != freq:
                continue
            d0 = ((day - 1) % 7) * SLOTS
            pos = SUB if freq == 3 else tuple(range(SLOTS))
            for p, v in zip(pos, vals):
                g[key][d0 + p] = v
        out[pid] = {"order": order[pid], **g}
    return out


def subsample(y: np.ndarray) -> np.ndarray:
    """Keep only slots Q1, Q5, Q9 of each day."""
    z = np.full_like(y, np.nan)
    keep = np.isin(np.arange(y.shape[-1]) % SLOTS, SUB)
    z[..., keep] = y[..., keep]
    return z


def split(ids: list[str], data: dict[str, dict[str, Any]], frac: float, seed: int) -> tuple[list[str], list[str]]:
    """Calibration/validation persons, stratified by order."""
    rng = np.random.default_rng(seed)
    cal, val = [], []
    for o in ("3-9", "9-3"):
        s = sorted(i for i in ids if data[i]["order"] == o)
        rng.shuffle(s)
        k = int(round(frac * len(s)))
        cal += s[:k]
        val += s[k:]
    return sorted(cal), sorted(val)


# ---------------------------------------------------------------- model


def unpack(th: np.ndarray, model: str) -> dict[str, float]:
    """Unconstrained vector -> parameters (fixed ones set by the model)."""
    p = {"rho_s": 1 / (1 + math.exp(-th[0])), "rho_f": 1 / (1 + math.exp(-th[1])),
         "v_s": math.exp(th[2]), "v_f": math.exp(th[3]), "R": math.exp(th[4]), "Sb": math.exp(th[5]),
         "tau": math.exp(th[6]), "q": math.exp(th[7]), "mu": float(th[8])}
    if model in ("ar1slot", "ar1clock", "ar1clock_drift"):
        p["v_s"], p["rho_s"] = 0.0, 0.0
    if model == "ar1slot":
        p["tau"] = 0.0
    if not model.endswith("_drift"):
        p["q"] = 0.0
    return p


N_FREE = {"ar1slot": 5, "ar1clock": 6, "ar1clock_drift": 7, "twoscale": 8, "twoscale_drift": 9}


def _step(p: dict[str, float], night: bool) -> tuple[np.ndarray, np.ndarray]:
    g = 1.0 + p["tau"] if night else 1.0
    a1, a2 = p["rho_s"] ** g, p["rho_f"] ** g
    f = np.diag([1.0, a1, a2])
    q = np.diag([p["q"] if night else 0.0, p["v_s"] * (1 - a1 * a1), p["v_f"] * (1 - a2 * a2)])
    return f, q


def kalman(y: np.ndarray, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray, float]:
    """Batch Kalman over persons (rows of y, NaN = missing).

    Returns one-step predictive mean/variance of y[:, t] given y[:, <t] and the Gaussian negative log-lik.
    """
    n, t_len = y.shape
    h = np.ones(3)
    x = np.tile(np.array([p["mu"], 0.0, 0.0]), (n, 1))
    pm = np.tile(np.diag([p["Sb"], p["v_s"], p["v_f"]]), (n, 1, 1))
    fd, qd = _step(p, False)
    fn, qn = _step(p, True)
    m_out, v_out = np.empty((n, t_len)), np.empty((n, t_len))
    nll = 0.0
    for t in range(t_len):
        if t:
            f, q = (fn, qn) if t % SLOTS == 0 else (fd, qd)
            x = x @ f.T
            pm = f @ pm @ f.T + q
        ph = pm @ h
        s = ph @ h + p["R"]
        m = x @ h
        m_out[:, t], v_out[:, t] = m, s
        o = ~np.isnan(y[:, t])
        if o.any():
            e = y[o, t] - m[o]
            nll += 0.5 * float(np.sum(np.log(2 * np.pi * s[o]) + e * e / s[o]))
            k = ph[o] / s[o, None]
            x[o] += k * e[:, None]
            pm[o] -= k[:, :, None] * ph[o][:, None, :]
    return m_out, v_out, nll


def level_filter(y: np.ndarray, p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Comparator A: Bayesian static person level + white noise (its own parameters mu, Sb, g0)."""
    g0 = p["g0"]
    n, t_len = y.shape
    md, pd_ = np.full(n, p["mu"]), np.full(n, p["Sb"])
    m_out, v_out = np.empty((n, t_len)), np.empty((n, t_len))
    for t in range(t_len):
        m_out[:, t], v_out[:, t] = md, pd_ + g0
        o = ~np.isnan(y[:, t])
        k = pd_[o] / (pd_[o] + g0)
        md[o] += k * (y[o, t] - md[o])
        pd_[o] *= 1 - k
    return m_out, v_out


def fit_level(y: np.ndarray) -> dict[str, float]:
    """Gaussian ML of the comparator (static level ~ N(mu, Sb), white noise g0), fitted once and shared."""
    def obj(z: np.ndarray) -> float:
        p = {"mu": float(z[0]), "Sb": math.exp(z[1]), "g0": math.exp(z[2])}
        m, v = level_filter(y, p)
        o = ~np.isnan(y)
        return float(0.5 * np.sum((np.log(2 * np.pi * v) + (y - m) ** 2 / v)[o]))
    v0 = float(np.nanvar(y))
    r = minimize(obj, np.array([float(np.nanmean(y)), math.log(v0 / 2), math.log(v0 / 2)]), method="Nelder-Mead",
                 options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-5})
    return {"mu": float(r.x[0]), "Sb": math.exp(r.x[1]), "g0": math.exp(r.x[2]), "nll": float(r.fun)}


def fit(y: np.ndarray, model: str, th0: np.ndarray | None = None) -> dict[str, Any]:
    """Pooled Gaussian ML (Nelder-Mead on the free parameters)."""
    mu0 = float(np.nanmean(y))
    v0 = float(np.nanvar(y))
    full = np.array([2.0, 0.5, math.log(v0 / 8), math.log(v0 / 4), math.log(v0 / 4), math.log(v0 / 3),
                     math.log(3.0), math.log(v0 / 100), mu0]) if th0 is None else th0.copy()
    free = {"ar1slot": [1, 3, 4, 5, 8], "ar1clock": [1, 3, 4, 5, 6, 8],
            "ar1clock_drift": [1, 3, 4, 5, 6, 7, 8],
            "twoscale": [0, 1, 2, 3, 4, 5, 6, 8], "twoscale_drift": list(range(9))}[model]

    def obj(z: np.ndarray) -> float:
        th = full.copy()
        th[free] = z
        if not np.all(np.abs(th[:8]) < 30):
            return 1e12
        return kalman(y, unpack(th, model))[2]

    best = None
    for start in range(2):
        z0 = full[free] if start == 0 else full[free] + np.random.default_rng(7).normal(0, 0.3, len(free))
        r = minimize(obj, z0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4,
                                                               "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    th = full.copy()
    th[free] = best.x
    return {"model": model, "nll": float(best.fun), "aic": float(2 * best.fun + 2 * N_FREE[model]),
            "params": unpack(th, model), "theta": th.tolist(), "converged": bool(best.success)}


def simulate(p: dict[str, float], n: int, rng: np.random.Generator) -> np.ndarray:
    """n persons x 63 slots from the generator (level ~ N(mu, Sb))."""
    y = np.empty((n, T))
    mu = rng.normal(p["mu"], math.sqrt(p["Sb"]), n)
    s = rng.normal(0, math.sqrt(p["v_s"]), n) if p["v_s"] > 0 else np.zeros(n)
    f = rng.normal(0, math.sqrt(p["v_f"]), n)
    for t in range(T):
        if t:
            night = t % SLOTS == 0
            g = 1.0 + p["tau"] if night else 1.0
            a1, a2 = p["rho_s"] ** g, p["rho_f"] ** g
            if p["v_s"] > 0:
                s = a1 * s + rng.normal(0, math.sqrt(p["v_s"] * (1 - a1 * a1)), n)
            f = a2 * f + rng.normal(0, math.sqrt(p["v_f"] * (1 - a2 * a2)), n)
            if night and p["q"] > 0:
                mu = mu + rng.normal(0, math.sqrt(p["q"]), n)
        y[:, t] = mu + s + f + rng.normal(0, math.sqrt(p["R"]), n)
    return y


# ---------------------------------------------------------------- gain


def person_gains(y: np.ndarray, p: dict[str, float], lev: dict[str, float], d: H2Design) -> np.ndarray:
    """Per-person mean Gaussian log-score gain of the model's Kalman over the level comparator (NaN if too few)."""
    mk, vk, _ = kalman(y, p)
    ml, vl = level_filter(y, lev)
    lk = -0.5 * (np.log(2 * np.pi * vk) + (y - mk) ** 2 / vk)
    ll = -0.5 * (np.log(2 * np.pi * vl) + (y - ml) ** 2 / vl)
    sc = ~np.isnan(y)
    sc[:, : d.burn_days * SLOTS] = False
    g = np.where(sc, lk - ll, 0.0).sum(1)
    k = sc.sum(1)
    return np.where(k >= d.min_scored, g / np.maximum(k, 1), np.nan)


def predicted_gain(p: dict[str, float], lev: dict[str, float], masks: np.ndarray, d: H2Design, seed: int) -> float:
    """Expected population gain under the generator, with the target design's real missingness masks."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(d.sim_reps):
        y = simulate(p, masks.shape[0], rng)
        y[~masks] = np.nan
        vals.append(np.nanmean(person_gains(y, p, lev, d)))
    return float(np.mean(vals))


def eligible(y: np.ndarray, d: H2Design) -> np.ndarray:
    """Rows with at least ``min_scored`` observed points after burn-in."""
    return (~np.isnan(y[:, d.burn_days * SLOTS:])).sum(1) >= d.min_scored


# ---------------------------------------------------------------- stages


def stage_predict(path: Path, d: H2Design) -> dict[str, Any]:
    """Fit all generators on calibration persons' 9/day week; freeze predicted gains for Tests A and B."""
    data = load(path, d.items)
    ids = sorted(i for i in data if (~np.isnan(data[i]["w9"])).sum() >= d.min_obs_calib)
    cal, val = split(ids, data, d.calib_frac, d.seed)
    y_cal = np.array([data[i]["w9"] for i in cal])
    a_rows = np.array([subsample(data[i]["w9"]) for i in val])
    a_ok = eligible(a_rows, d)
    ids_a = [i for i, ok in zip(val, a_ok) if ok]
    b_all = np.array([data[i]["w3"] for i in sorted(data)])
    b_ok = eligible(b_all, d)
    ids_b = [i for i, ok in zip(sorted(data), b_ok) if ok]
    mask_a = ~np.isnan(a_rows[a_ok])
    mask_b = ~np.isnan(b_all[b_ok])
    res: dict[str, Any] = {"design": asdict(d), "ids_cal": cal, "ids_A": ids_a, "ids_B": ids_b, "models": {}}
    lev = fit_level(y_cal)
    res["level"] = lev
    rng = np.random.default_rng(d.seed)
    th_prev = None
    for k, m in enumerate(MODELS):
        f = fit(y_cal, m, th_prev if m == "twoscale_drift" else None)
        if m == "twoscale":
            th_prev = np.array(f["theta"])
        p = f["params"]
        pa = predicted_gain(p, lev, mask_a, d, d.seed + 10 * k + 1)
        pb = predicted_gain(p, lev, mask_b, d, d.seed + 10 * k + 2)
        boot_a, boot_b = [], []
        for b in range(d.param_boot):  # parameter uncertainty: refit on persons resampled
            yb = y_cal[rng.integers(0, len(cal), len(cal))]
            fb = fit(yb, m, np.array(f["theta"]))
            lb = fit_level(yb)
            dd = H2Design(**{**asdict(d), "sim_reps": 20})
            boot_a.append(predicted_gain(fb["params"], lb, mask_a, dd, d.seed + 1000 + b))
            boot_b.append(predicted_gain(fb["params"], lb, mask_b, dd, d.seed + 5000 + b))
        res["models"][m] = {**f, "pred_A": pa, "pred_B": pb,
                            "pred_A_ci": np.quantile(boot_a, [0.025, 0.975]).tolist(),
                            "pred_B_ci": np.quantile(boot_b, [0.025, 0.975]).tolist()}
        print(m, json.dumps({kk: res["models"][m][kk] for kk in ("aic", "pred_A", "pred_B")}), flush=True)
    res["decision_rule"] = ("consistent if |obs-pred| <= max(min_relevant_gain, rel_tolerance*|pred|); obs = mean "
                            "over persons of the model's Kalman-vs-level Gaussian log-score gain, scored after "
                            "burn-in, with the frozen calibration parameters")
    return res


def stage_score(path: Path, pred: dict[str, Any]) -> dict[str, Any]:
    """Score frozen parameters on Test A and Test B; bootstrap over persons."""
    d = H2Design(**{k: tuple(v) if k == "items" else v for k, v in pred["design"].items()})
    data = load(path, d.items)
    ya = np.array([subsample(data[i]["w9"]) for i in pred["ids_A"]])
    yb = np.array([data[i]["w3"] for i in pred["ids_B"]])
    yb_val = np.array([data[i]["w3"] for i in pred["ids_B"] if i not in set(pred["ids_cal"])])
    rng = np.random.default_rng(d.seed + 99)
    res: dict[str, Any] = {"tests": {}, "contrasts": {}}
    for test, y in (("A", ya), ("B_val", yb_val), ("B_all", yb)):
        gains = {m: person_gains(y, pred["models"][m]["params"], pred["level"], d) for m in MODELS}
        res["contrasts"][test] = {}
        for name, (hi, lo) in {"D2_clock_minus_slot": ("ar1clock", "ar1slot"),
                               "D1_drift_minus_clock": ("twoscale_drift", "ar1clock"),
                               "drift_minus_twoscale": ("twoscale_drift", "twoscale"),
                               "G_clock_vs_level": ("ar1clock", None)}.items():
            diff = gains[hi] - gains[lo] if lo else gains[hi].copy()
            diff = diff[~np.isnan(diff)]
            bm = diff[rng.integers(0, len(diff), (d.boot, len(diff)))].mean(1)
            lb = float(np.quantile(bm, 0.05))
            res["contrasts"][test][name] = {"mean": float(diff.mean()), "lb95_one_sided": lb,
                                            "supported": bool(lb > 0), "n": int(len(diff))}
        idx = rng.integers(0, len(y), (d.boot, len(y)))
        out = {}
        for m in MODELS:
            p = pred["models"][m]["params"]
            g = person_gains(y, p, pred["level"], d)
            mk, vk, nll = kalman(y, p)
            sc = ~np.isnan(y)
            sc[:, : d.burn_days * SLOTS] = False
            lk = np.where(sc, -0.5 * (np.log(2 * np.pi * vk) + (y - mk) ** 2 / np.where(sc, vk, 1)), 0).sum(1)
            obs = float(np.nanmean(g))
            pg = pred["models"][m]["pred_A" if test == "A" else "pred_B"]
            tol = max(d.min_relevant_gain, d.rel_tolerance * abs(pg))
            bm = np.nanmean(g[idx], axis=1)
            out[m] = {"obs": obs, "obs_ci": np.quantile(bm, [0.025, 0.975]).tolist(), "pred": pg,
                      "consistent": bool(abs(obs - pg) <= tol), "tolerance": tol,
                      "logscore_per_point": float(lk.sum() / sc.sum()), "n": int(np.sum(~np.isnan(g)))}
        res["tests"][test] = out
    c = res["contrasts"]["A"]
    p1 = c["D2_clock_minus_slot"]["supported"] and c["G_clock_vs_level"]["supported"]
    res["verdict"] = {"P1_primary": p1, "P2_secondary": c["D1_drift_minus_clock"]["supported"],
                      "multiscale_supported": p1 and c["D1_drift_minus_clock"]["supported"]}
    return res


def main(argv: list[str]) -> None:
    """CLI: ``predict DATA`` | ``score DATA``; never overwrites completed outputs."""
    stage, path = argv[0], Path(argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    tgt = OUT / ("prediction.json" if stage == "predict" else "results.json")
    if tgt.exists():
        raise SystemExit(f"{tgt} exists; refusing to overwrite")
    (OUT / f"{stage}.status").write_text("running")
    if stage == "predict":
        out = stage_predict(path, H2Design())
    else:
        out = stage_score(path, json.loads((OUT / "prediction.json").read_text()))
    out["status"] = "completed"
    tgt.write_text(json.dumps(out, indent=1, default=float))
    (OUT / f"{stage}.status").write_text("completed")


if __name__ == "__main__":
    main(sys.argv[1:])
