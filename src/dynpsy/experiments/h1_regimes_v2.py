# ruff: noqa: B023  (closures are called immediately inside the loop)
"""H1 v2: persistence x level heterogeneity (corrects the v1 confound).

The v1 campaign (``h1_regimes``, commit a80d141) drew ``u`` and ``c`` once per
trajectory, so each trajectory had its own fixed point ``(I-M)^-1 (B u + E c)``.
An adversarial review showed that the window gain came from estimating that
per-trajectory level, and that the v1 R3 regime confounded lower persistence
with lower level heterogeneity. v1 results are preserved unchanged; this module
replaces their interpretation.

Design (frozen in ``H1v2Design`` before the run; all values synthetic):

* 2x2 factorial: ``persistence`` in {``high`` (SYN-001 M), ``low`` (diagonal
  halved)} x ``level`` in {``individual`` (u, c drawn per trajectory, as v1),
  ``fixed`` (u, c at the midpoint of their ranges for every trajectory)},
  swept over process-noise std (D05 OPEN: results are conditional).
* Fixed points matched across persistence: for each trajectory the low-
  persistence drive is ``d_L = (I - M_L) x*`` with ``x* = (I - M_H)^-1 d_H``, so
  both regimes share the same (untruncated) level distribution. ``x_0 = x*``
  removes transients.
* Within-trajectory stationary variance matched: the low-persistence noise
  variances ``q_L`` solve ``diag(Sigma_L(q_L)) = diag(Sigma_H(sigma^2 I))`` for
  the linear-Gaussian recursion (exact before truncation; the realised variance
  and the realised ordinal ICC are measured and reported per cell).
* ``signal = obs`` (ordinal, MCAR) in ``partial`` cells; ``signal = state`` in
  ``oracle`` cells (ceiling per condition).
* Feature sets: ``inst``, ``mean7``, ``mean21``, ``win21``, ``shuf21`` (lags
  1..20 permuted, ``y_t`` kept in place), ``ewma0.1``, ``ewma0.3``, ``cummean``
  (expanding mean of all past observations: individual-intercept estimator),
  ``inst+cummean``. The key persistence contrast is ``inst+cummean`` vs
  ``cummean``: does recency add anything beyond the individual level?
* Seeds are shared across cells on purpose (paired contrasts across
  conditions); train/test seed ranges are disjoint. The bootstrap resamples test
  trajectories only (training-set variance not included; stated limitation).

Classification of outputs: facts of the simulation; no clinical claim.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dynpsy.experiments.g3_gain_simulation import (
    MissingnessSpec,
    sample_battery_observations,
    truncated_normal_step,
)
from dynpsy.experiments.h1_regimes import N_CHANNELS, OrderedLogit, _bootstrap, lowpersist_m
from dynpsy.experiments.synthetic_design import SYN_001_B, SYN_001_E, SYN_001_M
from dynpsy.m2.types import STATE_DIM
from dynpsy.observation.fixtures import SYN_OBS_BATTERY_5D

FEATURE_SETS: tuple[str, ...] = (
    "inst",
    "mean7",
    "mean21",
    "win21",
    "shuf21",
    "ewma0.1",
    "ewma0.3",
    "cummean",
    "inst+cummean",
)


@dataclass(frozen=True)
class H1v2Design:
    """Frozen design of the H1 v2 campaign (chosen before the run)."""

    horizon_days: int = 120
    first_origin: int = 21
    horizons: tuple[int, ...] = (1, 7)
    n_train: int = 200
    n_test: int = 200
    train_seed_base: int = 7_100_000
    test_seed_base: int = 7_200_000
    shuffle_seed: int = 7_300_000
    bootstrap_seed: int = 7_400_000
    bootstrap_resamples: int = 2000
    l2: float = 1.0
    u_high: float = 0.20
    c_low: float = 0.20
    c_high: float = 0.60
    lowpersist_diag_factor: float = 0.5
    noise_grid: tuple[float, ...] = (0.01, 0.03, 0.06)
    missing_rate: float = 0.10
    oracle_noise: float = 0.03

    def all_cells(self) -> tuple[tuple[str, str, str, float], ...]:
        """Cells ``(signal, persistence, level, noise_std)`` in run order."""
        cells = [
            ("partial", p, lv, s)
            for p in ("high", "low")
            for lv in ("individual", "fixed")
            for s in self.noise_grid
        ]
        cells += [
            ("oracle", p, lv, self.oracle_noise)
            for p in ("high", "low")
            for lv in ("individual", "fixed")
        ]
        return tuple(cells)


def _variance_map(m: np.ndarray, n_terms: int = 400) -> np.ndarray:
    """``A`` with ``diag(Sigma) = A q`` for ``x' = M x + w``, ``w ~ N(0, diag(q))``."""
    a = np.zeros((STATE_DIM, STATE_DIM))
    power = np.eye(STATE_DIM)
    for _ in range(n_terms):
        a += power**2
        power = power @ m
    return a


def matched_low_noise_std(noise_std: float, factor: float) -> np.ndarray:
    """Low-persistence per-domain noise std matching the high-persistence stationary variance."""
    m_h = np.asarray(SYN_001_M)
    m_l = np.asarray(lowpersist_m(factor))
    target = _variance_map(m_h) @ np.full(STATE_DIM, noise_std**2)
    q_l = np.linalg.solve(_variance_map(m_l), target)
    if np.any(q_l < 0):
        raise ValueError("no non-negative noise variance matches the target")
    return np.sqrt(q_l)


def simulate_case_v2(
    persistence: str, level: str, design: H1v2Design, noise_std: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one trajectory; returns ``(states, obs)`` with ``obs`` NaN where withheld."""
    rng = np.random.default_rng(seed)
    n = design.horizon_days
    if level == "individual":
        u = rng.uniform(0.0, design.u_high, 3)
        c = rng.uniform(design.c_low, design.c_high, 3)
    elif level == "fixed":
        rng.uniform(size=6)  # keep the downstream random stream aligned with "individual"
        u = np.full(3, design.u_high / 2)
        c = np.full(3, (design.c_low + design.c_high) / 2)
    else:
        raise ValueError(level)
    m_h = np.asarray(SYN_001_M)
    d_h = np.asarray(SYN_001_B) @ u + np.asarray(SYN_001_E) @ c
    x_star = np.linalg.solve(np.eye(STATE_DIM) - m_h, d_h)
    if persistence == "high":
        m, drive, std = m_h, d_h, np.full(STATE_DIM, noise_std)
    elif persistence == "low":
        m = np.asarray(lowpersist_m(design.lowpersist_diag_factor))
        drive = (np.eye(STATE_DIM) - m) @ x_star
        std = matched_low_noise_std(noise_std, design.lowpersist_diag_factor)
    else:
        raise ValueError(persistence)
    states = np.empty((n + 1, STATE_DIM))
    states[0] = np.clip(x_star, 0.0, 1.0)
    for t in range(n):
        states[t + 1] = truncated_normal_step(m @ states[t] + drive, std, rng)
    contexts = tuple(tuple(float(v) for v in c) for _ in range(n + 1))
    rows = sample_battery_observations(
        SYN_OBS_BATTERY_5D,
        tuple(tuple(float(v) for v in s) for s in states),
        contexts,
        MissingnessSpec(design.missing_rate),
        rng,
    )
    obs = np.array([[np.nan if v is None else float(v) for v in r] for r in rows])
    return states, obs


def _ewma(signal: np.ndarray, alpha: float) -> np.ndarray:
    """Causal EWMA per channel; missing values carry the previous estimate (NaN before first)."""
    out = np.full_like(signal, np.nan)
    cur = np.full(signal.shape[1], np.nan)
    for t in range(signal.shape[0]):
        y = signal[t]
        obs = ~np.isnan(y)
        first = obs & np.isnan(cur)
        cur = np.where(first, y, cur)
        upd = obs & ~first
        cur = np.where(upd, cur + alpha * (y - cur), cur)
        out[t] = cur
    return out


def _cummean(signal: np.ndarray) -> np.ndarray:
    """Causal expanding mean per channel over observed values (NaN before first)."""
    present = ~np.isnan(signal)
    total = np.cumsum(np.where(present, signal, 0.0), axis=0)
    count = np.cumsum(present, axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _enc(values: np.ndarray) -> np.ndarray:
    """Values (0 where missing) plus missing flags."""
    miss = np.isnan(values)
    return np.hstack([np.where(miss, 0.0, values), miss.astype(float)])


def _window_mean(signal: np.ndarray, origins: np.ndarray, k: int) -> np.ndarray:
    block = signal[origins[:, None] - np.arange(k)[None, :]]
    present = ~np.isnan(block)
    count = present.sum(axis=1)
    total = np.where(present, block, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def build_features_v2(
    name: str, signal: np.ndarray, origins: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Features of one set at the given origins; uses only ``signal[: t + 1]`` for origin ``t``."""
    if name == "inst":
        return _enc(signal[origins])
    if name in ("mean7", "mean21"):
        return _enc(_window_mean(signal, origins, int(name[4:])))
    if name in ("win21", "shuf21"):
        k = 21
        block = signal[origins[:, None] - np.arange(k)[None, :]]
        if name == "shuf21":
            perm = np.argsort(rng.random((block.shape[0], k - 1)), axis=1) + 1
            perm = np.hstack([np.zeros((block.shape[0], 1), dtype=int), perm])
            block = np.take_along_axis(block, perm[:, :, None], axis=1)
        return _enc(block.reshape(block.shape[0], -1))
    if name.startswith("ewma"):
        return _enc(_ewma(signal, float(name[4:]))[origins])
    if name == "cummean":
        return _enc(_cummean(signal)[origins])
    if name == "inst+cummean":
        return np.hstack([_enc(signal[origins]), _enc(_cummean(signal)[origins])])
    raise ValueError(f"unknown feature set {name!r}")


def ordinal_icc(obs: list[np.ndarray]) -> list[float]:
    """One-way ICC(1) of the observed ordinal values per channel across trajectories."""
    out = []
    for ch in range(N_CHANNELS):
        groups = [o[~np.isnan(o[:, ch]), ch] for o in obs]
        means = np.array([g.mean() for g in groups])
        within = np.mean([g.var(ddof=1) for g in groups])
        n_bar = np.mean([len(g) for g in groups])
        between = means.var(ddof=1) - within / n_bar
        out.append(float(max(between, 0.0) / (max(between, 0.0) + within)))
    return out


def evaluate_cell_v2(
    signal_kind: str, persistence: str, level: str, noise_std: float, design: H1v2Design
) -> dict[str, Any]:
    """Simulate, fit every feature set per channel, score on test trajectories."""

    def sim(base: int, count: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [
            simulate_case_v2(persistence, level, design, noise_std, base + i) for i in range(count)
        ]

    train, test = (
        sim(design.train_seed_base, design.n_train),
        sim(design.test_seed_base, design.n_test),
    )
    pick = (lambda s, o: s) if signal_kind == "oracle" else (lambda s, o: o)
    out: dict[str, Any] = {
        "signal": signal_kind,
        "persistence": persistence,
        "level": level,
        "noise_std": noise_std,
        "ordinal_icc": ordinal_icc([o for _, o in test]),
        "within_traj_state_var": [
            float(v)
            for v in np.mean([s[design.first_origin :].var(axis=0) for s, _ in test], axis=0)
        ],
        "between_traj_state_var": [
            float(v)
            for v in np.var([s[design.first_origin :].mean(axis=0) for s, _ in test], axis=0)
        ],
    }
    boot_rng = np.random.default_rng(design.bootstrap_seed)
    for h in design.horizons:
        origins = np.arange(design.first_origin, design.horizon_days + 1 - h)
        per_case: dict[str, np.ndarray] = {}
        for name in FEATURE_SETS:
            ll_sum, n_sum = np.zeros(design.n_test), np.zeros(design.n_test)
            for ch in range(N_CHANNELS):
                rng = np.random.default_rng(design.shuffle_seed + 31 * ch + h)

                def stack(cases: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, ...]:
                    xs, ys, ids = [], [], []
                    for i, (s, o) in enumerate(cases):
                        target = o[origins + h, ch]
                        keep = ~np.isnan(target)
                        xs.append(build_features_v2(name, pick(s, o), origins, rng)[keep])  # noqa: B023
                        ys.append(target[keep])
                        ids.append(np.full(int(keep.sum()), i))
                    return np.vstack(xs), np.concatenate(ys), np.concatenate(ids)

                xtr, ytr, _ = stack(train)
                xte, yte, ids = stack(test)
                lp = OrderedLogit(design.l2).fit(xtr, ytr).log_prob(xte, yte)
                np.add.at(ll_sum, ids, -lp)
                np.add.at(n_sum, ids, 1.0)
            per_case[name] = ll_sum / np.maximum(n_sum, 1.0)

        def contrast(a: str, b: str) -> dict[str, Any]:
            delta = per_case[a] - per_case[b]
            lo, hi = _bootstrap(delta, design.bootstrap_resamples, boot_rng)
            return {"delta_mean": float(delta.mean()), "ci95": [lo, hi]}

        out[f"h{h}"] = {
            "mean_logloss": {k: float(v.mean()) for k, v in per_case.items()},
            "inst_minus_x": {n: contrast("inst", n) for n in FEATURE_SETS if n != "inst"},
            "cummean_minus_inst+cummean": contrast("cummean", "inst+cummean"),
            "shuf21_minus_win21": contrast("shuf21", "win21"),
            "cummean_minus_ewma0.1": contrast("cummean", "ewma0.1"),
        }
    return out


def _key(cell: tuple[str, str, str, float]) -> str:
    return "|".join(str(v) for v in cell)


def _run(args: tuple[tuple[str, str, str, float], H1v2Design]) -> tuple[str, dict[str, Any]]:
    cell, design = args
    t0 = time.time()
    res = evaluate_cell_v2(*cell, design)
    res["seconds"] = round(time.time() - t0, 1)
    return _key(cell), res


def run_campaign_v2(
    output_dir: Path, design: H1v2Design | None = None, workers: int = 1
) -> dict[str, Any]:
    """Config first, incremental checkpoint, status file; refuses to overwrite a completed run."""
    design = design or H1v2Design()
    output_dir.mkdir(parents=True, exist_ok=True)
    status = output_dir / "status.json"
    if status.exists() and json.loads(status.read_text())["status"] == "completed":
        raise RuntimeError(f"{output_dir} already completed; refusing to overwrite")
    cfg = asdict(design) | {
        "cells": [list(c) for c in design.all_cells()],
        "feature_sets": FEATURE_SETS,
    }
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    ckpt = output_dir / "checkpoint.json"
    done: dict[str, Any] = json.loads(ckpt.read_text()) if ckpt.exists() else {}
    status.write_text(json.dumps({"status": "running"}))
    todo = [(c, design) for c in design.all_cells() if _key(c) not in done]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_run, j) for j in todo]):
            key, res = fut.result()
            done[key] = res
            ckpt.write_text(json.dumps(done, indent=2))
            print(f"done {key} in {res['seconds']}s", flush=True)
    (output_dir / "results.json").write_text(json.dumps(done, indent=2))
    status.write_text(json.dumps({"status": "completed"}))
    return done


if __name__ == "__main__":  # pragma: no cover
    import sys

    run_campaign_v2(
        Path(sys.argv[1] if len(sys.argv) > 1 else "reports/h1_regimes_v2"),
        workers=int(sys.argv[2]) if len(sys.argv) > 2 else 1,
    )
