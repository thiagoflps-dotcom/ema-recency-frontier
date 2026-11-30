"""H1 (canonical, spec milestone M6): instantaneous observation vs recent window.

Question (falsification framing): under which regimes of observability,
persistence, process noise and missingness does the recent observation history
``y_{t-K+1:t}`` improve the out-of-sample prediction of ``y_{t+h}`` relative to
the instantaneous observation ``y_t`` alone?

Design (frozen in ``H1Design`` before any run; all numbers are synthetic seeds,
not clinical parameters):

* Generator: M2-core with SYN-001 (D20), the registered 5D ordinal battery
  ``SYN_OBS_BATTERY_5D``, ``Δt = 1 day`` (D09), planned MCAR (D15, synthetic
  scope). Process noise is the existing componentwise truncated Gaussian of the
  Gate 3 simulator; its magnitude is swept, **D05 stays OPEN** and every result
  is conditional on the magnitude.
* Regimes:
    - ``R0_state``: predictors see the *true latent state* (no observation
      noise). Markov (D17) ⇒ the window cannot help. Negative control.
    - ``R1_iid``: latent states drawn i.i.d. each day (no dynamics). Window
      cannot help. Negative control.
    - ``R2_partial``: the central test — ordinal, partial, MCAR observations of
      the M2-core trajectory.
    - ``R3_lowpersist``: as R2 with the diagonal of ``M`` halved (still valid
      under D12). Expected: small or no gain.
    - ``R4_memory_state``: per-domain stationary oscillatory AR(2) latent
      ``x_{t+1} − μ = φ1 (x_t − μ) + φ2 (x_{t−1} − μ) + w_t`` (a competing
      generator *outside* the M2-core, used only as a positive control; it does
      not modify D17) and predictors that see the true state. Window must help.
      A first pilot with a weak momentum term on top of SYN-001 (γ = 0.6,
      noise 0.03) produced no detectable gain, i.e. it had no power as a
      control; the AR(2) oscillator replaced it before the campaign.
* Predictors: one proportional-odds (ordered logit) regression per channel,
  pooled over independent training trajectories, L2-penalised, fitted with
  ``scipy.optimize``. Feature sets: ``inst`` (``y_t``), ``win{K}`` (full
  window), ``mean{K}`` (window mean), ``nolast{K}`` (window without ``y_t``),
  ``shuf{K}`` (window with lag order permuted per row, train and test).
* Metric: mean log-loss of the observed ``y_{t+h}``, averaged per test
  trajectory; paired difference ``Δ = LL(inst) − LL(other)`` (``Δ > 0`` means
  the alternative predicts better), percentile bootstrap over test
  trajectories. Training and test trajectories use disjoint seed ranges.

Classification of outputs: facts of the simulation; no clinical claim.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.random import Generator
from scipy.optimize import minimize
from scipy.special import expit

from dynpsy.experiments.g3_gain_simulation import (
    MissingnessSpec,
    sample_battery_observations,
    truncated_normal_step,
)
from dynpsy.experiments.synthetic_design import SYN_001_B, SYN_001_E, SYN_001_M
from dynpsy.m2.candidates import validate_matrix_candidates
from dynpsy.m2.types import STATE_DIM, Matrix
from dynpsy.observation.fixtures import SYN_OBS_BATTERY_5D

N_CHANNELS = len(SYN_OBS_BATTERY_5D)
N_CATEGORIES = 5
_P_FLOOR = 1e-12


@dataclass(frozen=True)
class H1Design:
    """Frozen design of the H1 campaign (chosen before any run)."""

    horizon_days: int = 120
    first_origin: int = 21
    horizons: tuple[int, ...] = (1, 7)
    windows: tuple[int, ...] = (3, 7, 21)
    n_train: int = 200
    n_test: int = 200
    train_seed_base: int = 7_100_000
    test_seed_base: int = 7_200_000
    shuffle_seed: int = 7_300_000
    bootstrap_seed: int = 7_400_000
    bootstrap_resamples: int = 2000
    l2: float = 1.0
    x0_low: float = 0.05
    x0_high: float = 0.85
    u_high: float = 0.20
    c_low: float = 0.20
    c_high: float = 0.60
    ar2_phi1: float = 1.2
    ar2_phi2: float = -0.6
    ar2_mean: float = 0.45
    ar2_noise: float = 0.06
    lowpersist_diag_factor: float = 0.5
    central_noise_grid: tuple[float, ...] = (0.01, 0.03, 0.06)
    central_missing_grid: tuple[float, ...] = (0.0, 0.10, 0.30)
    control_noise: float = 0.03
    control_missing: float = 0.10
    cells: tuple[tuple[str, float, float], ...] = field(default_factory=tuple)

    def all_cells(self) -> tuple[tuple[str, float, float], ...]:
        """Regime cells ``(regime, noise_std, missing_rate)`` in run order."""
        if self.cells:
            return self.cells
        controls = tuple(
            (regime, self.control_noise, self.control_missing)
            for regime in ("R0_state", "R1_iid", "R4_memory_state")
        )
        central = tuple(
            ("R2_partial", noise, miss)
            for noise in self.central_noise_grid
            for miss in self.central_missing_grid
        )
        low = (("R3_lowpersist", self.control_noise, self.control_missing),)
        return controls + central + low

    def feature_sets(self) -> tuple[str, ...]:
        """Names of the compared predictor feature sets."""
        names = ["inst"]
        for k in self.windows:
            names += [f"win{k}", f"mean{k}", f"nolast{k}", f"shuf{k}"]
        return tuple(names)


def lowpersist_m(factor: float) -> Matrix:
    """SYN-001 ``M`` with its diagonal multiplied by ``factor`` (validated under D12)."""
    rows = [list(r) for r in SYN_001_M]
    for i in range(STATE_DIM):
        rows[i][i] *= factor
    m: Matrix = tuple(tuple(float(v) for v in r) for r in rows)
    validate_matrix_candidates(m, SYN_001_B, SYN_001_E)
    return m


def simulate_case(
    regime: str, design: H1Design, noise_std: float, missing: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one trajectory and return ``(signal, target_obs)``.

    ``signal`` is what predictors see (shape ``(T+1, 5)``): the true state for
    ``R0``/``R4`` (with NaN never), or ordinal categories with NaN for missing.
    ``target_obs`` is the ordinal observation to predict (shape ``(T+1, 5)``,
    NaN where withheld), always drawn from the registered battery under MCAR.
    """
    rng = np.random.default_rng(seed)
    n = design.horizon_days
    x0 = rng.uniform(design.x0_low, design.x0_high, STATE_DIM)
    u = rng.uniform(0.0, design.u_high, 3)
    c = rng.uniform(design.c_low, design.c_high, 3)
    m = np.asarray(
        lowpersist_m(design.lowpersist_diag_factor) if regime == "R3_lowpersist" else SYN_001_M
    )
    b = np.asarray(SYN_001_B)
    e = np.asarray(SYN_001_E)
    drive = b @ u + e @ c
    std = np.full(STATE_DIM, noise_std)

    states = np.empty((n + 1, STATE_DIM))
    states[0] = x0
    for t in range(n):
        if regime == "R1_iid":
            states[t + 1] = rng.uniform(design.x0_low, design.x0_high, STATE_DIM)
            continue
        if regime == "R4_memory_state":
            prev = states[t - 1] if t >= 1 else states[t]
            mean = (
                design.ar2_mean
                + design.ar2_phi1 * (states[t] - design.ar2_mean)
                + design.ar2_phi2 * (prev - design.ar2_mean)
            )
            states[t + 1] = truncated_normal_step(
                mean, np.full(STATE_DIM, design.ar2_noise), rng
            )
            continue
        mean = m @ states[t] + drive
        states[t + 1] = truncated_normal_step(mean, std, rng)

    contexts = tuple(tuple(float(v) for v in c) for _ in range(n + 1))
    obs_rows = sample_battery_observations(
        SYN_OBS_BATTERY_5D,
        tuple(tuple(float(v) for v in s) for s in states),
        contexts,
        MissingnessSpec(missing),
        rng,
    )
    obs = np.array([[np.nan if v is None else float(v) for v in row] for row in obs_rows])
    signal = states.copy() if regime in ("R0_state", "R4_memory_state") else obs
    return signal, obs


def _lag_block(signal: np.ndarray, origins: np.ndarray, k: int) -> np.ndarray:
    """Lags ``0..k-1`` of every channel at each origin: shape ``(n, k, 5)``."""
    idx = origins[:, None] - np.arange(k)[None, :]
    return signal[idx]


def _encode(block: np.ndarray) -> np.ndarray:
    """Flatten a lag block into features: value (0 if missing) + missing flag per entry."""
    flat = block.reshape(block.shape[0], -1)
    missing = np.isnan(flat)
    value = np.where(missing, 0.0, flat)
    return np.hstack([value, missing.astype(float)])


def build_features(
    name: str, signal: np.ndarray, origins: np.ndarray, rng: Generator
) -> np.ndarray:
    """Feature matrix of one feature set for one trajectory at the given origins."""
    if name == "inst":
        return _encode(_lag_block(signal, origins, 1))
    kind = name.rstrip("0123456789")
    k = int(name[len(kind):])
    block = _lag_block(signal, origins, k)
    if kind == "win":
        return _encode(block)
    if kind == "nolast":
        return _encode(block[:, 1:, :])
    if kind == "shuf":
        perm = np.argsort(rng.random((block.shape[0], k)), axis=1)
        return _encode(np.take_along_axis(block, perm[:, :, None], axis=1))
    if kind == "mean":
        present = ~np.isnan(block)
        count = present.sum(axis=1)
        total = np.where(present, block, 0.0).sum(axis=1)
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        all_missing = np.isnan(mean)
        return np.hstack([np.where(all_missing, 0.0, mean), all_missing.astype(float)])
    raise ValueError(f"unknown feature set {name!r}")


def _unpack(theta: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    beta = theta[:p]
    tau = np.concatenate([[theta[p]], theta[p] + np.cumsum(np.exp(theta[p + 1 :]))])
    return beta, tau


def _nll_grad(
    theta: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float
) -> tuple[float, np.ndarray]:
    """Penalised negative log-likelihood of the proportional-odds model and its gradient."""
    p = x.shape[1]
    beta, tau = _unpack(theta, p)
    eta = x @ beta
    yi = y.astype(int)  # categories 1..J
    tau_ext = np.concatenate([[-np.inf], tau, [np.inf]])
    a = tau_ext[yi] - eta
    b = tau_ext[yi - 1] - eta
    sa = np.where(np.isinf(a), 1.0, expit(a))
    sb = np.where(np.isinf(b), 0.0, expit(b))
    prob = np.maximum(sa - sb, _P_FLOOR)
    nll = -np.sum(np.log(prob)) + 0.5 * l2 * float(beta @ beta)
    da = sa * (1 - sa) / prob
    db = -sb * (1 - sb) / prob
    g_eta = da + db  # d log p / d eta = -(da + db); nll gets the sign flip
    grad_beta = x.T @ g_eta + l2 * beta
    j = len(tau)
    g_tau = np.zeros(j)
    for m in range(j):
        g_tau[m] = -np.sum(da[yi - 1 == m]) - np.sum(db[yi - 2 == m])
    # chain rule through the cumulative-exp parametrisation
    g_raw = np.zeros(j)
    g_raw[0] = np.sum(g_tau)
    incr = np.exp(theta[p + 1 :])
    for m in range(1, j):
        g_raw[m] = np.sum(g_tau[m:]) * incr[m - 1]
    return float(nll), np.concatenate([grad_beta, g_raw])


@dataclass
class OrderedLogit:
    """Minimal proportional-odds regression with standardised features."""

    l2: float
    mu: np.ndarray | None = None
    sd: np.ndarray | None = None
    theta: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> OrderedLogit:
        """Fit on rows with observed ``y`` (categories ``1..5``)."""
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        z = (x - self.mu) / self.sd
        p = z.shape[1]
        counts = np.bincount(y.astype(int), minlength=N_CATEGORIES + 1)[1:] + 1.0
        cum = np.cumsum(counts)[:-1] / counts.sum()
        tau0 = np.log(cum / (1 - cum))
        theta0 = np.concatenate([np.zeros(p), [tau0[0]], np.log(np.diff(tau0) + 1e-3)])
        res = minimize(
            _nll_grad, theta0, args=(z, y, self.l2), jac=True, method="L-BFGS-B",
            options={"maxiter": 500},
        )
        self.theta = res.x
        return self

    def log_prob(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Log-probability of the observed categories."""
        assert self.theta is not None and self.mu is not None and self.sd is not None
        z = (x - self.mu) / self.sd
        beta, tau = _unpack(self.theta, z.shape[1])
        eta = z @ beta
        tau_ext = np.concatenate([[-np.inf], tau, [np.inf]])
        yi = y.astype(int)
        a = tau_ext[yi] - eta
        b = tau_ext[yi - 1] - eta
        sa = np.where(np.isinf(a), 1.0, expit(a))
        sb = np.where(np.isinf(b), 0.0, expit(b))
        return np.log(np.maximum(sa - sb, _P_FLOOR))


def _dataset(
    cases: list[tuple[np.ndarray, np.ndarray]],
    name: str,
    channel: int,
    h: int,
    design: H1Design,
    rng: Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack features/targets over cases; returns ``(X, y, case_index)`` for observed targets."""
    xs, ys, ids = [], [], []
    origins = np.arange(design.first_origin, design.horizon_days + 1 - h)
    for i, (signal, obs) in enumerate(cases):
        target = obs[origins + h, channel]
        keep = ~np.isnan(target)
        feats = build_features(name, signal, origins, rng)
        xs.append(feats[keep])
        ys.append(target[keep])
        ids.append(np.full(int(keep.sum()), i))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(ids)


def _bootstrap(delta: np.ndarray, resamples: int, rng: Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(delta), (resamples, len(delta)))
    means = delta[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def evaluate_cell(
    regime: str, noise_std: float, missing: float, design: H1Design
) -> dict[str, Any]:
    """Run one regime cell: simulate, fit every feature set, score on test cases."""
    train = [
        simulate_case(regime, design, noise_std, missing, design.train_seed_base + i)
        for i in range(design.n_train)
    ]
    test = [
        simulate_case(regime, design, noise_std, missing, design.test_seed_base + i)
        for i in range(design.n_test)
    ]
    out: dict[str, Any] = {"regime": regime, "noise_std": noise_std, "missing_rate": missing}
    boot_rng = np.random.default_rng(design.bootstrap_seed)
    for h in design.horizons:
        per_case: dict[str, np.ndarray] = {}
        for name in design.feature_sets():
            ll_sum = np.zeros(design.n_test)
            n_sum = np.zeros(design.n_test)
            for ch in range(N_CHANNELS):
                shuf_rng = np.random.default_rng(design.shuffle_seed + 31 * ch + h)
                xtr, ytr, _ = _dataset(train, name, ch, h, design, shuf_rng)
                xte, yte, ids = _dataset(test, name, ch, h, design, shuf_rng)
                model = OrderedLogit(design.l2).fit(xtr, ytr)
                lp = model.log_prob(xte, yte)
                np.add.at(ll_sum, ids, -lp)
                np.add.at(n_sum, ids, 1.0)
            per_case[name] = ll_sum / np.maximum(n_sum, 1.0)
        res_h: dict[str, Any] = {
            "mean_logloss": {k: float(v.mean()) for k, v in per_case.items()}
        }
        contrasts: dict[str, Any] = {}
        for name in design.feature_sets():
            if name == "inst":
                continue
            delta = per_case["inst"] - per_case[name]
            lo, hi = _bootstrap(delta, design.bootstrap_resamples, boot_rng)
            contrasts[name] = {"delta_mean": float(delta.mean()), "ci95": [lo, hi]}
        for k in design.windows:  # order matters? full window vs shuffled window
            delta = per_case[f"shuf{k}"] - per_case[f"win{k}"]
            lo, hi = _bootstrap(delta, design.bootstrap_resamples, boot_rng)
            contrasts[f"win{k}_vs_shuf{k}"] = {"delta_mean": float(delta.mean()), "ci95": [lo, hi]}
        res_h["contrasts_inst_minus_x"] = contrasts
        out[f"h{h}"] = res_h
    return out


def _run_cell(args: tuple[str, float, float, H1Design]) -> tuple[str, dict[str, Any]]:
    regime, noise, miss, design = args
    t0 = time.time()
    res = evaluate_cell(regime, noise, miss, design)
    res["seconds"] = round(time.time() - t0, 1)
    return f"{regime}|noise={noise}|missing={miss}", res


def run_campaign(
    output_dir: Path, design: H1Design | None = None, workers: int = 1
) -> dict[str, Any]:
    """Run every cell with config-first, incremental checkpoint and status files."""
    design = design or H1Design()
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "status.json"
    if status_path.exists() and json.loads(status_path.read_text())["status"] == "completed":
        raise RuntimeError(f"{output_dir} already completed; refusing to overwrite")
    config = asdict(design) | {"resolved_cells": [list(c) for c in design.all_cells()]}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    ckpt_path = output_dir / "checkpoint.json"
    done: dict[str, Any] = json.loads(ckpt_path.read_text()) if ckpt_path.exists() else {}
    status_path.write_text(json.dumps({"status": "running"}))
    todo = [
        (r, n, m, design)
        for r, n, m in design.all_cells()
        if f"{r}|noise={n}|missing={m}" not in done
    ]
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_cell, job) for job in todo]
        for fut in as_completed(futures):
            key, res = fut.result()
            done[key] = res
            ckpt_path.write_text(json.dumps(done, indent=2))
            print(f"done {key} in {res['seconds']}s", flush=True)
    (output_dir / "results.json").write_text(json.dumps(done, indent=2))
    status_path.write_text(json.dumps({"status": "completed"}))
    return done


if __name__ == "__main__":  # pragma: no cover
    import sys

    run_campaign(
        Path(sys.argv[1] if len(sys.argv) > 1 else "reports/h1_regimes"),
        workers=int(sys.argv[2]) if len(sys.argv) > 2 else 1,
    )
