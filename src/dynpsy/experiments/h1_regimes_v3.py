# ruff: noqa: B023  (closures are called immediately inside the loop)
"""H1 v3: test of the analytic recency-vs-level frontier (pre-registered).

Predictions were fixed before this run in
``reports/h1_regimes_v2/FRONTEIRA_ANALITICA_fable.md`` (derived without seeing
any v2 result). This campaign varies the observational resolution and checks
them quantitatively.

Design (frozen before the run; all values synthetic):

* Latent: H1 v2 generator (``simulate_case_v2``), level ``individual``,
  persistence ``high`` (plus two ``low`` check cells), MCAR 10%.
* Observation: ``J`` conditionally independent ordinal items per domain, each
  ``P(y <= k) = sigmoid(tau_k - lambda * x_d)``, 5 categories. Thresholds are
  either ``rescaled`` (``tau_k = lambda * (0.125, 0.375, 0.625, 0.875)``: same
  latent cut-points as the registered battery) or ``fixed`` (``0.5..3.5``, as
  registered). ``lambda = 4``, rescaled or fixed, is the registered battery.
  Missingness is per domain-day (all items of a domain missing together).
* Target: item 1 of each domain at ``t + h`` (single-item target).
* Comparators (all use the 5 domains as inputs):
    - ``cummean``: expanding mean of the item-mean score (level estimator, A);
    - ``inst+cummean``; ``ewma0.3``;
    - ``kf``: Kalman filter with the *true* M, Q, item response linearisation
      and population prior for the person drive (level unknown, estimated
      jointly as a constant state); feature = predicted latent mean of
      ``x_{t+h}`` (theoretical limit of recency, B).
* Primary contrast: ``LL(cummean) - LL(kf)`` per domain and pooled.
* Per cell the realised within-person state variance, effective Fisher
  information and the scalar Riccati prediction of the frontier derivation
  are stored next to the observed gains.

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
from scipy.special import expit

from dynpsy.experiments.h1_regimes import OrderedLogit, _bootstrap, lowpersist_m
from dynpsy.experiments.h1_regimes_v2 import H1v2Design, matched_low_noise_std
from dynpsy.experiments.synthetic_design import SYN_001_B, SYN_001_E, SYN_001_M
from dynpsy.m2.types import STATE_DIM

CUT_POINTS = np.array([0.125, 0.375, 0.625, 0.875])
REGISTERED_TAU = np.array([0.5, 1.5, 2.5, 3.5])
FEATURE_SETS: tuple[str, ...] = ("cummean", "inst+cummean", "ewma0.3", "kf", "kf_level")


@dataclass(frozen=True)
class H1v3Design:
    """Frozen design of the H1 v3 campaign."""

    base: H1v2Design = H1v2Design()
    missing_rate: float = 0.10
    min_relevant_gain: float = 1e-3

    def all_cells(self) -> tuple[tuple[str, float, str, int, float], ...]:
        """Cells ``(persistence, lambda, thresholds, J, sigma)``."""
        cells = [
            ("high", lam, "rescaled", j, s)
            for s in (0.03, 0.06)
            for lam in (4.0, 8.0)
            for j in (1, 3, 5)
        ]
        cells += [
            ("high", 8.0, "fixed", 1, 0.03),
            ("low", 4.0, "rescaled", 1, 0.06),
            ("low", 8.0, "rescaled", 3, 0.06),
        ]
        return tuple(cells)


def taus(lam: float, kind: str) -> np.ndarray:
    """Item thresholds for a loading and threshold scheme."""
    return lam * CUT_POINTS if kind == "rescaled" else REGISTERED_TAU.copy()


def category_probs(x: np.ndarray, lam: float, tau: np.ndarray) -> np.ndarray:
    """Category probabilities, shape ``x.shape + (5,)``."""
    cum = expit(tau[None, :] - lam * np.asarray(x).reshape(-1, 1))
    cum = np.hstack([np.zeros((cum.shape[0], 1)), cum, np.ones((cum.shape[0], 1))])
    return np.diff(cum, axis=1).reshape(np.shape(x) + (5,))


def fisher_info(x: np.ndarray, lam: float, tau: np.ndarray) -> np.ndarray:
    """Exact Fisher information of one cumulative-logit item about ``x``."""
    f = expit(tau[None, :] - lam * np.asarray(x).reshape(-1, 1))
    g = f * (1 - f)
    g = np.hstack([np.zeros((g.shape[0], 1)), g, np.zeros((g.shape[0], 1))])
    p = np.maximum(category_probs(x, lam, tau).reshape(-1, 5), 1e-300)
    return (lam**2 * ((np.diff(g, axis=1)) ** 2 / p).sum(axis=1)).reshape(np.shape(x))


def item_linearisation(lam: float, tau: np.ndarray) -> tuple[float, float, float]:
    """Least-squares ``E[y|x] ~ alpha + beta x`` on [0,1] and mean residual variance."""
    grid = np.linspace(0.0, 1.0, 201)
    p = category_probs(grid, lam, tau)
    cats = np.arange(1, 6)
    mean = p @ cats
    var = p @ cats**2 - mean**2
    beta, alpha = np.polyfit(grid, mean, 1)
    resid = mean - (alpha + beta * grid)
    return float(alpha), float(beta), float(var.mean() + resid.var())


def dynamics(persistence: str, sigma: float, design: H1v3Design) -> tuple[np.ndarray, np.ndarray]:
    """Transition matrix and per-domain noise std for a persistence condition.

    ``diag`` (ablation added after run 2, not pre-registered): SYN-001 with the
    cross-domain couplings removed; noise chosen so the marginal stationary
    variances equal those of ``high``.
    """
    from dynpsy.experiments.h1_regimes_v2 import _variance_map

    m_h = np.asarray(SYN_001_M)
    if persistence == "high":
        return m_h, np.full(STATE_DIM, sigma)
    if persistence == "low":
        f = design.base.lowpersist_diag_factor
        return np.asarray(lowpersist_m(f)), matched_low_noise_std(sigma, f)
    if persistence == "diag":
        a = np.diag(m_h)
        target = _variance_map(m_h) @ np.full(STATE_DIM, sigma**2)
        return np.diag(a), np.sqrt(target * (1 - a**2))
    raise ValueError(persistence)


def simulate_v3(
    persistence: str, lam: float, kind: str, j: int, sigma: float, design: H1v3Design, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(states, item_mean_score, target_item1)``; NaN where withheld."""
    b = design.base
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, b.u_high, 3)
    c = rng.uniform(b.c_low, b.c_high, 3)
    m_h = np.asarray(SYN_001_M)
    d_h = np.asarray(SYN_001_B) @ u + np.asarray(SYN_001_E) @ c
    x_star = np.linalg.solve(np.eye(STATE_DIM) - m_h, d_h)
    m, std = dynamics(persistence, sigma, design)
    drive = (np.eye(STATE_DIM) - m) @ x_star
    from dynpsy.experiments.g3_gain_simulation import truncated_normal_step

    n = b.horizon_days
    states = np.empty((n + 1, STATE_DIM))
    states[0] = np.clip(x_star, 0.0, 1.0)
    for t in range(n):
        states[t + 1] = truncated_normal_step(m @ states[t] + drive, std, rng)
    tau = taus(lam, kind)
    p = category_probs(states, lam, tau)  # (n+1, 5, 5)
    cum = np.cumsum(p, axis=-1)
    uni = rng.random((n + 1, STATE_DIM, j))
    items = 1 + (uni[..., None] > cum[:, :, None, :-1]).sum(axis=-1)  # (n+1, 5, j)
    present = rng.random((n + 1, STATE_DIM)) >= design.missing_rate
    score = np.where(present, items.mean(axis=-1), np.nan)
    target = np.where(present, items[..., 0].astype(float), np.nan)
    return states, score, target


def _population_prior(persistence: str, design: H1v3Design) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of ``[x*, d]`` over the population of persons."""
    b = design.base
    rng = np.random.default_rng(99)
    u = rng.uniform(0.0, b.u_high, (20000, 3))
    c = rng.uniform(b.c_low, b.c_high, (20000, 3))
    m_h = np.asarray(SYN_001_M)
    d_h = u @ np.asarray(SYN_001_B).T + c @ np.asarray(SYN_001_E).T
    x_star = np.linalg.solve(np.eye(STATE_DIM) - m_h, d_h.T).T
    m_p, _ = dynamics(persistence, 0.0, design)
    d = x_star @ (np.eye(STATE_DIM) - m_p).T
    z = np.hstack([x_star, d])
    return z.mean(axis=0), np.cov(z.T) + 1e-10 * np.eye(2 * STATE_DIM)


def kalman_forecast(
    score: np.ndarray,
    m: np.ndarray,
    q: np.ndarray,
    alpha: float,
    beta: float,
    r: float,
    prior: tuple[np.ndarray, np.ndarray],
    horizons: tuple[int, ...],
) -> dict[int, np.ndarray]:
    """Causal Kalman forecasts of ``x_{t+h}`` from item-mean scores up to ``t``.

    State ``z = [x, d]`` with ``x' = M x + d + w``, ``d' = d``; observation
    ``score_d = alpha + beta x_d + v``, ``Var(v) = r`` (already divided by J).
    """
    k = STATE_DIM
    f = np.block([[m, np.eye(k)], [np.zeros((k, k)), np.eye(k)]])
    qz = np.zeros((2 * k, 2 * k))
    qz[:k, :k] = np.diag(q)
    h_full = np.hstack([beta * np.eye(k), np.zeros((k, k))])
    z, p = prior[0].copy(), prior[1].copy()
    n = score.shape[0]
    out = {h: np.empty((n, k)) for h in horizons}
    fpow = {h: np.linalg.matrix_power(f, h) for h in horizons}
    for t in range(n):
        if t > 0:
            z = f @ z
            p = f @ p @ f.T + qz
        obs = ~np.isnan(score[t])
        if obs.any():
            hm = h_full[obs]
            s = hm @ p @ hm.T + r * np.eye(int(obs.sum()))
            gain = np.linalg.solve(s, hm @ p).T
            z = z + gain @ (score[t, obs] - alpha - hm @ z)
            p = (np.eye(2 * k) - gain @ hm) @ p
        for h in horizons:
            out[h][t] = (fpow[h] @ z)[:k]
    return out


def riccati_gain(
    a: float, s_w2: float, r_filter: float, r_target: float, m: float, h: int
) -> float:
    """Scalar frontier prediction ``G = -1/2 ln(1 - rho_h^2)`` (Fable derivation, sec. 2)."""
    p = s_w2
    for _ in range(2000):
        prior = a * a * p + (1 - a * a) * s_w2
        post = prior * r_filter / (prior + r_filter)
        p = (1 - m) * post + m * prior
    rho2 = a ** (2 * h) * (s_w2 - p) / (s_w2 + r_target)
    return float(-0.5 * np.log(1 - rho2))


def _cummean(x: np.ndarray) -> np.ndarray:
    pres = ~np.isnan(x)
    tot = np.cumsum(np.where(pres, x, 0.0), axis=0)
    cnt = np.cumsum(pres, axis=0)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _ewma(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.full_like(x, np.nan)
    cur = np.full(x.shape[1], np.nan)
    for t in range(x.shape[0]):
        y = x[t]
        ob = ~np.isnan(y)
        first = ob & np.isnan(cur)
        cur = np.where(first, y, cur)
        upd = ob & ~first
        cur = np.where(upd, cur + alpha * (y - cur), cur)
        out[t] = cur
    return out


def _enc(v: np.ndarray) -> np.ndarray:
    miss = np.isnan(v)
    return np.hstack([np.where(miss, 0.0, v), miss.astype(float)])


def evaluate_cell_v3(
    persistence: str, lam: float, kind: str, j: int, sigma: float, design: H1v3Design
) -> dict[str, Any]:
    """Simulate, fit every comparator per domain, score, and attach the theory prediction."""
    b = design.base
    m, std = dynamics(persistence, sigma, design)
    q = std**2
    tau = taus(lam, kind)
    alpha, beta, r1 = item_linearisation(lam, tau)
    prior = _population_prior(persistence, design)
    # Diagnostic added after the first run (not pre-registered): Bayesian level-only
    # filter (M = 0, iid deviations with the true stationary variance), to separate
    # better level estimation from genuine recency in the kf contrast.
    from dynpsy.experiments.h1_regimes_v2 import _variance_map

    q_level = _variance_map(m) @ q
    cxx = prior[1][:STATE_DIM, :STATE_DIM]
    prior_level = (
        np.concatenate([prior[0][:STATE_DIM], prior[0][:STATE_DIM]]),
        np.block([[cxx, cxx], [cxx, cxx]]) + 1e-10 * np.eye(2 * STATE_DIM),
    )

    def sim(base: int) -> list[dict[str, Any]]:
        cases = []
        for i in range(b.n_train):
            s, sc, tg = simulate_v3(persistence, lam, kind, j, sigma, design, base + i)
            kf = kalman_forecast(sc, m, q, alpha, beta, r1 / j, prior, b.horizons)
            kfl = kalman_forecast(
                sc,
                np.zeros((STATE_DIM, STATE_DIM)),
                q_level,
                alpha,
                beta,
                r1 / j,
                prior_level,
                b.horizons,
            )
            cases.append(
                {
                    "state": s,
                    "score": sc,
                    "target": tg,
                    "kf": kf,
                    "kf_level": kfl,
                    "cum": _cummean(sc),
                    "ewma": _ewma(sc, 0.3),
                }
            )
        return cases

    train, test = sim(b.train_seed_base), sim(b.test_seed_base)
    states = np.concatenate([c["state"][b.first_origin :] for c in test])
    i_eff = fisher_info(states, lam, tau).mean(axis=0)
    within = np.mean([c["state"][b.first_origin :].var(axis=0) for c in test], axis=0)
    diag = np.diag(m)
    out: dict[str, Any] = {
        "persistence": persistence,
        "lambda": lam,
        "thresholds": kind,
        "J": j,
        "sigma": sigma,
        "fisher_eff": i_eff.tolist(),
        "within_state_var": within.tolist(),
        "linearisation": [alpha, beta, r1],
    }
    boot = np.random.default_rng(b.bootstrap_seed)
    for h in b.horizons:
        origins = np.arange(b.first_origin, b.horizon_days + 1 - h)

        def feats(name: str, c: dict[str, Any]) -> np.ndarray:
            if name == "cummean":
                return _enc(c["cum"][origins])
            if name == "inst+cummean":
                return np.hstack([_enc(c["score"][origins]), _enc(c["cum"][origins])])
            if name == "ewma0.3":
                return _enc(c["ewma"][origins])
            return c[name][h][origins]

        ll = {n: np.zeros((b.n_test, STATE_DIM)) for n in FEATURE_SETS}
        for name in FEATURE_SETS:
            for d in range(STATE_DIM):

                def stack(cases: list[dict[str, Any]]) -> tuple[np.ndarray, ...]:
                    xs, ys, ids = [], [], []
                    for i, c in enumerate(cases):
                        y = c["target"][origins + h, d]
                        keep = ~np.isnan(y)
                        xs.append(feats(name, c)[keep])
                        ys.append(y[keep])
                        ids.append(np.full(int(keep.sum()), i))
                    return np.vstack(xs), np.concatenate(ys), np.concatenate(ids)

                xtr, ytr, _ = stack(train)
                xte, yte, ids = stack(test)
                lp = OrderedLogit(b.l2).fit(xtr, ytr).log_prob(xte, yte)
                s_ll = np.zeros(b.n_test)
                n_ll = np.zeros(b.n_test)
                np.add.at(s_ll, ids, -lp)
                np.add.at(n_ll, ids, 1.0)
                ll[name][:, d] = s_ll / np.maximum(n_ll, 1.0)

        def contrast(a: str, c: str, d: int | None) -> dict[str, Any]:
            delta = (ll[a] - ll[c]).mean(axis=1) if d is None else ll[a][:, d] - ll[c][:, d]
            lo, hi = _bootstrap(delta, b.bootstrap_resamples, boot)
            return {"delta_mean": float(delta.mean()), "ci95": [lo, hi]}

        pred = [
            riccati_gain(
                float(diag[d]),
                float(within[d]),
                1 / (i_eff[d] * j),
                1 / i_eff[d],
                design.missing_rate,
                h,
            )
            for d in range(STATE_DIM)
        ]
        out[f"h{h}"] = {
            "mean_logloss": {n: float(v.mean()) for n, v in ll.items()},
            "kf_gain_over_cummean_pooled": contrast("cummean", "kf", None),
            "kf_gain_over_kf_level_pooled": contrast("kf_level", "kf", None),
            "kf_gain_over_kf_level_by_domain": [
                contrast("kf_level", "kf", d) for d in range(STATE_DIM)
            ],
            "kf_level_gain_over_cummean_pooled": contrast("cummean", "kf_level", None),
            "kf_gain_over_cummean_by_domain": [contrast("cummean", "kf", d) for d in range(5)],
            "inst+cummean_gain_pooled": contrast("cummean", "inst+cummean", None),
            "ewma0.3_gain_pooled": contrast("cummean", "ewma0.3", None),
            "theory_gain_by_domain": pred,
            "theory_gain_pooled": float(np.mean(pred)),
        }
    return out


def _key(cell: tuple[Any, ...]) -> str:
    return "|".join(str(v) for v in cell)


def _run(args: tuple[tuple[Any, ...], H1v3Design]) -> tuple[str, dict[str, Any]]:
    cell, design = args
    t0 = time.time()
    res = evaluate_cell_v3(*cell, design)
    res["seconds"] = round(time.time() - t0, 1)
    return _key(cell), res


def run_campaign_v3(
    output_dir: Path, design: H1v3Design | None = None, workers: int = 1
) -> dict[str, Any]:
    """Config first, incremental checkpoint, status file; refuses to overwrite a completed run."""
    design = design or H1v3Design()
    output_dir.mkdir(parents=True, exist_ok=True)
    status = output_dir / "status.json"
    if status.exists() and json.loads(status.read_text())["status"] == "completed":
        raise RuntimeError(f"{output_dir} already completed; refusing to overwrite")
    cfg = asdict(design) | {"cells": [list(c) for c in design.all_cells()]}
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    ckpt = output_dir / "checkpoint.json"
    done: dict[str, Any] = json.loads(ckpt.read_text()) if ckpt.exists() else {}
    status.write_text(json.dumps({"status": "running"}))
    todo = [(c, design) for c in design.all_cells() if _key(c) not in done]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_run, t) for t in todo]):
            key, res = fut.result()
            done[key] = res
            ckpt.write_text(json.dumps(done, indent=2))
            print(f"done {key} in {res['seconds']}s", flush=True)
    (output_dir / "results.json").write_text(json.dumps(done, indent=2))
    status.write_text(json.dumps({"status": "completed"}))
    return done


if __name__ == "__main__":  # pragma: no cover
    import sys

    run_campaign_v3(
        Path(sys.argv[1] if len(sys.argv) > 1 else "reports/h1_regimes_v3"),
        workers=int(sys.argv[2]) if len(sys.argv) > 2 else 1,
    )


@dataclass(frozen=True)
class H1v3CouplingAblation(H1v3Design):
    """Post-hoc ablation (after run 2): couplings removed, marginal variances preserved."""

    def all_cells(self) -> tuple[tuple[str, float, str, int, float], ...]:
        """Diagonal-dynamics twins of three high-persistence cells."""
        return (
            ("diag", 8.0, "rescaled", 5, 0.06),
            ("diag", 8.0, "rescaled", 3, 0.03),
            ("diag", 4.0, "rescaled", 3, 0.06),
        )
