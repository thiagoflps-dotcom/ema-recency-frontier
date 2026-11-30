# Codebook of derived outputs

## Source variables (openESM)
| Dataset | Variable | Scale | Use |
|---|---|---|---|
| 0039_kuczynski | `depressed` | 0–10, daily | target |
| 0006_rowland | `depressed`; `sad` (C1 only) | 0–100, 6 beeps/day (`day`, `beep`) | target |
| 0060_beck | `sad` | 1–5, irregular surveys ordered by date, hour, minute | target (`depressed` has ~1,740 obs; not used) |

Time grid: Kuczynski one step = one calendar day; Rowland slot = (day−1)·6 + beep − 1 (a night counts as one step); Beck one step = one survey. Missing slots are NaN.

## prediction.json
| Field | Meaning |
|---|---|
| `design` | frozen design: eligibility thresholds, split (0.6, 0.8), score bounds, tolerance, seed |
| `ids` | eligible person ids (openESM ids) |
| `params` | pooled training estimates: `a` (AR coefficient), `sw2` (latent within-person variance s_w²), `R` (noise variance), `g0` (corrected lag-0 autocovariance), `mu`, `Sb` (between-person level mean and variance) |
| `test_missing_rate` | m, share of missing test slots |
| `pred_gain`, `pred_ci` | predicted G (nats/step) and person-bootstrap 95% CI |
| `a_ind`, `a_ind_tertile_cuts`, `strata` | person-level a and tertile predictions (calibration check) |

## results.json
| Field | Meaning |
|---|---|
| `kf_vs_level_g` / `_d` | B − A mean log-score difference per step: Gaussian (`_g`, primary) and discretized (`_d`); `mean`, bootstrap `lo`/`hi`, `n` persons |
| `kf_vs_cummean_*`, `level_vs_cummean_*` | contrasts with the cumulative-mean forecast |
| `verdict` | `pred`, `obs`, `tolerance` = max(0.001, 0.5·pred), `consistent` |
| `per_person` | per-person mean scores by model (pseudonymous ids) |

## Simulation outputs
`h1_level_learning_sim/KEY.json`: `theory_G`; for `oracle`, `learned`, `refit`: mean, median, 2.5/97.5% quantiles over replicates, `n_gt_3G` (pathological refits).
`h1_c2_parametric_bootstrap.json`: true a, a², simulated a at 6/day and 3/day (mean, 95% band), observed refit a, P(sim ≥ obs).
