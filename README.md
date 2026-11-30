# When does recent history beat the person mean? — reproduction package

Code and outputs for the manuscript *"When does recent history beat the person mean?
A reliability-based design criterion for EMA forecasting"* (Thiago Ferreira Lopes, independent researcher).

## Data (not redistributed)
openESM datasets, CC BY-NC 4.0, downloaded from Zenodo. Verify the files with `paper/DATA_SHA256SUMS`.

| Key | Dataset | Zenodo (concept DOI) | File used |
|---|---|---|---|
| 0039_kuczynski | Kuczynski et al. (2022), daily diary | 10.5281/zenodo.17347657 | `0039_kuczynski_ts.tsv` |
| 0006_rowland | Rowland & Wenzel (2020), 6 beeps/day | 10.5281/zenodo.17347351 | `0006_rowland_ts.tsv` |
| 0060_beck | Beck & Jackson (2022), irregular surveys | 10.5281/zenodo.17361673 | `0060_beck_ts.tsv` |

## Environment
Python 3.12; `pip install -e .` (numpy, scipy); figures also need matplotlib. Run from the repository root with `PYTHONPATH=src`.

## Pipeline (order matters; every stage refuses to overwrite completed outputs)
| Step | Command | Output (reports/…) | Status |
|---|---|---|---|
| Pilot prediction (frozen, commit 1cfd530) | `python -m dynpsy.experiments.h1_empirical_kuczynski predict DATA` | h1_empirical_kuczynski/prediction.json | pilot |
| Pilot score | `… h1_empirical_kuczynski score DATA` | h1_empirical_kuczynski/results.json | pilot |
| Confirmatory predictions (frozen, commit da0017d; OSF yn3ve) | `python -m dynpsy.experiments.h1_empirical_replication predict KEY DATA` | h1_empirical_replication/KEY/prediction.json | confirmatory |
| Confirmatory scores (commit 1f2116e) | `… h1_empirical_replication score KEY DATA` | …/KEY/results.json | confirmatory |
| Joint CI obs−pred | `python -m dynpsy.experiments.h1_replication_jointci KEY DATA` | …/secondary.json | secondary |
| Counterfactual predictions (commit 4b8b9f5; OSF g9qdr) | `python -m dynpsy.experiments.h1_counterfactual_design predict DESIGN DATA` | h1_counterfactual_design/DESIGN/prediction.json | confirmatory |
| Counterfactual scores (commit e27cf8f) | `… score DESIGN DATA` | …/DESIGN/results.json | confirmatory |
| Naive heuristic | `python -m dynpsy.experiments.h1_naive_heuristic KUCZ_DATA ROWLAND_DATA BECK_DATA` | h1_naive_heuristic.json/.md | exploratory |
| C2 parametric bootstrap | `python -m dynpsy.experiments.h1_c2_parametric_bootstrap ROWLAND_DATA 300` | h1_c2_parametric_bootstrap.json | exploratory |
| Level-learning simulation | `python -m dynpsy.experiments.h1_level_learning_sim KEY DATA 200` | h1_level_learning_sim/KEY.json | exploratory |
| κ_min table | `python -m dynpsy.experiments.h1_kappa_min_table` | h1_kappa_min_table.json/.md | design tool |
| Figures 1–3 | `python -m dynpsy.experiments.h1_figures OUTDIR` | PNG/PDF | — |

KEY ∈ {0006_rowland, 0060_beck}; DESIGN ∈ {C1_two_items, C2_3_per_day, C3_2_per_day}. Seeds are fixed in the design objects. Variable definitions: `paper/CODEBOOK.md`.

## Where each number in the manuscript comes from
| Manuscript element | Output file(s) in `reports/` | Script (`src/dynpsy/experiments/`) |
|---|---|---|
| Section 2, approximation accuracy (3% / 17%) | printed to console | `h1_approx_check.py` |
| Table 1 (κ_min) and full κ_min table | `h1_kappa_min_table.md/.json` | `h1_kappa_min_table.py` |
| Table 2, Kuczynski row; Section 3 pilot numbers | `h1_empirical_kuczynski/prediction.json`, `results.json` | `h1_empirical_kuczynski.py` |
| Table 2, Rowland and Beck rows; tolerance 25%/35%, joint CI | `h1_empirical_replication/KEY/prediction.json`, `results.json`, `secondary.json` | `h1_empirical_replication.py`, `h1_replication_jointci.py` |
| Section 3, naive-heuristic comparison | `h1_naive_heuristic.json/.md` | `h1_naive_heuristic.py` |
| Table 3 (level learning) | `h1_level_learning_sim/KEY.json` | `h1_level_learning_sim.py` |
| Table 4 and Section 4 (C1–C3) | `h1_counterfactual_design/DESIGN/prediction.json`, `results.json` | `h1_counterfactual_design.py` |
| Section 4, C2 parametric bootstrap and autocovariances | `h1_c2_parametric_bootstrap.json` | `h1_c2_parametric_bootstrap.py` |
| Figures 1–3 | written to OUTDIR | `h1_figures.py` |
| Appendix A | describes the scripts above | — |

Training-parameter estimates (a, s_w², R, κ) are in each `prediction.json`. `RESULTADOS.md` files are the author's working notes (Portuguese).

## Provenance
This repository is a clean snapshot of the private development repository. The commit hashes cited above and in the manuscript (e.g. 1cfd530, da0017d, 4b8b9f5) refer to that development history, where predictions were frozen before scoring. The confirmatory predictions are independently timestamped in the OSF registrations yn3ve and g9qdr; the development history is available from the author on request.

## License
Code: MIT (see `LICENSE`). Data: not included; openESM datasets are CC BY-NC 4.0.

Code outside `src/dynpsy/experiments/h1_*` belongs to the wider project this paper came from and is not needed to reproduce it.
