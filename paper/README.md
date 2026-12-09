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

Code outside `src/dynpsy/experiments/h1_*` belongs to the wider project this paper came from and is not needed to reproduce it.

## Follow-up study (H2): transfer of predicted recency gains across sampling frequencies

Code and frozen outputs for the short report *"Limited transfer of predicted recency gains across sampling
frequencies: a preregistered test in experience sampling"* (preregistration: https://doi.org/10.17605/OSF.IO/XSNJ9;
protocol copy in `docs/h2/PREREGISTRATION_H2.md`). Data: openESM 0024 (Hasselhorn et al., 2022; Zenodo record
22953032, CC BY-NC 4.0), file `0024_hasselhorn_ts.tsv`, not redistributed (SHA-256 in `paper/DATA_SHA256SUMS`).

| Step | Command | Output (reports/…) | Status |
|---|---|---|---|
| Exploratory fits on burned data (Rowland 0006, train) | `python -m dynpsy.experiments.h2_twoscale_fit ROWLAND_DATA`; `… h2_drift_fit ROWLAND_DATA` | h2_frequency/fit_rowland_train*.json | exploratory |
| Exploratory retrodiction of the C2/C3 counterfactuals | `… h2_twoscale_retro MODEL REPS ROWLAND_DATA`; `… h2_drift_retro ROWLAND_DATA MODEL REPS`; `… h2_hetero_retro ROWLAND_DATA REPS` | h2_frequency/retro_*.json | exploratory |
| Frozen predictions (commit a764ee8, sha256 2b592e35…) | `python -m dynpsy.experiments.h2_hasselhorn predict HASSELHORN_DATA` | h2_hasselhorn/prediction.json | confirmatory |
| Cross-prediction matrix (commit a1b0ea6) | `python -m dynpsy.experiments.h2_hasselhorn_cross HASSELHORN_DATA REPS` | h2_hasselhorn/prediction_cross.json | pre-registered addendum |
| Operating characteristics of the criteria | `python -m dynpsy.experiments.h2_hasselhorn_power HASSELHORN_DATA REPS` | h2_hasselhorn/operating_characteristics*.json | pre-registration support |
| Confirmatory score (commit 712e9fd, after OSF registration) | `python -m dynpsy.experiments.h2_hasselhorn score HASSELHORN_DATA` | h2_hasselhorn/results.json | confirmatory |

Commit hashes refer to the author's development repository; this package reproduces `results.json` exactly
from the frozen `prediction.json` (checked 2026-12-08). Unit tests: `pytest tests/unit/test_h2_hasselhorn.py`.

## Atlas: multi-dataset transport test (openESM)

Code and frozen outputs for *"Does a reliability-based recency criterion transport across experience-sampling
datasets? A preregistered multi-dataset test with a held-out reserve"*. Preregistration:
https://doi.org/10.17605/OSF.IO/XV6K4 (protocol copy: `reports/atlas/PREREGISTRO_ATLAS_rascunho.md`, in Portuguese).
Data: openESM datasets on Zenodo, not redistributed; records and SHA-256 in `reports/atlas/DATA_MANIFEST_dev.json`
and `reports/atlas/reserve/DATA_MANIFEST_reserve.json`. Put the development TSVs in `DEV/` and the reserve TSVs in `RES/`.

| Step | Command | Output (reports/atlas/…) | Status |
|---|---|---|---|
| Design and reserve draw (seed 20261205) | `python -m dynpsy.atlas.design` | design_v1.json, DESIGN_v1.md | design |
| Operating characteristics 4b-i (simulated values on real masks) | `python -m dynpsy.atlas.oc_sim DEV`; `… oc_gate`; `… oc_summary`; `… oc_gate_summary` | oc_4b_i/, oc_4b_i_gate/ | pre-registration support |
| Predictions + applicability gate (frozen) | `python -m dynpsy.atlas.predict DEV dev`; `… predict RES reserve` | predict/, reserve/predict/ | confirmatory |
| Decision thresholds 4b-ii | `python -m dynpsy.atlas.oc_4b_ii DEV 300 dev`; `… RES 300 reserve` | oc_4b_ii/, reserve/oc_4b_ii/ | confirmatory |
| Score (after OSF registration) | `python -m dynpsy.atlas.score DEV`; `… score RES reserve 3 4` | score/, reserve/score/ | confirmatory |
| Discretized-score sensitivity | `python -m dynpsy.atlas.score_disc DEV`; `… score_disc RES reserve 3 4` | score_disc/, reserve/score_disc/ | post hoc |
| E1–E3 | `python -m dynpsy.atlas.explore_e1e3` | explore/e1e3.json | exploratory (pre-registered) |

Every stage refuses to overwrite completed outputs. Commit hashes in the manuscript refer to the author's
development repository; this package contains the same files.
