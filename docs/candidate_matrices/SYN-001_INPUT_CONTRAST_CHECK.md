# SYN-001 — Technical Input-Contrast Check

- Candidate ID: SYN-001
- Check type: technical input-contrast check
- Repository commit used: `edeca7dddae77b6cd1347722bacb45fdc9e4a6d2` (docs: add SYN-001 technical
  trajectory notebook)
- Matrix source: `docs/candidate_matrices/SYN-001.md`

## Method

- `run_trajectory(M, B, E, x0, u_sequence, c_sequence)` (`src/dynpsy/m2/trajectory.py`,
  M2-P4), called once per condition.
- `horizon = 7` (i.e. `len(u_sequence) == len(c_sequence) == 7`).
- `c_t` constant across all 7 steps within every condition.
- D19 domain-exit policy applied by `run_trajectory` itself, per step, per condition.
- No clipping, projection, or correction of any kind.
- No graph produced.
- No permanent simulation infrastructure added; computation was done by a temporary/scratch
  script, removed after use (see Reproducibility note below).

## Inputs

- `x0 = [0.50, 0.45, 0.55, 0.40, 0.50]`
- `c_t = [0.30, 0.20, 0.10]`, constant for all 7 steps, identical across all 5 conditions.

Five constant-input conditions (`u_t` held fixed for all 7 steps within each condition):

| Condition  | `u_t = [u_Psy, u_Sleep, u_Pharm]` |
|------------|-----------------------------------|
| NO_INPUT   | `[0.00, 0.00, 0.00]`               |
| PSY_ONLY   | `[0.20, 0.00, 0.00]`               |
| SLEEP_ONLY | `[0.00, 0.20, 0.00]`               |
| PHARM_ONLY | `[0.00, 0.00, 0.20]`               |
| COMBINED   | `[0.20, 0.20, 0.20]`               |

## Results

| Condition  | `u_t`                | Final state `t=7` `[T, A, D, V, F]`             | `domain_admissible` | `violation_step` |
|------------|-----------------------|--------------------------------------------------|----------------------|-------------------|
| NO_INPUT   | `[0.00, 0.00, 0.00]` | `[0.1574, 0.1711, 0.2064, 0.1605, 0.6937]`        | True                 | None              |
| PSY_ONLY   | `[0.20, 0.00, 0.00]` | `[0.0962, 0.1560, 0.2024, 0.0967, 0.6458]`        | True                 | None              |
| SLEEP_ONLY | `[0.00, 0.20, 0.00]` | `[0.1574, 0.1711, 0.1412, 0.1605, 0.6720]`        | True                 | None              |
| PHARM_ONLY | `[0.00, 0.00, 0.20]` | `[0.1085, 0.1104, 0.1860, 0.1486, 0.6656]`        | True                 | None              |
| COMBINED   | `[0.20, 0.20, 0.20]` | `[0.0473, 0.0953, 0.1169, 0.0848, 0.5960]`        | True                 | None              |

All 5 conditions are domain-admissible (no violation in any step, in any condition).

### Full trajectory, COMBINED condition (t = 0..7)

Included here for reference, following the pattern of C4
(`docs/candidate_matrices/SYN-001_SHORT_TRAJECTORY_CHECK.md`); the other 4 conditions' full
trajectories are not repeated to keep this document short.

| t | `[T, A, D, V, F]`                              |
|---|--------------------------------------------------|
| 0 | `[0.5000, 0.4500, 0.5500, 0.4000, 0.5000]`        |
| 1 | `[0.3520, 0.3500, 0.4330, 0.3330, 0.6165]`        |
| 2 | `[0.2484, 0.2722, 0.3419, 0.2713, 0.6779]`        |
| 3 | `[0.1759, 0.2132, 0.2711, 0.2177, 0.6997]`        |
| 4 | `[0.1251, 0.1690, 0.2162, 0.1730, 0.6943]`        |
| 5 | `[0.0896, 0.1364, 0.1739, 0.1366, 0.6709]`        |
| 6 | `[0.0647, 0.1126, 0.1415, 0.1076, 0.6364]`        |
| 7 | `[0.0473, 0.0953, 0.1169, 0.0848, 0.5960]`        |

## D19 note

D19 (domain-exit policy — no clipping/projection/correction, fail-fast/invalid trajectory) was
applied by `run_trajectory` for each of the 5 conditions independently. No violation occurred in
any condition; had one occurred, the affected trajectory would have been halted at the first
violating step and the violating state recorded exactly as produced.

## Interpretation limits

This document is a **technical input-contrast fixture only**. It is explicitly **not**:

- a clinical simulation;
- a treatment comparison;
- a statement of therapeutic efficacy;
- a clinical inference;
- a statement of clinical validity;
- a causal neurobiological claim;
- a treatment recommendation.

The differences between conditions reflect only the deterministic algebra of the synthetic
`SYN-001` candidate (`M`, `B`, `E`) under D07/D12/D13/D18/D19, applied to a hand-designed,
non-empirically-calibrated exploratory matrix. No clinical, causal, or therapeutic conclusion may
be drawn from these numbers.

## Reproducibility note

The trajectories above were computed by a temporary/scratch script that called
`run_trajectory(M, B, E, x0, u_sequence, c_sequence)` once per condition, with `M`, `B`, `E`, `x0`
copied from `docs/candidate_matrices/SYN-001.md` and `c_t` held constant as specified above. The
script was not committed and was removed after use; the inputs, method, and outputs are fully
documented in this file.
