# SYN-002 — Short Domain-Stress Trajectory Check

- Candidate ID: SYN-002
- Check type: short domain-stress trajectory check
- Repository commit used: a55ad2867f4dfe8a08df2b01442423832a6c7ac1 (docs: register SYN-002 domain-stress candidate)
- Matrix source: [docs/candidate_matrices/SYN-002.md](SYN-002.md)

## Inputs

`x0`, order `[T, A, D, V, F]`:

```
[0.70, 0.70, 0.70, 0.70, 0.70]
```

`u_t`, order `[u_Psy, u_Sleep, u_Pharm]`, constant across all 7 steps:

```
[0.00, 0.00, 0.00]
```

`c_t`, order `[S, Caff, Alc]`, constant across all 7 steps:

```
[1.00, 1.00, 1.00]
```

Horizon: 7 steps.

These vectors are synthetic technical fixtures designed to stress-test domain admissibility, not
clinical data.

## Method

`run_trajectory(M, B, E, x0, u_sequence, c_sequence)` from `src/dynpsy/m2/trajectory.py`, using `M`,
`B`, `E` exactly as registered in [SYN-002.md](SYN-002.md), with constant `u_t` and `c_t` at every
step. `run_trajectory` applies the D19 trajectory-domain policy internally: after each computed
state, it checks the result against `[0,1]^5` (D07) and halts the run at the first violation,
recording the violating state exactly as produced. No clipping, projection, saturation, or
correction of any kind was applied at any point, either by `run_trajectory` or by this check.

## Output

Table shown only up to the violation.

`t`, `T`, `A`, `D`, `V`, `F`:

| t | T | A | D | V | F |
|---|--------|--------|--------|--------|--------|
| 0 | 0.7000 | 0.7000 | 0.7000 | 0.7000 | 0.7000 |
| 1 | 0.8940 | 0.9920 | 1.0740 | 0.8520 | 1.1200 |

## Domain check

- `domain_admissible = False`
- `violation_step = 1`
- `violation_state = (0.8940, 0.9920, 1.0740, 0.8520, 1.1200)`
- Components outside `[0,1]` at `t = 1`: `D = 1.0740 > 1` and `F = 1.1200 > 1`. `T = 0.8940`,
  `A = 0.9920`, and `V = 0.8520` remained within `[0,1]`.

The trajectory is an **invalid trajectory under D19**: the run was interrupted immediately after
the first violation (`t = 1`); no further steps were computed, and no clipping, projection, or
correction was applied to `D`, `F`, or any other component.

## Interpretation limits

- Technical domain-stress fixture only.
- Not clinical simulation.
- No clinical inference.
- No clinical validity.
- No causal neurobiology.
- No therapeutic efficacy.
- No treatment recommendation.

## Reproducibility note

The trajectory was computed with a temporary/scratch script that imported
`dynpsy.m2.trajectory.run_trajectory`, initialized `x0`, and called
`run_trajectory(M, B, E, x0, u_sequence, c_sequence)` with the constant `u_t` and `c_t` above over
a 7-step horizon. The script was deleted after use and was not committed; the input values and
computed output are documented in full above for reproducibility.
