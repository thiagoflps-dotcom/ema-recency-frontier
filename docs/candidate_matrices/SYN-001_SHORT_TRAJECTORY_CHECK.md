# SYN-001 — Short Technical Trajectory Check

- Candidate ID: SYN-001
- Check type: short technical trajectory check
- Repository commit used: 44a0a958f2da30e01dc7c3960cea63e74797fbbb (docs: add one-step check for SYN-001)
- Matrix source: [docs/candidate_matrices/SYN-001.md](SYN-001.md)

## Inputs

`x0`, order `[T, A, D, V, F]`:

```
[0.50, 0.45, 0.55, 0.40, 0.50]
```

`u_t`, order `[u_Psy, u_Sleep, u_Pharm]`, constant across all 7 steps:

```
[0.20, 0.20, 0.20]
```

`c_t`, order `[S, Caff, Alc]`, constant across all 7 steps:

```
[0.30, 0.20, 0.10]
```

Horizon: 7 steps (`t = 0` to `t = 7`).

These vectors are synthetic technical fixtures, not clinical data.

## Method

Repeated calls to `validated_transition(M, B, E, x_t, u_t, c_t)`, using `M`, `B`, `E` exactly as
registered in [SYN-001.md](SYN-001.md), with constant `u_t` and `c_t` at every step. After each
step, the D19 trajectory-domain policy was applied: if any component of `x_next` fell outside
`[0,1]`, the trajectory would be marked as an invalid trajectory and interrupted immediately, with
no clipping, no projection, and no correction of any value. No loop-internal simulation
infrastructure was created; the loop existed only inside the temporary/scratch script described
below.

## Output

`t`, `T`, `A`, `D`, `V`, `F`:

| t | T | A | D | V | F |
|---|--------|--------|--------|--------|--------|
| 0 | 0.5000 | 0.4500 | 0.5500 | 0.4000 | 0.5000 |
| 1 | 0.3520 | 0.3500 | 0.4330 | 0.3330 | 0.6165 |
| 2 | 0.2484 | 0.2722 | 0.3419 | 0.2713 | 0.6779 |
| 3 | 0.1759 | 0.2132 | 0.2711 | 0.2177 | 0.6997 |
| 4 | 0.1251 | 0.1690 | 0.2162 | 0.1730 | 0.6943 |
| 5 | 0.0896 | 0.1364 | 0.1739 | 0.1366 | 0.6709 |
| 6 | 0.0647 | 0.1126 | 0.1415 | 0.1076 | 0.6364 |
| 7 | 0.0473 | 0.0953 | 0.1169 | 0.0848 | 0.5960 |

## Domain check

All five components of `x_t` remained in `[0,1]` at every step `t = 0` through `t = 7`. No domain
violation occurred. The microtrajectory was **domain-admissible under D19**.

Had any component fallen outside `[0,1]` at any step, the trajectory would have been marked as an
invalid trajectory and interrupted at that step, with no clipping, projection, or correction
applied — `validated_transition` performs no such correction, and none was performed here at the
trajectory level either.

## Interpretation

- Technical trajectory fixture only.
- Not clinical simulation.
- No clinical inference.
- No clinical validity.
- No causal neurobiology.
- No therapeutic efficacy.
- No treatment recommendation.

## D19 note

D19 was applied as a trajectory-domain policy: after each of the 7 `validated_transition` calls,
the resulting state was checked against `[0,1]^5` before being used as the input to the next step.
No clipping, projection, saturation, or automatic correction was applied at any point. This is the
first use of `validated_transition` in a multi-step (trajectory) context; it remains a synthetic
technical trajectory fixture, not a simulation infrastructure, not a clinical trajectory, and not a
mechanistic neurobiological model.

## Reproducibility note

The trajectory was computed with a temporary/scratch script that imported
`dynpsy.m2.validated_transition.validated_transition`, initialized `x0`, applied 7 sequential
calls of `validated_transition(M, B, E, x_t, u_t, c_t)` with the constant `u_t` and `c_t` above,
and checked D19 domain admissibility after each step. The script was deleted after use and was not
committed; the input values and computed output are documented in full above for reproducibility.
