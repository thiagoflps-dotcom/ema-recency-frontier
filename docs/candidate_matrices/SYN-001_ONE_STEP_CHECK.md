# SYN-001 — One-Step Technical Check

- Candidate ID: SYN-001
- Check type: one-step technical check
- Repository commit used: 9cbb66376695b83856e00058280137e631ea0bb0 (docs: register first synthetic matrix candidate)
- Matrix source: [docs/candidate_matrices/SYN-001.md](SYN-001.md)

## Inputs

`x_t`, order `[T, A, D, V, F]`:

```
[0.50, 0.45, 0.55, 0.40, 0.50]
```

`u_t`, order `[u_Psy, u_Sleep, u_Pharm]`:

```
[0.20, 0.20, 0.20]
```

`c_t`, order `[S, Caff, Alc]`:

```
[0.30, 0.20, 0.10]
```

These vectors are synthetic technical fixtures, not clinical data.

## Output

`x_next`, order `[T, A, D, V, F]`:

```
[0.3520, 0.3500, 0.4330, 0.3330, 0.6165]
```

(computed value: `(0.3519999999999999, 0.35, 0.43300000000000005, 0.33299999999999996, 0.6165)`;
difference from the rounded values above is ordinary floating-point representation noise.)

## Domain check

All five components of `x_next` are in `[0,1]`. No domain violation occurred in this one-step
check. Had any component fallen outside `[0,1]`, it would have been reported here as-is, without
clipping, projection, or correction — `validated_transition` performs no such correction.

## Method

`validated_transition(M, B, E, x_t, u_t, c_t)`, using `M`, `B`, `E` exactly as registered in
[SYN-001.md](SYN-001.md). Called exactly once. No loop, no simulation, no trajectory.

## Interpretation

- Technical fixture only.
- No simulation.
- No trajectory.
- No clinical inference.
- No clinical validity.
- No causal neurobiology.
- No therapeutic efficacy.
- No treatment recommendation.

## D19 note

D19 governs the domain-exit policy for future trajectories (sequences of steps). This check is
only a single-step calculation; D19 is not triggered as a trajectory policy here because no
trajectory exists. The domain check above is reported for this single step only.

## Reproducibility note

The calculation was performed with a temporary/scratch script that imported
`dynpsy.m2.validated_transition.validated_transition`, computed `x_next` from the `M`, `B`, `E`
values in [SYN-001.md](SYN-001.md) and the inputs above, and printed the result. The script was
deleted after use and was not committed; the input values and computed output are documented in
full above for reproducibility.
