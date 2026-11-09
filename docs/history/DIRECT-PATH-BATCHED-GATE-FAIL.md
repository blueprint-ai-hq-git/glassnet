# The batched direct-path step failed its gradient gate. Not trained on. (2026-11-09)

The single-chunk direct-path core passed its numeric check (worst abs 2.238e-10). The batched version,
written for the throughput the 8x batching work bought, does NOT:

```
batched step finite-difference check: worst abs 7.010e-03 at emb[1, 0]
GATE: FAIL
```

7e-3 against a 1e-6 bar is a real error in the analytic gradient, not float noise.

## What this means, and what it does not
- The batched direct-path trainer is NOT used for any run. The gate exists precisely so a bug like this
  cannot be hidden inside a training curve.
- The single-chunk direct-path implementation remains valid (2.238e-10) and can be trained with, at roughly
  99 scored tokens/s instead of 792.
- Suspect, recorded for the next attempt: the interaction between the two embedding gradient terms in the
  batched path - the tied-readout term `dlg.T @ dsel` and the scatter term from the recurrent path
  `np.add.at(g["emb"], chunks[b, :-1], dxs[b])`. The single-chunk version passes with the same structure,
  so the difference is in how the batch dimension is flattened or how the direct term is masked to scored
  positions.

## Rule kept
No claim, no number and no accuracy from this implementation until the check passes. A FAIL is published
as a FAIL, and this one was found before a single training step was spent.
