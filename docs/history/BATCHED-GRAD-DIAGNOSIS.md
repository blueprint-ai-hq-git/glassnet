# Narrowing the batched direct-path gradient bug (2026-11-09)

The batched step fails its finite-difference gate. This narrows WHERE, so the next attempt is not a guess.
Tool: `tools/diag_batched_grad.py` (per-parameter FD vs analytic, three scoring patterns).

```
all positions      -> b 4.17e-01  ba 2.00e-01  emb 9.68e-02  Wx 3.56e-02
partial (T-2,T-1)  -> emb 7.01e-03   Wx 1.68e-10  Wd 1.54e-10  Wh 1.44e-10
single (0)         -> emb 1.35e-02   Wx 1.86e-10  Wa 1.84e-10  ba 1.39e-10
```

## Two clear findings
1. **Only the embedding gradient is wrong** when a subset of positions is scored: Wx, Wd, Wh, Wa and ba
   all agree with finite differences to about 1e-10. So the recurrent path, the direct projection and the
   output layer are all correct - the fault is isolated to `emb`.
2. **The error appears exactly when `pos` is not every position.** With all positions scored, more
   parameters mismatch (b, ba, Wx), which points at a second, separate issue in the all-positions path.

## Where the fault must be
`emb` receives gradient through two routes:
- as the tied READOUT matrix: `g["emb"] += dlg.T @ dsel.reshape(-1, D)`
- as the INPUT embedding, via the scatter: `np.add.at(g["emb"], chunks[b, :-1], dxs[b])`

`Wx` and `Wd` disagree at 1e-10, and both depend on the same `dxs`/`dpre` tensors, so the scatter route is
sound. That isolates the fault to the tied-readout term when positions are masked - most likely that the
`dlg` rows and the `dsel` rows are not in the same order once `pos` selects a subset, or that the term is
added for positions whose logits were never scored.

## Next step, one change
Reorder the tied-readout term to gather `dsel` and `dlg` with the same explicit index arrays, and re-run
this diagnostic. The all-positions mismatch gets its own investigation only after the subset case passes.

No run uses this implementation until the gate passes.
