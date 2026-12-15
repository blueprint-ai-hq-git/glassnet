# Dynamic Sparse Training (DST) — Prep Spec for the glassnet_moe.py Scale-Up

STATUS: staged design (2026-12-15). NOT implemented. No retraining has used it yet.
Scope: Part 1 (public). The Part-2 switchboard stays strictly private and detached.

## Goal
Scale glassnet_moe.py to the 0.8B–4B class on the 6 GB 1660S without dead GlassLayer
neurons and without dense-model training cost, by recycling dead/weak neurons instead of
growing the layer.

## Core loop (per D-step window, e.g. every 500 optimizer steps)
1. **Health census (read-only, no_grad):** for every GlassLayer, collect per-neuron
   activation frequency (fraction of tokens where the neuron is in the top-K), mean gated
   value |val*gate|, and gradient magnitude over the window. Classify:
   - DEAD: activation freq == 0 across the window (never top-K).
   - ZOMBIE: freq > 0 but |grad| < 1e-4 × window median (learned nothing).
   - HOT: top decile by contribution norm.
2. **Recycle:** re-initialize each DEAD/ZOMBIE neuron's W1 row and W2 column from
   N(0, 0.02·std) — the same std=0.02 init law as the frozen build — and (key trick)
   **reset ONLY that neuron's slice of its AdamW state** (exp_avg=0, exp_avg_sq=0),
   leaving every other neuron's optimizer moments untouched. Never touch hot neurons.
3. **Gradient-guided re-warm (1 local Adam pass):** for the recycled slice only, take
   R=8 micro-batches, compute the sparse-FFN loss restricted to those neurons, and apply
   R local AdamW steps at 4× the global lr so recycled neurons reach useful outputs in
   minutes instead of thousands of steps. Gradients flow ONLY through the recycled
   slice (main model weights are frozen for these steps).
4. **Budget law:** recycled fraction per window ≤ 5% of features per layer (protects
   convergence); if a layer would exceed it, recycle the worst first and queue the rest.
5. **Logging (honest):** every window appends a row: step, n_dead_before, n_recycled,
   n_hot, per-layer recycle fraction, loss before/after. No silent resets.

## Why local Adam resets (the small-model trick)
Full-state Adam on a recycled neuron drags stale second moments and can pin it dead
forever; a zeroed moment pair + a few high-lr local steps gives the neuron a clean
fast-start gradient field. This is the same reason per-layer LR resets work in
Lottery-Ticket-style rewinding — but we never rewind; we only recycle.

## Relation to the K-sparse GlassLayer
GlassLayer keeps hard top-K (K per token). Recycling never changes K, d, or F — the
parameter count, the 1,024 B/token bank law, and the X-Ray contract are untouched. Only
which neuron sits behind each slot changes, and the X-Ray ids stay meaningful because
ids are positions, not learned indices.

## Gate before the scale-up uses DST
- Unit test: recycle 10% of a layer's neurons on the 10M ckpt for 3 windows → no loss
  spike > 2% and dead count returns to ≤ baseline.
- Then: DST-scale-up run logs dead-neuron counts ≈ 0 through the whole run (the 23/73
  death collapse of the 2026-12-13 ORPO must never reappear).
