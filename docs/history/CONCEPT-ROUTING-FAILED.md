# Per-concept input routing: tried, measured, and it made things worse

**Date:** 2026-12-11 · **Change:** one variable · **Logs:** `lens/runs/video/REAL-BENCH-ROUTED-LOG.txt`,
`REAL-VIDEO-BENCHMARK-perdomain.json` (baseline) vs `REAL-VIDEO-BENCHMARK-perdomain-routed.json` (routed)

## The problem it was meant to fix

Across every modality the same defect shows up: a concept neuron fires on **another concept's** signal. On video,
`is_bright` scored 0.992 AUROC on its own concept while `has_high_contrast` scored 0.949 on that same neuron — the two
neurons were near-copies. The cause was structural and visible in the code: all K concept neurons read **all** P·D patch
features through one shared matrix, so two concepts whose real formulas overlap in pixels cannot be separated.

## The change, and why it was the right one to try first

Give each concept neuron **only its own 1/K slice** of the patch features, enforced by a mask that is re-applied after every
optimizer step. If two concepts may not read the same inputs, they cannot become copies. Parameter count is unchanged
(4,442 either way), so any difference in the scores is caused by the routing and nothing else.

## Result: strictly worse on both axes

```
                          balanced acc (held-out)   names established
baseline (shared input)        76.15%                    3 / 8
per-concept routing            67.69%  (-8.46)            1 / 8  (-2)
```

Both arms: same 240 CC-BY-4.0 FineGym clips, same 200/40 split, same seed, same 14 epochs, same threshold rule.

## What this means

Cutting a concept's inputs is the wrong lever. With only 32 of 256 features available, a neuron cannot compute its own
concept well enough to be faithful to it, so **both** the task accuracy and the name audit get worse. "Force independence by
starving the input" is refuted by measurement, not by opinion.

The collinearity therefore is not caused by shared inputs being *available*; it is caused by the loss being happy to settle on
a correlated but wrong feature. The next single-variable candidate is a **decorrelation penalty** on these activations
(push |correlation| between concept pairs toward zero) — that targets the cause without taking information away from any
neuron.

Recorded so it is never re-tried by accident, and so the next arm starts from a known-refuted idea.
