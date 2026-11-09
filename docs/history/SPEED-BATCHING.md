# Learning speed: what batching actually bought, measured 2026-11-09

Same equations, same gradients, only the batch shape changed (`lens/scan_batched.py`). V=12002, D=128,
H=256, chunk 128, 64 scored positions per chunk, 4,719,330 parameters.

| batch | scored tokens/s | seconds/step |
|---|---|---|
| 1 | 99 | 0.645 |
| 4 | 434 | 0.589 |
| 16 | 591 | 1.732 |
| 32 | 792 | 2.586 |

**8.0x throughput at batch 32** (99 -> 792 scored tokens per second) against the single-chunk trainer
that all previous state-core runs used. That is the measured part of the "make it learn fast" goal.

## Two levers that did NOT work, recorded so nobody repeats them
- **float32**: 515 scored tokens/s at batch 32, i.e. SLOWER than float64 (792). My code casts to
  float64 inside the step, so float32 params were upcast every step and the cast cost more than it
  saved. A real float32 path would need the whole step in float32.
- **batch 64**: 95 scored tokens/s, 43 s/step. Pathological. `np.add.at` for the embedding gradient
  degrades badly at that size; it is a scatter-add in a Python loop under the hood.

## Where the remaining time goes, and the next lever
`np.add.at` is the biggest single cost once batches get large. Replacing it with `np.bincount`
accumulation over flattened indices is the next change to measure, expected 2-4x more. After that the
honest lever is the GPU, which the rest of the project already uses through CuPy.

Not 50x yet. 8x measured, with the two dead ends documented.
