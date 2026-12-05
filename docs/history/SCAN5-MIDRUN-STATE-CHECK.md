# Run 5 mid-flight check: is the spectral fix holding while it trains? (2026-11-09)

Checked the newest checkpoint mid-run rather than waiting for the end, because the earlier collapse
appeared gradually and a fix that decays under training is not a fix.

```
scan5_ep250.npz: radius 0.900   state norms [2.08, 2.17, 1.97, 2.01, 1.96, 1.95]
  pairwise cosines (six prefix-free words): max 0.5029  mean 0.4385
  tanh slope 0.9840
VERDICT: states still distinct (fix holding)
```

## Reading it honestly
- Radius is exactly 0.9 after 250 training steps, so the renormalisation is doing its job every update.
- State norms sit at about 2.0, far from the 15.96 saturation that made run 4 input-blind.
- The tanh slope is 0.984, so the units are responsive, not pinned.
- **But similarity is drifting up:** 0.2068 at step 120 in the standalone test, 0.5029 here at step 250.
  Still far below the +1.0000 of run 4 and below the 0.9 bar, but the direction is worth watching. If the
  trend continues, the next checkpoints will say so and the fix will need a smaller target radius or an
  explicit decorrelation term.

## Why this check exists
Run 4's failure was not visible in loss or accuracy - held-out loss looked normal while the model was
blind. So state identity is now a periodic measurement, not a one-off diagnosis.
