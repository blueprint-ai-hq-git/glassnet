# Run 6 at step 3750: the state collapse returns with longer training (2026-11-09)

Run 6 is the 4x-length test of the spectral fix (6000 steps against run 5's 1500). Measured at its newest
completed checkpoint, `scan6_ep3750.npz`:

```
KL across six prefix-free words : max 0.0091 nats     (K1 needs > 0.05 -> trending FAIL)
state cosine                   : max 0.9716          (K3 bar is 0.9 -> FAIL)
distinct top-5 sets            : 6 of 6
```

## Two things this settles
1. **Training longer does not raise input sensitivity.** KL actually fell slightly against run 5's 0.0102
   at step 1500. With capacity, bias, prior and (now) training length all eliminated by measurement, the
   readout's inability to amplify state differences is structural, not a training-budget problem.
2. **The state drift did NOT plateau.** I reported at step 1000 that similarity was levelling off at 0.8088
   with shrinking increments (0.30, 0.19, 0.08, 0.04) and concluded radius 0.9 was sufficient. At step 3750
   it is **0.9716**, past the 0.9 bar. That conclusion was wrong, and the reason is worth recording: I
   inferred a plateau from four points covering 1000 steps of a 6000-step run.

## What it means for run 7
The spectral constraint alone does not hold over longer training. Run 7 must add the decorrelation term
that was named as the alternative earlier, not just the direct path, or it will re-collapse for the same
reason run 6 did. Order: finish run 6, record its final numbers, then run 7 with direct path AND a
decorrelation penalty on states of different inputs.
