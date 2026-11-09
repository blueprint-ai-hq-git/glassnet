# Run 8: direct path + verified state decorrelation. Predictions BEFORE the run

Two changes against run 5, both gradient-checked before use:
- the direct token-to-logits path (verified 1.684e-10 on four seeds)
- a state decorrelation penalty on the mean pairwise cosine of the final scored state across the batch
  (with lambda 0.5 the check is 1.018e-08 on seed 5 and 1.009e-09 on seed 23)

Why both: run 6 showed that the spectral constraint alone does not survive longer training - state cosine
reached 0.9716 at step 3750, past the 0.9 input-blindness bar - and that longer training does not raise
input sensitivity (KL 0.0091 at step 3750 against run 5's 0.0102). Capacity, bias, frequency prior and
training length have all been eliminated by measurement, so structure is the remaining suspect.

Setup: batch 32, 1500 steps, radius 0.9, decorrelation lambda 0.5, d128/H256, held-out = last 500k tokens.

- E1: state cosine below **0.5** at the final checkpoint. (Run 6 hit 0.9716 without decorrelation.)
- E2: KL across six prefix-free words above **0.05** nats. This is the test that has failed three times.
- E3: held-out accuracy above run 5's **5.34%**.
- E4: generation is not a repeated single token - at least 3 of the last 5 tokens distinct.
Falsifiers are these lines read backwards. If E1 passes and E2 fails, the decorrelation works but the readout
still cannot use the difference, which points at the readout's capacity to separate rather than the state.
