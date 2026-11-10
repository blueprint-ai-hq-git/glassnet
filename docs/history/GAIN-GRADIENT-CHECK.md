# The readout gain is reachable, and that is a risk as well as a hope (2026-11-10)

Run 9's F4 depends on the new per-unit readout gain being learnable. Measured with
`tools/gain_gradient_check.py` at initialisation and after 6 and 12 real steps:

```
parameter gradient RMS, readout normalisation ON
step            gain_ro           Wa          emb
1             9.065e-03    1.174e-03    9.653e-04
6             7.260e-03    9.319e-04    7.701e-04
12            1.086e-02    1.438e-03    6.371e-04

gain_ro / Wa gradient ratio at step 12: 7.55
```

## Reading
The gain is NOT starved: its gradient is about **7.5x larger** than the readout weights' gradient, so plain
gradient descent will move it immediately. That removes the "the lever was never reachable" failure mode
before a two-hour run spends itself proving it.

## The risk this creates, stated before the run
A gain that can grow without limit can raise KL for the wrong reason. If the gain grows until the logits
become huge, the softmax saturates toward one-hot, the distributions for different prompts separate simply
because each is nearly deterministic in a slightly different direction, and KL rises while the model has
learned nothing useful.

So run 9's result must be read with two extra guards, added to the evaluation here and now:
- **G1**: the gain must stay bounded - report min and max of gain_ro at the final checkpoint, and treat an
  unbounded rise as a saturation artefact rather than a win.
- **G2**: report the mean predictive entropy at the final checkpoint. If entropy collapses toward 0 while KL
  rises, the KL gain came from saturation, not from the state being used.

A KL number without these two is not evidence. F4 stands, but it only counts with G1 and G2 beside it.
