# Direct token-to-logits path added to the state core, gradients verified (2026-11-09)

## Why
Four causes for the input-insensitive output were eliminated by measurement: recurrent instability (fixed,
accuracy doubled to 5.34%), capacity (d512 probe KL 0.0102 -> 0.0108), output bias (1/33 of the logit term,
KL identical without it), and the frequency prior (KL identical with it subtracted). The remaining
difference between this core and the published d512 model that reaches 37.37% is structural: that model
adds a DIRECT path from the token vectors to the logits, so input sensitivity does not have to survive the
whole recurrent loop.

## What was added (`lens/scan_direct.py`)
```
h_t    = tanh(x_t @ Wx + h_{t-1} @ Wh + b)     recurrent state, unchanged
d_t    = relu(x_t @ Wd)                        direct, per token
logits = h_t @ Wa + ba + d_t @ emb.T           tied output, both paths
```
Backward pass written by hand for every parameter, including the tied embedding receiving gradient from
BOTH paths.

## Gate (project rule: no unverified gradient is trained on)
```
direct-path gradient check: worst abs 2.238e-10  worst rel 3.782e-08  at Wh[0,0]
GATE: PASS
```
One fix was needed to get there: the tied-embedding gradient from the direct path was written as
`d.T @ dlg`, which is (D,V) against an (V,D) matrix; correct is `dlg.T @ d`. The numeric check caught it
immediately, which is exactly why the check exists.

## Not launched yet, and why
Run 6 (6000 steps, no direct path) owns the machine. Two heavy runs at once would corrupt both timings.
This component becomes run 7 as soon as run 6 finishes.
- K1 for run 7: KL across the six prefix-free words above **0.05 nats** (run 5: 0.0102). That is the bar
  that says the structure was the gap rather than training length.
- If K1 fails with the direct path AND with 4x training, then neither structure nor length is the limit,
  and the next suspect is the tokenisation of the readout target itself.
