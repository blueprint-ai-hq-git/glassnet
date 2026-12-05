# Why the output ignores the input: capacity ruled out, bias ruled out, projection collapse measured

Run 5's state core reads its input (state cosine 0.21-0.81 across words) but its output distribution is
nearly identical for every prompt (KL 0.0102 nats). Three tests, in order, each ruling something out.

## Test 1: is capacity the limit? NO
One knob, D 128 -> 512 (params 4,719,330 -> 9,426,402), 200 steps, batch 8, radius 0.9, same data.
Prediction written first: C1 wanted KL above 0.05 nats.
```
D=512 H=256 params 9,426,402   step 200: loss 10.9237 acc 6.45%
KL across words: max 0.0108 nats   (d128 run 5 was 0.0102)
state cosine: max 0.4696 (bar 0.9)  -> C2 PASS
C1 FAIL - capacity is not the limit
```
Four times the width changed input sensitivity by 0.0006 nats. So my pre-written next suspect, the tied
readout, was also wrong for this architecture: `scan_tiny` already has a separate output matrix `Wa`,
untied from the embedding.

## Test 2: is the output bias the limit? NO
```
logit scale, input part (h @ Wa) : std 0.2596
logit scale, bias part (ba)      : std 0.0078
ratio input/bias                 : 33.3x
KL across words, bias ON : 0.0102 nats
KL across words, bias OFF: 0.0102 nats   (identical to 4 dp)
```
The bias contributes 1/33rd of the logit variation, and removing it changes nothing. So frequency is not
being forced in through the bias.

## Test 3: what actually happens? A projection collapse
```
cosine between LOGIT vectors for different words: max 0.8908, mean 0.8752
singular values of the state differences: [1.624, 1.610, 1.460, 1.349, 1.282]
top-1 share of state variation: 0.2438
```
The six states differ in a genuinely multi-dimensional way - five comparable singular values, no single
dominant direction - and yet after multiplication by `Wa` their logit vectors point almost the same
way (cosine 0.88). The readout is collapsing real, varied state differences into one common direction,
which is exactly the behaviour of a head trained only long enough to learn the frequency prior: with
1500 steps on 6.1M tokens, the cheapest way to reduce loss is to predict frequent tokens.

## What this means for the next run
Not width, not bias. Either (a) train the readout much longer so input-specific signal beats the prior,
or (b) remove the prior explicitly at decode (subtract log token frequency) and measure how much input
structure is already present but swamped. (b) is nearly free and answers whether there is anything to
recover, so it goes first.
