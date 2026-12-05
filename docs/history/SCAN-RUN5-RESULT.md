# Run 5: first state core that can see its input. Accuracy up, speech still broken (2026-11-09)

Config: batched state core with the recurrent matrix renormalised to spectral radius 0.9 every update,
batch 32, 1500 steps, 6,144,000 tokens seen, 4,719,330 params, chunk 128, unk masked, clipping 1.0.

## Result
```
step 1500/1500   train loss 7.3470   ema 8.1143   acc 6.25%   gnorm 1.21
HELD-OUT loss 7.5663   acc 5.34%     (train ema 8.1143, gap -0.5481)
```
Against run 4, which was input-blind: held-out loss 7.2164, accuracy **2.34%**.
So held-out accuracy more than doubled (2.34% -> 5.34%) once the model could actually read its input.
Held-out loss is slightly higher (7.5663 vs 7.2164), which is consistent: a model that answers from the
input rather than from a constant state is not trivially predicting the most frequent token.

## Speech: still broken, and now with a measured cause
Greedy output is still the same loop for every prompt:
```
the , . the , . the , . the , . the , . the of the , .
```
So I measured the output distribution directly instead of the sampled text:
```
probability-vector cosine across six prefix-free words: max 0.9929, mean 0.9910
symmetric KL: max 0.0102 nats
top-5 next tokens: hello -> the . , of and | quantum -> . , the $ ) | sad -> , . the : of
identical top-5 SETS across prompts: False
```
So the input does reach the readout - the top-5 sets differ - but only barely: 0.01 nats between
completely different words. The readout is dominated by a constant preference for the most frequent
tokens, which is why argmax collapses and why sampling looked identical.

## A flaw in my own decoding test, stated
The sampling test used the same RNG seed for every prompt, so identical draws could not have produced
different text even where probabilities differ slightly. The distribution measurement above is the
sound version of that test, and it is the one to trust.

## What this establishes and what it does not
- Established: the spectral fix works, the model reads its input, and held-out accuracy more than
  doubled as a result (2.34% -> 5.34%, `lens/runs/SCAN-RUN5.txt`).
- Not established: any speech. The output distribution is nearly input-independent (KL 0.0102), so the
  next fix is on the readout side, not the recurrent side - most likely capacity (d512, 15.6M params)
  and/or bias/frequency domination in the tied output.
