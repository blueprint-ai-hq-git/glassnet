---
license: agpl-3.0
library_name: numpy
tags:
  - interpretable
  - transparency
  - from-scratch
  - concept-bottleneck
  - numpy
---

# glassnet-readable-2m

A word-level language model with **2,558,714 parameters (10.25 MB)** whose middle layer is 42 **named concepts** and whose
output is an **exact sum** of those concepts' contributions. Trained from scratch in NumPy: own tensors, own backward pass,
own optimiser. No PyTorch, no autograd library, no pretrained weights.

## Measured results (masked next-token accuracy on held-out data)

| arm | three seeds | mean |
|---|---|---|
| this model (42 concepts) | 63.81 / 63.09 / 63.36 | **63.42 ±0.36** |
| plain model, same shape, no concepts | — | 59.02 ±0.57 |
| readable arm with 26 concepts | 55.49 / 55.33 / 55.86 | 55.56 ±0.27 |

Parameter-matched control (26 concepts, d=302, 2,560,778 parameters against this model's 2,558,714, +0.08%): reading
**57.85%** at epoch 29 of 30 on one seed, which did not reach this model's 63.81 on the same seed. Published as a
provisional reading, not a verdict.

## What is transparent about it

- Every middle neuron is one named concept (`is_a_question`, `mentions_weather`, `contains_profanity`, …). 42 of them.
- A prediction is an exact sum, not an approximation: `logit = sum_k h_k * answer.W[k, w] + answer.b[w]`, and the residual
  closes at ~1e-15 in float64.
- Concept-name audit: 26 of 26 testable names pass; an audit control that plants a fake name fails 11 of 39, so the check
  can fail.
- Predict-then-cut: the model states the logit change of removing a specific wire before it is removed. Over 25 cuts the
  worst disagreement between prediction and measurement is 4.4e-06, which is float32 resolution.

## What is NOT fixed yet, stated plainly

- **The answer layer is dense.** Every word is wired to all 42 concepts. A word needs a median of **29 of 42** concepts to
  account for 90% of its weight, and keeping only 3 wires per word drops accuracy from 0.6068 to **0.0826**. So answers are
  readable but not sparse.
- **Weights are not portable between runs.** Two independent runs of identical configuration have concept-input cosine
  similarity of **+0.001**: names and behaviour reproduce, individual weights do not.
- 16 of the 42 concept columns had no occurrences in a 1,500-window audit sample and remain untested.
- Vocabulary is 6,256 word-level tokens with a 64-token window. This is a small research model, not a general assistant.
  It cannot hold a conversation.

## Files

`model_s0.npz`, `model_s1.npz`, `model_s2.npz` — one per seed, float32. Arrays: `emb (6256, 256)`, `concept.W (16384, 42)`,
`concept.b (42,)`, `answer.W (42, 6256)`, `answer.b (6256,)`.

Forward pass, exactly as trained:

```python
import numpy as np
d = np.load("model_s0.npz")
z = d["emb"][ids].reshape(len(ids), -1) @ d["concept.W"] + d["concept.b"]   # 64-token window, flattened
h = 1.0 / (1.0 + np.exp(-z))                                               # 42 named concepts
logits = h @ d["answer.W"] + d["answer.b"]                                 # exact sum of concept contributions
```

Code, tests and every measurement: https://github.com/blueprint-ai-hq-git/glassnet

Licence: AGPL-3.0, with a commercial option for companies that will not open their code.
