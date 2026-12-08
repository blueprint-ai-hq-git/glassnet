---
license: agpl-3.0
library_name: numpy
tags: [interpretable, transparency, from-scratch, concept-bottleneck, sparse, numpy]
---

# glassnet-readable-13wire

A word-level language model whose answer for a word is an **exact sum of named concept contributions**, with the answer layer trimmed so that a
word keeps only the **fewest wires that carry 90% of its weight**. Median **13 wires per word** (p90 15, max 17) out of 42 concepts.

## Measured on this exact file

| quantity | value |
|---|---|
| masked held-out accuracy | **0.5584** (1,500 windows, 1,259 masked positions) |
| parameters | **2,558,714** |
| wires per word | median **13**, p90 **15**, max **17** |
| answer weights exactly zero | **68.66%** |
| file size | 8.92 MB |
| sha256 | `d26eceebda251d7fa643eaebfc6a9f76ad1f8c28d6b8a3b94c446e514c408f47` |

## How it was made - stated exactly, because a checkpoint whose difference is unexplained is not transparent

It is `ours30topk20_s0_best` (trained with a hard top-20 projection, 30 epochs) with one post-training step: for each word, keep the fewest
wires whose absolute weights cover **90%** of that word's total absolute weight (floor 1, no cap). **No retraining.** Measured cost of this trim:
**1.19 points** on the same windows (0.5703 before, 0.5584 after).

## Why this file exists

The dense 42-concept model reads 0.6068 on the same windows but needs far more wiring; the 42-wire model's *median reader cost* is 9 concepts for
90% of an answer, while this file needs about 5. The trim is nearly free in every arm measured (1.2-1.7 points), so this is the most readable
checkpoint on the project so far.

## What is honest about it

- It is one seed. The untrimmed top-20 arm has two seeds: 58.67% and 58.37% (58.52 +/-0.15), with paired gaps of -5.13 and -4.72 against the
  dense arm - so readability at this wire count costs about **4.9 +/-0.3 points**, and the trim adds roughly another 1.2.
- Concept names pass the label-honesty audit **26 of 26** in this family of arms, and the audit survives sparsity (26/26 at 10 and 20 wires).
- The model is **6,256-word vocabulary, 64-token window**, word-level. It is a research model, not an assistant. It cannot hold a conversation.
- The projection is a choice made after training on held-out data for measurement; it uses no labels, only the weights, so no test information is
  used to build the wiring.

## Load

```python
import numpy as np
d = np.load("readable_text_13wire_mass90.npz")
logits = (1/(1+np.exp(-(d["emb"][ids].reshape(len(ids), -1) @ d["concept.W"] + d["concept.b"])))) @ d["answer.W"] + d["answer.b"]
```

Code, tests and every measurement: https://github.com/blueprint-ai-hq-git/glassnet
