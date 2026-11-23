---
license: mit
tags:
  - arithmetic
  - tiny
  - interpretable
  - from-scratch
library_name: glassnet
---

# GlassNet math1 - two-digit addition, written working, 9,084 parameters

A small arithmetic model trained from scratch (own engine, own gradients, own optimiser; no pretrained weights, no external training code).

## Verified numbers, from the file's own metadata

```
params            9,084
held-out accuracy 100.0   (300 of 300 problems never seen in training)
steps trained     8,000
task              two-digit addition
context           15 tokens
vocab             23 tokens
```

Reproduce the held-out check: train with `lens/math_app.py`, which re-scores 300 fresh problems before it exports anything. It refuses to export if the written working does not rebuild real arithmetic (checked on 400 generated traces first).

## How it computes

It writes its working as output tokens before the answer, the way a person writes a column: digit and carry pairs, least-significant first. Because the reason is produced as output, a wrong reason forces a wrong answer. The explanation is not generated after the fact.

## Honest limits

- **Two-digit addition only.** Subtraction, multiplication and division are separate models in this project and are not in this file.
- **9,084 parameters.** It is tiny by design. It is not a language model and cannot read questions; it reads two digits and writes a trace.
- **One operation.** The four-operator container is `mathall.glassnet` and its accuracy is not verifiable from its metadata alone.
- Four-digit addition was measured at 100.0% held-out (420 of 500 problems requiring carries) but **that run saved no weights**, so it is not downloadable. That failure is why this campaign now saves and verifies on every export.

## Files

| file | contents |
|---|---|
| `math1.safetensors` | 15 tensors, 37,728 bytes, held-out 100.0 |
| `math1.gguf` | same weights in GGUF, 37,529 bytes |
| `math1_weights.json` | same weights, base64, for the browser/APK app |
| `mathall.glassnet` | four-operator container |

## Correction history

An earlier version of this card claimed 67,484 parameters and 100.0% for a file that was actually a 9,212-parameter, 200-step, 0.0% smoke-test stub. That claim was false, was caught, and was replaced by this card together with the real trained file.

## Licence

MIT.
