---
license: mit
tags:
  - arithmetic
  - tiny
  - interpretable
  - from-scratch
library_name: glassnet
---

# GlassNet arithmetic - UNTRAINED STUB, NOT A WORKING MODEL

**Read this before downloading anything.**

The files in this repository are a **200-step smoke-test stub**, not the trained model. Its own metadata says so:

```
params            : 9,212
heldout_accuracy  : 0.0
steps trained     : 200
digits            : 3
```

**The trained four-digit model that measured 100.0% held-out accuracy is NOT in this repository, because its weights were never saved to disk.** Only its run log survives (a 8,000-step run reaching 100.0% train and 100.0% held-out exact match on 500 fresh problems, 420 of them requiring carries).

This card was corrected on 2026-11-23 after an earlier version claimed 67,484 parameters and 100.0% accuracy that the uploaded file does not have. The earlier claim was wrong and has been removed rather than quietly adjusted.

## What is in this repository

| file | what it actually is |
|---|---|
| `math1.safetensors` | 9,212-param smoke-test stub, 200 steps, held-out accuracy 0.0 |
| `math1.gguf` | the same stub in a GGUF container, 15 tensors |
| `mathall.glassnet` | four-operator container; its accuracy is not verifiable from its metadata |

## What was measured but is not shipped

Four-digit addition, 67,740 parameters, 8,000 steps, run on 2026-11-23:

- train exact match **100.0%** (with-carry 100.0%, n=404)
- held-out exact match **100.0%** (no-carry 100.0%, n=80, with-carry 100.0%, n=420)
- example: `2706 + 9406` writes `2,1,1,0,1,1,2,1`

That run is real and logged. It simply produced no checkpoint, so it cannot be downloaded or run.

## Status

This repository will be replaced when a trained model with saved weights exists and has been re-scored on held-out data. Until then it should not be treated as a working arithmetic model.

## Licence

MIT.
