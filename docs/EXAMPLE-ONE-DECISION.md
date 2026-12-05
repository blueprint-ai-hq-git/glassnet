# One decision, opened up

A small readable model (21 concepts, 10 output classes) classified one 28x28 image. Below is the complete arithmetic behind its answer - not a summary of it.

**The image:** Fashion-MNIST test image #3 (a publicly licensed dataset, MIT).

**The answer:** `Trouser`, probability **0.9969**, logit **+7.910010**.


## Every contribution to that answer

The model's middle layer is a list of named concepts. Each one is a single sigmoid; the answer layer is one dot product over them, so each concept contributes a definite amount:


| concept | its value | its weight into `Trouser` | its contribution |
|---|---|---|---|
| `top_bottom_symmetric` | 0.5493 | +2.961226 | +1.626609 |
| `has_diagonal_structure` | 0.6274 | +2.533910 | +1.589761 |
| `is_thin_structure` | 0.9945 | +1.358921 | +1.351440 |
| `has_vertical_edges` | 0.4880 | +2.742495 | +1.338443 |
| `top_half_heavier` | 0.9705 | +1.223946 | +1.187862 |
| `is_dark` | 0.9060 | +0.998164 | +0.904345 |
| *(the other 15 concepts)* | | | -0.209873 |
| **sum of contributions** | | | **+7.788587** |
| **answer bias** | | | +0.121423 |
| **= the logit** | | | **+7.910010** |

**Residual against the model's own computation: 8.882e-16.** Zero means the table above does not approximate the answer - it *is* the answer, added up.


## And where that concept came from

The image is cut into 4 patches. The strongest concept in the table above, `top_bottom_symmetric`, gets its value from them in these amounts:


| patch (grid row, col) | contribution |
|---|---|
| (1, 0) | -1.138968 |
| (0, 0) | +0.733011 |
| (0, 1) | +0.716770 |
| (1, 1) | -0.150011 |

---

## What this file does not say

- It does not say the answer is correct. This project measures readability, not truth, and we publish a case where a model was 100% accurate while a named concept fired backwards.

- It does not say the model is smart. It is 16k parameters and classifies clothing.

- Every number here is reproduced by one command on a checkpoint we ship; if it is wrong, you can catch it in five minutes, which is the point.

