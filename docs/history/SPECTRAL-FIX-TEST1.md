# Spectral-radius fix, test 1: saturation fixed, the falsifier still fires (2026-11-09)

One change against run 4: after every update, rescale the recurrent matrix to a target spectral radius
(`renorm_recurrent` in `lens/scan_batched.py`). 120 steps, batch 8, lr 0.02, clipping 1.0 unchanged.

## Before (run 4 checkpoint, radius 3.406)
```
state norms 15.96 | tanh slope 0.00516 | pairwise cosine +1.0000 everywhere
```

## After (radius held at 1.000)
```
step 50:  loss 10.1165 acc 0.39%  radius_before_renorm 1.015
step 100: loss 9.7929  acc 3.32%  radius_before_renorm 1.017
final spectral radius 1.000
state norms: [3.512, 3.655, 3.481, 3.127]
pairwise cosines: [0.9867, 0.8079, 0.7858, 0.8138, 0.7920, 0.9885]
max cosine 0.9885 | tanh slope 0.95353
```

## Verdict, by the rule written before the test
**P1 PARTIAL PASS:** state norms fell 15.96 -> ~3.5 and the tanh slope rose 0.005 -> 0.954, so the
saturation is gone and the units can respond again.
**P2 FAIL:** the falsifier was pairwise cosine below 0.9 and the maximum is 0.9885. Two of the six pairs
are still nearly identical, so the model is not yet reading its input reliably.

## The confound I have to state
The four test prompts all begin with the same tokens, "human :". Two pairs scoring 0.987 and 0.989 are
the pairs sharing the most prefix content, so part of that cosine is the shared prefix and not
necessarily input-blindness. The next test must use prompts with no shared prefix (for example "hello"
against "quantum"), or compare states after the same number of tokens from different words.

## Next test, one knob
Radius 0.9 instead of 1.0, prefix-free prompts, same 120-step budget, and the same P2 threshold. If the
cosines stay high with no shared prefix, the recurrent path is not carrying input even at a stable
radius, and the core needs a different design (input written into the state every step, not just mixed).
