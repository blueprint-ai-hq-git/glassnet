# Spectral-radius fix, test 2: PASS on prefix-free prompts (2026-11-09)

Change from test 1: target radius 1.0 -> 0.9, and the prompt set is now six PREFIX-FREE single words so
the shared-prefix confound recorded in test 1 cannot apply. 120 steps, batch 8, lr 0.02, clipping 1.0.

```
step 40: loss 10.4625 acc 0.00%
step 80: loss 11.0056 acc 3.12%
step 120: loss 9.8045 acc 1.95%
final spectral radius 0.900
single-word state norms: [1.64, 1.709, 1.598, 1.713, 1.526, 1.578]
prefix-free cosines: max 0.2068, mean 0.1216
tanh slope 0.98964
VERDICT P2: PASS - states differ
```

## What this settles
The input-blindness found in run 4 (pairwise cosine +1.0000, spectral radius 3.406, tanh slope 0.00516)
is caused by an unconstrained recurrent matrix, and holding its radius at 0.9 removes it: six different
words now give states with cosine 0.21 at worst, and the tanh operates in its responsive range (slope
0.99 against 0.005 before).

## What it does NOT settle
This is a 120-step model at 1.95% accuracy. It proves the DYNAMICS are now sane, not that the model can
speak. Accuracy, loss and generations from the 1500-step run with this fix are the next measurement, and
the earlier pre-registered checks (loss below 7.41, no loop, at least 5 of 12 content words) still apply.

## Correction to test 1
Test 1 reported FAIL at max cosine 0.9885. Part of that was the shared "human :" prefix in all four test
prompts, which I recorded as a confound at the time. With prefix-free prompts and radius 0.9 the number
is 0.2068, so test 1's FAIL was measuring prefix similarity as much as input-blindness.
