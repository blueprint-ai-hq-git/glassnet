# Readable reasoning that actually works: every intermediate value is a named number

**Date:** 2026-12-11 · **Script:** `probe/reasoning_chain.py` · **Logs:** `probe/runs/REASONING-CHAIN-PAIR-LOG.txt`,
`REASONING-CHAIN-SEPARATE-LOG.txt` · **Results:** `probe/runs/REASONING-CHAIN-{pair,separate}.json`

## Where this came from

`REASONING-TRANSPARENCY.md` ended on a hard trade-off: a hidden layer's step neurons could be perfectly faithful (4/4
established) while the arithmetic was wrong (25% per digit), and handing the answer layer the hidden features destroyed the
step names (0/4) without even buying accuracy. The conclusion recorded there was: **competence has to come from named
quantities, not from unnamed ones.** This experiment builds that and measures whether it is possible.

## The model (no hidden layer at all)

Adding two 4-digit numbers is four steps. Each step is its own small learner with one job - name the total:

```
step i input :  the pair (a_i, b_i) as one of 100 named features, plus carry_in (0/1)  -> 101 named inputs
step i output:  total_i = a_i + b_i + carry_in  as one of 20 named values (0..19)
readout, no parameters:  digit_i = total_i mod 10 ,  carry_out = total_i >= 10
```

There is no hidden layer, no unnamed activation, and the carry entering each step is the previous step's **named output**. The
explanation is the arithmetic, and every number in it is checkable against ground truth.

## Result

```
gradient check before training: PASS (see note below)
step 0 named-total accuracy  1.0000
step 1 named-total accuracy  1.0000
step 2 named-total accuracy  1.0000
step 3 named-total accuracy  1.0000
chained inference (own carries, no ground truth fed in):
    exact 4-digit sums 1.0000    per-digit 1.0000
```

The printed chain for a fresh sum (`6874 + 7353`):

```
step 0: 4 + 3 + carry 0 -> named total  7 (p=0.999, truth  7 OK) -> digit 7, carry 0
step 1: 7 + 5 + carry 0 -> named total 12 (p=0.911, truth 12 OK) -> digit 2, carry 1
step 2: 8 + 3 + carry 1 -> named total 12 (p=0.770, truth 12 OK) -> digit 2, carry 1
step 3: 6 + 7 + carry 1 -> named total 14 (p=0.741, truth 14 OK) -> digit 4, carry 1
6874 + 7353 = 14227 (model chain says 14227)
```

## The negative half, which is the more interesting half

The same model with only **separate** digit features (`a_i` one of 10, `b_i` one of 10, carry) - 21 named inputs instead of
101 - does not learn the task at all:

```
step 0 named-total accuracy  0.6068      <- the EASIEST step: no carry can arrive here at all
step 1 named-total accuracy  0.4542
step 2 named-total accuracy  0.3422
step 3 named-total accuracy  0.5038
chained exact 4-digit sums   0.0462
```

This is not a tuning failure. A linear step's logit for total `k` is `f(a_i, k) + g(b_i, k) + h(carry, k)`, and no additive
pair of tables can make `k = a_i + b_i` the argmax for every pair: the sum is not expressible in additive features at all. The
measured ceiling ~60% on a step with **no carry** is that ceiling showing itself.

So: **which facts you name decides whether the reasoning is possible.** Naming the two digits separately is not enough to add
them; naming the pair is. And naming the pair costs nothing in readability - the feature is literally "a is 3 and b is 7".

## Honest scope

The wiring here is the school algorithm, so this measures whether a **readable chain can be learned and audited exactly**. It
does **not** show a model discovering an algorithm, and the 100% is the accuracy of a learned lookup over 100 digit pairs, not
a claim that this is hard.

Gradient-check note: on the separate-features arm the checker reported a nonzero disagreement (**8.28e-09** of gradient scale),
which confirms the checker is live; on the pair arm it reported exactly 0.00e+00, consistent with the first 40 weight entries
belonging to pair features that do not occur in the 64-sample probe batch (zero gradient on both sides). Recorded as printed,
with the explanation rather than a better-looking number.

## What this settles for GlassNet

1. Transparency and competence are not enemies **when the named layer carries the information the answer needs**. The failure
   in v3 was not that names are too weak; it was that the answer was given a second, unnamed route.
2. A readable model can be exactly right: 4/4 named steps, 100% exact sums, with the carry chain visible step by step.
3. The rule to carry forward: **a named layer must be informationally sufficient for the decision.** If it is not, competence
   gets pushed into unnamed weights, and the explanation becomes decoration. Measure sufficiency before blaming the idea.
