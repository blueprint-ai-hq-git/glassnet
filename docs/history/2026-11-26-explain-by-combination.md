# 2026-11-26 - the units we can name are NOT the units doing the work (8.1% of the margin)

Source: lens/runs/EXPLAIN-FROM-CARDS.json, exp_explain_from_cards.py. Cached model (lens/runs/PATTERN-MODEL.npz), 27 honestly
named units out of 256.

## The attribution is exact

The model's margin on an example decomposes exactly over units:

    margin = sum_u  h1[u] * (W2[u, correct] - W2[u, best wrong])  + bias difference

so each unit's share is a number and the shares sum to the margin (residual printed and checked). Nothing here is a story about
what the model "seems" to be doing.

## What it measured

**The 27 named units carry 8.1% of the positive margin, against 10.5% of the unit count** - a representation ratio of 0.77x.
So the nameable units are if anything UNDER-represented in the actual decision. The falsifier fired (bar was 10%).

Reading it plainly: the units that are clean enough to deserve a name are not the units that decide the answer. The decision is
carried by unnamed, mixed units - the 115 that last night could only be described as "ranks X first but also responds to Y".

## Consequence, stated honestly

Single-neuron explanations are not available at this model size. Any tool that claims "I said 132 because of neuron 34" would
be citing a unit responsible for about a twelfth of the decision. The honest options are:

  1. attribution over named units PLUS an explicit statement of how much came from unnamed ones (the current output does this:
     it prints the share and refuses to pretend it is the whole story)
  2. attribution over DIRECTIONS or small groups of units rather than single units
  3. train a model whose named units are the deciding ones - which is the open research question, not a coding task

## Two of my own bugs on the way here

  * unpacked fwd() as a 4-tuple when it returns 3 - the SAME mistake I made in lens/patterns.py earlier the same day
  * the JSON save crashed on numpy float32 not being serialisable, after the measurement had already printed
