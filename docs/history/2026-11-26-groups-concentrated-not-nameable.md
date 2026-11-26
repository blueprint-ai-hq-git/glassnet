# 2026-11-26 - the decision is concentrated in 3 groups, but none of them can be named

Source: lens/runs/EXPLAIN-GROUPS.json. Cached model, 256 units clustered into 8 groups by their 24-concept response fingerprint
(own k-means, numpy only). Each group was then tested as a whole: sum its units' activations, score that signal against every
computable concept, and require the same bar a single unit had to pass (AUROC >= 0.90 and quiet when the concept is absent).

    groups            8   sizes 23, 41, 26, 24, 67, 34, 34, 7
    named groups      0 of 8
    top-3 groups      carry 75.7% of the positive margin
    named groups      carry 0.0% of it

## Two separate facts, and they must not be merged

**1. The reason is highly concentrated.** Three of the eight groups carry 75.7% of the decision margin. So the model is not
diffusely "using everything" - a small part of it decides the answer. That is good news for explainability in principle.

**2. None of those groups maps onto a concept we can compute.** Every group's best AUROC failed the bar, so no group earned a
name. The concentration is real; the naming is absent.

Put together: the answer is decided by a few groups whose meaning is not any of the 24 properties we know how to measure. The
limit is our concept vocabulary again - the third time in two days that this, rather than the model, has been the binding
constraint (coverage, unit naming, group naming).

## What this rules out

A single-neuron explanation is out (8.1% of the margin). A group-of-units explanation, matched against hand-computable concepts,
is also out (0 of 8 groups named). What is left is either a richer set of measurable concepts, or describing a group by the
INPUTS that best drive it rather than by a property we predefined - the pattern card idea taken to the group level.

## Honest caveat about the test itself

The group test summed activations. A sum can saturate and lose discrimination, so this run shows that "summed group signal vs
predefined concept" does not work; it does not show that no description of these groups exists. The next version should describe
a group by the inputs that maximise its signal, which is how the single-unit cards were built before they were matched to
concepts.
