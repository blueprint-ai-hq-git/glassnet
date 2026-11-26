# 2026-11-26 - the maths model cannot do the sums it writes: 4.6% on single-token arithmetic

Source: tools/probe_arith_inside.py, lens/runs/ARITH-INSIDE.json. Checkpoint `math_explain_v2_ep3.npz` (15,367,773 params,
MetaMathQA, group split by original question).

The probe takes every "<number> <op> <number> = <number>" the corpus itself states in HELD-OUT questions, hides the stated result,
and asks the model for the ONE token where the result belongs. No generation, so nothing can drift: a single-token question with a
verifiable right answer. Only statements that are arithmetically TRUE in the source were kept, so the reference is never wrong.

    stated sums tested   2,000
    model correct         92
    accuracy              4.6%

    by operator:  + 21/184 = 11.4%   - 0/46 = 0.0%   * 11/124 = 8.9%   x 5/48 = 10.4%   / 4/73 = 5.5%

## My prediction was wrong, and the falsifier fired

I wrote: "arithmetic accuracy at least 50%... FALSIFIER: if accuracy is under 20%, the model cannot do the sums it writes and the
next step must be arithmetic itself, not planning." It came out at **4.6%**, far under the falsifier bar. The prediction is wrong;
the falsifier is confirmed. Subtraction scored **0 of 46**.

Four real items, verbatim from the probe:

    50 x 6 =          wanted 300     model said 50
    384 - 300 =       wanted 84      model said 16
    4 * 6000 =        wanted 24000   model said <unk>
    24000 + 3000 =    wanted 27000   model said 54

It repeats an OPERAND instead of computing a result, and on the largest product it emits `<unk>` - it has no representation for that
number at all.

## What this settles

The 2.4% MATH-500 and 2.0% in-domain scores are not planning failures. **Every worked solution this model writes is arithmetically
wrong from its first computed step**, so the final answer is noise by construction. More prose, more epochs and more paraphrases
cannot fix that: the model has learned the SHAPE of a solution while being unable to perform the operation the shape is about.

## So the next lever is a compute path, not more text

This project already has a working piece: the shipped single-operation model is 100% on 300 unseen problems with 9,084 parameters,
and four-digit addition was measured at 100% on 500 carry-requiring problems. Those arithmetic abilities live in a separate model and
are not available to the solver. The next build must give the maths model an arithmetic route it can actually execute - numbers
computed, not looked up, which is Yahya's standing rule - and then the solution shape it has already learned becomes worth something.
