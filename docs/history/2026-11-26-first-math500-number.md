# 2026-11-26 - first MATH-500 number in this project: 2.4% (12/500), and the model's working is formula-shaped nonsense

Scored `lens/runs/chat/math_explain_v2_ep3.npz` (15,367,773 params, trained on MetaMathQA with a group split by original question)
with `tools/eval_math500.py`. MATH-500 is test only and no training file reads it. Greedy, 120 new tokens, window 32, batched.

    MATH-500                     12 / 500  =   2.4%
    MetaMathQA held-out (in-domain)  0 / 300 = 0.0%   <- INVALID, my bug, see below

## What the model actually writes

Three real generations, unedited:

    "we can solve this equation by $ 2 $ , we have $ x ^ 2 + 3 x ^ 2 $ . dividing both sides by $ 2 $ , we get $ x ^ 2 $"
    "since $ \theta $ is $ \boxed { \frac { 1 } { 2 } } $ . the answer is : \frac { 1 } { 2 } $"
    "we can substitute this value into $ f ( x ) $ . multiplying both of $ y $ , we get $ x ( x ) = \frac { x ^ 2 } { x } $"

It has learned the SHAPE of a worked solution, including the "the answer is :" convention and LaTeX structure, and the content is
wrong. 2.4% is therefore mostly arithmetic coincidence rather than reasoning: a model that reasoned would not need luck to hit a
number.

## The in-domain row was an instrument fault, not a result

My reference extraction split each MetaMathQA solution on `"the answer is:"` in lower case, but the corpus writes
`"The answer is:"` with a capital T. Every reference therefore became the entire solution text and could never match, which is how
a model scored WORSE in-domain (0.0%) than on competition maths (2.4%). Caught by the contradiction, not by inspection. Fixed to a
case-insensitive split and re-run.

## Honest framing of the 2.4%

* It is the first real benchmark number on a named benchmark in this project, measured with code that prints its own evidence.
* It is not evidence of maths ability. The generations show the format being imitated with wrong content.
* The comparison that matters is against what a competent small model of this size does on MATH-500, and that has not been run.
