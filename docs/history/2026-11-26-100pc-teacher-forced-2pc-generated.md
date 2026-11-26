# 2026-11-26 - 100% teacher-forced next-token, 2% free-running: the window cannot see the question

Two experiments back to back tonight, and together they move the wall.

## 1. Memorisation gate: capacity is NOT the problem

Trained on only 200 distinct-question worked solutions with the SAME 12,000-word vocabulary, 40 epochs:

    ep 40/40   loss 0.0053   train acc 100.00%
    checkpoint lens/runs/chat/math_memorise_ep40.npz, 61,486,848 bytes

My prediction was train accuracy above 95%; it hit **100.00%**. So this architecture can fit a worked solution exactly. Capacity and
architecture are ruled out as the wall.

## 2. ...and it still cannot produce the answer: 4 of those same 200 = 2.0%

Greedy generation from the same 200 prompts, 160 new tokens: **4/200 = 2.0%** correct final answers. So:

    100.00% next-token accuracy on the very text it fitted
      2.0%  end-to-end answer accuracy on the very same problems

## The reason, and it is measurable

The model's window is **32 tokens**. The questions are a **median of 41 words** and a mean of 41. The prompt is built as
"Human: <question>\n\nAssistant:", so a 32-token window sees only the TAIL of the question, and often not even the numbers that
matter. The model can therefore predict the next word of a solution it has already seen, because local phrasing is enough, while
never being conditioned on the question that determines the answer. Teacher forcing hides this completely: every training window has
a correct prefix, so train accuracy reads 100% while the thing the task requires - conditioning on the question - is never exercised
and never measured.

This also explains the earlier results without contradiction: 43% held-out next-token accuracy, 4.6% of its own sums right, and a
compute path that changed nothing, because the compute path fixed sums the model had no way to select the inputs for.

## The next experiment, launched with its prediction on record

Same corpus, same trainer, same everything except **window 32 -> 128**, so the whole question fits:

    PREDICTION: in-domain held-out answer accuracy rises from 2.0% to at least 8%.
    FALSIFIER: if it stays under 4%, the window is not the constraint either and conditioning must be tested directly.

## What this rules in

The next lever is how much of the problem the model can see when it writes its first token - a data-shape and window question, not
a capacity question, and not an arithmetic question.
