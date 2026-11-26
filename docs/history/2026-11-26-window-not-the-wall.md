# 2026-11-26 - the window is NOT the wall: widening 32 -> 128 made the maths model worse (2.4% -> 0.4%)

Source: lens/runs/chat/math_w128_ep{1,2,3}.npz, unit glassnet-w128, eval unit glassnet-w128eval. Same corpus, same trainer, same
vocabulary; the ONE change was window 32 -> 128 so the whole question fits (questions are a median of 38 words).

    run                window   best VAL ppl   VAL acc   MATH-500       in-domain held-out
    math_explain_v2      32       21.66 (ep2)   42.58%    12/500 = 2.4%   6/300 = 2.0%
    math_w128            128      38.29 (ep2)   34.52%     2/500 = 0.4%   1/300 = 0.3%

## My prediction was wrong for the third time tonight

I predicted in-domain answer accuracy would rise from 2.0% to at least 8%, with a falsifier at "under 4%". It came out **0.3%**. The
falsifier fired, and the direction was the opposite of my prediction.

## Why it made things worse, in the trainer's own numbers

* 42,269,153 parameters against 253,255 training windows - the trainer printed **UNDER-TRAINED**.
* The learning rate is a CONSTANT 0.4. At 128-token windows that diverged: VAL ppl 53.50 -> 38.29 -> **72.06** across the three
  epochs, while train accuracy climbed to 94.14%. Classic divergence-at-fixed-lr, not a window effect.
* VAL next-token accuracy fell from 42.58% to 34.52%, so the bigger-window model is simply a worse model at this budget.

So this experiment changed two things at once - window AND effective model size at a fixed learning rate - and the learning rate
was not adapted. **That is my error in the design of the test, and it is why this run cannot settle the window question by itself.**
What it does settle is that "widen the window" is not a free win.

## Where the maths line now stands after three falsified hypotheses

    capacity / architecture   RULED OUT    100.00% train accuracy on 200 solutions (loss 0.0053)
    arithmetic                RULED OUT    repairing every visible sum moved no final answer (2.4% -> 2.4%)
    window 32 too small       FALSIFIED    widening to 128 made it worse (2.4% -> 0.4%), confounded by fixed lr
    training budget/schedule  UNTESTED     the trainer prints UNDER-TRAINED on every run and lr never decays

## Next arm, launched with its prediction on record

Back to window 32 (the better model), same corpus, and change ONLY the budget and schedule: 10 epochs with lr decaying 0.7 per
epoch instead of 3 epochs at a constant 0.4.

    PREDICTION: in-domain held-out answer accuracy rises from 2.0% to at least 5%.
    FALSIFIER: if it stays under 3.0%, training budget is not the constraint either, and the problem is the data shape - what the
    model is asked to predict, not how long it trains.
