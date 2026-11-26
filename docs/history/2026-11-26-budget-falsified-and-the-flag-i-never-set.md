# 2026-11-26 - training budget falsified too, and the trainer flag I never set

## The budget arm result

Window 32, same corpus, 10 epochs with lr decaying 0.4 -> 0.12 (the only change from the 3-epoch run):

    ep  5/10  train 92.82%  VAL ppl  31.18  VAL acc 42.80%   <- best
    ep  6/10  train 95.11%  VAL ppl  38.93  VAL acc 42.63%
    ep  8/10  train 97.78%  VAL ppl  73.75  VAL acc 41.92%
    ep 10/10  train 98.87%  VAL ppl 126.58  VAL acc 42.38%

    end-to-end, best checkpoint (ep5):  MATH-500 7/500 = 1.4%   in-domain 7/300 = 2.3%

I predicted in-domain would reach at least 5%, with a falsifier at under 3%. It came out **2.3%**. FALSIFIER FIRED. Seven times the
training at a decaying learning rate, and the end-to-end number is 0.3 points different - inside noise. The MATH-500 number went
DOWN from 2.4% to 1.4%, which is also noise-level but certainly not an improvement.

## Five hypotheses closed on the maths line

    capacity / architecture   RULED OUT   100.00% train acc on 200 solutions (loss 0.0053)
    arithmetic                RULED OUT   repairing every visible sum: 2.4% -> 2.4%
    window 32 too small       FALSIFIED   128: 2.4% -> 0.4% (confounded by fixed lr; my error)
    vocabulary too small      RULED OUT   99.45% of number occurrences writable
    training budget/schedule  FALSIFIED   7x more training, decaying lr: 2.0% -> 2.3%

## The defect I should have seen before any of those runs

The trainer has two flags I never set, and they change WHAT the model is trained to predict:

    --assistant-only   train only on the assistant's turn
    --train-turn-end   train on the turn-ending token as well

Every maths run tonight trained on the WHOLE conversation text, questions included. So a large share of the model's gradient went to
reproducing the QUESTION, and its held-out accuracy of 42.6% is measured across question tokens and solution tokens together. The
thing the task requires - produce the solution given the question - was never the thing being optimised, and the 42.6% number was
never a measure of it.

That also explains why capacity, window, vocabulary and budget all failed to move the end-to-end score: none of them changed what the
loss asks for. This is the same class of error as the three verdict bugs earlier today - the measurement was not measuring the
claimed quantity.

## Next arm, prediction on record

Same corpus, same window 32, same d=512, same 3 epochs. ONE change: `--assistant-only --train-turn-end`, so the loss is computed on
the solution only.

    PREDICTION: in-domain held-out answer accuracy rises from 2.3% to at least 6%.
    FALSIFIER: if it stays under 3.5%, the data shape is not the constraint either and the maths line needs a structural change
    rather than another training configuration.
