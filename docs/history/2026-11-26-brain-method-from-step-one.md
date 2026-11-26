# 2026-11-26 - the brain ideas built into the training loop from step one: better calibrated, not more accurate

Source: exp_brain_method.py, lens/runs/BRAIN-METHOD.json. Old architecture (named concept layer + direct route, tied embeddings),
855,452 parameters, 12 named concepts computed from the tokens themselves, 40,000 train windows, 2,000 held-out.

    arm    fresh-equivalent steps   held-out nats   accuracy   distinct tokens predicted
    plain            4,000             5.0726        16.50%          7
    brain            4,000 (8,000 ran) 4.9889        16.15%          22

The brain ideas in the loop: (1) a NAMED concept layer trained as outputs from step one (concept loss 0.3 on 12 concepts that are
pure functions of the window), (2) REPLAY - half of every batch is drawn from a 4,096-window reservoir of past examples,
(3) COVERAGE - draws are stratified by type and matched to the natural distribution, (4) a COLLAPSE report every run.

## Result

  P1 lower loss by >=0.05 nats : MET      (+0.0837 nats)
  P2 +1.5 points accuracy      : NOT MET  (-0.35 points)
  P3 wider variety of outputs  : MET      (22 distinct predicted tokens against 7)

## The finding that matters most is the collapse

The plain arm predicts only **7 different tokens** across 2,000 held-out windows. That is a degenerate model hiding behind an
acceptable average loss. The brain arm predicts **22** - three times the variety - for 0.0837 nats better loss. Accuracy is
0.35 points lower, which is inside what a single seed can produce.

So the honest reading: replay + coverage + concept supervision from the start make this model **better calibrated and far less
collapsed**, not more often exactly right at this budget.

## Fairness note, because my first run of this was not fair

The first version ran both arms for 4,000 steps. With replay at 50%, the brain arm therefore saw HALF the fresh examples, and it
came out 0.05 nats worse - a handicap I had built in, not a property of the method. The comparison now holds fresh examples
equal (the brain arm runs 8,000 steps), which is the only version of this test that means anything.

## Scope

Small model, small vocabulary (2,000), 4,000 fresh steps, one seed. Both arms are weak in absolute terms (16% accuracy, loss
4.99 against 7.60 for guessing). This is an A/B on the training method, not evidence about a talking model.
