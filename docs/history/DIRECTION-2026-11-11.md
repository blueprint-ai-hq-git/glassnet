# Direction from Yahya, 2026-11-11 (his words, translated into gates)

## What he said, in his own dictation, and what it means

**"we don't want the model to be honest like it ... should be 100% better than normal models and quickly learning the
data that we give, understand properly and generalise, and memorise but better than normal model in every task while
being small and beating everything ... but still be understandable"**

Meaning: readability is NOT allowed to be paid for with accuracy. The order is accuracy, learning speed and
generalisation FIRST, with the readable structure carried along, not traded away. The previous direction - measuring
what honesty costs and accepting a 5.22 pp bill - is rejected as backwards.

**"the training is the problem - make our own custom training method in RL so it actually understands, checks each for
repetition and everything, in the RL"**

Meaning: the lever is the TRAINING METHOD, not the architecture and not the data. Build our own reinforcement-learning
loop from scratch, whose reward directly contains the things we care about: is it right, is it repeating itself, is its
confidence honest. Supervised next-token training cannot express those; a reward can.

**"when we have a perfect model that can talk and understand ... we will add a checking model so other models that we
dream are checked for repetition and extra"**

Meaning: later, a small judge/checker model of our own that audits any model's output for repetition and other
pathologies.

**"why the hell is the model being confident - check how it gets all of that power and throw that the answer"**

Meaning: explain where the confidence comes from and make it earned, not decorative. Confidence must be measured
against being right, not just printed.

**"should be line-able in the training ... like me choose 50 million parameter, we just choose it, the model
automatically selects that ... while training it continuously changes to align data properly and generalise"**

Meaning: the model should select its own size during training - grow where it needs capacity, shrink where it does
not - instead of a human picking d=512 or d=768 by hand. Capacity becomes a trained variable, not a hyperparameter.

## The honest version of "beats everything"

A model under 50M parameters will not out-knowledge a frontier model: knowledge volume is set by how much text was
read. That is not defeatism, it is what makes the goal testable. The claims we can win, and will measure:

1. **At matched size, we win everywhere.** For every task in our suite, our model beats a normal model of the same
   parameter count. That is a fair fight and it is the one the project can win outright.
2. **On learning speed we win against bigger models.** Words of training data needed to reach a given score - we
   publish that curve next to theirs.
3. **On rule-following and consistency we win outright**, because a reward can punish repetition and self-
   contradiction in ways a next-token loss cannot see.

I will not claim anything beyond what the numbers show, and I will keep publishing the losses.

## The plan, one problem at a time

### Phase 1 - our own RL trainer (foundation, being built now)
From-scratch policy-gradient training on the existing model. Reward = right/wrong, plus a repetition charge, plus a
confidence-honesty charge. No external RL library: the score-function estimator is written into `lens/tensor.py` and
gradient-checked numerically before it is trusted, exactly like every other op in this project.

Gate 1a (mechanical): the new op's gradient passes the finite-difference check.
Gate 1b (does it learn): RL-only training holds task accuracy within 2 pp of supervised training on the same task.
Gate 1c (does it fix the loop): repetition at generation time falls by at least half against the supervised baseline
- something none of the four supervised levers achieved.
Gate 1d (honest confidence): expected calibration error improves against the supervised baseline.

### Phase 2 - the model picks its own size
Growth and pruning driven by the same reward: add capacity where the model is consistently wrong and its gradient
signal agrees, remove capacity that is dead. Gate: same accuracy with fewer parameters, or better accuracy at the same
parameter count.

### Phase 3 - our own judge
A small checker model trained to flag repetition, loops and self-contradiction in text from ANY model. Gate: catches
all of our known looping outputs while raising no false alarm on clean text.

### Phase 4 - the talk model on the benchmark, with all of it together
Re-run the fair-split evaluation with RL training and self-sizing, and publish the comparison against the supervised
baseline, before and after.

## What is NOT being done any more
- No more arms whose goal is to measure the price of readability. Readability is a constraint we design into the
  reward, not a tax we accept.
- No more width-for-accuracy arms: +89% parameters for +0.50 pp is measured and closed.
- No single-epoch conclusions: two levers today looked like wins at epoch 1 and were behind by epoch 3.
