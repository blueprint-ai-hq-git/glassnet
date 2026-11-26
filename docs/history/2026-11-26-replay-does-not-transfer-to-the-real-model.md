# 2026-11-26 - replay does NOT transfer to the real 47.5M model: +0.04 accuracy points, which is noise

Source: lens/runs/OLD-MODEL-REPLAY.json, journal of unit glassnet-oldreplay2. Model: direct1024_d512 (d=1024, 36 named
concepts, direct route, tied embeddings, 47.5M parameters). Both arms start from IDENTICAL weights, see the same data in the same
order per seed, and run 1,500 steps at lr 1e-4, batch 16. THREE seeds each.

    BEFORE fine-tuning            6.7324 nats   12.83%
    no_replay, 3 seeds mean       6.5954 nats   12.41%      (seeds: 12.43, 12.40, 12.40)
    replay,    3 seeds mean       6.5951 nats   12.45%      (seeds: 12.45, 12.40, 12.50)
    replay advantage             +0.0003 nats   +0.04 points

## The honest reading

**The 0.93-point replay gain measured on the small copy did NOT reproduce on the real model.** +0.04 points against a within-arm
seed spread of about 0.1 is noise. Prediction was "at least 0.5 points, and under 0.2 means it does not transfer" - it came out
at 0.04, so by my own pre-registered bar this is a failure to transfer.

## And the experiment itself ran in a starved regime - my own instrument problem

Both arms DEGRADE accuracy (12.83% -> ~12.4%) while improving loss (6.73 -> 6.60). That dissociation is what fine-tuning on too
narrow a slice looks like: 6,000 training windows drawn from 400,000 tokens, against a model originally trained on millions. The
reservoir can only replay windows from that same narrow slice, so there is nothing for rehearsal to protect against - the whole
run is inside the drift it would otherwise guard.

So this is not yet evidence that replay is useless on the real model. It is evidence that **this test could not have shown a
benefit**, because both arms were degrading the thing being measured. The test needs the full corpus as its training pool and a
longer budget before it can answer the question.

## What is actually established

* On the small copy of this architecture (855k parameters, 8,000 vocabulary): replay is worth +0.93 accuracy points at 3.5 sigma.
* On the real 47.5M model at 1,500 steps and 6,000 training windows: no measurable effect, in a regime where the model is losing
  accuracy to a narrow data slice.
* Coverage is worse than useless and stays dropped; the concept loss stays neutral.
