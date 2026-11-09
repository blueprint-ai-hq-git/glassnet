# State core, run 3 - predictions written BEFORE the run (2026-11-09)

## What failed and why, from the logs
Run 1 (30k steps): loss 9.54 -> 5.55, acc 6.25%, emitted <unk> for content words.
Run 2 (80k steps, unk masked): loss rose late (6.2417 at step 40k, 7.4623 at step 80k) and the
generation degenerated into ". . . . a = , . a = , . a the = ," - a loop.

Diagnosis to test: no gradient clipping anywhere in my hand-written BPTT over a 128-step unroll, and
no learning-rate schedule. Rising loss with a degenerate loop is the signature of that, not of a model
that is simply too small.

## Three changes, and nothing else
1. Global gradient-norm clipping at 1.0 (the actual candidate cause).
2. Linear learning-rate decay from LR to LR/10 across the run.
3. Wider state (H=256, D=128) and 64 scored positions per 128-token chunk, so more learning signal per
   chunk instead of 32.
Held-out set is now real: the last 500,000 tokens of the corpus are never trained on.

## Predictions
- P1: the final training loss is LOWER than run 2's 7.41 EMA. Falsified if it ends at or above 7.41.
- P2: no degenerate single-character loop in the greedy generations: at least 3 of the 5 last generated
  tokens are distinct words longer than 2 characters. Falsified if it loops punctuation or one token.
- P3: held-out loss is within 1.0 of training loss (not memorising noise at this size). Falsified if the
  gap exceeds 1.0.
- P4: at least 5 of 12 generated content tokens are real words rather than function words and
  punctuation. Otherwise the model is still learning only structure.

A FAIL is published as a FAIL. If P1 fails again, clipping is not the cause and I stop guessing and
test the optimizer and the output layer separately.
