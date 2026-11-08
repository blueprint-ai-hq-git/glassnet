# 16M windows, plain SGD (the other loop's arm): VAL 28.30% - recorded, not merged

Produced by the other agent loop on this machine, not by this ladder. Log `lens/runs/DATASCALE-16M-NOGATE.txt`, tag
`datascale_16m_nogate`, script commit 064b9b9 (sha256 02592ed024f22d45...), finished 2026-11-08 ~09:35, exit 0.

    16M windows, gates off, seed 0, 3 epochs, d=256, batch 256, **plain SGD** (no --method ours, no --opt-lr)
    VAL    28.30%      ASST 30.42%      ppl 80.15      concepts 36/36
    path   27.27 (96.20) -> 27.90 (84.62) -> 28.30 (80.15)
    best   epoch 3 at ASST 30.42%

## Why this is filed separately

This ladder's arms all use this project's own step rule (relgrad, `--method ours --opt-lr 1.0`). This arm uses plain
SGD. At 500k the two were 2.24 pp apart (ours 22.05 vs SGD 19.81), so they are not interchangeable and a number from one
must not appear in the other's table. It gets no verdict against `NOGATE-16M-PREDICTIONS.md` (Y1-Y5 assume relgrad); the
grader enforces that mechanically and refuses this log.

## The comparison it makes possible

The two 16M runners differ **only** in the optimiser: diffing the trainer invocations with seed/tag/windows normalised
leaves `--method ours --opt-lr 1.0` (plus `--gate-tol 0.05`, inert under `--no-gates`). Same corpus
(`prepared_mix_ctrl_honest`), same 16,000,000 windows, same seed 0, same 3 epochs, same batch, same lam-concept,
assistant-only, turn-end, gates off.

So when this ladder's own 16M arm finishes (`datascale_16m_ours_s0`, started 09:36:21), the pair is a controlled
optimiser comparison at a rung where the data axis is still climbing - the first such comparison at 16x the data of the
500k pair that gave +2.24 pp to our rule.

**Prediction for that pair, written now, before the result exists:** our rule should still win, but by less than the
2.24 pp it won at 500k. If SGD wins at 16M, the +2.24 pp advantage reverses with data and every sentence that treats
the step rule as an unconditional improvement needs rewriting.

## Provenance

3 epoch checkpoints plus a best checkpoint on disk under `datascale_16m_nogate_*`. The log is a mixed file (it also
holds this ladder's killed 16M attempt from 21:52), which is why both the arm registry and the ladder grader now refuse
to read a single METHOD line from it - see `docs/history/16M-COLLISION.md`.

## INTERIM 10:30 - epoch 1 of the pair, and it points against my prediction

My arm's first epoch finished (`DATASCALE-16M-OURS.txt`, 53:58 elapsed, 180% CPU):

    epoch 1    ours (relgrad)   VAL 24.65%   ASST 26.57%   ppl 88.27
    epoch 1    SGD             VAL 27.27%   ASST 28.96%   ppl 96.20

So after one epoch of identical data, the plain-SGD arm is **2.62 pp ahead** on held-out accuracy. My written prediction was
that our rule would still win, by less than the 2.24 pp it won at 500k; on this epoch it is losing by more than that.
Note the split: ours has the better perplexity (88.27 vs 96.20) and the worse accuracy - it is more confident and less
often right, which is the opposite of what the perplexity would suggest and worth watching across epochs 2-3.

**This is one epoch of three and is NOT a verdict.** Two epochs remain, the ordering already flipped once today between
rungs, and no delta may be quoted until all three finish and `compare_16m_optimisers.py` applies the pre-named rule.
Recorded now, before epochs 2 and 3, precisely so the final claim cannot be read backwards.

## Is the ppl/accuracy split an artefact of the metric? Checked: no

The two runs share one evaluation path. `train_chat.py` has no branch on the optimiser anywhere in the validation code -
`--opt {sgd,relgrad}` selects only the update rule (`lens/opt.py`: `w <- w - lr * g / (||g||_2 + eps)` for relgrad), and
`val_asst_acc` is computed from the same counts (`train_chat.py:1364`) for both arms. So ours really did learn weights that
give lower perplexity and lower argmax accuracy on the same held-out set; the metric did not do it.

Honest caveat about the pair: the two rules carry their own step-size parameter, and it is not the same number. SGD uses
`--lr 0.4` with decay 0.5; relgrad uses `--opt-lr 1.0`, a unit-norm step in weight space, and its own header says `--lr` is
unused. So "same hyperparameters, different rule" would be wrong to claim - the comparison is between two complete
optimisers, each with the step size its rule requires.

## One testable consequence, written before epochs 2 and 3

If relgrad's constant-size step is overshooting at this data scale - 187,500 updates of fixed norm 1.0 per tensor, where
SGD's steps shrink as the gradient shrinks - then its accuracy should PLATEAU OR FALL across epochs 2-3 while its
perplexity stays low or keeps improving. SGD, with decaying steps, should keep climbing.

    prediction (before ep2/ep3):
      * ours: ep3 VAL <= ep2 VAL + 0.3 pp, and ep3 ppl <= ep2 ppl
      * SGD:  ep3 VAL >  ep2 VAL (it went 27.27 -> 27.90, so a third rise is the expected shape)

Falsifier: if ours climbs strongly across epochs 2-3, the overshoot story is wrong and the epoch-1 gap is something else
(an unlucky seed at this scale, or relgrad simply needing a smaller step) - not this mechanism.

## The gap has to be read against a seed spread this project already measured - and I nearly over-read it

Before quoting "SGD is 2.62 pp ahead" as if it were decisive, the existing three-seed optimiser sweep matters
(`docs/history/PUBLIC-NUMBER-AUDIT.md:73-74`, source `lens/runs/OPT-VS-SGD.txt`, 1,500,000 windows, 12 epochs):

    our relgrad --opt-lr 0.5   29.32 / 29.03 / 27.43   mean 28.59%   spread 1.89
    plain SGD  --lr 1.0        27.99 / 27.68 / 27.76   mean 27.81%   spread 0.31

Two things follow, both inconvenient for a clean story:

1. **The step rule is the noisy one** (1.89 pp across seeds) while SGD is stable (0.31 pp). A single-seed gap of 2.62 pp
   is only ~1.4x the spread of the rule it favours against - suggestive, not decisive. My interim note above said SGD is
   "2.62 pp ahead"; with this spread in hand the accurate sentence is "2.62 pp ahead on one seed, against a rule whose
   seed spread is 1.89 pp".
2. **The +0.78 pp public claim and the +2.24 pp claim live in different regimes.** +0.78 is a 3-seed mean at 1.5M windows
   and 12 epochs, and the project's own summary calls it "level with SGD, not a win" because the advantage sits inside
   relgrad's spread. +2.24 is one seed at 500k windows and 3 epochs. Neither is wrong; quoting either without its regime
   and n is.
3. **This 16M pair matches neither**: my arm runs `--opt-lr 1.0` (not 0.5) and their SGD runs `--lr 0.4` (not 1.0). So it
   is a third regime, not a replication of the sweep.

So the honest expectation for the 16M pair is not "ours should win by < 2.24"; it is "ours and SGD should be within about
2 pp of each other, and one seed cannot resolve a difference smaller than relgrad's ~1.9 pp seed spread". Any conclusion
stronger than that from this pair would need seeds 1 and 2 at the same rung.

## INTERIM 11:15 - epoch 2, and the overshoot prediction is holding so far

    epoch          ours VAL   ours ppl   ours ASST      SGD VAL   SGD ppl
    1              24.65%     88.27      26.57%         27.27%    96.20
    2              24.49%     86.04      26.36%         27.90%    84.62

Ours: accuracy **-0.16 pp** from epoch 1 to 2 while perplexity fell **2.23** (88.27 -> 86.04). SGD: accuracy **+0.63 pp**
and perplexity fell 11.58. That is the signature predicted at 10:45 - "its accuracy should plateau or fall while its
perplexity stays low" - and it is consistent with a fixed-size unit step overshooting at this scale. It is also, still, two
epochs.

Epoch 2 took 2,051 s. One epoch left; the pair verdict waits for it and for `compare_16m_optimisers.py`.
