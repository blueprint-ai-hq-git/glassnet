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
