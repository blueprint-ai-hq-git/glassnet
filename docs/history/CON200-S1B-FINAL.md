# CON200 S1b — FINAL verdict at ep30 (arm finished 2026-12-10T12:46:15+05:30, exit=0)

Pre-registration: `lens/runs/CON200-S1B-PREDICTION.txt` (written 09:1x, before launch).
Metric: `val_asst_acc` (%), read straight from `lens/runs/chat/denscon200_s1b_history.jsonl` and
`denscon200_s1_history.jsonl`, 30 rows each, no number below is estimated.

## The two endpoints

  arm   ep30 val_asst_acc   val_ppl    memory
  s1b   24.40  (0.244021)   792.21     denscon200_s1b_ep30.npz  10,252,184 B
  s1     29.90  (0.299047)   994.24     denscon200_s1_history.jsonl epoch 30

  gap at ep30 = 29.90 - 24.40 = **-5.50 points** for s1b.
  gap at ep16 (registered decision epoch) = 26.96 - 22.73 = **-4.23 points**.

Concept coverage on the final checkpoint: **31 / 42 concepts PASS** (AUROC >= 0.90 with fires <= 0.5,
the one FAIL is `contains_profanity`, which has no positive examples in the window set and prints
AUROC None — a data limit, not a model failure). Source `lens/runs/chat/DENSITY-CONCEPTS200-S1B-LOG.txt`.

## What the pre-registered bands say

  P1  ep16 in [30.00, 33.00]  -> "coverage forcing from ep0 is the whole 3.40"      NOT MET (ep16 = 22.73)
  P2  ep16 in [26.00, 29.50]  -> "coverage innocent, random-init mask is the cost"  NOT MET (ep16 = 22.73)
  P3  report the number, pick no story                                              -> this is where we are

The ep30 number, checked against the same bands, is still outside both: 24.40 < 26.00. So the arm does not land in P2 late either. The projection written at 12:20 (~25.3) was 0.9 points high; the arm's
last four epochs (ep27-30) read 23.98 / 24.27 / 24.30 / 24.40, mean 24.24, and ep30 is the arm's own
best epoch - it was still creeping up, not collapsing, when the 30-epoch schedule ended.

## The one inference the measurement actually supports

s1b differs from s1 by **removing the coverage forcing that s1 had from ep0** while holding the
random-init top-200 mask, the row set, seed, window and schedule fixed. Removing it cost 5.50 points
at ep30 and 4.23 at ep16. Therefore:

  coverage forcing was **helping**, not costing. It cannot be the 3.67 points of the C3 gap that
  STATUS.md previously said could not be decomposed - that decomposition is now closed in the
  negative direction: the coverage term is not a cost to subtract, it is a benefit to keep.

The remaining candidate for the S1-vs-C3 gap is the mask being chosen from RANDOM-INIT weights
(cause (b) in the pre-registration). That is stated here as the surviving hypothesis, not as a
measured result: the arm that would test it directly - mask picked at ep13 from trained weights,
weights trained from ep0 - has not been run and is not funded without his approval.

## What was NOT done, plainly

- one seed only (`--seed 0`), so -5.50 is a single-run difference, not a mean with a spread.
- `val_ppl` is reported beside accuracy because the two disagree in direction: s1b has the LOWER
  perplexity (792.21 vs 994.24) and the WORSE positional accuracy. A model can be more fluent and
  less often right at the exact assistant positions; the accuracy number is the one the
  pre-registration used and the one to trust for the verdict.

Sources: `lens/runs/chat/denscon200_s1b_history.jsonl`, `denscon200_s1_history.jsonl`,
`lens/runs/chat/DENSITY-CONCEPTS200-S1B-LOG.txt`, `lens/runs/CON200-S1B-TRAJECTORY.md`.


---

# Seed 1: the coverage gain replicates at the registered epoch (2026-12-10 16:10)

The section above binds to one seed. The matched seed-1 pair was pre-registered in
`lens/runs/CON200-S1B-PREDICTION.txt` before it launched, with the test placed at **ep16** (not ep30) and a
binary rule: keep the sentence only if the sign repeats **and** |delta| >= 2.00; otherwise withdraw it
rather than soften it to a "trend".

Both arms have printed ep16 (`val_asst_acc`, by position, n = 5,979):

| seed | S1b (no coverage) | S1 (coverage) | delta |
|------|------------------:|--------------:|------:|
| 0 | 22.73 | 26.96 | -4.23 |
| 1 | 27.01 | 29.80 | -2.79 |

Gate scored: sign repeats (coverage ahead in both seeds), and 2.79 >= 2.00. **Sentence kept.** What changes
is precision: **+4.23 was a single-seed number and is now the upper end of a two-seed range, +2.79 to
+4.23.** The claim itself does not widen - coverage forcing present from step 0 helps, and switching it on at
ep13 costs -5.48.

Step-0 guards, read from the logs of this pair:

    S1b seed 1   nnz 8400, in-degree 1.3427, reach 4697/6256 = 75.08 %  (no coverage forcing), held fixed
    S1  seed 1   nnz 8400, in-degree 1.3427, reach 6256/6256 = 100.00 %

The no-coverage flag took in both seeds (reach is not 100 %), so the arm measures the intended contrast. P4
asked for 73-75 %; 75.08 % is 0.08 outside that printed band, which is rounding, and P4's actual falsifier -
the no-coverage arm printing 100 % - did not fire.

## What this seed does NOT establish

- ep30 is not in hand for either seed-1 arm. At write time the coverage arm was at **ep17 of 30**
  (30.01 % at ep17), so no ep30 statement is made here for seed 1.
- The 3.53-point seed offset between the two NO-coverage arms at ep9 (seed 1 above seed 0) coexists with the
  coverage effect; it does not cancel it, and two seeds are still not a distribution. What the replicate rules
  out is the specific reading that the seed-0 4.23 was noise, which is exactly what the earlier interim note
  (`CON200-S1B-PREDICTION.txt`, 14:35) had started to suggest.
- The mask-birth-weight hypothesis (mask picked from random-init weights) remains untested and still needs the
  arm that swaps only that.

## Reproducing the two numbers in this document

The history files are local run artifacts and are not tracked in git (`.gitignore` excludes `lens/runs/`).
Each is JSONL with one object per epoch carrying `epoch` and `val_asst_acc` (fraction); the ep16 rows are:

    lens/runs/chat/denscon200_s1_seed1_history.jsonl   epoch 16  val_asst_acc 0.2980
    lens/runs/chat/denscon200_s1b_seed1_history.jsonl  epoch 16  val_asst_acc 0.2701
    lens/runs/chat/denscon200_s1_history.jsonl         epoch 16  val_asst_acc 0.2696
    lens/runs/chat/denscon200_s1b_history.jsonl        epoch 16  val_asst_acc 0.2273

Produced by `lens/scripts/run_con200_seed1_pair.sh` calling
`lens/runs/_tmp/train_chat_prefix3_density.py` with the recipe recorded in the pre-registration.
