# CON200 S1b at epoch 14: mask-from-random-init and no coverage both cost accuracy

Written 2026-12-10 10:0x while S1b is still running (epoch 14 of 30). Every number below is read
from the arms' own `lens/runs/chat/*_history.jsonl`, key `val_asst_acc` (BY POSITION assistant-turn
accuracy), converted to percent. Nothing here is projected into the table; the projection is labelled.

## Matched-epoch valley: S1 vs S1b (one change: --freeze-mask instead of --density-partition)

| epoch | S1 asst% | S1b asst% | diff  | S1 concept_loss | S1b concept_loss |
|-------|----------|-----------|-------|-----------------|------------------|
| 1     | 15.91    | 12.64     | -3.26 | 0.8793          | 0.8298           |
| 2     | 18.35    | 16.09     | -2.26 | 0.3673          | 0.3299           |
| 3     | 21.04    | 16.79     | -4.25 | 0.3285          | 0.3024           |
| 5     | 22.81    | 19.20     | -3.61 | 0.3403          | 0.3391           |
| 8     | 24.92    | 20.30     | -4.62 | 0.3563          | 0.4164           |
| 10    | 25.87    | 21.04     | -4.83 | 0.3676          | 0.4201           |
| 12    | 26.29    | 21.61     | -4.68 | 0.3768          | 0.3983           |
| 14    | 26.34    | 22.48     | -3.86 | 0.3972          | 0.3637           |

S1b is BELOW S1 at every one of the eight matched epochs, mean gap -3.92 points (range -2.26 .. -4.83).
Files: lens/runs/chat/denscon200_s1_history.jsonl, lens/runs/chat/denscon200_s1b_history.jsonl.

## What that means for the pre-registered question

`lens/scripts/run_density_concepts200_s1b.sh` states the purpose: split the 3.40-point gap between
S1 (partition from scratch, ep16 26.96) and C3 (partition from ep13, ep16 30.36) into
"coverage was on for epochs 0-13" vs "the mask was picked on random-init weights".
Prediction on file (`lens/runs/CON200-S1B-PREDICTION.txt`): P1 30.00-33.00 at ep16 = coverage explains
the gap; P2 26.00-29.50 = it does not.

At ep16 the trend required by P1 would need +7.5 points in two epochs; S1b has gained +0.87 in its
best two-epoch stretch (ep12->ep14). PROJECTION, not a result: S1b lands near 23, i.e. below BOTH
band edges. If that holds, neither explanation in the pre-registration covers it - the arm is worse
than the from-scratch partition arm it was meant to explain - and the honest reading is that the
random-init mask fixed from step 0 loses about as much as both other hypotheses predicted combined.

## Context table (all denscon arms on disk, best val_asst%, as of 10:0x)

| arm                        | epochs logged | last asst% | best asst% | best @ep | final concept_loss |
|----------------------------|---------------|------------|------------|----------|--------------------|
| densconmatch_s0            | 30            | 58.62      | 58.62      | 30       | 0.5085 |
| denscon200_s0              | 21            | 36.80      | 36.96      | 20       | 0.3869 |
| denscon200_s0frozenonly13  | 3             | 35.84      | 35.88      | 15       | 0.3760 |
| denscon200_s0frozenf13     | 3             | 30.36      | 30.36      | 16       | 0.3660 |
| denscon200_s1              | 30            | 29.90      | 30.01      | 29       | 0.4675 |
| denscon200_s1b             | 14 (running)  | 22.48      | 22.48      | 13       | 0.3637 |
| denscon20_s0               | 30            | 17.14      | 17.49      | 26       | 0.2128 |

Note on the s0frozen* rows: only 3 epochs are in their history files while their best epoch is 15/16,
so those files are truncated/resumed and the "epochs logged" column is not comparable - their best
values come from the log json, not from a full curve. Do not read those two rows as 3-epoch training.
