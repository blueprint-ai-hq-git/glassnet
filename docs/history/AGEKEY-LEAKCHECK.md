# The delayed-recall probe carried its own answer at short delay (2026-12-10)

## Why this exists

`lens/runs/AGEKEY-PROBE.txt` reports the age-key arm beating the pre-age-key bank by +63.38 points at delay 8
(83.20% against 19.82%, chance 3.12%). That file also printed one line nobody acted on:

```
P1 wiring check (delay 1 near chance means no leak): agekey 100.00% plain 100.00% -> SUSPECT: both high at delay 1
```

P1 was written as "if both arms are high everywhere the wiring leaks". Both were at ceiling at delay 1, so every
number in that file has carried an unanswered objection since 2026-11-19. This document answers it with a
measurement instead of an argument.

## What was measured

`tools/delayed_recall_leakcheck.py` (launcher `lens/scripts/run_agekey_leakcheck.sh`) trains two **memory-ablated**
arms on the identical task, data stream, seed and 3,000 steps as the working arm:

```
nobank        out = hseq[:, -1]        the bank read is removed entirely; the answer cannot come from storage
randcontent   the bank reads a window filled with random tokens independent of x[:,0]
```

Both arms keep `age_emb` present at zero, so the ablation is the only difference. Chance is 3.12% (V=32); the
ceiling used for a leak call is 3x chance = **9.38%**.

## Result (seed 0, 3,000 steps)

```
delay  nobank     randcontent   verdict
1      92.97%     52.73%        CONFOUNDED
2      27.25%     13.77%        CONFOUNDED
4       5.37%      4.88%        clean
8       2.54%      2.73%        clean
```

Raw logs: `lens/runs/AGEKEY-LEAKCHECK-20261210-2054.log` (delays 1,2) and `...-2055.log` (delays 4,8), both local run
artifacts, which is why the numbers are quoted here.

## What it means

**The leak is not in the bank's wiring - it is in the probe's feature extractor.** `hs_of()` runs a recurrent
`tanh(emb[x_t] @ Wx + h @ Wh)` over the whole sequence, so the token at position 0 is carried into the last hidden
state by the recurrence itself. `nobank` reaching **92.97% at delay 1 with no memory at all** is that channel, and
it decays as the recurrence does: 92.97% -> 27.25% -> 5.37% -> 2.54% at delays 1, 2, 4, 8.

Consequences, stated as narrowly as the data allows:

- The **delay 1 and delay 2 lines in `AGEKEY-PROBE.txt` are not evidence about the bank** - the answer is reachable
  without it at those delays (nobank 92.97% / 27.25%, both above the 9.38% ceiling).
- The **delay 8 headline survives**: at delay 8 the ablated arms sit at 2.54% and 2.73%, i.e. below chance, so the
  bank is the only route to the answer and 83.20% against 19.82% is a difference in the bank, not in the shortcut.
  Delay 4 (5.37% / 4.88%) is clean by the same rule.
- P1's SUSPECT flag is **explained, not re-scored**. P1 as written stays failed: it cannot distinguish a bank leak
  from a feature-extractor leak, and a check that cannot tell two failures apart is a badly specified check. It was
  not "passed in spirit" - it was replaced by an ablation that separates the two.

## What is still open

Whether the same recurrent channel contaminates any other probe in `tools/` that calls `winmem.forward_batch` with a
recurrent feature extractor. Any such probe must report a `nobank` row or it cannot claim the bank did the work.
That is a check to run, not a result - it has not been run.

Reproduce:

```
STEPS=3000 DELAYS=1,2,4,8 bash lens/scripts/run_agekey_leakcheck.sh
```
