# 16M, our rule at 0.5, SIX epochs: the matched-epoch head-to-head (predictions, before the run)

2026-11-09 11:2x IST, written before `lens/scripts/run_datascale_16m_ours05_ep6.sh` is launched.

## Why this is the arm that decides the rule question at the top

Every comparison so far pits our 3-epoch arm against SGD's 3-epoch arm - except the one that matters most, where SGD has a
six-epoch result and ours does not:

    16M, our rule, 0.5, 3 epochs   26.76%   ppl 71.69
    16M, plain SGD,   3 epochs     28.30%   ppl 80.15    SGD +1.54
    16M, plain SGD,   6 epochs     28.61%   ppl 72.25    SGD +1.54 vs our 3-epoch, +1.85 vs ... nothing yet

Six epochs bought SGD +0.31 pp and 7.90 ppl at this rung. We have never measured what it buys our rule. Until we do, "SGD is ahead
at the head rung" is a statement about two *different* training budgets wearing the same label. Cost: our rule is ~2.5x slower per
epoch, so 16M x 6 epochs is roughly 3.5-4 h - the longest arm tonight, and the reason it is worth writing down first.

## Predictions

G1  **BEATS ITS OWN 3-EPOCH ARM (26.76)** strictly.
    FALSIFIER: at or below 26.76 means extra passes do nothing for our rule at the head rung while they bought SGD +0.31, which
    would make the rule deficit larger under matched budgets, not smaller.

G2  **CLOSES AT LEAST HALF THE GAP TO SGD's 6-EPOCH 28.61**: lands **>= 27.69%** (i.e. within 0.92 of it).
    FALSIFIER: below 27.69 means the deficit under matched epochs is >= 0.92 pp and the honest sentence is that our rule loses at
    the head rung even when given the same budget.

G3  **ppl improves below 71.69** - the one axis where six epochs helped SGD unambiguously (80.15 -> 72.25).

G4  0 agreement-step / 0 gate-step lines, METHOD ours, step named as 0.5, **six** epochs in the log's own schedule line.

G5  concepts >= 36.

## The confound to state in the write-up, not discover later

`--lr-decay 0.5` spreads over the run, so a 6-epoch arm decays more gently and ends at 0.20 where a 3-epoch arm ended at 0.20 having
spent epochs 2-3 at higher lr. Comparing 6-vs-3 therefore compares "more passes at a gentler decay" with "fewer passes at a
steeper one". That is the same caveat recorded for the SGD six-epoch arm, and it applies here identically.

## Limits

* One seed; the 0.31 pp epoch gain SGD showed is itself inside noise, so G2's threshold is a magnitude, not a measurement.
* Long run: if it is killed, the resume runner restarts from the newest epoch checkpoint (same pattern as this morning's 16M arm).
* Gates off, d=256.
