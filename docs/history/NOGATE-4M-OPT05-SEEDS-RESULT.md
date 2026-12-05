# 4M at opt-lr 0.5, three seeds: mean 26.00%, spread 0.26 pp - the step gain survives seeds

`DATASCALE-4M-OPT05-SEEDS.txt`, finished 20:22:01, exit 0. Provenance 2 arms, 0 problems.

    4M windows, gates off, 3 epochs, OUR step rule at --opt-lr 0.5
    seed 0   26.06%   ppl 85.60   concepts 36/36   (DATASCALE-4M-OPT05.txt:154)
    seed 1   26.10%   ppl 85.61   concepts 35/36   (DATASCALE-4M-OPT05-SEEDS.txt:151)
    seed 2   25.84%   ppl 86.02   concepts 36/36   (DATASCALE-4M-OPT05-SEEDS.txt:301)
    mean 26.00%   range 25.84 - 26.10   spread 0.26 pp

## S1-S5

| # | prediction | result | verdict |
|---|---|---|---|
| S1 | each seed 24.5 - 27.5% | 26.10, 25.84 | **PASS** |
| S2 | three-seed spread <= 2.0 pp | 0.26 pp | **PASS** |
| S3 | three-seed mean in 24.2 - 26.5 | 26.00 | **PASS** |
| S3b | mean above EVERY old-step 4M seed (max 24.13) | 26.00 vs 24.13 | **PASS** |
| S4 | 0 gate lines, both arms | 0 | **PASS** |
| S5 | concepts >= 36 in both arms | seed 1 has 35 | **FAIL** |

**S5 failed and it stays failed.** Seed 1's `mentions_a_name` has AUROC **0.9909** but fires on **0.016** of windows against the
0.02 floor (`lens/api.py:174`) - a **0.004** miss on firing rate, the next-rarest concept in that arm firing at 0.043. It is a
threshold verdict, not a lost capability, and `docs/history/CONCEPT-FLOOR-AUDIT.md` shows this is 1 of 569 such verdicts in the
project's whole audit history (8.5% of all concept fails; 75% fail on AUROC). Raising or lowering that floor would reclassify
569 historical verdicts and is a project decision, not mine.

## What the block establishes

**The improvement is not a seed artefact.** Three seeds at 4M give 26.06 / 26.10 / 25.84 - a **0.26 pp** spread - and the
three-seed mean **26.00%** clears the best old-step seed (24.13) by **1.87 pp**. So the earlier single-seed statements hold up.

**The new step is reproducible at this rung, and slightly less noisy than the rule's project-wide figure.** The 1.89 pp spread
quoted in `docs/history/PUBLIC-NUMBER-AUDIT.md:73-74` is the rule's spread across its history; at 4M with this corpus the
measured spread is 0.26 pp (old step, 3 seeds: 0.10 pp). Both are far inside the 1.87 pp gap, which is why the conclusion is
safe in either reading.

Perplexity tracks accuracy here: 85.60 / 85.61 / 86.02 across the three seeds - the tightest three-way agreement on any rung
in this ladder.

## Still open, and what it means for the ladder's story

The step question is settled **within this rule**: ~2.2 pp, constant across rungs, and the improvement survives seeds. But it
does not change the ranking at the top: plain SGD at 16M reaches **28.30%** (`lens/runs/DATASCALE-16M-NOGATE.txt:136`), which
is **1.54 pp above** the best this rule can do at 16M even at the better step (26.76%). The crossing between "our rule wins"
(500k: +2.24 pp) and "SGD wins" (16M: -3.72 pp) is currently unlocated - nothing in the ladder sits between 500k and 16M at the
same rung for both rules. That is the next arm.

## Limits

* Three seeds at 4M only; 8M and 16M remain single-seed at both steps.
* Gates off, width d=256 throughout.
* The mean is published with its range, never as a +- interval.
