# 500k with our rule at opt-lr 0.5: 22.97% - the step is worth less here, and the small-data win is worth more

`DATASCALE-500K-OURS05.txt`, finished 10:15:15, exit 0, three epochs, `METHOD: OURS STEP RULE`, `--opt-lr 0.5`, gates off.

    500k windows, gates off, seed 0, 3 epochs, our rule at --opt-lr 0.5
    VAL    22.97%      ppl 139.47      concepts 36/36
    our 1.0 arm at the same rung: 22.05% / ppl 140.27
    plain SGD at the same rung:   19.81% / ppl 221.78

## B1-B5

| # | prediction | result | verdict |
|---|---|---|---|
| B1 | strictly above 22.05, predicted 23.0-25.5 | **22.97%** (+0.92) | strict **PASS**, band **FAIL** by 0.03 pp |
| B2 | concepts stay 36/36 | 36/36 | **PASS** |
| B3 | ppl < 140.27 | 139.47 | **PASS** (by 0.80) |
| B4 | 0 gate lines, METHOD ours, step 0.5 | 0 / ours / norm 0.5 | **PASS** |
| B5 | gap to SGD stays >= 3 pp | **+3.16 pp** | **PASS** |

## Two things, one of which was not predicted

**1. The step effect is smaller at the bottom rung.** +0.92 pp here against +2.32 / +2.12 / +2.18 at 4M / 8M / 16M. So the
"constant handicap" reading needs a floor in it: the step matters about 2.2 pp once there is data, and less when there is not.
Caveat on the caveat: 500k is the noisiest rung in this project (the 200k rung spread 3.07 pp across seeds), so 0.92 pp is not
distinguishable from noise here - what can be said is that it is **not** another 2.2 pp.

**2. The one rung our rule wins, it wins by more than the step correction explains.** At our better setting the 500k gap to plain
SGD is **3.16 pp** (22.97 vs 19.81), not the 2.24 pp the old table showed. That was B5 and it was the point of the arm: the
small-data advantage is not an artefact of comparing our worse setting with SGD's default.

B1's band missed by **0.03 pp** and is recorded as a FAIL rather than being widened - the same treatment U1 got at 2M for a 0.10 pp
miss. A band that moves after the result is not a band.

## What this does to the comparison table

    500k   our rule 1.0   22.05      our rule 0.5   22.97      plain SGD 19.81
    2M     our rule 1.0   23.12      our rule 0.5   not run    plain SGD 25.10
    4M     our rule 1.0   23.97      our rule 0.5   26.00      plain SGD 26.51
    16M    our rule 1.0   24.58      our rule 0.5   26.76      plain SGD 28.30 (six epochs: 28.61)

The crossing between the rules is unchanged (between 500k and 2M): at 500k ours wins by 3.16, at 2M SGD wins by 1.98 even against
our 1.0 arm. But the 2M cell for our 0.5 setting is still empty, and if the step is worth ~2 pp there as it is at 4M, the crossing
could sit above 2M. That is the next arm and it is cheap.

## Limits

* One seed on the noisiest rung in the ladder.
* It does not fill the 2M cell, which is the one that could move the crossing.
* Gates off, d=256; 3 epochs.
