# 2M with our rule at opt-lr 0.5: the cell that can move the crossing (predictions, before the run)

2026-11-09 10:1x IST, written before `lens/scripts/run_datascale_2m_ours05.sh` is launched.

## Why this arm, now

At 2M plain SGD leads our 1.0 arm by **1.98 pp** (25.10 vs 23.12). But the 0.5 setting has never been run at 2M - and at 4M the
0.5 setting is worth **+2.03 pp** over 1.0 (26.00 vs 23.97). At 500k, measured this morning, it was worth only **+0.92**
(22.97 vs 22.05). So 2M sits precisely between a rung where the step barely helps and rungs where it helps ~2 pp, and the answer
decides whether the rule crossing stays between 500k and 2M or moves above 2M.

Cost: 2M x 3 epochs under our rule is a few minutes (500k took ~3, 4M took 28).

## Predictions

C1  **BEATS OUR 1.0 ARM (23.12)**: lands **24.0 - 26.0**, consistent with a step effect between the 500k (+0.92) and 4M (+2.03)
    measurements.
    FALSIFIER: at or below 23.12 means the step effect is absent at 2M too, and the "+2 pp from 4M up" reading needs its floor
    moved up to 4M.

C2  **THE CROSSING TEST**: against SGD's 25.10, this arm is **too close to call** - I will report the margin with its sign and will
    not claim a crossing unless it exceeds 1.0 pp either way. If it lands above 25.10, the rule crossing moves above 2M and every
    "ours wins only at the smallest rung" sentence needs rewriting.

C3  concepts 36/36 (our 1.0 arm has them all here).

C4  ppl below 104.71 (our 1.0 arm's figure at this rung).

C5  0 gate lines, METHOD ours, step 0.5 named in the log - the same guard the last two arms used.

## Limits

* One seed; 2M has no measured spread of its own in this project (4M gave 0.10 pp across three seeds, 200k gave 3.07).
* It does not re-run SGD at 2M; that number (25.10) is single-seed too, so a sub-1 pp difference is not a settled ordering.
* Gates off, d=256, 3 epochs.

## INTERIM 10:30 (epoch 1 of 3)

    2M, epoch 1     our rule 1.0    22.81%   ppl 118.68   (DATASCALE-2M-NOGATE.txt, ep1)
                    our rule 0.5    24.28%   ppl 120.20   <- this arm
                    plain SGD       22.17%   ppl 176.32   (DATASCALE-2M-SGD.txt, ep1)

The 0.5 arm starts **+1.47 pp** above our 1.0 arm at the same epoch, on slightly worse perplexity - the same
accuracy-over-calibration trade seen at 0.25 on 4M, and the opposite of what 500k did (where the step gained only 0.92 pp by
the end). If that margin holds to epoch 3 it lands near 24.6, inside C1's 24.0-26.0 band and just under SGD's 25.10 final - which
would make C2 a genuine too-close-to-call rather than a clear answer either way. Two epochs to go.
