# 16M plain SGD at half the learning rate: does the winning rule have the same knob? (predictions, before the run)

2026-11-08 20:5x IST, written before `lens/scripts/run_datascale_16m_sgd_lr02.sh` is launched.

## Why

The ladder's best arm is now **16M plain SGD at 28.30% / ASST 30.42 / ppl 80.15**
(`lens/runs/DATASCALE-16M-NOGATE.txt:136`), and it has never had its learning rate touched: `lr 0.4 decaying linearly to 0.2`,
the default. Meanwhile the one knob that reliably moved accuracy in this project is *smaller steps per update*: halving the
relgrad step bought **+2.32 / +2.12 / +2.18 pp** at 4M / 8M / 16M, and a quarter step was level with the half.

So the obvious question: is SGD's default lr also above its own optimum? This arm runs the same 16M configuration with
`--lr 0.2` (decaying to 0.1 under the same linear schedule) - everything else identical, ~45 min at SGD's measured speed.

## Predictions

Q1  **A SMALL CHANGE EITHER WAY**: |delta| from 28.30% under **1.5 pp**.
    FALSIFIER: a gain above 1.5 pp means the winning arm has been leaving accuracy on the table, and the ladder's head moves
    tonight; a loss above 1.5 pp means SGD's default was already at or past its optimum and the "smaller steps help" pattern
    does **not** transfer to SGD.

Q2  **DIAGNOSTIC, not a coin flip**: if lr 0.2 *wins*, the smaller-step finding generalises across both rules and becomes a
    statement about the architecture rather than about our optimiser. If it *loses*, the finding was specific to the relgrad
    rule, and every "smaller steps help" sentence must be scoped to `--method ours`. Either outcome is informative; neither is
    assumed.

Q3  **ppl improves or holds** (<= 80.15 at this rung): smaller lr usually means better calibration even when accuracy is flat.
    In our rule the reverse happened (0.25 had worse ppl than 0.5 with higher accuracy), so this is a real test, not a
    formality.

Q4  0 agreement-step / 0 gate-step lines, METHOD standard, STEP RULE plain SGD with lr 0.2 -> 0.1.

Q5  concepts >= 36.

## Limits

* One seed; 28.30 has no measured spread of its own at 16M, so a small win is not decisive.
* Single knob: lr only. If it wins, the next question is whether the gain compounds with 0.1, and that is another arm.
* Gates off, d=256.
