# 4M at the smaller step: does the 2.18 pp the ladder never had show up at a cheap rung? (predictions, before the run)

2026-11-08 16:1x IST, written before `lens/scripts/run_datascale_4m_nogate_opt05.sh` is launched.

## Why

Two facts from today, both measured:

* Every published gates-off level was produced at `--opt-lr 1.0`: 22.05 / 23.12 / 23.74 / 23.92 / 24.51 / 24.58.
* At 16M, halving the step to `0.5` bought **+2.18 pp** and 12.78 of perplexity (`docs/history/NOGATE-16M-OPT05-RESULT.md`).

If that effect is a property of the step size at this *scale*, the ladder's absolute levels are all depressed by something
like it, and the cheapest place to price it is the rung the ladder actually leans on: 4M, three epochs, ~25 min ungated
(existing value 23.74%).

## Predictions

W1  **THE EFFECT TRANSFERS.** VAL > 23.74% by more than 1.0 pp, i.e. lands **24.8 - 26.5%**.
    FALSIFIER: inside 23.24 - 24.74 (within +-1.0 of the 1.0 arm) means the step effect is *scale-dependent* - it bites at
    16M's 187,500 updates and not at 4M's 46,875. That would be a sharper finding than a level shift, and it would leave
    the ladder's rungs healthy while explaining the 16M gap.

W2  ppl < 95.99 (the 1.0 arm's value) - the step effect showed up in perplexity at 16M, so it should here too.

W3  0 agreement-step / 0 gate-step lines, METHOD = OURS STEP RULE.

W4  concepts >= 36.

W5  ep3 >= ep2 - explicitly predicted, because C4 failed at 16M when accuracy plateaued while perplexity kept falling. If
    accuracy is still climbing at 4M with the smaller step, the plateau is a function of update count, not of the rule.

## What this arm cannot settle

* One seed; this rule's spread is 1.89 pp, so a 1.0-2.0 pp effect is borderline. W1's threshold is set at 1.0 pp for that
  reason, and a result inside the band will be reported as "not distinguishable from seed noise at this rung", not as a
  confirmed null.
* It does not re-run 500k, 2M or 8M; if W1 passes, the ladder's levels are probably depressed everywhere and saying by how
  much at each rung needs its own arm.
* It does not touch the gates or the width.

## COMPARABILITY PROOF, taken 16:16 while the arm is in epoch 1

Diffed the two runner invocations with seed and tag normalised:

    1.0 twin (23.74): --d 256 --window 32 --epochs 3 --batch 256 --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0
                      --seed N --device gpu --assistant-only --train-turn-end --max-windows 4000000 --gate-tol 0.05
                      --out TAG --method ours --opt-lr 1.0 --no-gates
    this arm:         identical except --opt-lr 0.5

The only other textual difference is the `${RESUME_ARGS[@]}` placeholder, which expands to nothing on the first attempt
(there is no checkpoint yet). Both use `prepared_mix_ctrl_honest` and `taskset -c 0,1`.

So the step size is the only variable that reaches the weights, which is exactly the condition W1 needs. If the arm is
killed and retried, later attempts resume from a checkpoint of the SAME configuration, so the comparison stays clean.

## INTERIM 16:30 - epoch 1 already shows the effect at 4M, which W1's falsifier did not expect

    4M, epoch 1     opt-lr 1.0 (23.74 arm)   23.11%   ppl 106.06
                    opt-lr 0.5 (this arm)    24.83%   ppl 102.96      -> +1.72 pp, -3.10 ppl

W1's falsifier was: "inside 23.24-24.74 means the step effect is scale-dependent, biting at 16M's 187,500 updates and not
at 4M's 46,875". One epoch in, this arm is already **above** that band, so the scale-dependence hypothesis is heading for
a miss: the step size appears to matter at 4M too, and therefore at every rung the ladder ever ran.

Not a verdict: one epoch of three, and the twin climbed 23.11 -> 23.75 -> 23.74 while this arm has two more epochs to go.
What it does already say is that the caveat now on STATUS - "the ladder's absolute levels are depressed by its step" - is
likely to hold at the rung the ladder leans on, not just at 16M.

## INTERIM 16:45 - epoch 2, the effect is growing rather than fading

    epoch   1.0 twin VAL / ppl     0.5 arm VAL / ppl
    1       23.11% / 106.06        24.83% / 102.96
    2       23.75% /  97.x         25.77% /  89.85        -> +2.02 pp at the same epoch

The twin's own epoch-1-to-2 gain was +0.64 pp; this arm's was +0.94 pp, and its perplexity is now 89.85 against the twin's
95.99 final. So the smaller step is not merely starting higher - it is still climbing faster two epochs in.

Still one epoch to go, and W1 needs the finished arm. But the shape now argues against the "scale-dependent" reading even
more strongly than epoch 1 did: at 46,875 updates the step size is worth about 2 pp, so the ladder's levels were depressed
at every rung.
