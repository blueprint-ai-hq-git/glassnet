# 16M at the step size the 3-seed sweep actually preferred (`--opt-lr 0.5`): predictions, before the run

2026-11-08 11:30 IST, written before `lens/scripts/run_datascale_16m_ours05.sh` is launched.

## Why

The 16M pair now running compares **two complete optimisers, each with its own step size**: relgrad at `--opt-lr 1.0`
against SGD at `--lr 0.4`. The one 3-seed sweep this project has (`lens/runs/OPT-VS-SGD.txt`, 1.5M windows, 12 epochs) used
`--opt-lr 0.5` for relgrad and `--lr 1.0` for SGD, and it found our rule **+0.78 pp** with a **1.89 pp** seed spread -
i.e. level, inside its own noise.

So if the running arm shows the overshoot signature (accuracy flat while perplexity falls), the first thing to test is not
"is our rule bad" but "was this arm's step simply too large". `--opt-lr 0.5` is the value that was measured to work.

## Predictions

Z1  **ACCURACY RECOVERS.** VAL > the `--opt-lr 1.0` arm's final VAL at the same rung, by more than 0.5 pp.
    FALSIFIER: within +-0.5 pp means the step size is not the issue and the epoch-1 gap was something else (seed, or the
    rule itself at this data scale).

Z2  **WHERE IT LANDS.** 24.5 - 28.5% VAL. That is deliberately wide: the only prior is a 3-seed mean of 28.59% at 1.5M
    windows/12 epochs (a different regime), and the current 16M run sits near 24.5%. Naming a narrow band here would be
    pretending to a precision the evidence does not have.

Z3  **PERPLEXITY.** ppl <= 86.0 (the 1.0 arm's epoch-2 value). A smaller step should be slightly worse on this, so this
    prediction is deliberately the harder direction.

Z4  MECHANICAL. 0 gate lines, METHOD reads OURS STEP RULE, 3,811,534 params.

Z5  CONCEPTS >= 36.

## What this arm cannot settle

* One seed. Per the 11:00 finding, relgrad's own seed spread is 1.89 pp, so this arm can say "the step size matters" or
  "it does not", but not "our rule beats SGD" or the reverse.
* It is not the matched pair - the matched pair is the running arm against the other loop's SGD arm. This is a
  within-rule step-size probe at the same data, and it is reported as such.
* It does not test the gates (still off) and does not test width (still d=256).

## INTERIM 15:00 - epoch 1 recovers 2.09 pp at the smaller step (NOT a verdict)

    arm                  ep1 VAL   ep1 ASST   ep1 ppl
    opt-lr 1.0            24.65%     26.57%    88.27
    opt-lr 0.5            26.74%     28.56%    78.79     <- this arm, epoch 1 of 3
    plain SGD (lr 0.4)    27.27%     28.96%    96.20

Z1 asked for "recovers by more than 0.5 pp": at epoch 1 the smaller step recovers **2.09 pp**, and it also drops perplexity
by 9.48. That is a large move for a single hyperparameter and it is the direction the overshoot reading predicted - the
1.0 step was too big for 187,500 updates.

It is still **one epoch of three**, and this arm is not yet comparable to the finished ones: the 1.0 arm finished at 24.58%,
and a first epoch above the other arm's *final* is exactly the shape that has misled this project before (200k, 4M). The
verdict waits for epoch 3 and `compare_16m_optimisers.py`, which already has the three Z1 branches written and tested.

Recorded now, before epochs 2 and 3, so the reading cannot be reversed after the fact.

## IMPLICATION FOUND WHILE THIS ARM RUNS: the whole gates-off ladder used the step size under test

Grepped every gates-off ladder runner rather than assuming (`lens/scripts/`):

    run_datascale_500k_nogate_s0.sh    --opt-lr 1.0
    run_datascale_2m_nogate.sh         --opt-lr 1.0
    run_datascale_4m_nogate.sh         --opt-lr 1.0
    run_datascale_4m_nogate_ep6.sh     --opt-lr 1.0
    run_datascale_8m_nogate.sh         --opt-lr 1.0
    run_datascale_4m_nogate_seeds.sh   --opt-lr 1.0

So **every published rung of the gates-off ladder - 22.05 / 23.12 / 23.74 / 23.92 / 24.51 - ran at the step size this
probe is testing as too large.** The one place 0.5 was ever measured is the 3-seed sweep at 1.5M windows and 12 epochs
(`lens/runs/OPT-VS-SGD.txt`), which is where the +0.78 pp / 1.89 pp spread figures come from.

What that does and does not damage, stated before the probe finishes:

* **Deltas between rungs are probably safe.** Every rung shares the same step, so a constant handicap cancels in
  4M -> 8M (+0.77) and 2M -> 4M (+0.62). What is *not* safe is any claim that the ladder's absolute levels are what this
  configuration can reach - if 0.5 is better, every rung sits below its own potential.
* **The comparison against plain SGD is not safe at all.** That pair differs in step size as well as rule, which is why
  today's -3.72 pp was ambiguous from the start. The probe is what makes it unambiguous.
* **It does not retroactively invalidate the 3-seed sweep** (that one used 0.5), but it does mean the sweep and the ladder
  were never measuring the same configuration, and no sentence should mix their numbers.

If Z1 holds at epoch 3, the honest next step is a step-size check at one ladder rung (4M is cheapest, ~25 min) before any
of these absolute levels is quoted as the configuration's ceiling. That is a decision for Yahya, not something to launch
silently.

## INTERIM 15:30 - epoch 2, two curves now clearly different in shape

    epoch   opt-lr 1.0 VAL / ppl      opt-lr 0.5 VAL / ppl
    1       24.65% / 88.27             26.74% / 78.79
    2       24.49% / 86.04             26.85% / 72.94

At 0.5 the accuracy is still climbing (+0.11 from ep1) while perplexity falls another 5.85. At 1.0 the accuracy was already
flat by epoch 2 (-0.16) with perplexity falling more slowly. Same data, same seed, same number of steps: only the size of
each step changed, and the two curves have different shapes, not just different heights.

That is the strongest form this evidence can take before epoch 3: a shape difference is harder to explain by noise than a
level difference, though one seed still cannot price it (1.89 pp spread for this rule).

Still not a verdict. Epoch 3 and the three-branch comparator decide, and Z1 remains "recovers by more than 0.5 pp".
