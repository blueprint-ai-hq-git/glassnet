# 500k plain SGD at lr 0.8: was the small-data loss a schedule artefact? (predictions, before the run)

2026-11-09 08:5x IST, written before `lens/scripts/run_datascale_500k_sgd_lr08.sh` is launched.

## Why

The one rung where our rule beats plain SGD is 500k, and the new concept/ppl columns say why that result may be an artefact
(`docs/history/RULE-COMPARISON.md`): at 500k SGD has **31/36** concepts and **ppl 221.78** against our 36/36 and 140.27. From 2M
upward it has all 36 and its ppl gap narrows to nothing at 16M (80.15 vs 84.47, SGD better). That is the signature of an
under-trained arm, not a worse rule.

SGD's schedule is fixed: lr 0.4 decaying linearly to 0.2, three epochs, whatever the corpus size. At 500k that is 1/32 of the
16M arm's data for the same lr. This arm doubles the lr to 0.8 (decaying to 0.4) at 500k and changes nothing else. Cost at SGD's
measured speed: ~3 minutes.

## Predictions

A1  **THE GAP NARROWS**: lands **>= 20.9%** (i.e. within 1.1 pp of our 22.05%, against 19.81% at lr 0.4).
    FALSIFIER: at or below 20.9% means the small-data advantage is not a step-size artefact and the crossing at 500k-2M stands
    on the rule, not the schedule.

A2  **CONCEPTS RECOVER**: >= 34/36, against 31/36 at lr 0.4. Under-training should show up here first, since the 500k loss was
    concentrated in five missing concepts.

A3  **ppl improves below 200** (from 221.78) - the same claim on calibration.

A4  0 agreement-step / 0 gate-step lines, METHOD standard, lr 0.8 -> 0.4.

A5  **cost under 6 minutes**, so this is a cheap question rather than a commitment.

## What it cannot settle

* One seed, one rung. It tests whether *this* rung's result is schedule-dependent, not whether the crossing moves everywhere.
* If A1 passes, the honest next step is 2M at lr 0.8 as well - the rung where SGD already leads - to see whether the crossing
  moves down or disappears. That is a separate ~7 min arm and is not assumed here.
* Gates off, d=256, seed 0.
