# 4M with the gates ON at our 0.5 step: what the wall costs at a rung that has a good baseline (predictions, before the run)

2026-11-09 14:0x IST, written before `lens/scripts/run_datascale_4m_ours05_gateson.sh` is launched. This arm is prepared for the
GATE pivot in `lens/runs/PLAN.txt`; it is not queued yet.

## Why

The project's original question - what the concept/agreement gates cost or buy - has not been measured since the ladder moved to
gates-off, and it has never been measured at a rung with a settled baseline. 4M with our rule at `--opt-lr 0.5` is the natural
place: **26.00% / ppl 85.60 / 36-36** over three seeds (26.06 / 26.10 / 25.84), which is the tightest baseline in the project.

The gates refuse a step when the batch/held-out gap or the assistant-agreement test fails. Every ladder arm since 500k runs
`--no-gates`, so the ladder's own numbers say nothing about whether the gates help, hurt, or are inert at this scale.

## Predictions

H1  **THE GATES COST ACCURACY HERE**: lands **below 26.00%** (strict). Predicted 24.0-26.0.
    FALSIFIER: at or above 26.00 means the gates are free on held-out accuracy at this rung - which would make gates-off the
    wrong default for the ladder and every published gates-off number a lower bound on what the method can do.

H2  **CONCEPTS DO NOT DEGRADE**: >= 36/36, the gates-off arm's figure. The gates' stated purpose is concept/agreement fidelity, so
    losing concepts while gaining nothing would be a strong negative result.

H3  ppl **<= 85.60** (the gates-off arm's).

H4  **THE GATES ACTUALLY FIRE.** The log must show a non-zero count of gate-refusal lines. If they never fire, this arm is a null
    test and cannot support any conclusion about the gates - that is a FAIL of H4 regardless of H1-H3, and it is the check that
    makes the other three meaningful.

H5  cost **<= 40 min** at this rung (28 min measured for gates-off 4M arms).

## What this cannot settle

* One seed. A sub-1 pp difference against a 0.26 pp three-seed spread would be meaningful, but a larger one is not resolvable here.
* It measures accuracy/ppl/concepts only - not the wall's stated benefit (refusing low-confidence steps), which needs a
  calibration or refusal-quality metric this arm does not produce.
* d=256, 3 epochs, window 32, unchanged.
