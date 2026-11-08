# 4M at opt-lr 0.5, seeds 1 and 2: putting a spread on the step that improved everything

2026-11-08 19:3x IST, written before `lens/scripts/run_datascale_4m_opt05_seeds.sh` is launched.

## Why

Every gates-off number in this project is seed 0 - the old step and the new one alike. Today's central claim (the `1.0` step
costs ~2.2 pp) is far outside any plausible seed spread, so it stands. But two things do not:

* the size of the improvement (+2.12 to +2.32 pp across rungs) rests on single seeds;
* the "0.25 and 0.5 are on a plateau" reading leans on a 0.72 pp difference that is *inside* the rule's 1.89 pp spread
  (`docs/history/PUBLIC-NUMBER-AUDIT.md:73-74`).

This block runs the 4M rung at `--opt-lr 0.5` for seeds 1 and 2 - the rung where the ladder is cheap and the effect is
largest - so the new step gets a measured spread rather than a borrowed one.

## Predictions

S1  **EACH SEED LANDS 24.5 - 27.5%** (26.06 +- 1.5, the old-step spread halved).
    FALSIFIER: outside that band means the new step is noisier than the old one, which would weaken - not strengthen - every
    per-rung claim built on it.

S2  **THE SPREAD ACROSS THREE SEEDS (26.06, s1, s2) IS <= 2.0 pp.** The old step's 4M spread was 0.10 pp, so a much wider
    spread at 0.5 would be a real surprise.
    FALSIFIER: > 2.0 pp means the improvement is less well determined than its single-seed point estimates suggest.

S3  **THE THREE-SEED MEAN STAYS ABOVE EVERY OLD-STEP 4M SEED** (23.74 / 24.13 / 24.03). This is the claim that matters: the
    step improvement survives seed variation.

S4  0 gate lines in both arms, METHOD = OURS STEP RULE.

S5  concepts >= 36 in both arms.

## What this block cannot settle

* It does not re-test 0.25; the plateau question needs paired seeds at both settings to be answered, which is a four-arm block.
* It says nothing about 8M or 16M spreads - those remain single-seed and are labelled so.
* Gates off, width d=256, unchanged.
