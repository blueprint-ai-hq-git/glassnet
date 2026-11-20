

---

# THE "CONCEPT SHARE" METRIC OVERSTATES THE NAMED LAYER BY UP TO 60x WHEN CONCEPTS CANCEL (2026-11-20 09:50)

Found by reading `lens/concepts.py` while the rank-boost arm finished, then proved with the exact arithmetic the file uses.

## The flaw, in one line

`concept_share` divides `sum(|contribution|)` by a denominator built from `|residual|`, where the residual is a single **signed** remainder. The
numerator counts concepts **disagreeing with each other**; the denominator cannot see that disagreement. So whenever concept contributions partly cancel,
the ratio inflates - and it inflates without bound as the cancellation grows.

## Proof on the exact formulas in the file

```
case A  concepts agree        contributions [2.0, 1.5, 0.5], bias 0.2, logit 7.4
        old concept_share 0.556 | signed concept +4.00 | direct +3.20 | cancellation 1.000

case B  concepts cancel       contributions [3.0, -3.0, 0.1], bias 0.2, logit 7.4
        old concept_share 0.462 | signed concept +0.10 | direct +7.10 | cancellation 0.016
        -> the named layer NET contributes 1.4% of the logit while the metric reports 46%   (33x overstatement)

case C  direct path carries it contributions [5.0, -4.9, 0.0], bias 0.2, logit 20.0
        old concept_share 0.334 | signed concept +0.10 | direct +19.70 | cancellation 0.010
        -> 0.5% of the logit reported as 33.4%                                                 (66x overstatement)
```

Every reconstruction is exact to 1e-9 in all three cases, so the decomposition itself was always right - it is the **ratio** that was not.

## The fix, applied

`explain(verify=True)` now also reports the **signed** terms, which reconstruct the predicted logit exactly:

```
bias_term + concept_signed + direct_term == predicted_logit     (checked, tolerance 1e-6)
```

plus `cancellation = |concept_signed| / concept_abs` (1.0 = no cancellation, 0.01 = the concepts nearly annihilate). The old two fields are kept so no
existing output changes meaning silently, but they now travel with the numbers that make them interpretable.

## What this means for numbers already published

The **"decision coverage: the concept layer carries a median 18.00% of the predicted logit at d512 and 8.89% at d1024"** figure in `PLAN.txt` is a
statement of **concept mass**, not of share of the decision, unless it was derived some other way. It must be **re-derived with the signed terms** before
it is quoted again. It is not retracted here - the derivation tool needs checking first - but it can no longer be read as "the named layer decides
8.89% of the answer". If the concepts cancel as they do in case B, the true figure could be far smaller, which strengthens rather than weakens the
existing conclusion that the direct pathway dominates and `explain()` cannot see it.

## Queued, not done

The model-level measurement (run `explain(verify=True)` on `exposure_d1024_e9_s0_best` and report signed terms, cancellation and reconstruction across
200 windows) needs the chat module plus the 1.1 GB corpus, so it is not a 2-minute job and was not attempted while a trainer held the cores.
