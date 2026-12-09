# The naming half of gate G435, measured: full vocabulary coverage costs names as well as accuracy

Run 2026-12-09 20:00 IST on `lens/runs/chat/denscon200_s1_ep30.npz` (10,253,188 bytes, epoch 30 of 30).

## What was owed

Gate G435 asked three things of the CON200 arm: held-out ASST, the firing-law intercept `b_200`, and the parameter-free
name count `n_pf`. The first was already measured (29.90%, a 28.72-point cost against the matched 2,980-wire arm's
58.62%). The last two had no instrument: `lens.api.audit` prints AUROC and firing rate at a fixed 0.5 cut, and a fitted
cut may not be published alone (G438).

## The instrument

`lens/scripts/audit_names_density.py`, launcher `lens/scripts/run_name_audit_s1.sh` (nice 19, ionice c3). It rebuilds the
42 concepts from `chat_concepts_wide_all` (the module the arm trained with, train windows rebuilt exactly as the trainer
built them), loads every parameter tensor from the checkpoint by name with a shape check, and scores 4,000 equally spaced
held-out windows - 56.1% of the 7,130 that exist - the same sample the trainer's own audit uses.

Two checks before any number is believed:

- the shipped 0.5 cut counts **32 of 42**, which is exactly what the arm's own fidelity audit printed at 19:33
  (`DENSITY-CONCEPTS200-S1-LOG.txt`);
- the unit the lift floor removes from the matched arm, `is_a_question`, is also the one it removes here
  (p@k 0.623, lift 1.18, PLANS §431.5).

## Numbers

| measure | denscon200_s1 (8,400 wires, 100% reach) | densconmatch_s0 reference |
|---|---|---|
| shipped 0.5 cut | **32 of 42** | 0 of 40 |
| parameter-free gate, p@k >= 0.5 AND lift >= 1.25 | **14 of 24 measurable** | **19 of 25 measurable** |
| concepts with >= 30 positives (instrument ceiling, G439) | 24 of 42 | 25 of 42 |
| firing law `logit(fires) = a*logit(support) + b` | a 0.3169, **b -1.2749**, R^2 0.155 | a ~0.27, b ~-0.3, R^2 0.79-0.88 |

G438 pair on one denominator (the 18 concepts with >= 30 positives on half B): a threshold fitted on half A and scored on
half B names **18**, the parameter-free gate names **8**. The two are printed together because they measure different
claims (a deployable procedure versus a selection-free one), not because one corrects the other.

The pre-registered prediction for `b` was 0.70-0.95. Measured: **-1.27**. The prediction missed, and it missed in sign;
the slope, predicted by the family at ~0.27, came out 0.3169. R^2 0.155 says that on this arm support explains little of
which concepts fire - reported as measured, with no cause invented after the fact.

## One error, logged

The first version of this audit gated on lift alone and reported 23 of 24. That is not the registered gate: lift alone
passes a rare concept at precision 0.30 (`mentions_a_quantity`: lift 14.11, p@k 0.222), which is a name that fires mostly
wrong. Re-gated to p@k >= 0.5 AND lift >= 1.25 the answer is 14 of 24. The wrong number existed for four minutes.

## What this changes

Both halves of G435 now agree: one concept per word is worse on language (28.72 points) **and** worse on names (19 -> 14
measurable units). The earlier hope that the cost sat only in the answer head is refuted by measurement, not by argument.

Not measured, stated so no one reads more: per-concept `b_k` (the law above is cross-concept, one point per concept), a
second seed for this audit, and any CON200 checkpoint other than ep30.
