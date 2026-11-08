# 16M, our step rule: 24.58% - and plain SGD beats it by 3.72 pp

`DATASCALE-16M-OURS.txt` (final VAL line), finished 12:40:46 after resuming from ep2, exit 0.

    16M windows, gates off, seed 0, 3 epochs, d=256, batch 256, OUR step rule (--opt-lr 1.0)
    VAL    24.58%      ASST 26.40%      ppl 84.47      concepts **35/36**
    path   24.65 (88.27) -> 24.49 (86.04) -> 24.58 (84.47)
    ASST   26.57 -> 26.36 -> 26.40
    mechanical  0 agreement-step lines, 0 gate-step lines, 1 attempt after the external stop

## The pre-registered verdicts (Y1-Y5)

| # | prediction | result | verdict |
|---|---|---|---|
| Y1 | VAL > 24.51% strict | 24.58% | **PASS by 0.07 pp** - inside any noise, see below |
| Y2 | lands 24.7 - 25.4% | 24.58% | **OUTSIDE** (low side) |
| Y3 | ppl < 87.55 | 84.47 | **PASS** |
| Y4 | 0 gate lines, METHOD = OURS STEP RULE | 0 / 0 | **PASS** |
| Y5 | concepts >= 36 | 35/36 | **FAIL** - `mentions_a_name` AUROC 0.9982 but fires 0.018 |

Y1 is a pass on paper and meaningless in practice: 0.07 pp against a **1.89 pp** seed spread for this rule
(`docs/history/PUBLIC-NUMBER-AUDIT.md:73-74`). It is recorded as PASS because that is what the threshold says, and it is
labelled as noise because that is what it is.

Y5's failure is a coverage failure, not a discrimination one: `mentions_a_name` separates its concept almost perfectly
(AUROC 0.9982) but activates on 1.8% of rows, below the audit's firing floor. The name means what it says; it rarely says it.

## The matched pair: SGD wins, and the prediction I wrote was wrong

    16M, identical corpus/windows/seed/epochs/batch, only the optimiser differs
    ours (relgrad, --opt-lr 1.0)   24.58% VAL   26.40% ASST   ppl 84.47
    plain SGD (--lr 0.4)           28.30% VAL   30.42% ASST   ppl 80.15
    delta                          -3.72 pp

I predicted (before either arm finished) that our rule would still win, by less than the 2.24 pp it won at 500k, and
`compare_16m_optimisers.py` applies that rule mechanically:

    VERDICT: PREDICTION FALSIFIED - SGD wins at 16M by 3.72 pp.

**What that means, stated plainly.** The 500k result (ours 22.05 vs SGD 19.81, +2.24 pp) is a small-data result. At 16M
windows the ordering is reversed and the margin is larger than the one it reverses. Any sentence that treats our step rule
as an unconditional improvement over SGD is wrong at this scale and must be rewritten - the public page included, where
STATUS still carries "+2.24 pp" as the optimiser's headline property.

## The overshoot hypothesis: supported, and it was written down first

At 10:45, before epochs 2 and 3 existed, I recorded: if relgrad's fixed-size unit step is overshooting at this scale, its
accuracy should plateau or fall while its perplexity stays low. Measured:

    accuracy   24.65 -> 24.49 -> 24.58      (net -0.07 pp over two epochs)
    perplexity 88.27 -> 86.04 -> 84.47      (net -3.80, still falling)

That is the predicted signature, and the stated falsifier (strong climbing) did not occur: ep3 - ep2 = +0.09, inside the
+0.3 the prediction allowed. SGD, with decaying steps, climbed 27.27 -> 27.90 -> 28.30.

This is a mechanism consistent with the data, not a proof of it: one seed, and a step-size probe at `--opt-lr 0.5`
(`run_datascale_16m_ours05.sh`, Z1-Z5 already written) is the arm that would test it directly.

## What this arm does not say

* Not a proof that our rule is worse in general: it is one seed, and this rule's own seed spread is 1.89 pp. The 3.72 pp
  gap exceeds that, which is why it is reported as a real reversal rather than a wobble - but two seeds would settle it.
* Not a claim about the gates (still off here) or about width (still d=256).
* The 37.37% headline is unaffected: it was produced by plain SGD, not by this rule.

## Provenance, checked after publication rather than before it

I published this arm's numbers and only then ran `verify_wall_ab_ckpt.py` on both logs. That order was wrong; the result is
clean, so it is recorded here rather than as a correction:

    datascale_16m_ours_s0   24.58%  ppl 84.47  35/36  params 3,811,534  best=ep3  sha True  arrays True  meta: seed ok,
                            direct=off/False, ep3            -> 0 problems
    datascale_16m_nogate    28.30%  ppl 80.15  36/36  params 3,811,534  best=ep3  sha True  arrays True  meta True
                                                              -> 0 problems

So both 16M numbers quoted on STATUS rest on checkpoints that match the log lines that carry them, including the
resumed arm - whose ep1/ep2 came from before the external stop and whose ep3 came after the resume. The verifier reads the
mixed log correctly because it skips blocks without a final line (the killed attempt wrote none).
Lesson kept: provenance is cheap (seconds, CPU only) and belongs BEFORE the public edit, not after it.
