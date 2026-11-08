# The concept fire floor: what it actually costs, measured across every arm on disk

Question raised by seed 1 of the 0.5 block (`mentions_a_name`, AUROC 0.9909, fires 0.016, FAIL at a 0.02 floor): **is the
fire floor quietly penalising rare-but-detectable concepts across the project, or is it a rounding nuisance?**

Read-only scan of every concept-audit line in `lens/runs/*.txt`. No thresholds changed, no arms re-run.

    audit lines parsed                 17,133
    FAIL lines                          6,711
      AUROC below bar only              5,061   (75.4%)
      both below                        1,060   (15.8%)
      fires below floor ONLY              569   ( 8.5%)
      no measurement (AUROC None)          18   ( 0.3%)
      both printed above bar AND FAIL        3   <- see below

## Answer

**The fire floor is not the main driver of concept failures.** Three quarters of every concept FAIL in this project is an
AUROC miss; the floor alone accounts for 569 of 6,711 (8.5%). So the floor is not systematically hiding a large set of
detectable-but-rare concepts - but it *does* decide 8.5% of the verdicts on its own, and those cases are exactly the ones a
reader should be able to see, because "AUROC 0.99, FAIL" is otherwise inexplicable.

## The three contradictions, and their cause

    GATE-TOL-SWEEP.txt:298   is_a_list          AUROC 0.5500  fires 0.079  FAIL
    LAMCONCEPT.txt:1942      is_an_agreement    AUROC 0.5655  fires 0.020  FAIL
    WALL-REP.txt:767         mentions_health    AUROC 0.5500  fires 0.429  FAIL

Not a bug in the verdict - a bug in the **display**. The audit compares full precision (`lens/api.py:174`,
`pass = au >= 0.55 and fires >= 0.02`) but printed AUROC to 4 dp and fires to 3 dp, so `0.54997` printed as `0.5500` and
`0.01961` printed as `0.020`. The verdict was right and the printed numbers appeared to contradict it - the exact failure
mode this project keeps catching elsewhere: a right number beside a verdict that looks wrong, or the reverse.

**Fixed** in `lens/scripts/train_chat.py`: both fields now print to 5 dp, which makes every boundary case self-explanatory.
The line format is unchanged otherwise (same columns, same PASS/FAIL token), verified against the parser used for this audit,
so historical logs still parse and future logs cannot show a PASS-like number beside a FAIL.

## What this means for the 0.5 seed block

Seed 1's `mentions_a_name` is one of the 569: highly detectable, firing at 0.016 against the 0.02 floor, the next-rarest
concept in that arm firing at 0.043. It is a threshold verdict, not a lost capability, and it is recorded as an S5 FAIL
(`docs/history/NOGATE-4M-OPT05-SEEDS-PREDICTIONS.md`) rather than reclassified after the fact.

Raising or lowering the floor would reclassify 569 historical verdicts and is **not** done here: that is a project decision,
not a formatting fix.
