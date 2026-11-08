# 16M plain SGD at half the learning rate: 27.90% - the smaller-step gain does not transfer

`DATASCALE-16M-SGD-LR02.txt`, finished 21:22:59, exit 0, three epochs (36 min 10 s), `METHOD: standard`, header confirms
`lr 0.2 decaying linearly to 0.1`.

    16M windows, gates off, seed 0, 3 epochs, plain SGD at lr 0.2 -> 0.1
    VAL    27.90%      ppl 91.17      concepts 36/36
    baseline (same rung, default lr 0.4 -> 0.2): 28.30% / ppl 80.15 / 36-36

## Q1-Q5

| # | prediction | result | verdict |
|---|---|---|---|
| Q1 | \|delta\| from 28.30 under 1.5 pp | **-0.40 pp** | **PASS** |
| Q2 | diagnostic: does the smaller-step gain generalise? | -0.40 pp | **TOO CLOSE TO CALL** on accuracy |
| Q3 | ppl <= 80.15 | **91.17** | **FAIL** |
| Q4 | 0 gate lines, METHOD standard | 0 / 0, standard | **PASS** (after a grader fix, below) |
| Q5 | concepts >= 36 | 36/36 | **PASS** |

## What this means, and what it does not

On **accuracy** the arm is 0.40 pp below the default-lr twin, which is inside a one-seed margin - so the honest headline is not
"lr 0.2 is worse", it is **"lr 0.2 buys nothing measurable on accuracy"**. On **calibration** it is unambiguous: ppl **91.17**
against 80.15, an 11.02 point regression, larger than anything the accuracy comparison could hide.

Together with the earlier arms that is enough to scope the finding:

    our rule, halving the step       +2.32 / +2.12 / +2.18 pp at 4M / 8M / 16M
    plain SGD, halving the lr        -0.40 pp accuracy, +11.02 ppl worse

**The smaller-step gain is a property of this project's relgrad rule, not of the architecture or the task.** Every sentence
that presented it as a general "smaller steps help here" must now say `--method ours`. That was the point of Q2 being written as a
diagnostic rather than a bet.

## A grader bug this arm exposed

The first grading run reported **Q4 FAIL - 1 gate line**. It was my grader, not the arm: it counted any line containing
`agreement-step` or `gate-step`, and the log's own authoritative summary line reads
`MECHANICAL: agreement-step lines=0  gate-step lines=0`. So a clean run was marked as violating its own invariant.

Fixed by reading that summary line (`MECHANICAL: agreement-step lines=(\d+) gate-step lines=(\d+)`) and only falling back to
counting violation lines if the summary is absent. Verified both ways: the real log now passes with 0, and a fixture with
`agreement-step lines=2` still fails. This is the "a right number, a wrong verdict" class again - and it was inside the tool
written to catch it.

## Limits

* One seed each; the accuracy margin cannot settle 0.40 pp.
* Single knob (lr). A higher lr was not tried and is not planned unless something else points at it.
* Gates off, width d=256.
