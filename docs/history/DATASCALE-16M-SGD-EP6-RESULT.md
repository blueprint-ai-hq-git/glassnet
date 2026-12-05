# 16M plain SGD, six epochs: 28.61% - a new ladder best, bought with calibration more than accuracy

`DATASCALE-16M-SGD-EP6.txt`, finished 10:03:26, exit 0, six epochs, `METHOD: standard`, lr 0.4 decaying to 0.2 over the run.

    16M windows, gates off, seed 0, plain SGD, SIX epochs
    VAL    28.61%      ppl 72.25      concepts 36/36
    three-epoch twin at the same rung: 28.30% / ppl 80.15 / 36/36
    path   27.27 (96.20) 27.81 (83.79) 28.17 (78.83) 28.46 (75.46) 28.46 (73.91) 28.61 (72.25)

## E1-E5

| # | prediction | result | verdict |
|---|---|---|---|
| E1 | six epochs beat three (28.30) | **28.61%** | **PASS**, +0.31 pp |
| E2 | lands 28.2 - 29.6 | 28.61 | **PASS** |
| E3 | ppl < 80.15 | **72.25** | **PASS**, 7.90 better |
| E4 | 0 gate lines, METHOD standard, lr 0.4 | 0 / standard / 0.4 | **PASS** |
| E5 | concepts >= 36 | 36/36 | **PASS** |

## What it actually bought

**+0.31 pp of accuracy and 7.90 points of perplexity.** The accuracy gain is inside a one-seed margin and must be reported as a
magnitude, not a settled effect. The calibration gain is not small: 72.25 is the second-best perplexity this capped-window ladder has produced, behind only
our own rule's 16M/0.5 arm at 71.69 (`lens/runs/DATASCALE-16M-OURS05.txt:226`) - which is worth remembering before reading
SGD's calibration as a win for SGD.

The epoch path says the same thing twice: accuracy moved at epochs 1, 2, 3 (27.27 -> 27.81 -> 28.17) and then **stopped**
(28.46, 28.46, 28.61), while perplexity fell at every one of the six epochs (96.20 -> 72.25, monotone). So epochs 4-6 bought
confidence, not correctness. That is the shape to expect if the model's remaining error is not a matter of more passes over the
same 16M windows - which is what E1's failure condition would have implied at the extreme.

**The confound, stated as planned before the result:** `--lr-decay 0.5` decays *over the run*, so this arm is not "the
three-epoch arm continued". At the shared epoch 3 it sits at lr ~0.30 where the twin had already reached 0.20, and it finishes
at 0.20 where the twin finished. So the honest description is **"six passes at a gentler decay"**, not "six passes". Nothing in
this arm separates the two.

## Where the ladder stands

    16M plain SGD, 6 epochs   28.61%   <- best
    16M plain SGD, 3 epochs   28.30%
    16M our rule (0.5)        26.76%
    16M our rule (1.0)        24.58%

The head of the table moved by 0.31 pp today, and the rule ordering did not change. The one thing this arm rules out is "the
3-epoch arms were badly undertrained": doubling the passes bought under half a point of accuracy, so the ladder's data-scaling
reading is not sitting on a large training deficit.

## Cost

1 h 45 m 38 s wall (08:17:48 -> 10:03:26), of which **7 min (420 s)** was spent waiting for another owner's trainer
(`DATASCALE-16M-SGD-EP6.txt:72` logs the wait) and the rest under load 16-18 from a competing scan. Epoch times are upper bounds, not arm performance.

## Limits

* One seed; the accuracy margin is inside noise, the ppl gain is not.
* Epochs and decay shape are confounded (above).
* Gates off, d=256, 3.8M parameters.

## A grader bug this result exposed

The first grading run printed **"7/6 epochs"**. The runner appends the final epoch and final lines to its own log when it finishes,
so the grader's raw match count double-counted one line. Fixed to count *distinct* epoch numbers, and verified it now prints
"6/6" on the same log. Cosmetic, but a report that says an arm ran seven epochs out of six is exactly the kind of number that
erodes trust in the ones that matter.
